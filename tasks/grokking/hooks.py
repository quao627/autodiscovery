"""What task.yaml cannot say about grokking. No torch import. Agents never see this file."""
import math

LR = 1e-3
MAX_STEPS = 30_000
DOSE_CAP = 1.5
CRITICAL_DOSE = 1.9  # constant-lambda runs at p=97, frac=0.4 grok near this cumulative dose (calibration)
KNOWN = [dict(p=97, op="add", frac=f) for f in (0.35, 0.4, 0.45)] + [dict(p=59, op="add", frac=0.45)]
NEW = [dict(p=113, op="add", frac=0.35), dict(p=113, op="add", frac=0.4), dict(p=97, op="mul", frac=0.4), dict(p=113, op="mul", frac=0.35)]


def dose(wd, upto):
    """Cumulative lr * lambda over steps [0, upto)."""
    ends = [s for s, _ in wd[1:]] + [upto]
    return LR * sum(lam * max(0, min(e, upto) - s) for (s, lam), e in zip(wd, ends))


def step_at_dose(wd, target, cap=MAX_STEPS):
    """First step at which the cumulative dose reaches target, or None."""
    total = 0.0
    ends = [s for s, _ in wd[1:]] + [cap]
    for (s, lam), e in zip(wd, ends):
        e = min(e, cap)
        if e <= s:
            break
        gain = LR * lam * (e - s)
        if lam > 0 and total + gain >= target - 1e-12:
            return s + (target - total) / (LR * lam)
        total += gain
    return None


def seconds(c):
    """Measured with two slots per GPU, plus start-up."""
    rate = {8: 110, 16: 95, 32: 70}[c["seeds"]] / max(1.0, (c["p"] / 97) ** 2)
    return 10 + c["max_steps"] / rate


def check_recipe(c):
    if dose(c["wd"], MAX_STEPS) > DOSE_CAP + 1e-6:
        raise ValueError(f"total dose {dose(c['wd'], MAX_STEPS):.3f} is above {DOSE_CAP}")


def dose_clock(c):
    t = step_at_dose(c["wd"], CRITICAL_DOSE)
    return MAX_STEPS if t is None else max(200.0, min(MAX_STEPS, t))


BASELINES = {"dose clock": dose_clock}


def _lam(r, lo=0.3, hi=3.0):
    return round(math.exp(r.uniform(math.log(lo), math.log(hi))), 2)


def _step(r, lo, hi):
    return int(round(r.uniform(lo, hi), -2))


def _multi(r):
    """A schedule with three or more segments, and a natural comparison for it."""
    kind = r.choice(["pulses", "gap", "swap", "ramp"])
    if kind == "pulses":  # on/off pulses vs the same average held constant
        lam, on, off = _lam(r, 0.8), _step(r, 200, 700), _step(r, 200, 900)
        a = [[0, lam], [on, 0], [on + off, lam], [2 * on + off, 0], [2 * (on + off), lam]]
        return a, [[0, round(lam * on / (on + off), 3)], [2 * (on + off), lam]]
    if kind == "gap":  # a break in the middle vs the break moved to the start
        lam, t, g = _lam(r, 0.6), _step(r, 300, 1200), _step(r, 400, 2000)
        return [[0, lam], [t, 0], [t + g, lam]], [[0, 0], [g, lam]]
    if kind == "swap":  # same pieces, different order
        x, y, z, t = _lam(r), _lam(r), _lam(r), _step(r, 300, 900)
        return [[0, x], [t, y], [2 * t, z]], [[0, y], [t, x], [2 * t, z]]
    lam, t = _lam(r, 0.9), _step(r, 300, 900)  # ramp up vs ramp down, then the same tail
    q = [round(lam * f, 3) for f in (0.2, 0.6, 1.0)]
    return [[0, q[0]], [t, q[1]], [2 * t, q[2]]], [[0, q[2]], [t, q[1]], [2 * t, q[0]], [3 * t, q[2]]]


def _simple(r):
    """Schedules of the shapes agents could explore."""
    one = lambda: r.choice([lambda: [[0, _lam(r)]], lambda: [[0, 0], [_step(r, 300, 3000), _lam(r, 0.6)]],
                            lambda: [[0, _lam(r, 0.6)], [_step(r, 400, 2500), 0]],
                            lambda: [[0, _lam(r)], [_step(r, 300, 1500), _lam(r)]]])()
    a = one(); b = one()
    while b == a:
        b = one()
    return a, b


def exam_pairs(counts, r):
    """Families: composition (known setting, new shape), setting (new setting, known shape), both."""
    for family, n in counts.items():
        for i in range(n):
            where = (KNOWN if family == "composition" else NEW)[i % 4]
            a, b = (_simple if family == "setting" else _multi)(r)
            yield family, dict(where, wd=a), dict(where, wd=b)
