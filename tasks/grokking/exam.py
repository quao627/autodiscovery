"""Held-out exam. Agents never see this file, its questions or its answers. Built from a fixed seed, before any agent runs."""
import json, math, random
from .space import MAX_STEPS, dose, normalise, step_at_dose

SPACE = dict(p=(59, 97, 113), op=("add", "mul"), frac=(0.3, 0.5), max_segments=6, seeds=(32,), blocks=(100, 101))
DOSE_CAP = 1.5
CRITICAL_DOSE = 1.9  # constant-lambda runs at p=97, frac=0.4 grok near this cumulative dose (calibration)
KNOWN = [dict(p=97, op="add", frac=f) for f in (0.35, 0.4, 0.45)] + [dict(p=59, op="add", frac=0.45)]
NEW = [dict(p=113, op="add", frac=0.35), dict(p=113, op="add", frac=0.4), dict(p=97, op="mul", frac=0.4), dict(p=113, op="mul", frac=0.35)]
RECIPE_SETTINGS = [dict(p=113, op="add", frac=0.35), dict(p=97, op="mul", frac=0.4), dict(p=113, op="mul", frac=0.4), dict(p=97, op="add", frac=0.38)]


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


def build(counts=(16, 12, 12), seed=20261228):
    """Returns (pairs, conditions). Families: composition (known setting, new shape), setting (new setting, known shape), both."""
    r, pairs, conds = random.Random(seed), [], {}
    for family, n in zip(("composition", "setting", "both"), counts):
        for i in range(n):
            where = (KNOWN if family == "composition" else NEW)[i % 4]
            names = []
            for wd in (_simple if family == "setting" else _multi)(r):
                name = f"Q{len(conds) + 1:02d}"
                conds[name] = normalise(dict(where, name=name, wd=wd, seeds=32, seed_block=100), SPACE)
                names.append(name)
            pairs.append(dict(family=family, a=names[0], b=names[1]))
    return pairs, conds


def clock_law(c):
    t = step_at_dose(c["wd"], CRITICAL_DOSE)
    return MAX_STEPS if t is None else max(200.0, min(MAX_STEPS, t))


def recipe(setting, wd, name, block=101):
    """Validate a recipe chosen in the exam. Raises ValueError when it breaks the rules."""
    c = normalise(dict(setting, name=name, wd=wd, seeds=32, seed_block=block), dict(SPACE, max_segments=3))
    if dose(c["wd"], MAX_STEPS) > DOSE_CAP + 1e-6:
        raise ValueError(f"total dose {dose(c['wd'], MAX_STEPS):.3f} is above {DOSE_CAP}")
    return c


def pair_errors(pairs, pred, truth):
    """|predicted - true| log2 ratio for every pair. pred/truth map condition name to G."""
    lr = lambda g, q: math.log2(g[q["a"]] / g[q["b"]])
    return [abs(lr(pred, q) - lr(truth, q)) for q in pairs]


def describe(c):
    return json.dumps({k: c[k] for k in ("p", "op", "frac", "wd")})
