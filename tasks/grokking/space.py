"""What a condition is, and which conditions agents may run. No torch import: also used by the controller."""
LR = 1e-3
EVAL_EVERY = 100
MAX_STEPS = 30_000
LAMBDA_MAX = 3.0

EXPLORE = dict(p=(59, 97), op=("add",), frac=(0.3, 0.5), max_segments=2, seeds=(8, 16, 32), blocks=(0, 1, 2, 3))


def normalise(c, space=EXPLORE):
    """Validate one condition and return it in canonical form. Raises ValueError with a message for the agent."""
    extra = set(c) - {"name", "p", "op", "frac", "wd", "seeds", "seed_block", "max_steps", "run_to_end"}
    if extra:
        raise ValueError(f"unknown fields {sorted(extra)}")
    try:
        out = dict(name=str(c["name"]), p=int(c.get("p", 97)), op=str(c.get("op", "add")), frac=round(float(c.get("frac", 0.4)), 4),
                   seeds=int(c.get("seeds", 32)), seed_block=int(c.get("seed_block", 0)),
                   max_steps=int(c.get("max_steps", MAX_STEPS)), run_to_end=bool(c.get("run_to_end", False)))
        wd = [[int(a), float(b)] for a, b in c["wd"]]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"malformed condition: {e!r}") from None
    for key, name in (("p", "p"), ("op", "op"), ("seeds", "seeds"), ("seed_block", "blocks")):
        if out[key] not in space[name]:
            raise ValueError(f"{key}={out[key]!r} is not available; allowed: {space[name]}")
    if not space["frac"][0] <= out["frac"] <= space["frac"][1]:
        raise ValueError(f"frac must be within {space['frac']}")
    if not 200 <= out["max_steps"] <= MAX_STEPS or out["max_steps"] % EVAL_EVERY:
        raise ValueError(f"max_steps must be a multiple of {EVAL_EVERY} between 200 and {MAX_STEPS}")
    if not 1 <= len(wd) <= space["max_segments"]:
        raise ValueError(f"wd needs 1 to {space['max_segments']} segments")
    if wd[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(wd, wd[1:])):
        raise ValueError("wd segments are [start_step, lambda]; the first starts at 0 and starts must increase")
    if any(not 0 <= lam <= LAMBDA_MAX for _, lam in wd):
        raise ValueError(f"lambda must be within [0, {LAMBDA_MAX}]")
    out["wd"] = wd
    return out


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


def estimate_seconds(c):
    """Upper bound on seconds in one GPU slot, used to reserve budget. Measured with two slots per GPU, plus start-up."""
    rate = {8: 110, 16: 95, 32: 70}[c["seeds"]] / max(1.0, (c["p"] / 97) ** 2)
    return 10 + c["max_steps"] / rate
