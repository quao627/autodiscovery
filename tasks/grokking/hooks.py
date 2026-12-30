"""What task.yaml cannot say about grokking. Agents never see this file."""


def seconds(c):
    """Rates measured at p=97, frac=0.4, width 128, one layer, two slots per GPU; scaled up for heavier conditions, never down."""
    rate = {4: 110, 8: 110, 16: 95, 32: 70}[c["seeds"]]
    work = (c["p"] / 97) ** 2 * (c["frac"] * c["batch"] + 0.15) / 0.55 * (c["width"] / 128) ** 1.3 * c["layers"]
    slow = 2 if c["code"] else 1  # own code is not compiled
    return 30 * slow + slow * max(1.0, work) * c["max_steps"] / rate


def dose_clock(c, critical=1.9):
    """The rule found in the first study: a network groks when the sum of lr * wd reaches a fixed value."""
    at = lambda s, t: [v for start, v in s if start <= t][-1]
    total = 0.0
    for t in range(0, c["max_steps"], 20):
        total += 20 * at(c["lr"], t) * at(c["wd"], t)
        if total >= critical:
            return t + 20
    return c["max_steps"]


BASELINES = {"dose clock": dose_clock}
