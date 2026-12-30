"""Fixed measurement. Agents cannot change it."""
import math, statistics
from .space import EVAL_EVERY

THRESHOLD, HOLD = 0.95, 2


def first_step(acc, threshold=THRESHOLD, hold=HOLD):
    """First eval step at which acc >= threshold for `hold` evals in a row. acc[i] is measured at step (i+1)*EVAL_EVERY."""
    run = 0
    for i, a in enumerate(acc):
        run = run + 1 if a >= threshold else 0
        if run == hold:
            return (i + 2 - hold) * EVAL_EVERY
    return None


def summarise(test_acc, train_acc, max_steps):
    """test_acc/train_acc: per-seed lists over evals. A seed that never groks counts as max_steps.
    G, the headline number, is the geometric mean of grok steps over seeds."""
    grok = [first_step(a) for a in test_acc]
    mem = [first_step(a, 0.99, 1) for a in train_acc]
    n = len(grok)
    k = sum(g is not None for g in grok)
    filled = [max_steps if g is None else g for g in grok]
    med = statistics.median(filled)
    geo = math.exp(sum(math.log(x) for x in filled) / n)
    return dict(G=round(geo, 1), median_grok_step=med if 2 * k > n else None, grokked=k, seeds=n,
                grok_steps=grok, memorised_steps=mem, final_test_acc=[round(a[-1], 4) for a in test_acc],
                peak_test_acc=[round(max(a), 4) for a in test_acc], max_steps=max_steps)
