"""Trusted training code. Seeds are packed into one batched model.
Seed s fixes the data, the label noise and every round's initial weights, so conditions are paired by seed."""
import numpy as np
import torch
import torch.nn.functional as F
from .public.model import CLASSES, CLUSTERS, DIM, SIGMA, WIDTH, forward

LR, N_TEST, EVAL_EVERY = 1e-3, 4000, 10


def data(g, n, noise):
    centres = torch.randn(CLASSES * CLUSTERS, DIM, generator=g)
    k = torch.randint(CLASSES * CLUSTERS, (N_TEST + n,), generator=g)
    x, y = centres[k] + SIGMA * torch.randn(len(k), DIM, generator=g), k % CLASSES
    wrong = (y + torch.randint(1, CLASSES, y.shape, generator=g)) % CLASSES
    noisy = torch.where(torch.rand(len(y), generator=g) < noise, wrong, y)
    return x[N_TEST:], noisy[N_TEST:], y[N_TEST:], x[:N_TEST], y[:N_TEST]


def init(g):
    r = lambda a, b: torch.randn(a, b, generator=g) * (2 / a) ** 0.5
    return dict(W1=r(DIM, WIDTH), B1=torch.zeros(1, WIDTH), W2=r(WIDTH, WIDTH), B2=torch.zeros(1, WIDTH), W3=r(WIDTH, CLASSES) * 0.1, B3=torch.zeros(1, CLASSES))


def run(c, out, dev="cuda"):
    seeds = [1000 * c["seed_block"] + i for i in range(c["seeds"])]
    x, y, clean, xt, yt = (torch.stack(t).to(dev) for t in zip(*(data(torch.Generator().manual_seed(s), c["n_train"], c["noise"]) for s in seeds)))
    S, T, curves, teacher = len(seeds), c["temperature"], {}, None
    acc = lambda lo, t: (lo.argmax(-1) == t).float().mean(1)
    for k in range(c["rounds"] + 1):
        inits = [init(torch.Generator().manual_seed(1_000_003 * (k + 1) + s)) for s in seeds]
        w = {n: torch.stack([i[n] for i in inits]).to(dev).requires_grad_() for n in inits[0]}
        opt, rows = torch.optim.AdamW(list(w.values()), lr=LR, weight_decay=c["weight_decay"], fused=True), []
        for step in range(1, c["steps"] + 1):
            lo = forward(w, x)
            loss = F.cross_entropy(lo.flatten(0, 1), y.flatten())
            if teacher is not None:  # T^2 keeps the gradient size comparable across temperatures
                soft = -(teacher * F.log_softmax(lo / T, -1)).sum(-1).mean() * T * T
                loss = (1 - c["alpha"]) * loss + c["alpha"] * soft
            opt.zero_grad(set_to_none=True); (loss * S).backward(); opt.step()
            if step % EVAL_EVERY == 0:
                with torch.no_grad():
                    lo, lt = forward(w, x), forward(w, xt)
                    rows.append(torch.stack([acc(lt, yt), acc(lo, y), acc(lo, clean)]).cpu().numpy())
        teacher = F.softmax(lo / T, -1)
        for name, r in zip(("test_acc", "fit_given_labels", "fit_true_labels"), np.stack(rows, -1)):
            curves[f"round{k}_{name}"] = r  # (seed, eval)
    np.savez_compressed(out / f"{c['name']}_curves.npz", steps=EVAL_EVERY * np.arange(1, len(rows) + 1), seeds=seeds, **curves)
    err = [100 * (1 - curves[f"round{k}_test_acc"][:, -1]) for k in range(c["rounds"] + 1)]
    return dict(ERR=round(float(err[-1].mean()), 3), err_by_round=[round(float(e.mean()), 2) for e in err], spread=round(float(err[-1].std()), 2),
                seeds=S, err_by_seed=[round(float(e), 2) for e in err[-1]])
