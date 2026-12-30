"""Trains one condition with many seeds at once: python train.py condition.json outdir"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

INPUTS, CLASSES, CLUSTERS, WIDTH, N_TEST, EVERY = 32, 10, 5, 256, 4000, 10
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def data(seed, n, noise):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(CLASSES * CLUSTERS, INPUTS, generator=g)
    k = torch.randint(CLASSES * CLUSTERS, (N_TEST + n,), generator=g)
    x, y = centres[k] + torch.randn(len(k), INPUTS, generator=g), k % CLASSES
    wrong = (y + torch.randint(1, CLASSES, y.shape, generator=g)) % CLASSES
    given = torch.where(torch.rand(len(y), generator=g) < noise, wrong, y)
    return x[N_TEST:], given[N_TEST:], y[N_TEST:], x[:N_TEST], y[:N_TEST]


def init(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda a, b: torch.randn(a, b, generator=g) * (2 / a) ** 0.5
    return dict(W1=r(INPUTS, WIDTH), B1=torch.zeros(1, WIDTH), W2=r(WIDTH, WIDTH), B2=torch.zeros(1, WIDTH), W3=r(WIDTH, CLASSES) * 0.1, B3=torch.zeros(1, CLASSES))


def forward(w, x):
    h = torch.relu(torch.bmm(x, w["W1"]) + w["B1"])
    h = torch.relu(torch.bmm(h, w["W2"]) + w["B2"])
    return torch.bmm(h, w["W3"]) + w["B3"]


def run(c, out):
    seeds = [1000 * c["seed_block"] + i for i in range(c["seeds"])]
    x, given, true, xt, yt = (torch.stack(t).to(DEV) for t in zip(*(data(s, c["n_train"], c["noise"]) for s in seeds)))
    acc = lambda logits, y: (logits.argmax(-1) == y).float().mean(1)
    a, T, teacher, curves, err = c["alpha"], c["temperature"], None, {}, []
    for k in range(c["rounds"] + 1):
        ws = [init(1_000_003 * (k + 1) + s) for s in seeds]
        w = {n: torch.stack([i[n] for i in ws]).to(DEV).requires_grad_() for n in ws[0]}
        opt, rows = torch.optim.AdamW(list(w.values()), lr=1e-3, weight_decay=c["weight_decay"], fused=DEV == "cuda"), []
        for step in range(1, c["steps"] + 1):
            logits = forward(w, x)
            loss = F.cross_entropy(logits.flatten(0, 1), given.flatten())
            if teacher is not None:
                loss = (1 - a) * loss - a * T * T * (teacher * F.log_softmax(logits / T, -1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            (loss * len(seeds)).backward()
            opt.step()
            if step % EVERY == 0 or step == c["steps"]:
                with torch.no_grad():
                    logits = forward(w, x)
                    rows.append(torch.stack([acc(forward(w, xt), yt), acc(logits, given), acc(logits, true)]).cpu().numpy())
        teacher = F.softmax(logits / T, -1)
        curves |= {f"round{k}_{n}": r for n, r in zip(("test_acc", "fit_given", "fit_true"), np.stack(rows, -1))}
        err.append(100 * (1 - rows[-1][0]))
    np.savez_compressed(out / "curves.npz", **curves)
    return dict(ERR=round(float(err[-1].mean()), 3), err_by_round=[round(float(e.mean()), 2) for e in err], seeds=len(seeds), err_by_seed=[round(float(e), 2) for e in err[-1]])


if __name__ == "__main__":
    out = Path(sys.argv[2])
    result = run(json.loads(Path(sys.argv[1]).read_text()), out)
    (out / "result.json").write_text(json.dumps(result))
