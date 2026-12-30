"""Trusted training code. Usage: python -m tasks.grokking.run job.json outdir
job = {"conditions": [normalised condition, ...]}. Seeds are packed into one batched model.
Seed s fixes both the data split and the initial weights, whatever the condition, so conditions are paired by seed."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .space import LR, EVAL_EVERY
from .measure import summarise
from .public.model import D, M, forward

BETAS, EPS = (0.9, 0.98), 1e-8
CKPT_SEEDS, N_CKPT = 4, 8
GROUPS = {"embed": ("E", "Pos"), "attn": ("Q", "K", "V", "O"), "mlp": ("W1", "B1", "W2"), "unembed": ("U",)}


def data(p, op):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    y = (a + b) % p if op == "add" else (a * b) % p
    return torch.stack([a, b, torch.full_like(a, p)], 1), y


def init_seed(seed, p, frac):
    g = torch.Generator().manual_seed(1_000_003 * seed + p)
    n = int(frac * p * p)
    perm = torch.randperm(p * p, generator=g)
    r = lambda *s, fan: torch.randn(*s, generator=g) * fan ** -0.5
    w = dict(E=r(p + 1, D, fan=D), Pos=r(3, D, fan=D), Q=r(D, D, fan=D), K=r(D, D, fan=D), V=r(D, D, fan=D), O=r(D, D, fan=D),
             W1=r(D, M, fan=D), B1=torch.zeros(1, M), W2=r(M, D, fan=M), U=r(D, p, fan=D))
    return perm[:n], perm[n:], w


def lam_at(wd, step):
    lam = 0.0
    for s, l in wd:
        if step >= s:
            lam = l
    return lam


def run_condition(c, out, fwd, dev="cuda"):
    t0 = time.time()
    seeds = [1000 * c["seed_block"] + i for i in range(c["seeds"])]
    inits = [init_seed(s, c["p"], c["frac"]) for s in seeds]
    X, Y = (t.to(dev) for t in data(c["p"], c["op"]))
    tr, te = (torch.stack([i[j] for i in inits]).to(dev) for j in (0, 1))
    w = {k: torch.stack([i[2][k] for i in inits]).to(dev).requires_grad_() for k in inits[0][2]}
    opt = torch.optim.AdamW(list(w.values()), lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0, fused=True)
    S, amp = len(seeds), torch.autocast("cuda", torch.bfloat16)
    xtr, ytr, xte, yte = X[tr], Y[tr], X[te], Y[te]
    curves = {k: [] for k in ("train_loss", "train_acc", "test_loss", "test_acc", *(f"norm_{g}" for g in GROUPS))}
    ckpt_at = {EVAL_EVERY * round(c["max_steps"] * f / EVAL_EVERY) for f in np.geomspace(0.01, 1, N_CKPT)}
    done = [False] * S
    loss_of = lambda lo, y: F.cross_entropy(lo.float().flatten(0, 1), y.flatten(), reduction="none").view(S, -1).mean(1)
    for step in range(c["max_steps"]):
        opt.param_groups[0]["weight_decay"] = lam_at(c["wd"], step)
        with amp:
            lo = fwd(w, xtr)
        loss = loss_of(lo, ytr)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        n = step + 1
        if n % EVAL_EVERY == 0:
            with torch.no_grad(), amp:
                lt, lv = fwd(w, xtr), fwd(w, xte)
            with torch.no_grad():
                row = [loss_of(lt, ytr), (lt.argmax(-1) == ytr).float().mean(1), loss_of(lv, yte), (lv.argmax(-1) == yte).float().mean(1)]
                row += [sum(w[k].flatten(1).square().sum(1) for k in ks).sqrt() for ks in GROUPS.values()]
                row = torch.stack(row).cpu().tolist()
            for k, r in zip(curves, row):
                curves[k].append(r)
            acc = curves["test_acc"]
            if len(acc) > 1:
                done = [d or (a >= 0.95 and b >= 0.95) for d, a, b in zip(done, acc[-1], acc[-2])]
            stop = all(done) and not c["run_to_end"]
            if n in ckpt_at or stop or n == c["max_steps"]:
                torch.save({"step": n, "seeds": seeds[:CKPT_SEEDS], "train_idx": tr[:CKPT_SEEDS].cpu(),
                            **{k: v[:CKPT_SEEDS].detach().half().cpu() for k, v in w.items()}}, out / f"{c['name']}_step{n}.pt")
            if stop:
                break
    arr = {k: np.array(v, dtype=np.float32).T for k, v in curves.items()}  # (seed, eval)
    np.savez_compressed(out / f"{c['name']}_curves.npz", steps=EVAL_EVERY * np.arange(1, arr["test_acc"].shape[1] + 1), seeds=seeds, **arr)
    s = summarise(arr["test_acc"].tolist(), arr["train_acc"].tolist(), c["max_steps"])
    return dict(condition=c, **s, steps_run=n, seconds=round(time.time() - t0, 2))


def main(job, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    fwd = torch.compile(forward, dynamic=False)
    res = {}
    for c in json.loads(Path(job).read_text())["conditions"]:
        res[c["name"]] = run_condition(c, out, fwd)
        tmp = out / "summary.tmp"; tmp.write_text(json.dumps(res)); tmp.rename(out / "summary.json")


if __name__ == "__main__":
    main(*sys.argv[1:3])
