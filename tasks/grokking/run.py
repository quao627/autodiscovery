"""Training code. Seeds are packed into one batched model.
Seed s fixes the data split and the initial weights, whatever the recipe, so conditions are paired by seed."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .measure import EVAL_EVERY, HOLD, THRESHOLD, summarise
from .public.model import OPS, data, forward

OPS = dict(OPS, mul=lambda a, b: a * b, quad=lambda a, b: a * a + a * b + b * b)
CKPT_SEEDS, N_CKPT = 4, 8
GROUPS = ("embed", "attn", "mlp", "unembed")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")
compiled = torch.compile(forward, dynamic=False) if DEV == "cuda" else forward


def init_seed(seed, c):
    p, D, g = c["p"], c["width"], torch.Generator().manual_seed(1_000_003 * seed + c["p"])
    n, perm = int(c["frac"] * p * p), torch.randperm(p * p, generator=g)
    r = lambda a, b, fan: torch.randn(a, b, generator=g) * fan ** -0.5 * c["init_scale"]
    w = {"embed.E": r(p + 1, D, D), "embed.Pos": r(3, D, D)}
    for l in range(c["layers"]):
        w |= {f"attn{l}.{k}": r(D, D, D) for k in "QKVO"}
        w |= {f"mlp{l}.W1": r(D, 4 * D, D), f"mlp{l}.B1": torch.zeros(1, 4 * D), f"mlp{l}.W2": r(4 * D, D, 4 * D)}
    w["unembed.U"] = r(D, p, D)
    wrong = torch.rand(n, generator=g) < c["label_noise"]
    return perm[:n], perm[n:], w, wrong * torch.randint(1, p, (n,), generator=g)


def group(name):
    return name.split(".")[0].rstrip("0123456789")


def at(schedule, step):
    return [v for s, v in schedule if s <= step][-1]


def default_loss(kind):
    def loss(logits, y, w, step):
        if kind == "mse":
            return (logits - F.one_hot(y, logits.shape[-1])).square().sum(-1).mean(1)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(y.shape).mean(1)
    return loss


def run(c, out):
    own = dict(torch=torch, F=F, math=math)
    exec(compile(c["code"], "code", "exec"), own)
    seeds = [1000 * c["seed_block"] + i for i in range(c["seeds"])]
    inits = [init_seed(s, c) for s in seeds]
    X, Y = (t.to(DEV) for t in data(c["p"], c["op"], OPS))
    tr, te, shift = (torch.stack([i[j] for i in inits]).to(DEV) for j in (0, 1, 3))
    xtr, ytr, xte, yte = X[tr], (Y[tr] + shift) % c["p"], X[te], Y[te]
    w = {k: torch.stack([i[2][k] for i in inits]).to(DEV) for k in inits[0][2]}
    if "init" in own:
        w = own["init"](w)
    w = {k: v.detach().to(DEV, copy=True).requires_grad_() for k, v in w.items()}
    fwd, loss_fn, state = own.get("forward", compiled), own.get("loss", default_loss(c["loss"])), {}
    mult = {g: c[f"wd_{g}"] for g in GROUPS}
    opt = torch.optim.AdamW([dict(params=[v], mult=mult.get(group(k), 1.0)) for k, v in w.items()], betas=(c["beta1"], c["beta2"]), fused=DEV == "cuda")
    S, n_tr = tr.shape
    size, rng = max(1, round(c["batch"] * n_tr)), torch.Generator(DEV).manual_seed(c["seed_block"])
    row_of, amp = torch.arange(S, device=DEV)[:, None], torch.autocast(DEV, torch.bfloat16)
    curves = {k: [] for k in ("train_loss", "train_acc", "test_loss", "test_acc", *(f"norm_{g}" for g in GROUPS))}
    ckpt_at = {EVAL_EVERY * max(1, round(c["max_steps"] * f / EVAL_EVERY)) for f in np.geomspace(0.01, 1, N_CKPT)}
    held, done, ce = np.zeros(S, int), np.zeros(S, bool), default_loss("ce")
    for step in range(c["max_steps"]):
        x, y = xtr, ytr
        if size < n_tr:
            pick = torch.randint(n_tr, (S, size), generator=rng, device=DEV); x, y = xtr[row_of, pick], ytr[row_of, pick]
        with amp:
            logits = fwd(w, x)
        opt.zero_grad(set_to_none=True)
        loss_fn(logits.float(), y, w, step).sum().backward()
        with torch.no_grad():
            g = {k: torch.zeros_like(v) if v.grad is None else v.grad for k, v in w.items()}
            if "grads" in own:
                g = own["grads"](g, w, step, state)
            for k, v in w.items():
                v.grad = g[k]
            if "update" in own:
                own["update"](w, g, step, state)
            else:
                lr, wd = at(c["lr"], step), at(c["wd"], step)
                for pg in opt.param_groups:
                    pg["lr"], pg["weight_decay"] = lr, wd * pg["mult"]
                opt.step()
        n = step + 1
        if n % EVAL_EVERY == 0:
            with torch.no_grad():
                with amp:
                    lt, lv = fwd(w, xtr).float(), fwd(w, xte).float()
                row = [ce(lt, ytr, w, n), (lt.argmax(-1) == ytr).float().mean(1), ce(lv, yte, w, n), (lv.argmax(-1) == yte).float().mean(1)]
                row += [sum((v.flatten(1).square().sum(1) for k, v in w.items() if group(k) == g), torch.zeros(S, device=DEV)).sqrt() for g in GROUPS]
            for k, r in zip(curves, torch.stack(row).cpu().numpy()):
                curves[k].append(r)
            held = np.where(curves["test_acc"][-1] >= THRESHOLD, held + 1, 0); done |= held >= HOLD
            stop = n == c["max_steps"] or (done.all() and not c["run_to_end"])
            if n in ckpt_at or stop:
                torch.save(dict(step=n, seeds=seeds[:CKPT_SEEDS], train_idx=tr[:CKPT_SEEDS].cpu(), w={k: v[:CKPT_SEEDS].detach().half().cpu() for k, v in w.items()}), out / f"{c['name']}_step{n}.pt")
            if stop:
                break
    arr = {k: np.array(v, dtype=np.float32).T for k, v in curves.items()}  # (seed, eval)
    np.savez_compressed(out / f"{c['name']}_curves.npz", steps=EVAL_EVERY * np.arange(1, arr["test_acc"].shape[1] + 1), seeds=seeds, **arr)
    return dict(summarise(arr["test_acc"].tolist(), arr["train_acc"].tolist(), c["max_steps"]), steps_run=n)
