"""Trains one condition with many seeds at once: python train.py condition.json outdir"""
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

EVERY, HOLD, HEADS, GROUPS = 20, 5, 4, ("embed", "attn", "mlp", "unembed")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def data(p, op):
    a, b = (t.flatten() for t in torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij"))
    return torch.stack([a, b, torch.full_like(a, p)], 1), eval(op, {}, dict(a=a, b=b)) % p


def forward(w, x):
    """x: (seed, example, 3 tokens). The answer is read at the last token."""
    S, N, _ = x.shape
    lin = lambda h, m: torch.bmm(h.flatten(1, 2), m).view(S, N, h.shape[2], -1)
    h = w["embed.E"][torch.arange(S, device=x.device)[:, None, None], x] + w["embed.Pos"][:, None]
    layers = sum(k.endswith(".Q") for k in w)
    for l in range(layers):
        to = h[:, :, -1:] if l == layers - 1 else h
        q, k, v = (lin(z, w[f"attn{l}.{m}"]).unflatten(-1, (HEADS, -1)).transpose(2, 3) for m, z in (("Q", to), ("K", h), ("V", h)))
        att = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        h = to + lin((att @ v).transpose(2, 3).flatten(3), w[f"attn{l}.O"])
        h = h + lin(torch.relu(lin(h, w[f"mlp{l}.W1"]) + w[f"mlp{l}.B1"][:, None]), w[f"mlp{l}.W2"])
    return torch.bmm(h[:, :, -1], w["unembed.U"])


def init(seed, c):
    """Everything random about a seed: data split, weights, wrong labels."""
    p, D, g = c["p"], c["width"], torch.Generator().manual_seed(1_000_003 * seed + c["p"])
    n, perm = int(c["frac"] * p * p), torch.randperm(p * p, generator=g)
    r = lambda a, b, fan: torch.randn(a, b, generator=g) * fan ** -0.5 * c["init_scale"]
    w = {"embed.E": r(p + 1, D, D), "embed.Pos": r(3, D, D)}
    for l in range(c["layers"]):
        w |= {f"attn{l}.{k}": r(D, D, D) for k in "QKVO"}
        w |= {f"mlp{l}.W1": r(D, 4 * D, D), f"mlp{l}.B1": torch.zeros(1, 4 * D), f"mlp{l}.W2": r(4 * D, D, 4 * D)}
    w["unembed.U"] = r(D, p, D)
    wrong = (torch.rand(n, generator=g) < c["label_noise"]) * torch.randint(1, p, (n,), generator=g)
    return perm[:n], perm[n:], wrong, w


def losses(kind):
    ce = lambda logits, y, w, step: F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(y.shape).mean(1)
    mse = lambda logits, y, w, step: (logits - F.one_hot(y, logits.shape[-1])).square().sum(-1).mean(1)
    return dict(ce=ce, mse=mse)[kind]


def run(c, out):
    at = lambda schedule, step: [v for s, v in schedule if s <= step][-1]
    group = lambda name: name.split(".")[0].rstrip("0123456789")
    own = dict(torch=torch, F=F, math=math)
    exec(compile(c["code"], "code", "exec"), own)

    seeds = [1000 * c["seed_block"] + i for i in range(c["seeds"])]
    inits = [init(s, c) for s in seeds]
    X, Y = (t.to(DEV) for t in data(c["p"], c["op"]))
    tr, te, wrong = (torch.stack([i[j] for i in inits]).to(DEV) for j in range(3))
    xtr, ytr, xte, yte = X[tr], (Y[tr] + wrong) % c["p"], X[te], Y[te]
    w = {k: torch.stack([i[3][k] for i in inits]).to(DEV) for k in inits[0][3]}
    w = {k: v.detach().to(DEV, copy=True).requires_grad_() for k, v in own.get("init", lambda w: w)(w).items()}
    fwd = own.get("forward") or (torch.compile(forward, dynamic=False) if DEV == "cuda" else forward)
    loss_fn, ce, state = own.get("loss", losses(c["loss"])), losses("ce"), {}
    opt = torch.optim.AdamW([dict(params=[v], mult=c.get(f"wd_{group(k)}", 1)) for k, v in w.items()], betas=(c["beta1"], c["beta2"]), fused=DEV == "cuda")

    S, n = tr.shape
    size, rng, rows = max(1, round(c["batch"] * n)), torch.Generator(DEV).manual_seed(c["seed_block"]), torch.arange(S, device=DEV)[:, None]
    amp = torch.autocast(DEV, torch.bfloat16)
    names = ["train_loss", "train_acc", "test_loss", "test_acc", *(f"norm_{g}" for g in GROUPS)]
    save_at = {EVERY * round(c["max_steps"] * f / EVERY) for f in np.geomspace(0.01, 1, 8)}
    curves, held, grok = [], np.zeros(S, int), np.full(S, c["max_steps"])
    done = np.zeros(S, bool)
    for step in range(1, c["max_steps"] + 1):
        x, y = xtr, ytr
        if size < n:
            pick = torch.randint(n, (S, size), generator=rng, device=DEV)
            x, y = xtr[rows, pick], ytr[rows, pick]
        with amp:
            logits = fwd(w, x)
        opt.zero_grad(set_to_none=True)
        loss_fn(logits.float(), y, w, step - 1).sum().backward()
        with torch.no_grad():
            g = {k: torch.zeros_like(v) if v.grad is None else v.grad for k, v in w.items()}
            if "grads" in own:
                g = own["grads"](g, w, step - 1, state)
            if "update" in own:
                own["update"](w, g, step - 1, state)
            else:
                for k, v in w.items():
                    v.grad = g[k]
                for pg in opt.param_groups:
                    pg["lr"], pg["weight_decay"] = at(c["lr"], step - 1), at(c["wd"], step - 1) * pg["mult"]
                opt.step()
            if step % EVERY:
                continue
            with amp:
                a, b = fwd(w, xtr).float(), fwd(w, xte).float()
            row = [ce(a, ytr, w, step), (a.argmax(-1) == ytr).float().mean(1), ce(b, yte, w, step), (b.argmax(-1) == yte).float().mean(1)]
            row += [sum((v.flatten(1).square().sum(1) for k, v in w.items() if group(k) == g), torch.zeros(S, device=DEV)).sqrt() for g in GROUPS]
        curves.append(torch.stack(row).cpu().numpy())
        held = np.where(curves[-1][3] >= 0.95, held + 1, 0)
        new = (held == HOLD) & ~done
        grok[new], done = step - (HOLD - 1) * EVERY, done | new
        if step in save_at or done.all():
            torch.save(dict(step=step, seeds=seeds[:4], train_idx=tr[:4].cpu(), w={k: v[:4].detach().half().cpu() for k, v in w.items()}), out / f"step{step}.pt")
        if done.all():
            break
    np.savez_compressed(out / "curves.npz", steps=EVERY * np.arange(1, len(curves) + 1), **{k: np.stack([r[i] for r in curves], 1) for i, k in enumerate(names)})
    # a seed that never groks counts as 30,000 however early the run was stopped
    grok = np.where(done, grok, 30_000)
    return dict(G=round(float(np.exp(np.log(grok).mean())), 1), grokked=int(done.sum()), seeds=S, steps_run=step, grok_steps=[int(s) if d else None for s, d in zip(grok, done)])


if __name__ == "__main__":
    out = Path(sys.argv[2])
    result = run(json.loads(Path(sys.argv[1]).read_text()), out)
    (out / "result.json").write_text(json.dumps(result))
