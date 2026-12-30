"""The network, exactly as trained. Runs on CPU, so you can load checkpoints and probe them.

    ck = torch.load("results/E001/A_step1000.pt"); w = {k: v.float() for k, v in ck["w"].items()}
    x, y = data(97, "add"); logits = forward(w, x[None].expand(len(ck["seeds"]), -1, -1))   # (seed, example, class)
ck["train_idx"][s] lists the rows of data(p, op) that seed s trained on; all other rows are its test set."""
import torch

HEADS = 4
OPS = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, sum_sq=lambda a, b: a * a + b * b)


def data(p, op, ops=OPS):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    return torch.stack([a, b, torch.full_like(a, p)], 1), ops[op](a, b) % p


def forward(w, x):
    """x: (seed, example, 3 tokens). Weights have a leading seed dimension. The answer is read at the last token."""
    S, N, _ = x.shape
    lin = lambda h, m: torch.bmm(h.flatten(1, 2), m).view(S, N, h.shape[2], -1)
    h = w["embed.E"][torch.arange(S, device=x.device)[:, None, None], x] + w["embed.Pos"][:, None]
    L = sum(k.endswith(".Q") for k in w)
    for l in range(L):
        split = lambda m, z: lin(z, w[f"attn{l}.{m}"]).unflatten(-1, (HEADS, -1)).transpose(2, 3)
        to = h[:, :, -1:] if l == L - 1 else h
        q, k, v = split("Q", to), split("K", h), split("V", h)
        att = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        h = to + lin((att @ v).transpose(2, 3).flatten(3), w[f"attn{l}.O"])
        h = h + lin(torch.relu(lin(h, w[f"mlp{l}.W1"]) + w[f"mlp{l}.B1"][:, None]), w[f"mlp{l}.W2"])
    return torch.bmm(h[:, :, -1], w["unembed.U"])
