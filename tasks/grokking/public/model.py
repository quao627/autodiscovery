"""The network, exactly as trained. Runs on CPU, so you can load checkpoints and probe them.

    ck = torch.load("results/E001/A_step1000.pt"); w = {k: v.float() for k, v in ck.items() if k not in ("step", "seeds", "train_idx")}
    x, y = data(97); logits = forward(w, x[None].expand(len(ck["seeds"]), -1, -1))   # (seed, example, class)
train_idx[s] lists the rows of data(p) that seed s trained on; all other rows are its test set."""
import torch
import torch.nn.functional as F

D, H, M = 128, 4, 512  # width, heads, MLP width


def data(p):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    return torch.stack([a, b, torch.full_like(a, p)], 1), (a + b) % p


def forward(w, x):
    S, N, _ = x.shape
    rep = torch.arange(S, device=x.device)[:, None, None]
    h = (w["E"][rep, x] + w["Pos"][:, None]).reshape(S, N * 3, D)
    split = lambda m: torch.bmm(h, m).view(S, N, 3, H, D // H).transpose(2, 3)
    q, k, v = split(w["Q"])[:, :, :, -1:], split(w["K"]), split(w["V"])
    att = ((q @ k.transpose(-1, -2)) / (D // H) ** 0.5).softmax(-1)
    last = h.view(S, N, 3, D)[:, :, -1]
    y = last + torch.bmm((att @ v).reshape(S, N, D), w["O"])
    y = y + torch.bmm(F.relu(torch.bmm(y, w["W1"]) + w["B1"]), w["W2"])
    return torch.bmm(y, w["U"])
