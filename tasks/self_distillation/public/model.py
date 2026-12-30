"""The network and the constants of the data, exactly as trained."""
import torch

DIM, CLASSES, CLUSTERS, SIGMA, WIDTH = 32, 10, 5, 1.0, 256  # inputs, classes, clusters per class, spread within a cluster, hidden width


def forward(w, x):
    """x: (seed, example, DIM) -> logits (seed, example, class)"""
    h = torch.relu(torch.bmm(x, w["W1"]) + w["B1"])
    h = torch.relu(torch.bmm(h, w["W2"]) + w["B2"])
    return torch.bmm(h, w["W3"]) + w["B3"]
