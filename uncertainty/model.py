import torch
import torch.nn.functional as F
from torch import nn

MEAN, STD = 0.2860, 0.3530  # Fashion-MNIST training set


class Classifier(nn.Module):
    """A small convolutional network with dropout after every block."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 10),
        )  # fmt: skip

    def forward(self, x):
        return self.net((x - MEAN) / STD)


def train(model, x, y, *, epochs, batch_size=128):
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(batch_size):
            images = x[rows]
            flip = torch.rand(len(rows)) < 0.5
            images[flip] = images[flip].flip(-1)
            optimiser.zero_grad()
            F.cross_entropy(model(images), y[rows]).backward()
            optimiser.step()


@torch.no_grad()
def _probs(model, x, batch_size):
    return torch.cat([model(b).softmax(1) for b in x.split(batch_size)]).numpy()


def softmax_probs(model, x, batch_size=1000):
    """The usual prediction: one pass with dropout off."""
    model.eval()
    return _probs(model, x, batch_size)


def mc_probs(model, x, n_passes, batch_size=1000):
    """Monte Carlo dropout: many passes with dropout left on. Returns passes x images x classes."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    passes = torch.stack([torch.from_numpy(_probs(model, x, batch_size)) for _ in range(n_passes)]).numpy()
    model.eval()
    return passes
