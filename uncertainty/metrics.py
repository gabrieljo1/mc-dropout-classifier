"""Measures of doubt and of how honest it is. Everything takes plain NumPy arrays."""

import numpy as np

EPS = 1e-12


def entropy(probs):
    """Total uncertainty of each prediction, in nats: 0 when sure, log(classes) when all are equal."""
    return -(probs * np.log(np.clip(probs, EPS, 1))).sum(-1)


def mutual_information(passes):
    """How much the passes disagree (the model's own doubt). `passes` is passes x images x classes."""
    return entropy(passes.mean(0)) - entropy(passes).mean(0)


def nll(probs, labels):
    """Mean negative log-likelihood. Punishes confident mistakes hardest."""
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, 1)).mean())


def calibration_bins(probs, labels, n_bins=15):
    """Mean confidence, accuracy and share of images in equal-width confidence bins (NaN where empty)."""
    confidence, right = probs.max(1), probs.argmax(1) == labels
    which = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    count = np.bincount(which, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        return (np.bincount(which, confidence, n_bins) / count, np.bincount(which, right, n_bins) / count,
                count / len(labels))  # fmt: skip


def ece(probs, labels, n_bins=15):
    """Expected calibration error: the gap between confidence and accuracy, weighted by bin size."""
    confidence, accuracy, share = calibration_bins(probs, labels, n_bins)
    return float(np.nansum(share * np.abs(confidence - accuracy)))


def auroc(low, high):
    """The chance that a random value from `high` is above a random one from `low`. Ties count as half."""
    if not len(low) or not len(high):
        return float("nan")
    _, which, counts = np.unique(np.concatenate([low, high]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[which]
    wins = ranks[len(low) :].sum() - len(high) * (len(high) + 1) / 2
    return float(wins / (len(low) * len(high)))
