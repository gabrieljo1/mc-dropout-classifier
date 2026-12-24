"""Train, measure and draw everything in the README.

    python -m uncertainty.run

Downloads Fashion-MNIST and MNIST on first use, then writes results.json and the figures to figures/.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision import datasets  # noqa: E402

from uncertainty.metrics import auroc, calibration_bins, ece, entropy, mutual_information, nll  # noqa: E402
from uncertainty.model import Classifier, mc_probs, softmax_probs, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#6b6b6b"


def load():
    """Images as floats from 0 to 1. MNIST digits are only ever used as the thing the model never saw."""

    def read(kind, is_train):
        d = kind(ROOT / "data", train=is_train, download=True)
        return d.data[:, None].float() / 255, d.targets

    return {"train": read(datasets.FashionMNIST, True), "test": read(datasets.FashionMNIST, False),
            "digits": read(datasets.MNIST, False)[0]}  # fmt: skip


def run_seed(seed, *, epochs, n_passes, threads=None):
    """Train one network and predict on clothes and digits, with and without MC dropout."""
    if threads:
        torch.set_num_threads(threads)
    data = load()
    torch.manual_seed(seed)
    model = Classifier()
    train(model, *data["train"], epochs=epochs)
    x, y = data["test"]
    out = {"labels": y.numpy()}
    for name, images in (("clothes", x), ("digits", data["digits"])):
        passes = mc_probs(model, images, n_passes)
        out[name] = {"softmax": softmax_probs(model, images), "mc_dropout": passes.mean(0),
                     "mutual_information": mutual_information(passes)}  # fmt: skip
    return out


def measure(run):
    """All the numbers for one trained network."""
    y, scores = run["labels"], {}
    for method in ("softmax", "mc_dropout"):
        probs = run["clothes"][method]
        doubts = {"entropy": (entropy(probs), entropy(run["digits"][method]))}
        if method == "mc_dropout":
            doubts["mutual_information"] = tuple(run[k]["mutual_information"] for k in ("clothes", "digits"))
        wrong = probs.argmax(1) != y
        scores[method] = {
            "accuracy": float(1 - wrong.mean()),
            "ece": ece(probs, y),
            "nll": nll(probs, y),
            "ood_auroc": {k: auroc(clothes, digits) for k, (clothes, digits) in doubts.items()},
            "error_auroc": {k: auroc(clothes[~wrong], clothes[wrong]) for k, (clothes, _) in doubts.items()},
        }
    return scores


def summarise(scores):
    """Turn a list of matching nested dicts into one, with a mean and spread at each leaf."""
    if isinstance(scores[0], dict):
        return {k: summarise([s[k] for s in scores]) for k in scores[0]}
    return {"mean": round(float(np.mean(scores)), 4), "sd": round(float(np.std(scores, ddof=1)), 4)}


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=GREY, length=0)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_reliability(run, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1, linestyle=(0, (4, 4)), label="Perfectly calibrated")
    for method, name, colour in (("softmax", "Softmax", ORANGE), ("mc_dropout", "MC dropout", BLUE)):
        confidence, accuracy, share = calibration_bins(run["clothes"][method], run["labels"])
        enough = share * len(run["labels"]) >= 20  # tiny bins are noise
        ax.plot(
            confidence[enough],
            accuracy[enough],
            color=colour,
            linewidth=2,
            marker="o",
            markersize=6,
            label=name,
        )
    ax.set(xlim=(0.2, 1.01), ylim=(0.2, 1.01), xlabel="Confidence", ylabel="How often it was right")
    _tidy(ax)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, path)


def draw_entropy(run, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    bins = np.linspace(0, np.log(10), 40)
    for ax, method, title in zip(axes, ("softmax", "mc_dropout"), ("Softmax", "MC dropout"), strict=True):
        for kind, name, colour in (
            ("clothes", "Clothes (seen in training)", BLUE),
            ("digits", "Digits (never seen)", ORANGE),
        ):
            values = entropy(run[kind][method])
            ax.hist(
                values,
                bins,
                weights=np.full(len(values), 100 / len(values)),
                color=colour,
                alpha=0.65,
                label=name,
            )
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Entropy (more doubt to the right)")
        _tidy(ax)
    axes[0].set_ylabel("% of images")
    axes[1].legend(frameon=False)
    _save(fig, path)


def draw_unsure(run, images, names, path, n=8):
    """The test images the model doubted most."""
    doubt, probs = entropy(run["clothes"]["mc_dropout"]), run["clothes"]["mc_dropout"]
    fig, axes = plt.subplots(1, n, figsize=(1.5 * n, 2.3))
    for ax, i in zip(axes, np.argsort(-doubt)[:n], strict=True):
        ax.imshow(images[i, 0].numpy(), cmap="gray_r")
        ax.set_title(
            f"{names[run['labels'][i]]}\nsaid {names[probs[i].argmax()]}\n{probs[i].max():.0%} sure",
            fontsize=8,
        )
        ax.axis("off")
    _save(fig, path)


def main(seeds=(0, 1, 2), epochs=10, n_passes=30, out=ROOT / "figures", workers=1):
    out = Path(out)
    out.mkdir(exist_ok=True)
    threads = max(1, torch.get_num_threads() // workers) if workers > 1 else None
    job = partial(run_seed, epochs=epochs, n_passes=n_passes, threads=threads)
    data = load()  # also downloads once, before any workers start
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            runs = list(pool.map(job, seeds))
    else:
        runs = [job(s) for s in seeds]

    results = {
        "setup": {"seeds": list(seeds), "epochs": epochs, "passes": n_passes, "torch": torch.__version__}
    }
    results |= summarise([measure(r) for r in runs])
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    draw_reliability(runs[0], out / "reliability.png")
    draw_entropy(runs[0], out / "entropy.png")
    draw_unsure(runs[0], data["test"][0], datasets.FashionMNIST.classes, out / "unsure.png")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=1, help="networks to train at once (about 1 GB each)")
    print(json.dumps(main(workers=parser.parse_args().workers), indent=2))
