"""The whole experiment on a few invented images, so CI needs no download."""

import json

import torch

from uncertainty import run


def test_a_tiny_experiment_writes_results_and_figures(tmp_path, monkeypatch):
    torch.manual_seed(0)
    y = torch.arange(200) % 10
    x = torch.rand(200, 1, 28, 28) * 0.2
    for i, c in enumerate(y):
        x[i, 0, 2 * c : 2 * c + 4] += 0.8
    monkeypatch.setattr(
        run, "load", lambda: {"train": (x, y), "test": (x, y), "digits": torch.rand(50, 1, 28, 28)}
    )
    run.main(seeds=(0, 1), epochs=1, n_passes=3, out=tmp_path)

    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["setup"]["seeds"] == [0, 1]
    for method in ("softmax", "mc_dropout"):
        assert {"accuracy", "ece", "nll"} <= results[method].keys()
        assert 0 <= results[method]["accuracy"]["mean"] <= 1
    assert {"entropy", "mutual_information"} <= results["mc_dropout"]["ood_auroc"].keys()
    assert {p.name for p in tmp_path.glob("*.png")} == {"reliability.png", "entropy.png", "unsure.png"}
