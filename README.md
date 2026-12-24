# Uncertainty-aware image classifier

A Fashion-MNIST classifier that can tell when it is out of its depth, using Monte Carlo dropout.

![The eight test images the model doubted most, each with its true label and the model's guess](figures/unsure.png)

*The eight test images one of the networks doubted most. Several are hard for a person too.*

## The problem

A normal classifier always gives an answer, even for a picture of something it has never seen. Show a clothes classifier a handwritten 7 and it may say "sandal, 99% sure". In medicine or trading, knowing when not to trust a model matters as much as its accuracy.

Monte Carlo dropout ([Gal and Ghahramani, 2016](https://arxiv.org/abs/1506.02142)) is a cheap way to get at this. Dropout switches off random parts of a network during training. Leave it on at prediction time, ask the same question 30 times, and see how much the answers disagree.

## How it works

```mermaid
flowchart LR
  I[Image] --> N["Same network, 30 passes<br>dropout left on"]
  N --> M["Average: the prediction"]
  N --> D["Disagreement:<br>mutual information"]
  M --> E["Spread of the average:<br>entropy"]
```

- **Entropy** is total doubt, including images that are just ambiguous.
- **Mutual information** is only the part where the passes disagree, which is the model's own ignorance.

## Results

Three networks trained from different random seeds on 60,000 images for 10 epochs, tested on 10,000. Mean ± standard deviation, run on 24 December 2026.

| | Softmax (the usual way) | MC dropout, 30 passes |
| --- | ---: | ---: |
| Accuracy | 91.2% ± 0.4 | 91.1% ± 0.4 |
| Calibration error (lower is better) | **0.008** ± 0.003 | 0.037 ± 0.005 |
| Negative log-likelihood (lower is better) | **0.241** ± 0.008 | 0.258 ± 0.010 |
| Spotting its own mistakes, by entropy (AUROC) | 0.908 ± 0.004 | 0.899 ± 0.003 |
| Spotting digits it never saw, by entropy (AUROC) | 0.61 ± 0.06 | 0.73 ± 0.07 |
| Spotting digits it never saw, by mutual information (AUROC) | not available | **0.84** ± 0.06 |

AUROC is the chance that the model doubts a random bad case more than a random good one. 0.5 is guessing and 1 is perfect.

**MC dropout helped with one thing, and it wasn't accuracy.** Shown handwritten digits, the normal network was hardly more doubtful than it was about clothes. The disagreement between passes picked them out much better. It cost 30 times the computing at prediction time, and the averaged answers were slightly too modest, so calibration got worse.

| Calibration | Doubt on clothes and on digits |
| --- | --- |
| ![Confidence against accuracy. Softmax follows the diagonal and MC dropout sits above it](figures/reliability.png) | ![Histograms of entropy. Digits and clothes overlap for softmax and separate partly for MC dropout](figures/entropy.png) |

*Both charts show the first of the three networks.*

## Run it

You need [uv](https://docs.astral.sh/uv/). It runs on a CPU, and the first run downloads Fashion-MNIST and MNIST.

```
uv sync
uv run python -m uncertainty.run              # one network at a time
uv run python -m uncertainty.run --workers 3  # all three at once
uv run pytest                                 # no download needed
```

It took about 10 minutes with three workers on a laptop with 8 cores. The numbers go to [`figures/results.json`](figures/results.json).

## Limitations

- Three seeds show the rough spread, no more. The digit scores vary a lot between networks.
- MNIST digits are one kind of unfamiliar image, and an easy one to tell apart by eye. Results on other kinds could differ.
- MC dropout is an approximation, and how doubtful it looks depends on the dropout rate, which I didn't tune.
- Nothing was tuned on the test set. The settings are common defaults.

## Next

Compare with a deep ensemble ([Lakshminarayanan et al., 2017](https://arxiv.org/abs/1612.01474)) and with temperature scaling ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)), two standard baselines.

## Credits

Built by Gabriel Singleton with help from AI coding tools. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is by Zalando Research, and MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges. [MIT licence](LICENSE).
