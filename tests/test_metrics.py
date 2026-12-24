import numpy as np
import pytest

from uncertainty.metrics import auroc, calibration_bins, ece, entropy, mutual_information

SURE = [1.0, 0.0]
OTHER = [0.0, 1.0]
SPLIT = [0.5, 0.5]


def test_entropy_is_zero_when_sure_and_log_n_when_uniform():
    np.testing.assert_allclose(entropy(np.array([SURE, SPLIT])), [0, np.log(2)], atol=1e-12)


def test_mutual_information_separates_disagreement_from_shared_doubt():
    # Shape: passes, images, classes. Both images average to 50/50, so their entropy is the same.
    # Image 0: the passes are sure but disagree. Image 1: every pass says 50/50.
    passes = np.array([[SURE, SPLIT], [OTHER, SPLIT]])
    np.testing.assert_allclose(entropy(passes.mean(0)), [np.log(2)] * 2)
    np.testing.assert_allclose(mutual_information(passes), [np.log(2), 0], atol=1e-12)


def test_ece_is_the_gap_between_confidence_and_accuracy():
    # Ten answers at 80% confidence, of which six are right: a gap of 0.2.
    probs = np.tile([0.8, 0.2], (10, 1))
    labels = np.array([0] * 6 + [1] * 4)
    assert ece(probs, labels) == pytest.approx(0.2)
    assert ece(probs, np.array([0] * 8 + [1] * 2)) == pytest.approx(0)


def test_ece_weights_each_bin_by_its_size():
    probs = np.array([[0.95, 0.05]] * 3 + [[0.55, 0.45]])
    labels = np.array([0, 0, 0, 1])
    assert ece(probs, labels) == pytest.approx(0.75 * 0.05 + 0.25 * 0.55)


def test_full_confidence_lands_in_the_last_bin():
    confidence, accuracy, share = calibration_bins(np.array([SURE, SURE]), np.array([0, 1]), n_bins=10)
    assert share[-1] == 1
    assert (confidence[-1], accuracy[-1]) == (1, 0.5)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        ([1, 2], [3, 4], 1),
        ([3, 4], [1, 2], 0),
        ([1, 1], [1, 1], 0.5),
        ([1, 3], [2, 4], 0.75),
        ([1], [1, 2, 3], 5 / 6),
    ],
)
def test_auroc_is_the_chance_that_a_high_case_outranks_a_low_one(low, high, expected):
    # The last case has one tie, which counts as half.
    assert auroc(np.array(low), np.array(high)) == pytest.approx(expected)
