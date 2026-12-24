import numpy as np
import torch

from uncertainty.model import Classifier, mc_probs, softmax_probs


def test_dropout_is_off_for_softmax_and_on_for_mc():
    torch.manual_seed(0)
    model, x = Classifier(), torch.rand(4, 1, 28, 28)
    np.testing.assert_array_equal(softmax_probs(model, x), softmax_probs(model, x))
    passes = mc_probs(model, x, n_passes=3)
    assert passes.shape == (3, 4, 10)
    assert not np.array_equal(passes[0], passes[1])
    np.testing.assert_allclose(passes.sum(-1), 1, atol=1e-5)


def test_mc_leaves_the_model_ready_for_normal_use():
    model, x = Classifier(), torch.rand(2, 1, 28, 28)
    mc_probs(model, x, n_passes=1)
    assert not any(m.training for m in model.modules())


def test_mc_average_does_not_depend_on_the_batch_size():
    torch.manual_seed(0)
    model, x = Classifier(), torch.rand(6, 1, 28, 28)
    a = mc_probs(model, x, n_passes=400, batch_size=6).mean(0)
    b = mc_probs(model, x, n_passes=400, batch_size=2).mean(0)
    np.testing.assert_allclose(a, b, atol=0.02)
