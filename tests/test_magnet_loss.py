import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magnet_loss.magnet_loss import MagnetLoss  # noqa: E402


def reference_magnet_loss(r, classes, m, d, alpha):
    """Direct numpy transcription of Eq. 1 (Rippel et al., 2016)."""
    r = np.asarray(r, dtype=np.float64)
    n = m * d
    means = r.reshape(m, d, -1).mean(axis=1)
    cluster_of = np.repeat(np.arange(m), d)
    cluster_classes = classes[::d]
    own = np.array([np.sum((r[i] - means[cluster_of[i]]) ** 2) for i in range(n)])
    var = own.sum() / (n - 1)
    losses = []
    for i in range(n):
        num = np.exp(-own[i] / (2 * var) - alpha)
        den = sum(np.exp(-np.sum((r[i] - means[c]) ** 2) / (2 * var))
                  for c in range(m) if cluster_classes[c] != classes[i])
        losses.append(max(0.0, -np.log(num / den)))
    losses = np.array(losses)
    return losses.mean(), losses


def test_matches_reference():
    rng = np.random.RandomState(42)
    m, d = 6, 4
    for cluster_classes in ([0, 1, 2, 3, 4, 5], [0, 1, 1, 3, 4, 5], [0, 0, 1, 1, 2, 2]):
        r = rng.randn(m * d, 5)
        classes = np.repeat(cluster_classes, d)
        total, losses = MagnetLoss()(torch.tensor(r, dtype=torch.float64), classes, m, d, 1.0)
        ref_total, ref_losses = reference_magnet_loss(r, classes, m, d, 1.0)
        np.testing.assert_allclose(losses.numpy(), ref_losses, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(total.item(), ref_total, rtol=1e-6)


def test_well_separated_clusters_have_zero_loss():
    m, d = 4, 5
    centers = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=np.float64)
    r = np.repeat(centers, d, axis=0) + 0.01 * np.random.RandomState(0).randn(m * d, 2)
    classes = np.repeat(np.arange(m), d)
    total, _ = MagnetLoss()(torch.tensor(r), classes, m, d, 1.0)
    assert total.item() == 0.0


def test_gradient_is_finite():
    r = torch.randn(64, 2, requires_grad=True)
    classes = np.repeat([0, 1, 2, 3, 4, 5, 6, 7], 8)
    total, _ = MagnetLoss()(r, classes, 8, 8, 1.0)
    total.backward()
    assert torch.isfinite(r.grad).all()


if __name__ == '__main__':
    test_matches_reference()
    test_well_separated_clusters_have_zero_loss()
    test_gradient_is_finite()
    print('ok')
