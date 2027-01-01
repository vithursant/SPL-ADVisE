import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magnet_loss.magnet_tools import ClusterBatchBuilder, spld_select  # noqa: E402


def threshold_rule(losses, groups, lam, gamma):
    """Algorithm 2, steps 7-13, with an absolute lambda."""
    selected = []
    for idx in groups:
        order = idx[np.argsort(losses[idx], kind='stable')]
        for i, j in enumerate(order, start=1):
            if losses[j] < lam + gamma / (np.sqrt(i) + np.sqrt(i - 1)):
                selected.append(j)
    return np.sort(selected)


def test_selection_matches_threshold_rule():
    rng = np.random.RandomState(0)
    n = 600
    losses = rng.exponential(size=n)
    perm = rng.permutation(n)
    groups = np.array_split(perm, 7)
    for gamma in (0.0, 0.3, 2.0):
        for n_select in (1, 50, 250, 599, 600):
            chosen = spld_select(losses, groups, n_select, gamma)
            assert len(chosen) == n_select
            # The equivalent lambda is the largest selected score.
            scores = {}
            for idx in groups:
                order = idx[np.argsort(losses[idx], kind='stable')]
                for i, j in enumerate(order, start=1):
                    scores[j] = losses[j] - gamma / (np.sqrt(i) + np.sqrt(i - 1))
            lam = max(scores[j] for j in chosen) + 1e-12
            np.testing.assert_array_equal(chosen, threshold_rule(losses, groups, lam, gamma))


def test_selection_uses_losses_not_index_order():
    # Within a single cluster, the easiest examples must be selected even when
    # they sit at the end of the index list.
    losses = np.array([5., 4., 3., 2., 1., 0.])
    chosen = spld_select(losses, [np.arange(6)], 2, 0.0)
    np.testing.assert_array_equal(chosen, [4, 5])


def test_diversity_spreads_selection():
    # Cluster A is slightly easier than cluster B; without gamma all picks come
    # from A, with a large gamma the easiest example of B is picked too.
    losses = np.array([0.10, 0.11, 0.12, 0.20, 0.21, 0.22])
    groups = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    np.testing.assert_array_equal(spld_select(losses, groups, 2, 0.0), [0, 1])
    np.testing.assert_array_equal(spld_select(losses, groups, 2, 1.0), [0, 3])


def test_batch_builder():
    rng = np.random.RandomState(0)
    labels = np.repeat(np.arange(10), 50)
    reps = rng.randn(len(labels), 2) + labels[:, None] * 3.0
    b = ClusterBatchBuilder(labels, k=4, m=8, d=8, seed=0)
    b.update_clusters(reps)
    assert sum(len(v) for v in b.cluster_assignments.values()) == len(labels)
    for c, members in b.cluster_assignments.items():
        assert (labels[members] == c // 4).all()
    for _ in range(20):
        idx, batch_classes = b.gen_batch()
        assert idx.shape == (64,)
        cls = labels[idx].reshape(8, 8)
        assert (cls == cls[:, :1]).all()                 # each cluster is one class
        assert cls[0, 0] not in set(cls[1:, 0])          # impostors are of other classes
        assert len(set(idx_c for idx_c in map(tuple, idx.reshape(8, 8)))) == 8
        # batch-local class indexes are consistent with the true classes
        local = batch_classes.reshape(8, 8)[:, 0]
        assert len(set(zip(local, cls[:, 0]))) == len(set(cls[:, 0])) == len(set(local))
        b.update_losses(idx, rng.rand(64))
    assert b.cluster_losses is not None and np.isfinite(b.cluster_losses).all()


if __name__ == '__main__':
    test_selection_matches_threshold_rule()
    test_selection_uses_losses_not_index_order()
    test_diversity_spreads_selection()
    test_batch_builder()
    print('ok')
