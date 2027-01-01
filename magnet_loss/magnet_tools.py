# Copyright 2018 Vithursan Thangarasa.
#
# This file is part of SPL-ADVisE.
#
# SPL-ADVisE is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# SPL-ADVisE is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with
# SPL-ADVisE. If not, see <http://www.gnu.org/licenses/>.

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader


def _loader(data, batch_size, num_workers):
    """Accept a ready DataLoader (must not shuffle) or a Dataset."""
    if isinstance(data, DataLoader):
        return data
    return DataLoader(data, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers)


@torch.no_grad()
def compute_reps(model, data, device, batch_size=500, num_workers=0):
    """Embed the whole dataset (in dataset order) with ``model`` in eval mode."""
    was_training = model.training
    model.eval()
    reps = []
    for images, _ in _loader(data, batch_size, num_workers):
        output, _ = model(images.to(device))
        reps.append(output.float().cpu().numpy())
    model.train(was_training)
    return np.vstack(reps)


@torch.no_grad()
def compute_losses(model, data, device, batch_size=500, num_workers=0):
    """Per-example cross-entropy of the whole dataset under the current model."""
    was_training = model.training
    model.eval()
    losses = []
    for images, targets in _loader(data, batch_size, num_workers):
        logits, _ = model(images.to(device))
        loss = F.cross_entropy(logits, targets.to(device), reduction='none')
        losses.append(loss.float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(losses)


def spld_select(losses, cluster_assignments, n_select, gamma):
    """Self-paced sample selection with diversity (Algorithm 2, steps 6-13).

    Within every cluster the examples are sorted by increasing loss and the
    example of rank i (1-based) is selected when

        L_i < lambda + gamma / (sqrt(i) + sqrt(i - 1)).

    lambda is shared by all clusters, so the diversity term favors the easiest
    examples of many clusters over many examples of a single cluster. As in the
    paper, lambda is set from ranked statistics rather than as an absolute
    value: it is the smallest threshold that admits ``n_select`` examples.

    Args:
        losses: (N,) current loss of every training example.
        cluster_assignments: dict or list mapping cluster -> example indexes.
        n_select: number of examples to select.
        gamma: diversity pace parameter.

    Returns:
        Sorted array of the selected example indexes.
    """
    losses = np.asarray(losses, dtype=np.float64)
    if isinstance(cluster_assignments, dict):
        groups = [cluster_assignments[c] for c in sorted(cluster_assignments)]
    else:
        groups = list(cluster_assignments)

    idx_all, score_all = [], []
    for idx_incluster in groups:
        idx_incluster = np.asarray(idx_incluster, dtype=np.int64)
        if idx_incluster.size == 0:
            continue
        order = np.argsort(losses[idx_incluster], kind='stable')
        sorted_idx = idx_incluster[order]
        rank = np.arange(1, sorted_idx.size + 1, dtype=np.float64)
        # L_i - gamma / (sqrt(i) + sqrt(i - 1)) < lambda  <=>  selection rule.
        score = losses[sorted_idx] - gamma / (np.sqrt(rank) + np.sqrt(rank - 1.0))
        idx_all.append(sorted_idx)
        score_all.append(score)

    idx_all = np.concatenate(idx_all)
    score_all = np.concatenate(score_all)
    n_select = int(min(max(n_select, 1), idx_all.size))
    if n_select == idx_all.size:
        return np.sort(idx_all)
    chosen = np.argpartition(score_all, n_select - 1)[:n_select]
    return np.sort(idx_all[chosen])


class ClusterBatchBuilder(object):
    """Keeps the per-class k-means index of the embedding and builds batches.

    Args:
        labels: (N,) integer class labels 0..C-1 of the training set.
        k: number of clusters per class.
        m: number of clusters in a magnet loss mini-batch.
        d: number of examples drawn from each of those clusters.
    """

    def __init__(self, labels, k, m, d, seed=None):
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
        self.labels = np.asarray(labels).astype(np.int64).reshape(-1)
        self.num_classes = int(np.unique(self.labels).shape[0])
        if self.labels.min() != 0 or self.labels.max() != self.num_classes - 1:
            raise ValueError('labels must be the integers 0..C-1')

        self.k = k
        self.m = m
        self.d = d
        self.n_clusters = self.num_classes * k
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        self.centroids = None
        self.assignments = np.zeros_like(self.labels)
        self.cluster_assignments = {}
        self.cluster_classes = np.repeat(np.arange(self.num_classes), k)

        self.magnet_example_losses = np.zeros(len(self.labels), float)
        self.has_loss = np.zeros(len(self.labels), bool)
        self.cluster_losses = None

    def update_clusters(self, rep_data, max_iter=20):
        """Recompute the k-means index of every class from the representations
        of the whole training set (Algorithm 1, steps 1-2)."""
        if self.centroids is None:
            self.centroids = np.zeros([self.n_clusters, rep_data.shape[1]])

        for class_idx in range(self.num_classes):
            class_mask = self.labels == class_idx
            class_examples = rep_data[class_mask]
            random_state = None if self.seed is None else self.seed + class_idx
            kmeans = KMeans(n_clusters=self.k, init='k-means++', n_init=10,
                            max_iter=max_iter, random_state=random_state)
            kmeans.fit(class_examples)

            start = self.get_cluster_ind(class_idx, 0)
            stop = self.get_cluster_ind(class_idx, self.k)
            self.centroids[start:stop] = kmeans.cluster_centers_
            self.assignments[class_mask] = self.get_cluster_ind(class_idx, kmeans.labels_)

        for cluster in range(self.n_clusters):
            self.cluster_assignments[cluster] = np.flatnonzero(self.assignments == cluster)

        # Cluster membership changed, so the cluster losses must follow.
        self._recompute_cluster_losses()

    def update_losses(self, indexes, losses):
        """Store magnet losses of the examples in a batch and refresh the mean
        loss of every cluster."""
        if torch.is_tensor(losses):
            losses = losses.detach().cpu().numpy()
        indexes = np.asarray(indexes)
        self.magnet_example_losses[indexes] = losses
        self.has_loss[indexes] = True
        self._recompute_cluster_losses()

    def _recompute_cluster_losses(self):
        if not self.has_loss.any():
            self.cluster_losses = None
            return
        measured = self.has_loss
        sums = np.bincount(self.assignments[measured],
                           weights=self.magnet_example_losses[measured],
                           minlength=self.n_clusters)
        counts = np.bincount(self.assignments[measured], minlength=self.n_clusters)
        cluster_losses = np.zeros(self.n_clusters, float)
        seen = counts > 0
        cluster_losses[seen] = sums[seen] / counts[seen]
        # Clusters without a measured loss get the average so they can still
        # be drawn as seed clusters.
        cluster_losses[~seen] = cluster_losses[seen].mean()
        self.cluster_losses = cluster_losses

    def gen_batch(self):
        """
        Sample a batch by first sampling a seed cluster proportionally to
        the mean loss of the clusters, then finding nearest neighbor
        "impostor" clusters of other classes, then sampling d examples
        uniformly from each cluster.

        Returns (example indexes, batch-local class indexes); the batch holds
        m clusters of d consecutive examples.
        """
        sizes = np.array([len(self.cluster_assignments[c]) for c in range(self.n_clusters)])
        weights = (sizes > 0).astype(float)
        if self.cluster_losses is not None and (self.cluster_losses * weights).sum() > 0:
            weights = weights * self.cluster_losses
        p = weights / weights.sum()
        seed_cluster = self.rng.choice(self.n_clusters, p=p)

        # Impostor clusters: nearest centroids that belong to another class.
        sq_dists = ((self.centroids[seed_cluster] - self.centroids) ** 2).sum(axis=1)
        sq_dists[self.cluster_classes == self.get_class_ind(seed_cluster)] = np.inf
        clusters = np.argpartition(sq_dists, self.m - 2)[:self.m - 1]
        clusters = np.concatenate([[seed_cluster], clusters])

        batch_indexes = np.empty([self.m * self.d], int)
        for i, c in enumerate(clusters):
            members = self.cluster_assignments[c]
            replace = len(members) < self.d
            batch_indexes[i * self.d:(i + 1) * self.d] = self.rng.choice(members, self.d, replace=replace)

        # Translate class indexes to indexes of classes within the batch.
        class_inds = self.get_class_ind(clusters)
        inds_map = {}
        batch_class_inds = []
        for c in class_inds:
            if c not in inds_map:
                inds_map[c] = len(inds_map)
            batch_class_inds.append(inds_map[c])
        return batch_indexes, np.repeat(batch_class_inds, self.d)

    def gen_batch_spl(self, losses, n_select, gamma):
        """Select the self-paced training subset from the current clusters."""
        return spld_select(losses, self.cluster_assignments, n_select, gamma)

    def get_cluster_ind(self, c, i):
        """Global cluster index of cluster i of class c."""
        return c * self.k + i

    def get_class_ind(self, c):
        """Class index of global cluster index c."""
        return np.asarray(c) // self.k
