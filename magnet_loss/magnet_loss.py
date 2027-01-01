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
import torch.nn as nn
import torch.nn.functional as F


class MagnetLoss(nn.Module):
    """Magnet loss (Rippel et al., 2016), Eq. 1 of the SPL-ADVisE paper.

    The mini-batch holds ``m`` clusters of ``d`` consecutive examples each, as
    produced by ``ClusterBatchBuilder.gen_batch``. For an example r in cluster
    m with batch mean mu_m, the loss is

        { -log( exp(-|r - mu_m|^2 / (2 sigma^2) - alpha)
                / sum_{mu : C(mu) != C(r)} exp(-|r - mu|^2 / (2 sigma^2)) ) }_+

    where sigma^2 = 1 / (N - 1) * sum_n |r_n - mu(r_n)|^2 over the N = m * d
    examples of the batch and {.}_+ is the hinge at zero.
    """

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, r, classes, m, d, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        device = r.device
        n = r.size(0)
        if n != m * d:
            raise ValueError('Expected %d = m * d examples, got %d' % (m * d, n))

        classes = torch.as_tensor(np.asarray(classes), dtype=torch.long, device=device)
        clusters = torch.arange(m, device=device).repeat_interleave(d)
        cluster_classes = classes[0:m * d:d]

        # Cluster means within the batch (clusters are d consecutive rows).
        cluster_means = r.view(m, d, -1).mean(dim=1)

        # Squared distance of every example to every cluster mean, (N, m).
        sample_costs = ((r.unsqueeze(1) - cluster_means.unsqueeze(0)) ** 2).sum(dim=2)

        intra_cluster_mask = clusters.unsqueeze(1) == torch.arange(m, device=device).unsqueeze(0)
        intra_cluster_costs = (sample_costs * intra_cluster_mask).sum(dim=1)

        variance = intra_cluster_costs.sum() / float(n - 1)
        var_normalizer = -1.0 / (2.0 * variance)

        numerator_logit = var_normalizer * intra_cluster_costs - alpha

        # Only clusters of a different class enter the denominator.
        diff_class_mask = classes.unsqueeze(1) != cluster_classes.unsqueeze(0)
        denom_logits = (var_normalizer * sample_costs).masked_fill(~diff_class_mask, float('-inf'))
        log_denominator = torch.logsumexp(denom_logits, dim=1)

        losses = F.relu(log_denominator - numerator_logit)
        return losses.mean(), losses
