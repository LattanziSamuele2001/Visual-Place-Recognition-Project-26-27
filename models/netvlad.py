"""NetVLAD layer. Takes [B, C, H, W]; computes in float32 for numerical stability."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class NetVLAD(nn.Module):
    """NetVLAD layer (Arandjelovic et al., CVPR 2016).

    Implementation follows gmberton/deep-visual-geo-localization-benchmark,
    vectorised with a batched matrix product instead of a loop over clusters.
    Output dimension: clusters_num * dim.
    """

    def __init__(self, clusters_num=64, dim=256, normalize_input=True):
        super().__init__()
        self.clusters_num = clusters_num
        self.dim = dim
        self.normalize_input = normalize_input
        self.conv = nn.Conv2d(dim, clusters_num, kernel_size=1, bias=False)
        self.centroids = nn.Parameter(torch.rand(clusters_num, dim))

    @torch.no_grad()
    def init_params(self, centroids, descriptors):
        """Initialise from k-means centroids of local features (as in the paper)."""
        centroids_assign = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
        dots = np.dot(centroids_assign, descriptors.T)
        dots.sort(0)
        dots = dots[::-1, :]  # descending
        alpha = (-np.log(0.01) / np.mean(dots[0, :] - dots[1, :])).item()
        self.centroids.copy_(torch.from_numpy(centroids).float())
        self.conv.weight.copy_(
            torch.from_numpy(alpha * centroids_assign).float().unsqueeze(2).unsqueeze(3)
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            batch, dim = x.shape[:2]
            if self.normalize_input:
                x = F.normalize(x, p=2, dim=1)  # across descriptor dim
            x_flat = x.view(batch, dim, -1)  # [B, D, N]
            soft_assign = F.softmax(self.conv(x).view(batch, self.clusters_num, -1), dim=1)
            # V(k, d) = sum_i a_k(x_i) * (x_i(d) - c_k(d))
            vlad = torch.bmm(soft_assign, x_flat.transpose(1, 2))  # [B, K, D]
            vlad = vlad - soft_assign.sum(-1, keepdim=True) * self.centroids.unsqueeze(0)
            vlad = F.normalize(vlad, p=2, dim=2)  # intra-normalization
            vlad = vlad.flatten(1)
            return F.normalize(vlad, p=2, dim=1)
