"""GeM pooling. Takes [B, C, H, W]; computes in float32 for numerical stability."""

import torch
import torch.nn.functional as F
from torch import nn


class GeM(nn.Module):
    """Generalized-mean pooling (Radenovic et al., TPAMI 2018).

    f_c = ( 1/|X_c| * sum_{x in X_c} x^p )^(1/p), with p learnable (init 3).
    p = 1 gives average pooling, p -> inf gives max pooling.
    """

    def __init__(self, p=3.0, eps=1e-6, learnable=True):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float().clamp(min=self.eps).pow(self.p)
            return F.adaptive_avg_pool2d(x, 1).pow(1.0 / self.p)  # [B, C, 1, 1]
