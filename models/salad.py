"""SALAD layer. Takes [B, C, H, W]; computes in float32 for numerical stability."""

import math

import torch
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------
# SALAD (Izquierdo & Civera, CVPR 2024) - adapted from the official code
# https://github.com/serizba/salad (models/aggregators/salad.py)
# ----------------------------------------------------------------------------
def _log_otp_solver(log_a, log_b, M, num_iters=20, reg=1.0):
    """Sinkhorn iterations in log space for entropy-regularised optimal transport."""
    M = M / reg
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2).squeeze()
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1).squeeze()
    return M + u.unsqueeze(2) + v.unsqueeze(1)


def _get_matching_probs(S, dustbin_score=1.0, num_iters=3, reg=1.0):
    """Assignment probabilities of n local features to m clusters + 1 dustbin."""
    batch_size, m, n = S.size()
    if n <= m:
        raise ValueError(
            f"SALAD needs more local features ({n}) than clusters ({m}); "
            "reduce --salad-clusters or use an earlier crop layer."
        )
    S_aug = torch.empty(batch_size, m + 1, n, dtype=S.dtype, device=S.device)
    S_aug[:, :m, :n] = S
    S_aug[:, m, :] = dustbin_score
    norm = -torch.tensor(math.log(n + m), device=S.device)
    log_a, log_b = norm.expand(m + 1).contiguous(), norm.expand(n).contiguous()
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_a, log_b = log_a.expand(batch_size, -1), log_b.expand(batch_size, -1)
    log_P = _log_otp_solver(log_a, log_b, S_aug, num_iters=num_iters, reg=reg)
    return log_P - norm


class SALAD(nn.Module):
    """Sinkhorn Algorithm for Locally Aggregated Descriptors.

    Differences from the official DINOv2 version (to state in the report):
    a CNN has no [CLS] token, so the global token is the global average of
    the feature map. Output dimension: num_clusters * cluster_dim + token_dim.
    """

    def __init__(
        self,
        num_channels=256,
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        dropout=0.3,
        hidden_dim=512,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.token_features = nn.Sequential(
            nn.Linear(num_channels, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, token_dim)
        )
        self.cluster_features = nn.Sequential(
            nn.Conv2d(num_channels, hidden_dim, 1), drop, nn.ReLU(),
            nn.Conv2d(hidden_dim, cluster_dim, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(num_channels, hidden_dim, 1), drop, nn.ReLU(),
            nn.Conv2d(hidden_dim, num_clusters, 1),
        )
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            t = x.mean(dim=(2, 3))  # global token [B, C]
            f = self.cluster_features(x).flatten(2)  # [B, l, n]
            p = self.score(x).flatten(2)  # [B, m, n]
            t = self.token_features(t)  # [B, token_dim]
            p = torch.exp(_get_matching_probs(p, self.dust_bin, 3))
            p = p[:, :-1, :]  # drop dustbin row -> [B, m, n]
            # sum_i p[m, i] * f[l, i]  (einsum avoids the large repeat() of the original)
            v = torch.einsum("bln,bmn->blm", f, p)  # [B, l, m]
            v = F.normalize(v, p=2, dim=1).flatten(1)
            out = torch.cat([F.normalize(t, p=2, dim=-1), v], dim=-1)
            return F.normalize(out, p=2, dim=-1)
