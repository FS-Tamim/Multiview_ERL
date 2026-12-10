"""Shared building blocks: per-view MLP backbone and evidential (Dirichlet) losses.

Ported from the author repos (TMC ICLR @ a3272b87 `model.py`, RCML @ c9c5ab41
`loss_function.py`) with `.cuda()` calls removed. Numerical equality with the originals
is checked in tests/test_phase2_models.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViewMLP(nn.Module):
    """in_dim -> [Linear -> ReLU -> Dropout] x hidden_layers -> Linear -> head.

    hidden_layers=0 reproduces the authors' default heads (a single Linear layer).
    head: "softplus" (non-negative evidence) or "logits" (CE models).
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_layers: int = 0, width: int = 128,
                 dropout: float = 0.0, head: str = "softplus"):
        super().__init__()
        if head not in ("softplus", "logits"):
            raise ValueError(head)
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, out_dim))
        if head == "softplus":
            layers.append(nn.Softplus())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def kl_to_uniform_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1)), shape (n, 1). Same formula as TMC `KL` / RCML `kl_divergence`."""
    K = alpha.shape[1]
    ones = torch.ones((1, K), dtype=alpha.dtype, device=alpha.device)
    S_alpha = alpha.sum(1, keepdim=True)
    lnB = torch.lgamma(S_alpha) - torch.lgamma(alpha).sum(1, keepdim=True)
    lnB_uni = torch.lgamma(ones).sum(1, keepdim=True) - torch.lgamma(ones.sum(1, keepdim=True))
    dg0, dg1 = torch.digamma(S_alpha), torch.digamma(alpha)
    return ((alpha - ones) * (dg1 - dg0)).sum(1, keepdim=True) + lnB + lnB_uni


def edl_digamma_loss(alpha: torch.Tensor, y: torch.Tensor, epoch: int, annealing_step: int) -> torch.Tensor:
    """Per-sample digamma EDL loss + annealed KL on misleading evidence, shape (n, 1)."""
    K = alpha.shape[1]
    label = F.one_hot(y, K).to(alpha.dtype)
    S = alpha.sum(1, keepdim=True)
    A = (label * (torch.digamma(S) - torch.digamma(alpha))).sum(1, keepdim=True)
    coef = min(1.0, epoch / annealing_step)
    kl_alpha = (alpha - 1) * (1 - label) + 1
    return A + coef * kl_to_uniform_dirichlet(kl_alpha)


def dirichlet_probs(evidence: torch.Tensor) -> torch.Tensor:
    alpha = evidence + 1
    return alpha / alpha.sum(1, keepdim=True)


def dirichlet_uncertainty(evidence: torch.Tensor) -> torch.Tensor:
    return evidence.shape[1] / (evidence + 1).sum(1)
