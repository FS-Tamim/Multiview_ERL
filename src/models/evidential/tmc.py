"""A1 TMC (Han et al., ICLR 2021). Port of `TMC ICLR/model.py` @ a3272b87.

Per-view evidence heads, reduced Dempster combination applied sequentially over views
(view order matters, see P1_1_inspection_notes.md), digamma EDL loss on every view and on
the fused opinion, KL annealed over `lambda_epochs`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import ViewMLP, edl_digamma_loss

# Authors' train.py defaults (the "defaults" arm).
DEFAULTS = {"hidden_layers": 0, "lr": 3e-4, "weight_decay": 1e-5, "lambda_epochs": 50,
            "batch_size": 200, "epochs": 500}


def ds_combine_two(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    K = alpha1.shape[1]
    S1, S2 = alpha1.sum(1, keepdim=True), alpha2.sum(1, keepdim=True)
    b1, b2 = (alpha1 - 1) / S1, (alpha2 - 1) / S2
    u1, u2 = K / S1, K / S2
    C = b1.sum(1, keepdim=True) * b2.sum(1, keepdim=True) - (b1 * b2).sum(1, keepdim=True)
    b_a = (b1 * b2 + b1 * u2 + b2 * u1) / (1 - C)
    u_a = u1 * u2 / (1 - C)
    return b_a * (K / u_a) + 1


def ds_combine(alphas: list[torch.Tensor]) -> torch.Tensor:
    alpha_a = alphas[0]
    for a in alphas[1:]:
        alpha_a = ds_combine_two(alpha_a, a)
    return alpha_a


def dempster_conflict(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    """Conflict mass C between two views' opinions (used by Probe 2), shape (n,)."""
    S1, S2 = alpha1.sum(1, keepdim=True), alpha2.sum(1, keepdim=True)
    b1, b2 = (alpha1 - 1) / S1, (alpha2 - 1) / S2
    return (b1.sum(1) * b2.sum(1) - (b1 * b2).sum(1))


class TMC(nn.Module):
    kind = "evidential"

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 0, width: int = 128,
                 dropout: float = 0.0, lambda_epochs: int = 50):
        super().__init__()
        self.n_classes, self.lambda_epochs = n_classes, lambda_epochs
        self.heads = nn.ModuleList([ViewMLP(d, n_classes, hidden_layers, width, dropout, "softplus")
                                    for d in view_dims])

    def forward(self, X: list[torch.Tensor]):
        evidences = [h(x) for h, x in zip(self.heads, X)]
        alpha_a = ds_combine([e + 1 for e in evidences])
        return evidences, alpha_a - 1

    def loss(self, X: list[torch.Tensor], y: torch.Tensor, epoch: int) -> torch.Tensor:
        evidences, evidence_a = self(X)
        loss = sum(edl_digamma_loss(e + 1, y, epoch, self.lambda_epochs) for e in evidences)
        loss = loss + edl_digamma_loss(evidence_a + 1, y, epoch, self.lambda_epochs)
        return loss.mean()
