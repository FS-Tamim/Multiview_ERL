"""A4 RCML / ECML (Xu et al., AAAI 2024). Port of `model.py` + `loss_function.py` @ c9c5ab41.

Fusion is the authors' running pairwise average e_a = (e_v + e_a) / 2 over views in order
(NOT a true mean; see P1_1_inspection_notes.md). Loss = mean of digamma EDL losses over the
fused and per-view opinions + gamma * conflictive-degree loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import ViewMLP, edl_digamma_loss

# Authors' main.py defaults (the "defaults" arm). Dropout 0.1 only acts between hidden layers.
DEFAULTS = {"hidden_layers": 0, "dropout": 0.1, "lr": 3e-3, "weight_decay": 1e-5, "annealing_step": 50,
            "gamma": 1.0, "batch_size": 200, "epochs": 500}


def running_average(evidences: list[torch.Tensor]) -> torch.Tensor:
    e_a = evidences[0]
    for e in evidences[1:]:
        e_a = (e + e_a) / 2
    return e_a


def conflictive_degree_loss(evidences: list[torch.Tensor]) -> torch.Tensor:
    V = len(evidences)
    K = evidences[0].shape[1]
    alphas = torch.stack([e + 1 for e in evidences])            # (V, n, K)
    S = alphas.sum(2, keepdim=True)
    p = alphas / S
    u = (K / S).squeeze(2)                                        # (V, n)
    total = 0
    for i in range(V):
        pd = (p - p[i]).abs().sum(2) / 2 / (V - 1)
        total = total + (pd * (1 - u[i]) * (1 - u)).sum(0)
    return total.mean()


class RCML(nn.Module):
    kind = "evidential"

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 0, width: int = 128,
                 dropout: float = 0.1, annealing_step: int = 50, gamma: float = 1.0):
        super().__init__()
        self.n_classes, self.annealing_step, self.gamma = n_classes, annealing_step, gamma
        self.heads = nn.ModuleList([ViewMLP(d, n_classes, hidden_layers, width, dropout, "softplus")
                                    for d in view_dims])

    def forward(self, X: list[torch.Tensor]):
        evidences = [h(x) for h, x in zip(self.heads, X)]
        return evidences, running_average(evidences)

    def loss(self, X: list[torch.Tensor], y: torch.Tensor, epoch: int) -> torch.Tensor:
        evidences, evidence_a = self(X)
        acc = edl_digamma_loss(evidence_a + 1, y, epoch, self.annealing_step).mean()
        for e in evidences:
            acc = acc + edl_digamma_loss(e + 1, y, epoch, self.annealing_step).mean()
        acc = acc / (len(evidences) + 1)
        return acc + self.gamma * conflictive_degree_loss(evidences)
