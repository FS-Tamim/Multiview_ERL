"""A8 DBF, Discounted Belief Fusion (Bezirganyan et al.). Port of `model.py` (agg='dbf') @ 79b7d56b.

Each view's opinion is discounted by its agreement with every other view,
  agreement_i = prod_j (1 - (dc_ij + 1e-6)^lambda)^(1/lambda),  dc_ij = |p_i - p_j|_1 / 2 * (1-u_i)(1-u_j),
then the discounted opinions are mapped back to evidence and averaged over views (order-free).
Loss is the RCML loss (identical `loss_function.py` in the DBF repo).
The author model also builds an unused MultiheadAttention module; it is omitted (no effect on outputs).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import ViewMLP
from src.models.evidential.rcml import RCML

# Authors' main.py: per-dataset best_params; HandWritten shown. Fixed 1000 epochs, batch 200, last epoch.
DEFAULTS_HANDWRITTEN = {"hidden_layers": 0, "dropout": 0.1, "lr": 3e-3, "annealing_step": 50, "gamma": 0.7,
                        "weight_decay": 1e-5, "flambda": 1.0, "batch_size": 200, "epochs": 1000}


def discounted_belief_fusion(evidences: list[torch.Tensor], flambda: float = 1.0) -> torch.Tensor:
    E = torch.stack(evidences, dim=1)                           # (n, V, K)
    K, V = E.shape[2], E.shape[1]
    S = (E + 1).sum(-1, keepdim=True)
    belief, prob, u = E / S, (E + 1) / S, K / S                 # u: (n, V, 1)
    agreements = []   # author code multiplies a ones tensor in place; stacking is identical and autograd-safe
    for i in range(V):
        cp = (prob[:, i:i + 1] - prob).abs().sum(-1) / 2        # (n, V)
        cc = ((1 - u[:, i:i + 1]) * (1 - u)).squeeze(-1)        # (n, V)
        dc = cp * cc
        agreements.append(torch.prod((1 - (dc + 1e-6) ** flambda) ** (1 / flambda), dim=1))
    discount = torch.stack(agreements, dim=1).unsqueeze(-1)
    belief = belief * discount
    u = u * discount + 1 - discount
    return (K * belief / (u + 1e-6)).mean(dim=1)


class DBF(RCML):
    """Same heads and loss as RCML; only the fusion differs."""

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 0, width: int = 128,
                 dropout: float = 0.1, annealing_step: int = 50, gamma: float = 0.7, flambda: float = 1.0):
        super().__init__(view_dims, n_classes, hidden_layers, width, dropout, annealing_step, gamma)
        self.flambda = flambda

    def forward(self, X: list[torch.Tensor]):
        evidences = [h(x) for h, x in zip(self.heads, X)]
        return evidences, discounted_belief_fusion(evidences, self.flambda)
