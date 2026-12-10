"""A2 ETMC (Han et al., TPAMI 2022). Adapted from `ETMC TPAMI/models/TMC.py` @ a3272b87.

The released ETMC is image-only (RGB-D CNN encoders, two views). Tabular adaptation (ours):
encoders are the identity, so the pseudo-view head reads the concatenation of the scaled
views. Fusion follows the authors' order: Dempster over the real views in order, then the
pseudo-view last. Loss = digamma EDL on every real view, the pseudo-view and the fused opinion
(as in `train_ETMC_*.py` model_forward).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import ViewMLP, edl_digamma_loss
from src.models.evidential.tmc import ds_combine, ds_combine_two

# Authors' ETMC train script defaults that carry over to tabular data.
DEFAULTS = {"hidden_layers": 0, "dropout": 0.1, "lr": 1e-4, "annealing_epoch": 10, "max_epochs": 500,
            "patience": 20}


class ETMC(nn.Module):
    kind = "evidential"

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 0, width: int = 128,
                 dropout: float = 0.1, lambda_epochs: int = 10):
        super().__init__()
        self.n_classes, self.lambda_epochs = n_classes, lambda_epochs
        self.heads = nn.ModuleList([ViewMLP(d, n_classes, hidden_layers, width, dropout, "softplus")
                                    for d in view_dims])
        self.pseudo = ViewMLP(sum(view_dims), n_classes, hidden_layers, width, dropout, "softplus")

    def _all(self, X: list[torch.Tensor]):
        evidences = [h(x) for h, x in zip(self.heads, X)]
        pseudo_e = self.pseudo(torch.cat(X, dim=1))
        alpha_a = ds_combine_two(ds_combine([e + 1 for e in evidences]), pseudo_e + 1)
        return evidences, pseudo_e, alpha_a - 1

    def forward(self, X: list[torch.Tensor]):
        evidences, _, evidence_a = self._all(X)
        return evidences, evidence_a          # per-view outputs = real views only (for Liu 2D / probes)

    def loss(self, X: list[torch.Tensor], y: torch.Tensor, epoch: int) -> torch.Tensor:
        evidences, pseudo_e, evidence_a = self._all(X)
        loss = sum(edl_digamma_loss(e + 1, y, epoch, self.lambda_epochs) for e in evidences)
        loss = loss + edl_digamma_loss(pseudo_e + 1, y, epoch, self.lambda_epochs)
        loss = loss + edl_digamma_loss(evidence_a + 1, y, epoch, self.lambda_epochs)
        return loss.mean()
