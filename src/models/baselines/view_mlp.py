"""Per-view cross-entropy MLPs.

`PerViewCE` trains one softmax MLP per view, each with its OWN CE loss (no fused loss), and
fuses by averaging probabilities. It is the backbone of B1, and also the P4 auxiliary
selector when trained with the separate seed 100 (`train_p4_aux`), never sharing weights
with B1.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import ViewMLP
from src.models.train import FitResult, fit, predict
from src.protocols.conflict import P4_AUX_SEED, B1_TRAIN_SEEDS


class PerViewCE(nn.Module):
    kind = "softmax"

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 1, width: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        self.heads = nn.ModuleList([ViewMLP(d, n_classes, hidden_layers, width, dropout, "logits")
                                    for d in view_dims])

    def forward(self, X: list[torch.Tensor]):
        logits = [h(x) for h, x in zip(self.heads, X)]
        probs = torch.stack([torch.softmax(l, 1) for l in logits]).mean(0)
        return logits, torch.log(probs.clamp_min(1e-12))   # fused "logits": softmax gives back probs

    def loss(self, X: list[torch.Tensor], y: torch.Tensor, epoch: int) -> torch.Tensor:
        logits, _ = self(X)
        return sum(F.cross_entropy(l, y) for l in logits)


def train_p4_aux(train_views, y_train, val_views, y_val, *, device: torch.device, seed: int = P4_AUX_SEED,
                 hidden_layers: int = 1, width: int = 128, dropout: float = 0.0, lr: float = 1e-3,
                 weight_decay: float = 1e-5, batch_size: int = 128, max_epochs: int = 200,
                 patience: int = 20) -> tuple[PerViewCE, FitResult]:
    """Train the P4 auxiliary per-view selectors. Hyperparameters are provisional (not in the spec)."""
    if seed in B1_TRAIN_SEEDS:
        raise ValueError(f"P4 aux seed {seed} collides with B1 train seeds {B1_TRAIN_SEEDS}")
    model = PerViewCE([v.shape[1] for v in train_views], int(max(y_train.max(), y_val.max())) + 1,
                      hidden_layers, width, dropout)
    res = fit(model, train_views, y_train, val_views, y_val, seed=seed, device=device, lr=lr,
              weight_decay=weight_decay, batch_size=batch_size, max_epochs=max_epochs, patience=patience)
    return model, res


def per_view_predictions(model: PerViewCE, views: list[np.ndarray], device: torch.device) -> np.ndarray:
    """(n, V) argmax labels of each view's head."""
    raw = predict(model, views, device)["per_view_raw"]    # (V, n, K) logits
    return raw.argmax(2).T
