"""Softmax baselines B1, B1-PV, B2-Concat, B2-MCD, B3 and post-hoc B4, B5.

Spec: configs/search_space.yaml `baselines_*`. All operate on per-view logits from trained
models (src/models/baselines/view_mlp.py PerViewCE, or ConcatCE here).

- B1      : PerViewCE (own CE per view) -> mean of softmax(z_v / T), one shared T fitted on val_tune.
- B1-PV   : same heads, a separate T_v per view, fitted jointly on val_tune.
- B2-Concat: one MLP on the concatenated views, CE, shared T on val_tune.
- B2-MCD  : PerViewCE trained with dropout; S=30 stochastic passes at test time, probs averaged.
- B3      : M=5 independently seeded B1 members; mean of member probabilities.
- B4      : split conformal (LAC score 1 - p_y) calibrated on val_cal only, alpha=0.10.
- B5      : B1 heads; pairwise label disagreement and generalized JSD across views.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from src.models.common import ViewMLP

EPS = 1e-12


# ---------------------------------------------------------------- models
class ConcatCE(nn.Module):
    """B2-Concat: early fusion. `forward` returns ([], logits) to fit the shared interface."""

    kind = "softmax"

    def __init__(self, view_dims: list[int], n_classes: int, hidden_layers: int = 1, width: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        self.net = ViewMLP(sum(view_dims), n_classes, hidden_layers, width, dropout, "logits")

    def forward(self, X):
        z = self.net(torch.cat(X, 1))
        return [z], z

    def loss(self, X, y, epoch):
        return F.cross_entropy(self(X)[1], y)


# ---------------------------------------------------------------- helpers on numpy logits
def softmax(z: np.ndarray, T: float | np.ndarray = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, 1))).sum(-1)


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def fuse_mean(view_logits: np.ndarray, T: float | np.ndarray = 1.0) -> np.ndarray:
    """view_logits (V, n, K); T scalar or (V,) -> mean of per-view softmax."""
    T = np.asarray(T, dtype=np.float64).reshape(-1, 1, 1) if np.ndim(T) else T
    return softmax(view_logits.astype(np.float64), T).mean(0)


def fit_shared_temperature(view_logits: np.ndarray, y: np.ndarray) -> float:
    """B1 / B2-Concat: one T > 0 minimizing val_tune NLL (optimized in log T)."""
    res = minimize(lambda lt: _nll(fuse_mean(view_logits, float(np.exp(lt[0]))), y), x0=[0.0],
                   method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
    return float(np.exp(res.x[0]))


def fit_per_view_temperature(view_logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """B1-PV: T_v > 0 per view, fitted jointly on val_tune NLL of the fused mean."""
    V = view_logits.shape[0]
    res = minimize(lambda lt: _nll(fuse_mean(view_logits, np.exp(lt)), y), x0=np.zeros(V),
                   method="L-BFGS-B")
    return np.exp(res.x)


@torch.no_grad()
def mc_dropout_probs(model: nn.Module, views: list[np.ndarray], device: torch.device, passes: int = 30,
                     seed: int = 0) -> np.ndarray:
    """B2-MCD: keep dropout active at test time; average fused softmax over `passes` passes."""
    torch.manual_seed(seed)
    model.train()                       # enables dropout; no BatchNorm in ViewMLP
    X = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]
    acc = 0
    for _ in range(passes):
        logits, _ = model(X)
        acc = acc + torch.stack([torch.softmax(l, 1) for l in logits]).mean(0)
    model.eval()
    return (acc / passes).cpu().numpy()


def ensemble_probs(member_probs: list[np.ndarray]) -> np.ndarray:
    """B3: mean of the M members' fused (temperature-scaled) probabilities."""
    return np.mean(np.stack(member_probs), 0)


# ---------------------------------------------------------------- B4 conformal
def conformal_threshold(cal_probs: np.ndarray, y_cal: np.ndarray, alpha: float = 0.10) -> float:
    """Split conformal (LAC). Calibrate ONLY on val_cal."""
    n = len(y_cal)
    scores = 1.0 - cal_probs[np.arange(n), y_cal]
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(probs: np.ndarray, qhat: float) -> np.ndarray:
    """Boolean (n, K) prediction sets; set size is B4's uncertainty score."""
    return (1.0 - probs) <= qhat


# ---------------------------------------------------------------- B5 disagreement
def disagreement_scores(view_probs: np.ndarray) -> dict[str, np.ndarray]:
    """view_probs (V, n, K) -> pairwise label disagreement rate and generalized JSD per sample."""
    V = view_probs.shape[0]
    labels = view_probs.argmax(-1)
    pairs = [(i, j) for i in range(V) for j in range(i + 1, V)]
    dis = np.mean([labels[i] != labels[j] for i, j in pairs], axis=0)
    jsd = entropy(view_probs.mean(0)) - entropy(view_probs).mean(0)
    return {"pairwise_disagreement": dis, "jsd": jsd}
