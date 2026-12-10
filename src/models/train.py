"""Shared training loop and prediction helpers for all trained models.

Equal-budget arm (configs/search_space.yaml): Adam, batch 128, max 200 epochs, early stopping
on val_tune NLL with patience 20, restoring the best epoch. Authors' defaults arm: pass
`patience=None` to train for a fixed number of epochs and keep the last epoch (as the repos do).

Models implement `forward(X) -> (view_outputs, fused_output)` and `loss(X, y, epoch)`.
`kind == "evidential"`: outputs are non-negative evidence; `kind == "softmax"`: outputs are logits.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from src.models.common import dirichlet_probs, dirichlet_uncertainty


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True     # setup file: deterministic cuDNN (no effect on CPU runs)
    torch.backends.cudnn.benchmark = False


def to_tensors(views: list[np.ndarray], device: torch.device) -> list[torch.Tensor]:
    return [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]


@torch.no_grad()
def predict(model: nn.Module, views: list[np.ndarray], device: torch.device, batch_size: int = 1024) -> dict:
    """Fused probabilities (+ evidence / uncertainty for evidential models) and per-view outputs."""
    model.eval()
    n = views[0].shape[0]
    fused, per_view = [], []
    for s in range(0, n, batch_size):
        X = to_tensors([v[s:s + batch_size] for v in views], device)
        vo, fo = model(X)
        fused.append(fo.cpu())
        per_view.append(torch.stack([o.cpu() for o in vo]))
    fused_t, views_t = torch.cat(fused), torch.cat(per_view, dim=1)
    out = {"per_view_raw": views_t.numpy()}
    if model.kind == "evidential":
        out.update(probs=dirichlet_probs(fused_t).numpy(), evidence=fused_t.numpy(),
                   uncertainty=dirichlet_uncertainty(fused_t).numpy())
    else:
        out.update(probs=torch.softmax(fused_t, 1).numpy(), logits=fused_t.numpy())
    return out


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


@dataclass
class FitResult:
    best_epoch: int
    epochs_run: int
    best_val_nll: float | None
    history: list[dict] = field(default_factory=list)


def fit(model: nn.Module, train_views: list[np.ndarray], y_train: np.ndarray,
        val_views: list[np.ndarray] | None, y_val: np.ndarray | None, *, seed: int, device: torch.device,
        lr: float, weight_decay: float, batch_size: int = 128, max_epochs: int = 200,
        patience: int | None = 20, reinit: bool = True) -> FitResult:
    set_seed(seed)
    if reinit:  # initial weights depend only on `seed`, not on RNG state at construction time
        for m in model.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Optional model-specific schedules (TMUR): `lr_lambda(epoch_index)` and `on_epoch_start(epoch)`.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, model.lr_lambda) if hasattr(model, "lr_lambda") else None
    Xtr = to_tensors(train_views, device)
    ytr = torch.as_tensor(y_train, dtype=torch.long, device=device)
    n = ytr.shape[0]
    g = torch.Generator().manual_seed(seed)
    best_state, best_nll, best_epoch, bad, history = None, float("inf"), 0, 0, []
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        if hasattr(model, "on_epoch_start"):
            model.on_epoch_start(epoch)
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            loss = model.loss([x[idx] for x in Xtr], ytr[idx], epoch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
        if patience is None:
            continue
        v_nll = nll(predict(model, val_views, device)["probs"], y_val)
        history.append({"epoch": epoch, "val_nll": v_nll})
        if v_nll < best_nll - 1e-6:
            best_nll, best_epoch, bad = v_nll, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if patience is None:
        return FitResult(best_epoch=epoch, epochs_run=epoch, best_val_nll=None)
    model.load_state_dict(best_state)
    return FitResult(best_epoch=best_epoch, epochs_run=epoch, best_val_nll=best_nll, history=history)
