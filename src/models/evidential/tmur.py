"""A14 TMUR (ACM MM 2026). Thin wrapper around the authors' `src/release/model.py` @ 8d58cbea.

The TMUR repository has no licence file, so its code is NOT copied here. It is loaded at
runtime from a local clone: set TMUR_REPO, or clone to `<team2>/_ext/TMUR`.

Kept from the authors' main.py / config.py: architecture, objective
(fused EDL + alpha * mean expert EDL + beta * load balance + gamma * diversity), 10-epoch linear
warmup + cosine LR, router temperature 3 -> 1 over the first 60% of `schedule_epochs`.
NOT kept: the authors select the epoch with the best *test* accuracy (main.py:308), which is test
leakage; our `fit` early-stops on val_tune NLL instead.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_REPO = Path(__file__).resolve().parents[4] / "_ext" / "TMUR"
# Authors' config.py common recipe (+ HandWritten beta/gamma).
DEFAULTS = {"unified_dim": 256, "expert_hidden_dim": 512, "router_hidden_dim": 256, "num_attention_heads": 4,
            "dropout": 0.1, "router_noise_std": 0.1, "alpha": 0.3, "edl_annealing_epochs": 50,
            "edl_kl_weight": 0.0, "epochs": 300, "lr": 1e-3, "weight_decay": 1e-5, "batch_size": 128,
            "warmup_epochs": 10, "beta_handwritten": 0.10, "gamma_handwritten": 0.0}


def _load_author_module(repo: Path | None = None):
    repo = Path(repo or os.environ.get("TMUR_REPO", DEFAULT_REPO))
    path = repo / "src" / "release" / "model.py"
    if not path.exists():
        raise FileNotFoundError(f"TMUR author code not found at {path}. Clone "
                                "https://github.com/YilinZhang107/TMUR (commit 8d58cbea) and set TMUR_REPO.")
    spec = importlib.util.spec_from_file_location("tmur_author_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TMUR(nn.Module):
    kind = "evidential"

    def __init__(self, view_dims: list[int], n_classes: int, *, beta: float, gamma: float,
                 alpha: float = 0.3, edl_annealing_epochs: int = 50, edl_kl_weight: float = 0.0,
                 schedule_epochs: int = 300, warmup_epochs: int = 10, temp_start: float = 3.0,
                 temp_end: float = 1.0, temp_anneal_ratio: float = 0.6, repo: Path | None = None, **arch):
        super().__init__()
        self._m = _load_author_module(repo)
        a = {k: DEFAULTS[k] for k in ("unified_dim", "expert_hidden_dim", "router_hidden_dim",
                                      "num_attention_heads", "dropout", "router_noise_std")}
        a.update(arch)
        self.net = self._m.TMUR(list(view_dims), n_classes, **a)
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.edl_annealing_epochs, self.edl_kl_weight = edl_annealing_epochs, edl_kl_weight
        self.schedule_epochs, self.warmup_epochs = schedule_epochs, warmup_epochs
        self.temp_start, self.temp_end, self.temp_anneal_ratio = temp_start, temp_end, temp_anneal_ratio

    # ---- authors' schedules (main.py router_temperature / create_scheduler)
    def on_epoch_start(self, epoch: int) -> None:
        e = epoch - 1
        n_anneal = max(1, int(round(self.schedule_epochs * self.temp_anneal_ratio)))
        if e >= n_anneal:
            t = self.temp_end
        else:
            t = self.temp_start + (self.temp_end - self.temp_start) * e / max(1, n_anneal - 1)
        self.net.set_router_temperature(t)

    def lr_lambda(self, current_epoch: int) -> float:
        epoch = current_epoch + 1
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            return epoch / self.warmup_epochs
        remaining = max(1, self.schedule_epochs - self.warmup_epochs)
        progress = min(max((epoch - self.warmup_epochs) / remaining, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    # ---- shared interface
    def _out(self, X: list[torch.Tensor]) -> dict:
        return self.net({i: x for i, x in enumerate(X)})

    def forward(self, X: list[torch.Tensor]):
        o = self._out(X)
        V = len(X)
        return list(o["expert_evidences"][:V]), o["fused_evidence"]   # private experts = per-view outputs

    def loss(self, X: list[torch.Tensor], y: torch.Tensor, epoch: int) -> torch.Tensor:
        o = self._out(X)
        return self._m.compute_tmur_loss(self.net, o, y, epoch, self.alpha, self.beta, self.gamma,
                                         self.edl_annealing_epochs, self.edl_kl_weight)["total"]
