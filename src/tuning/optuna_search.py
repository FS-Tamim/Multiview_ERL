"""Equal-budget Optuna TPE search (configs/search_space.yaml `training_defaults`).

Each trial trains on the 60% train split of split seed 42 (optuna_split 0) with train seed 0 and
early stopping on val_tune NLL; the objective is the best val_tune NLL (B2-MCD: NLL of its 30-pass
MC-dropout predictive on val_tune at the restored epoch). test / val_cal are never
touched. The tuned config is then reused for all 9 (split x train seed) runs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch

from src.models import registry
from src.models.baselines.softmax_baselines import mc_dropout_probs
from src.models.train import fit, nll

SAMPLER_SEED = 0
MCD_PASSES = 30


def tune(method: str, part: dict, view_dims: list[int], n_classes: int, cfg: dict, *, device: torch.device,
         n_trials: int | None = None, train_seed: int = 0, out_path: Path | None = None,
         max_epochs: int | None = None) -> dict[str, Any]:
    """part = {"train": (views, y), "val_tune": (views, y)}. Returns best params + trial log."""
    td = cfg["training_defaults"]
    n_trials = n_trials or td["optuna_trials"]
    max_epochs = max_epochs or td["max_epochs"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        hp = registry.search_space(trial, method, cfg)
        if method == "TMUR":
            hp["schedule_epochs"] = max_epochs
        model = registry.build(method, view_dims, n_classes, hp)
        res = fit(model, *part["train"], *part["val_tune"], seed=train_seed, device=device, lr=hp["lr"],
                  weight_decay=hp["weight_decay"], batch_size=td["batch_size"], max_epochs=max_epochs,
                  patience=td["early_stopping_patience"])
        trial.set_user_attr("best_epoch", res.best_epoch)
        trial.set_user_attr("epochs_run", res.epochs_run)
        value = res.best_val_nll
        if method == "B2-MCD":
            # Score the model as it is used: the MC-dropout predictive (S passes), not the eval-mode network.
            probs = mc_dropout_probs(model, part["val_tune"][0], device, passes=MCD_PASSES, seed=train_seed)
            value = nll(probs, part["val_tune"][1])
            trial.set_user_attr("eval_mode_val_nll", res.best_val_nll)
        if not np.isfinite(value):
            raise optuna.TrialPruned()
        return value

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, catch=(RuntimeError, ValueError))
    best = study.best_trial
    best_hp = dict(best.params)
    if "evidential_lambda" in best_hp:
        best_hp[{"RCML": "gamma", "DBF": "gamma", "TMUR": "beta"}[method]] = best_hp.pop("evidential_lambda")
    if method == "TMUR":
        best_hp["schedule_epochs"] = max_epochs
    result = {"method": method, "n_trials": n_trials, "sampler": "TPE", "sampler_seed": SAMPLER_SEED,
              "objective": "val_tune NLL (best epoch)", "train_seed": train_seed, "max_epochs": max_epochs,
              "best_value": best.value, "best_hparams": best_hp, "best_trial": best.number,
              "best_epoch": best.user_attrs.get("best_epoch"), "seconds": round(time.perf_counter() - t0, 1),
              "trials": [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                          **t.user_attrs} for t in study.trials]}
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, default=float))
    return result
