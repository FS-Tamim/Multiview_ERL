"""One place that builds every trained method from a hyperparameter dict.

Trained methods: TMC, ETMC, RCML, DBF, TMUR (evidential) and B1, B2-Concat, B2-MCD (softmax).
B1-PV, B4, B5 are post-hoc on B1; B3 = 5 copies of B1's tuned config (handled by the runner).

`search_space(trial, method)` maps configs/search_space.yaml onto each method:
- all ViewMLP-based methods: hidden_layers {1,2}, width {64,128,256}, lr [1e-4,1e-2] log,
  weight_decay [1e-6,1e-3] log, dropout {0,0.2,0.5} (B2-MCD: mcd_dropout {0.1,0.2,0.5}).
- `evidential_lambda` [1e-3, 1] log is mapped to each model's auxiliary-loss weight:
  RCML / DBF gamma (conflictive-degree loss), TMUR beta (load balance). TMC / ETMC have no such
  weight, so nothing extra is tuned for them.   [PROVISIONAL: confirm with mentor]
- TMUR keeps the authors' fixed architecture (unified 256 / expert 512 / router 256, 4 heads);
  only lr, weight_decay, dropout and beta are tuned.   [PROVISIONAL: confirm with mentor]
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from src.models.baselines.softmax_baselines import ConcatCE
from src.models.baselines.view_mlp import PerViewCE
from src.models.evidential import dbf, etmc, rcml, tmc, tmur

TRAINED_METHODS = ("TMC", "ETMC", "RCML", "DBF", "TMUR", "B1", "B2-Concat", "B2-MCD")
EVIDENTIAL = ("TMC", "ETMC", "RCML", "DBF", "TMUR")


def build(method: str, view_dims: list[int], n_classes: int, hp: dict[str, Any]) -> nn.Module:
    mlp = {k: hp[k] for k in ("hidden_layers", "width", "dropout") if k in hp}
    if method == "TMC":
        return tmc.TMC(view_dims, n_classes, lambda_epochs=hp.get("lambda_epochs", 50), **mlp)
    if method == "ETMC":
        return etmc.ETMC(view_dims, n_classes, lambda_epochs=hp.get("lambda_epochs", 10), **mlp)
    if method == "RCML":
        return rcml.RCML(view_dims, n_classes, annealing_step=hp.get("annealing_step", 50),
                         gamma=hp.get("gamma", 1.0), **mlp)
    if method == "DBF":
        return dbf.DBF(view_dims, n_classes, annealing_step=hp.get("annealing_step", 50),
                       gamma=hp.get("gamma", 0.7), flambda=hp.get("flambda", 1.0), **mlp)
    if method == "TMUR":
        arch = {"dropout": hp["dropout"]} if "dropout" in hp else {}
        return tmur.TMUR(view_dims, n_classes, beta=hp.get("beta", 0.10), gamma=hp.get("tmur_gamma", 0.0),
                         schedule_epochs=hp.get("schedule_epochs", 300), **arch)
    if method in ("B1", "B2-MCD"):
        return PerViewCE(view_dims, n_classes, **mlp)
    if method == "B2-Concat":
        return ConcatCE(view_dims, n_classes, **mlp)
    raise KeyError(method)


def search_space(trial, method: str, cfg: dict) -> dict[str, Any]:
    s = cfg["search_space"]
    hp: dict[str, Any] = {
        "lr": trial.suggest_float("lr", *s["lr_log_uniform"], log=True),
        "weight_decay": trial.suggest_float("weight_decay", *s["weight_decay_log_uniform"], log=True),
    }
    if method == "B2-MCD":
        hp["dropout"] = trial.suggest_categorical("dropout", s["mcd_dropout"])
    else:
        hp["dropout"] = trial.suggest_categorical("dropout", s["dropout"])
    if method != "TMUR":
        hp["hidden_layers"] = trial.suggest_categorical("hidden_layers", s["hidden_layers"])
        hp["width"] = trial.suggest_categorical("width", s["hidden_width"])
    lam_range = s["evidential_lambda_range"]
    if method in ("RCML", "DBF"):
        hp["gamma"] = trial.suggest_float("evidential_lambda", *lam_range, log=True)
    elif method == "TMUR":
        hp["beta"] = trial.suggest_float("evidential_lambda", *lam_range, log=True)
    return hp


# TMUR src/release/config.py DATASET_HYPERPARAMS (beta, gamma): HandWritten, LandUse21, NUS.
# DBF main.py has presets only for CUB/HandWritten/PIE/CalTech/Scene: DS4/DS8 use its HandWritten preset.
TMUR_DATASET_PRESETS = {"DS1": (0.10, 0.0), "DS4": (0.05, 0.0001), "DS8": (0.05, 0.05)}


def authors_defaults(method: str, dataset: str = "DS1") -> dict[str, Any]:
    """Authors' published settings ("defaults" arm): zero-hidden-layer heads, fixed epochs, last epoch.

    Per-dataset author presets exist only for some datasets; DS1 (HandWritten) values shown.
    """
    if method == "TMC":
        d = tmc.DEFAULTS
        return {"hidden_layers": 0, "lr": d["lr"], "weight_decay": d["weight_decay"],
                "lambda_epochs": d["lambda_epochs"], "batch_size": d["batch_size"], "epochs": d["epochs"]}
    if method == "ETMC":
        # train_ETMC_*.py: Adam lr 1e-4, wd 1e-5, batch 32 x grad-accum 3, annealing 10, max 500 epochs,
        # early stopping (patience 20) + ReduceLROnPlateau on TEST accuracy (leak; we use val_tune instead).
        return {"hidden_layers": 0, "dropout": 0.1, "lr": 1e-4, "weight_decay": 1e-5, "lambda_epochs": 10,
                "batch_size": 96, "epochs": 500, "patience": 20}
    if method == "RCML":
        d = rcml.DEFAULTS
        return {"hidden_layers": 0, "dropout": d["dropout"], "lr": d["lr"], "weight_decay": d["weight_decay"],
                "annealing_step": d["annealing_step"], "gamma": d["gamma"], "batch_size": d["batch_size"],
                "epochs": d["epochs"]}
    if method == "DBF":
        d = dbf.DEFAULTS_HANDWRITTEN
        return {"hidden_layers": 0, "dropout": d["dropout"], "lr": d["lr"], "weight_decay": d["weight_decay"],
                "annealing_step": d["annealing_step"], "gamma": d["gamma"], "flambda": d["flambda"],
                "batch_size": d["batch_size"], "epochs": d["epochs"]}
    if method == "TMUR":
        d = tmur.DEFAULTS
        bg = TMUR_DATASET_PRESETS.get(dataset, (d["beta_handwritten"], d["gamma_handwritten"]))
        return {"dropout": d["dropout"], "lr": d["lr"], "weight_decay": d["weight_decay"],
                "beta": bg[0], "tmur_gamma": bg[1],
                "schedule_epochs": d["epochs"], "batch_size": d["batch_size"], "epochs": d["epochs"]}
    raise KeyError(f"No authors' defaults arm for {method}")
