"""Phase 2 smoke test: all 12 methods end to end on DS1 through the shared src/ pipeline.

NOT a pilot result. Uses provisional, untuned hyperparameters (no Optuna) to check that
loading -> committed split -> train-only scaling -> training with val_tune early stopping ->
P1-P3 corruption + P4 selection -> metrics -> JSON + .npz output runs cleanly for every method.

Uncertainty score used for AUROC (higher = more uncertain):
  evidential: u = K / S | B1, B1-PV, B2-Concat, B2-MCD, B3: predictive entropy |
  B4: conformal set size | B5: pairwise label disagreement (pre-registered primary; JSD also saved).

Usage (from experimentation/):
  python phases/phase_2_pilot_ds1/smoke_test_ds1.py --split-seed 42 --train-seed 0 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.data import load_dataset_splits, load_multiview_dataset  # noqa: E402
from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.diagnostics.liu_2d import liu_2d  # noqa: E402
from src.models.baselines import softmax_baselines as sb  # noqa: E402
from src.models.baselines.view_mlp import PerViewCE, per_view_predictions, train_p4_aux  # noqa: E402
from src.models.evidential.dbf import DBF  # noqa: E402
from src.models.evidential.etmc import ETMC  # noqa: E402
from src.models.evidential.rcml import RCML  # noqa: E402
from src.models.evidential.tmc import TMC  # noqa: E402
from src.models.evidential.tmur import TMUR  # noqa: E402
from src.models.train import fit, nll, predict  # noqa: E402
from src.protocols.conflict import apply_protocol, p4_select  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402

# Provisional equal-budget backbone for the smoke test only (Optuna replaces these in P2.4).
HP = {"hidden_layers": 1, "width": 128, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-5,
      "batch_size": 128, "max_epochs": 200, "patience": 20}
PROTOCOL_RUNS = [("P1", 0.3, None), ("P2", 0.3, None), ("P3", 0.3, 1.0)]
B3_MEMBERS = 5
MCD_DROPOUT, MCD_PASSES = 0.2, 30


def b3_member_seed(train_seed: int, m: int) -> int:
    """Provisional: disjoint from B1 seeds (0, 1, 2) and the P4 aux seed (100)."""
    return 1000 + 10 * train_seed + m


def score_metrics(probs, score, y, corrupted=None) -> dict:
    m = {"acc": float((probs.argmax(1) == y).mean()), "nll": nll(probs, y), "mean_score": float(score.mean())}
    if corrupted is not None and 0 < corrupted.sum() < len(corrupted):
        m.update(n_corrupted=int(corrupted.sum()), auroc=float(roc_auc_score(corrupted, score)),
                 mean_score_clean=float(score[~corrupted].mean()),
                 mean_score_corrupted=float(score[corrupted].mean()))
    return m


def train_model(model, part, seed, dev, hp=HP):
    return fit(model, *part["train"], *part["val_tune"], seed=seed, device=dev, lr=hp["lr"],
               weight_decay=hp["weight_decay"], batch_size=hp["batch_size"], max_epochs=hp["max_epochs"],
               patience=hp["patience"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", type=Path, default=EXP_ROOT / "data_raw")
    ap.add_argument("--out-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "phase2_smoke")
    args = ap.parse_args()
    dev, seed = torch.device(args.device), args.train_seed
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_all_configs(EXP_ROOT)["datasets"]
    ds = load_multiview_dataset("DS1", args.data_dir, cfg)
    sp = load_dataset_splits(EXP_ROOT / "splits", "DS1", args.split_seed, expected_y=ds.y)
    Z = TrainOnlyScaler("standard").fit_transform(ds.views, sp.train)
    part = {k: ([z[idx] for z in Z], ds.y[idx]) for k, idx in
            (("train", sp.train), ("val_tune", sp.val_tune), ("val_cal", sp.val_cal), ("test", sp.test))}
    Xte, yte = part["test"]
    K, dims = ds.n_classes, ds.view_dims

    corr_seed = 1000 * args.split_seed + 7
    test_sets = {"clean": (Xte, None)}
    for p, r, s in PROTOCOL_RUNS:
        res = apply_protocol(Xte, yte, p, r, seed=corr_seed, sigma=s, n_classes=K)
        test_sets[f"{p}_r{r}" + (f"_s{s}" if s else "")] = (res.views, res.mask)

    aux, aux_fit = train_p4_aux(*part["train"], *part["val_tune"], device=dev)
    p4 = p4_select(per_view_predictions(aux, Xte, dev))

    summary = {"phase": "P2 smoke test (NOT a pilot result)", "dataset": "DS1", "split_seed": args.split_seed,
               "train_seed": seed, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "scaler": "standard (train-only)", "provisional_hparams": HP,
               "p4": {"fraction": p4["fraction"], "qualifies": p4["qualifies"], "aux_seed": p4["aux_seed"],
                      "aux_best_epoch": aux_fit.best_epoch}, "models": {}}
    arrays = {"y_test": yte, "test_idx": sp.test, "p4_mask": p4["mask"]}
    for name, (_, mask) in test_sets.items():
        if mask is not None:
            arrays[f"{name}_mask"] = mask

    def record(method, per_set, extra):
        entry = dict(extra)
        for tname, (probs, score, liu) in per_set.items():
            mask = test_sets[tname][1]
            entry[tname] = score_metrics(probs, score, yte, mask)
            if liu is not None:
                entry[tname]["liu_2d_mean_over_" + ("corrupted" if mask is not None else "all")] = {
                    k: float(v[mask if mask is not None else slice(None)].mean()) for k, v in liu.items()}
            arrays[f"{method}_{tname}_probs"] = probs
            arrays[f"{method}_{tname}_score"] = score
        probs_c, score_c, _ = per_set["clean"]
        if p4["mask"].any():
            entry["P4"] = score_metrics(probs_c, score_c, yte, p4["mask"])
        summary["models"][method] = entry
        print(f"{method:10s} clean_acc={entry['clean']['acc']:.3f} " + " ".join(
            f"{t}:acc={entry[t]['acc']:.3f}/AUROC={entry[t]['auroc']:.3f}" for t in test_sets if t != "clean")
            + (f" P4:AUROC={entry['P4']['auroc']:.3f}" if "P4" in entry else ""), flush=True)

    # ---------------- evidential (A1, A2, A4, A8, A14)
    evidential = {
        "TMC": lambda: TMC(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"]),
        "ETMC": lambda: ETMC(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"]),
        "RCML": lambda: RCML(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"]),
        "DBF": lambda: DBF(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"], gamma=0.7),
        "TMUR": lambda: TMUR(dims, K, beta=0.10, gamma=0.0, schedule_epochs=HP["max_epochs"]),
    }
    for name, build in evidential.items():
        t0 = time.perf_counter()
        model = build()
        res = train_model(model, part, seed, dev)
        per_set = {}
        for tname, (views, _) in test_sets.items():
            o = predict(model, views, dev)
            liu = liu_2d([o["per_view_raw"][v] for v in range(o["per_view_raw"].shape[0])])
            per_set[tname] = (o["probs"], o["uncertainty"], liu)
        record(name, per_set, {"best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
                               "best_val_nll": res.best_val_nll, "seconds": round(time.perf_counter() - t0, 1)})

    # ---------------- B1 family (shared heads) + post-hoc B1-PV, B4, B5
    t0 = time.perf_counter()
    b1 = PerViewCE(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"])
    res_b1 = train_model(b1, part, seed, dev)
    vt_logits = predict(b1, part["val_tune"][0], dev)["per_view_raw"]
    T = sb.fit_shared_temperature(vt_logits, part["val_tune"][1])
    T_pv = sb.fit_per_view_temperature(vt_logits, part["val_tune"][1])
    qhat = sb.conformal_threshold(sb.fuse_mean(predict(b1, part["val_cal"][0], dev)["per_view_raw"], T),
                                  part["val_cal"][1], alpha=0.10)
    b1_sets, pv_sets, b4_sets, b5_sets, b4_cov = {}, {}, {}, {}, {}
    for tname, (views, _) in test_sets.items():
        lg = predict(b1, views, dev)["per_view_raw"]
        p = sb.fuse_mean(lg, T)
        b1_sets[tname] = (p, sb.entropy(p), None)
        p_pv = sb.fuse_mean(lg, T_pv)
        pv_sets[tname] = (p_pv, sb.entropy(p_pv), None)
        sets = sb.conformal_sets(p, qhat)
        b4_sets[tname] = (p, sets.sum(1).astype(np.float64), None)
        b4_cov[tname] = float(sets[np.arange(len(yte)), yte].mean())
        dis = sb.disagreement_scores(sb.softmax(lg.astype(np.float64), T))
        b5_sets[tname] = (p, dis["pairwise_disagreement"], None)
        arrays[f"B5_{tname}_jsd"] = dis["jsd"]
    secs = round(time.perf_counter() - t0, 1)
    base = {"best_epoch": res_b1.best_epoch, "epochs_run": res_b1.epochs_run, "seconds": secs}
    record("B1", b1_sets, {**base, "T": T})
    record("B1-PV", pv_sets, {**base, "T_per_view": T_pv.tolist()})
    record("B4", b4_sets, {**base, "qhat": qhat, "alpha": 0.10, "coverage": b4_cov})
    record("B5", b5_sets, {**base, "score": "pairwise disagreement (B1 heads); JSD saved in .npz"})

    # ---------------- B2-Concat
    t0 = time.perf_counter()
    cc = sb.ConcatCE(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"])
    res = train_model(cc, part, seed, dev)
    Tc = sb.fit_shared_temperature(predict(cc, part["val_tune"][0], dev)["per_view_raw"], part["val_tune"][1])
    per_set = {}
    for tname, (views, _) in test_sets.items():
        p = sb.fuse_mean(predict(cc, views, dev)["per_view_raw"], Tc)
        per_set[tname] = (p, sb.entropy(p), None)
    record("B2-Concat", per_set, {"best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "T": Tc,
                                  "seconds": round(time.perf_counter() - t0, 1)})

    # ---------------- B2-MCD
    t0 = time.perf_counter()
    mcd = PerViewCE(dims, K, HP["hidden_layers"], HP["width"], MCD_DROPOUT)
    res = train_model(mcd, part, seed, dev)
    per_set = {}
    for tname, (views, _) in test_sets.items():
        p = sb.mc_dropout_probs(mcd, views, dev, passes=MCD_PASSES, seed=seed)
        per_set[tname] = (p, sb.entropy(p), None)
    record("B2-MCD", per_set, {"best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
                               "dropout": MCD_DROPOUT, "passes": MCD_PASSES,
                               "seconds": round(time.perf_counter() - t0, 1)})

    # ---------------- B3 deep ensemble of B1
    t0 = time.perf_counter()
    member_probs = {t: [] for t in test_sets}
    for m in range(B3_MEMBERS):
        mem = PerViewCE(dims, K, HP["hidden_layers"], HP["width"], HP["dropout"])
        train_model(mem, part, b3_member_seed(seed, m), dev)
        Tm = sb.fit_shared_temperature(predict(mem, part["val_tune"][0], dev)["per_view_raw"], part["val_tune"][1])
        for tname, (views, _) in test_sets.items():
            member_probs[tname].append(sb.fuse_mean(predict(mem, views, dev)["per_view_raw"], Tm))
    per_set = {t: (sb.ensemble_probs(ps), sb.entropy(sb.ensemble_probs(ps)), None) for t, ps in member_probs.items()}
    record("B3", per_set, {"members": B3_MEMBERS, "member_seeds": [b3_member_seed(seed, m) for m in range(B3_MEMBERS)],
                           "seconds": round(time.perf_counter() - t0, 1)})

    stem = f"DS1_smoke_split{args.split_seed}_train{seed}"
    (args.out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(args.out_dir / f"{stem}.npz", **arrays)
    print(f"P4 fraction: {p4['fraction']:.4f} | saved {args.out_dir / (stem + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
