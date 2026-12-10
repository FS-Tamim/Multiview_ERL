"""P2.4 / Phase 3-4 runner: all 12 methods x 9 runs x (clean + P1-P4) on one dataset.

Arms
- optuna50 : equal budget. Train-only StandardScaler, tuned config from tune_ds1.py
             (results/raw_logs/phase2_tuning/<DS>__<method>__optuna.json), batch 128, max 200 epochs,
             early stopping on val_tune NLL (patience 20). All 12 methods.
- defaults : authors' settings (src/models/registry.authors_defaults), train-only MinMax scaler,
             fixed epochs + last epoch (ETMC: early stopping on val_tune instead of the authors' test set).
             Evidential methods only.

Test sets: clean; P1, P2 at rates {0.1, 0.3, 0.5}; P3 at rates x sigma grid; P4 (aux selector, seed 100).
Each (method, arm, split seed, train seed) writes one JSON + one .npz (src/evaluation/io_schema.py).
Exploratory extras per evidential run: Liu 2D, Probe 1, Probe 2. Probe 3 per (split, train seed) on
TMC + B1 heads of the optuna50 arm (DS1, DS3 only).

PRE-REGISTRATION GUARD: refuses to evaluate on the test split unless configs/preregistration.yaml has
status FROZEN, or --allow-unfrozen is passed (then outputs are tagged "UNFROZEN" and must not be reported).

Usage (from experimentation/):
  python phases/phase_2_pilot_ds1/run_pilot.py --dataset DS1 --device cpu [--arms optuna50 defaults]
  Probe 4: add --arms optuna50 --train-fraction 0.25 (then 0.5); 1.0 is the main run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.data import load_dataset_splits, load_multiview_dataset  # noqa: E402
from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.diagnostics import probes  # noqa: E402
from src.diagnostics.liu_2d import liu_2d  # noqa: E402
from src.evaluation import io_schema  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.baselines import softmax_baselines as sb  # noqa: E402
from src.models.baselines.view_mlp import per_view_predictions, train_p4_aux  # noqa: E402
from src.models.train import fit, predict  # noqa: E402
from src.protocols.conflict import apply_protocol, p4_select  # noqa: E402
from src.utils.env import get_git_commit, load_all_configs  # noqa: E402

B3_MEMBERS = 5
MCD_PASSES = 30
PROBE3_DATASETS = ("DS1", "DS3")


def b3_member_seed(train_seed: int, m: int) -> int:
    """PROVISIONAL (mentor to confirm): disjoint from B1 seeds (0, 1, 2) and the P4 aux seed (100)."""
    return 1000 + 10 * train_seed + m


def corruption_seed(ds: str, split_seed: int, name: str) -> int:
    """Deterministic and shared by all methods / train seeds -> paired comparisons."""
    return zlib.crc32(f"{ds}|{split_seed}|{name}".encode()) % (2**31)


def subsample_train(train_idx: np.ndarray, y: np.ndarray, fraction: float, split_seed: int) -> np.ndarray:
    """Probe 4: stratified subsample of the train split (nested across fractions via a fixed per-class order)."""
    if fraction >= 1:
        return train_idx
    rng = np.random.default_rng(split_seed + 4)
    keep = []
    for c in np.unique(y[train_idx]):
        idx = train_idx[y[train_idx] == c]
        idx = idx[rng.permutation(len(idx))]
        keep.append(idx[:max(1, int(round(fraction * len(idx))))])
    return np.sort(np.concatenate(keep))


def check_freeze(cfgs: dict, allow_unfrozen: bool) -> str:
    status = cfgs["preregistration"]["status"]
    if status == "FROZEN":
        return "FROZEN"
    if not allow_unfrozen:
        raise SystemExit(f"Pre-registration status is {status!r}. Test-split evaluation is blocked until the "
                         "mentor freeze (P0.4). Use --allow-unfrozen only for engineering checks; such outputs "
                         "are tagged UNFROZEN and must not be reported.")
    return "UNFROZEN"


def build_test_sets(ds_id, split_seed, Xte, yte, K, proto_cfg):
    sets = {"clean": (Xte, np.zeros(len(yte), bool), np.full(len(yte), -1))}
    rates = proto_cfg["corruption_rates"]
    for p in ("P1", "P2"):
        for r in rates:
            name = f"{p}_r{r}"
            res = apply_protocol(Xte, yte, p, r, seed=corruption_seed(ds_id, split_seed, name), n_classes=K)
            sets[name] = (res.views, res.mask, res.view_star)
    for r in rates:
        for s in proto_cfg["protocols"]["P3_gaussian_noise"]["sigma_grid"]:
            name = f"P3_r{r}_s{s}"
            res = apply_protocol(Xte, yte, "P3", r, seed=corruption_seed(ds_id, split_seed, name), sigma=s,
                                 n_classes=K)
            sets[name] = (res.views, res.mask, res.view_star)
    return sets


def evaluate_sets(per_set_probs_scores, test_sets, p4_mask, yte, n_bins, coverage):
    """per_set_probs_scores[T] = (probs, score). Adds a 'P4' entry evaluated on clean outputs."""
    per_set, mets = {}, {}
    for T, (probs, score) in per_set_probs_scores.items():
        mask = test_sets[T][1]
        per_set[T] = {"probs": probs, "score": score, "mask": mask}
        mets[T] = all_metrics(probs, yte, score, None if T == "clean" else mask, n_bins, coverage)
    probs_c, score_c = per_set_probs_scores["clean"]
    per_set["P4"] = {"probs": probs_c, "score": score_c, "mask": p4_mask}
    mets["P4"] = all_metrics(probs_c, yte, score_c, p4_mask, n_bins, coverage)
    return per_set, mets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="DS1")
    ap.add_argument("--arms", nargs="+", default=["optuna50", "defaults"])
    ap.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    ap.add_argument("--split-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--train-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", type=Path, default=EXP_ROOT / "data_raw")
    ap.add_argument("--tuning-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "phase2_tuning")
    ap.add_argument("--out-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "runs")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--no-save-models", action="store_true", help="do not write model weights (default: save)")
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="Probe 4 (exploratory): stratified subsample of the train split, e.g. 0.25 / 0.5")
    args = ap.parse_args()

    cfgs = load_all_configs(EXP_ROOT)
    freeze = check_freeze(cfgs, args.allow_unfrozen)      # BEFORE any test data is touched
    out_dir = args.out_dir / (args.dataset if freeze == "FROZEN" else f"{args.dataset}_UNFROZEN")
    if not 0 < args.train_fraction <= 1:
        raise SystemExit("--train-fraction must be in (0, 1]")
    if args.train_fraction < 1:
        out_dir = out_dir / f"probe4_frac{args.train_fraction}"
    dev = torch.device(args.device)
    td = cfgs["search_space"]["training_defaults"]
    prereg = cfgs["preregistration"]["statistical_plan"]
    n_bins, coverage = prereg["ece_bins"], prereg["selective_risk_coverage"]
    split_seeds = args.split_seeds or cfgs["datasets"]["splits"]["split_seeds"]
    train_seeds = args.train_seeds or cfgs["datasets"]["splits"]["train_seeds"]
    all_methods = list(registry.TRAINED_METHODS) + ["B1-PV", "B3", "B4", "B5"]
    methods = args.methods or all_methods

    tuned = {}
    if "optuna50" in args.arms:
        for m in registry.TRAINED_METHODS:
            f = args.tuning_dir / f"{args.dataset}__{m}__optuna.json"
            if f.exists():
                tuned[m] = json.loads(f.read_text())["best_hparams"]
        need = {"B1" if m in ("B1-PV", "B3", "B4", "B5") else m for m in methods} & set(registry.TRAINED_METHODS)
        missing = sorted(need - set(tuned))
        if missing:
            raise SystemExit(f"Missing tuning results for {missing} in {args.tuning_dir}; run tune_ds1.py first.")

    ds = load_multiview_dataset(args.dataset, args.data_dir, cfgs["datasets"])
    K, dims = ds.n_classes, ds.view_dims
    common = {"dataset": args.dataset, "freeze_status": freeze}
    git_commit = get_git_commit(EXP_ROOT)   # P4.4: all runs must come from one committed hash

    for split_seed in split_seeds:
        sp = load_dataset_splits(EXP_ROOT / "splits", args.dataset, split_seed, expected_y=ds.y)
        train_idx = subsample_train(sp.train, ds.y, args.train_fraction, split_seed)
        for arm in args.arms:
            scaler_kind = "standard" if arm == "optuna50" else "minmax"
            scaler = TrainOnlyScaler(scaler_kind).fit(ds.views, train_idx)
            Z = scaler.transform(ds.views)
            part = {k: ([z[idx] for z in Z], ds.y[idx]) for k, idx in
                    (("train", train_idx), ("val_tune", sp.val_tune), ("val_cal", sp.val_cal), ("test", sp.test))}
            Xte, yte = part["test"]
            test_sets = build_test_sets(args.dataset, split_seed, Xte, yte, K, cfgs["protocols"])
            aux, aux_res = train_p4_aux(*part["train"], *part["val_tune"], device=dev)
            if not args.no_save_models:
                # everything needed to reuse models without retraining: scaler + P4 selector for this split/arm
                mdir = out_dir / "models"
                mdir.mkdir(parents=True, exist_ok=True)
                tag = f"{args.dataset}__{arm}__split{split_seed}"
                np.savez(mdir / f"{tag}__scaler.npz", kind=scaler_kind, train_idx=train_idx,
                         **{f"offset_{i}": o for i, o in enumerate(scaler.offsets_)},
                         **{f"scale_{i}": c for i, c in enumerate(scaler.scales_)})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in aux.state_dict().items()},
                            "method": "P4-aux (PerViewCE 1x128, seed 100)", "view_dims": dims, "n_classes": K,
                            "best_epoch": aux_res.best_epoch}, mdir / f"{tag}__p4_aux.pt")
            p4 = p4_select(per_view_predictions(aux, Xte, dev))
            set_meta = {"scaler": f"{scaler_kind} (train-only)", "p4_fraction": p4["fraction"],
                        "p4_qualifies": p4["qualifies"], "p4_aux_seed": p4["aux_seed"],
                        "train_fraction": args.train_fraction, "n_train": int(len(train_idx)), **common}
            if args.train_fraction < 1:
                set_meta["exploratory_probe4"] = probes.EXPLORATORY
            view_stars = {T: v[2] for T, v in test_sets.items()}

            for train_seed in train_seeds:
                probe3_inputs = {}

                def save(method, hp, training, pss, extra_arrays=None, extra_json=None):
                    per_set, mets = evaluate_sets(pss, test_sets, p4["mask"], yte, n_bins, coverage)
                    io_schema.save_run(out_dir, dataset=args.dataset, method=method, arm=arm, split_seed=split_seed,
                                       train_seed=train_seed, hparams=hp, training=training, y_test=yte,
                                       test_idx=sp.test, per_set=per_set, metrics=mets,
                                       extra_arrays=extra_arrays, extra_json={**set_meta, **(extra_json or {})},
                                       git_commit=git_commit)
                    c = mets["clean"]
                    print(f"[{args.dataset} {arm} s{split_seed} t{train_seed}] {method:10s} acc={c['acc']:.4f} "
                          f"nll={c['nll']:.4f} ece={c['ece']:.4f} | P2_r0.3 AUROC="
                          f"{mets['P2_r0.3']['auroc_corrupted']:.3f} | P4 AUROC={mets['P4']['auroc_corrupted']}",
                          flush=True)

                def train(method, hp, seed, save_as=None):
                    model = registry.build(method, dims, K, hp)
                    if arm == "optuna50":
                        res = fit(model, *part["train"], *part["val_tune"], seed=seed, device=dev, lr=hp["lr"],
                                  weight_decay=hp["weight_decay"], batch_size=td["batch_size"],
                                  max_epochs=td["max_epochs"], patience=td["early_stopping_patience"])
                    else:
                        res = fit(model, *part["train"], *part["val_tune"], seed=seed, device=dev, lr=hp["lr"],
                                  weight_decay=hp["weight_decay"], batch_size=hp["batch_size"],
                                  max_epochs=hp["epochs"], patience=hp.get("patience"))
                    info = {"best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
                            "best_val_nll": res.best_val_nll}
                    if not args.no_save_models:
                        stem = io_schema.run_stem(args.dataset, save_as or method, arm, split_seed, train_seed)
                        mpath = out_dir / "models" / f"{stem}.pt"
                        mpath.parent.mkdir(parents=True, exist_ok=True)
                        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    "method": method, "hparams": hp, "view_dims": dims, "n_classes": K,
                                    "seed": seed, "scaler": scaler_kind, "train_fraction": args.train_fraction,
                                    **info}, mpath)
                        info["model_path"] = str(mpath.relative_to(out_dir))
                    return model, info

                # ---------------- evidential
                for m in registry.EVIDENTIAL:
                    if m not in methods:
                        continue
                    t0 = time.perf_counter()
                    hp = tuned[m] if arm == "optuna50" else registry.authors_defaults(m, args.dataset)
                    if arm == "optuna50" and m == "TMUR":
                        hp = {**hp, "schedule_epochs": td["max_epochs"]}
                    model, training = train(m, hp, train_seed)
                    outs = {T: predict(model, v[0], dev) for T, v in test_sets.items()}
                    pss = {T: (o["probs"], o["uncertainty"]) for T, o in outs.items()}
                    ev = {T: o["per_view_raw"] for T, o in outs.items()}
                    explo = {"label": probes.EXPLORATORY, "liu_2d": {}, "probe1": {}, "probe2": {}}
                    for T, e in ev.items():
                        liu = liu_2d([e[v] for v in range(e.shape[0])])
                        sel = test_sets[T][1] if T != "clean" else slice(None)
                        explo["liu_2d"][T] = {k: float(x[sel].mean()) for k, x in liu.items()}
                        p2 = probes.probe2_conflict_spread(e)
                        explo["probe2"][T] = {k: v for k, v in p2.items() if k != "per_sample_C_max"}
                        if T != "clean":
                            explo["probe1"][T] = probes.probe1_evidence_scale(
                                ev["clean"], e, outs["clean"]["evidence"], outs[T]["evidence"], view_stars[T])
                    training["seconds"] = round(time.perf_counter() - t0, 1)
                    save(m, hp, training, pss, extra_json={"exploratory": explo})
                    if m == "TMC" and arm == "optuna50":
                        probe3_inputs["tmc_ev"] = ev

                if arm != "optuna50":
                    continue

                # ---------------- B1 family + post-hoc
                if {"B1", "B1-PV", "B4", "B5"} & set(methods):
                    t0 = time.perf_counter()
                    b1, training = train("B1", tuned["B1"], train_seed)
                    lg = {T: predict(b1, v[0], dev)["per_view_raw"] for T, v in test_sets.items()}
                    vt = predict(b1, part["val_tune"][0], dev)["per_view_raw"]
                    T1 = sb.fit_shared_temperature(vt, part["val_tune"][1])
                    Tpv = sb.fit_per_view_temperature(vt, part["val_tune"][1])
                    qhat = sb.conformal_threshold(sb.fuse_mean(predict(b1, part["val_cal"][0], dev)["per_view_raw"], T1),
                                                  part["val_cal"][1], alpha=0.10)
                    training["seconds"] = round(time.perf_counter() - t0, 1)
                    p1 = {T: sb.fuse_mean(x, T1) for T, x in lg.items()}
                    if "B1" in methods:
                        save("B1", tuned["B1"], {**training, "T": T1}, {T: (p, sb.entropy(p)) for T, p in p1.items()})
                    if "B1-PV" in methods:
                        ppv = {T: sb.fuse_mean(x, Tpv) for T, x in lg.items()}
                        save("B1-PV", tuned["B1"], {**training, "T_per_view": Tpv.tolist()},
                             {T: (p, sb.entropy(p)) for T, p in ppv.items()})
                    if "B4" in methods:
                        sets_ = {T: sb.conformal_sets(p, qhat) for T, p in p1.items()}
                        cov = {T: float(s[np.arange(len(yte)), yte].mean()) for T, s in sets_.items()}
                        save("B4", tuned["B1"], {**training, "qhat": qhat, "alpha": 0.10, "coverage": cov},
                             {T: (p1[T], s.sum(1).astype(np.float64)) for T, s in sets_.items()},
                             extra_json={"score": "conformal set size [OPEN QUESTION: empty sets, see task.md]"})
                    if "B5" in methods:
                        dis = {T: sb.disagreement_scores(sb.softmax(x.astype(np.float64), T1)) for T, x in lg.items()}
                        save("B5", tuned["B1"], {**training, "T": T1},
                             {T: (p1[T], d["pairwise_disagreement"]) for T, d in dis.items()},
                             extra_arrays={f"{T}__score_jsd": d["jsd"] for T, d in dis.items()},
                             extra_json={"score": "pairwise_disagreement (pre-registered primary); JSD in .npz"})
                    probe3_inputs["b1_probs"] = {T: sb.softmax(x.astype(np.float64), T1) for T, x in lg.items()}

                # ---------------- B2-Concat
                if "B2-Concat" in methods:
                    t0 = time.perf_counter()
                    cc, training = train("B2-Concat", tuned["B2-Concat"], train_seed)
                    Tc = sb.fit_shared_temperature(predict(cc, part["val_tune"][0], dev)["per_view_raw"],
                                                   part["val_tune"][1])
                    pc = {T: sb.fuse_mean(predict(cc, v[0], dev)["per_view_raw"], Tc) for T, v in test_sets.items()}
                    training.update(T=Tc, seconds=round(time.perf_counter() - t0, 1))
                    save("B2-Concat", tuned["B2-Concat"], training, {T: (p, sb.entropy(p)) for T, p in pc.items()})

                # ---------------- B2-MCD
                if "B2-MCD" in methods:
                    t0 = time.perf_counter()
                    mcd, training = train("B2-MCD", tuned["B2-MCD"], train_seed)
                    pm = {T: sb.mc_dropout_probs(mcd, v[0], dev, passes=MCD_PASSES, seed=train_seed)
                          for T, v in test_sets.items()}
                    training.update(passes=MCD_PASSES, seconds=round(time.perf_counter() - t0, 1))
                    save("B2-MCD", tuned["B2-MCD"], training, {T: (p, sb.entropy(p)) for T, p in pm.items()})

                # ---------------- B3
                if "B3" in methods:
                    t0 = time.perf_counter()
                    member = {T: [] for T in test_sets}
                    seeds = [b3_member_seed(train_seed, i) for i in range(B3_MEMBERS)]
                    for s in seeds:
                        mem, _ = train("B1", tuned["B1"], s, save_as=f"B3-member{seeds.index(s)}")
                        Tm = sb.fit_shared_temperature(predict(mem, part["val_tune"][0], dev)["per_view_raw"],
                                                       part["val_tune"][1])
                        for T, v in test_sets.items():
                            member[T].append(sb.fuse_mean(predict(mem, v[0], dev)["per_view_raw"], Tm))
                    pe = {T: sb.ensemble_probs(ps) for T, ps in member.items()}
                    save("B3", tuned["B1"], {"member_seeds": seeds, "seconds": round(time.perf_counter() - t0, 1)},
                         {T: (p, sb.entropy(p)) for T, p in pe.items()})

                # ---------------- Probe 3 (exploratory)
                if args.dataset in PROBE3_DATASETS and {"tmc_ev", "b1_probs"} <= set(probe3_inputs):
                    rows = probes.probe3_fusion_isolation(probe3_inputs["tmc_ev"], probe3_inputs["b1_probs"], yte,
                                                          {T: (None if T == "clean" else vs) for T, vs in view_stars.items()},
                                                          list(range(2, len(dims) + 1)))
                    p3 = out_dir / "probe3" / f"{args.dataset}__probe3__split{split_seed}__train{train_seed}.json"
                    p3.parent.mkdir(parents=True, exist_ok=True)
                    p3.write_text(json.dumps({"label": probes.EXPLORATORY, **common, "rows": rows}, indent=1))
    print("done:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
