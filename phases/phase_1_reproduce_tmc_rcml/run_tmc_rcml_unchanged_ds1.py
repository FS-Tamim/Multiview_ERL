"""Phase 1 (P1.2): Reproduce TMC and RCML unchanged on DS1 (Handwritten).

Uses each author repository's own modules, data files, split scheme, normalization,
model, loss and hyperparameters. The training/evaluation loops below copy the authors'
`TMC ICLR/train.py` and `RCML/main.py` loops line for line. The only deviations, all
logged in the output JSON, are:
  1. Fixed seeds (authors' scripts are unseeded) so runs are repeatable.
  2. Device: TMC hard-codes `.cuda()` (and CUDA_VISIBLE_DEVICES="1"); we redirect
     `.cuda()` to the selected device so the code runs on CPU/Kaggle unchanged.
  3. RCML `main.conflict()` is hard-wired to PIE; we run the same conflict recipe
     (noise 10% @ sigma 0.5 + conflict 40%) on HandWritten, matching Table 3 of the paper.
Extra (read-only) logging: fused uncertainty u = K / S on clean vs. corrupted test samples.

Usage:
  python run_tmc_rcml_unchanged_ds1.py --tmc-dir <TMC repo> --rcml-dir <RCML repo> \
      --seeds 0 1 2 3 4 --out-dir results/raw_logs/phase1
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

# Published HandWritten accuracies (%), RCML/ECML paper (AAAI 2024), Tables 2 & 3.
PUBLISHED = {
    "TMC_clean": (98.51, 0.13),
    "RCML_clean": (99.40, 0.00),
    "TMC_conflict": (92.76, 0.15),
    "RCML_conflict": (94.40, 0.05),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def chdir(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def redirect_cuda(device: torch.device) -> None:
    """Make the authors' hard-coded `.cuda()` calls land on `device`."""
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)
    nn.Module.cuda = lambda self, *a, **k: self.to(device)


def git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- TMC (authors' setup)
def run_tmc_own_setup(tmc_dir: Path, seed: int, device: torch.device) -> dict:
    """TMC ICLR/train.py, verbatim settings: fixed 1600/400 split in handwritten_6views.mat."""
    code = tmc_dir / "TMC ICLR"
    tmc_model = load_module("tmc_model", code / "model.py")
    tmc_data = load_module("tmc_data", code / "data.py")
    # Compatibility only: TMC calls MinMaxScaler([0, 1]); sklearn >= 1.2 requires a tuple. Same scaling.
    _MMS = tmc_data.MinMaxScaler
    tmc_data.MinMaxScaler = lambda fr=(0, 1), **k: _MMS(tuple(fr), **k)
    set_seed(seed)

    batch_size, epochs, lambda_epochs, lr = 200, 500, 50, 0.0003
    dims = [[240], [76], [216], [47], [64], [6]]
    data_path = str(code / "datasets" / "handwritten_6views")
    train_loader = DataLoader(tmc_data.Multi_view_data(data_path, train=True), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(tmc_data.Multi_view_data(data_path, train=False), batch_size=batch_size, shuffle=False)

    model = tmc_model.TMC(10, len(dims), dims, lambda_epochs)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.cuda()

    for epoch in range(1, epochs + 1):
        model.train()
        for data, target in train_loader:
            for v in range(len(data)):
                data[v] = data[v].cuda()
            target = target.long().cuda()
            optimizer.zero_grad()
            _, _, loss = model(data, target, epoch)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, n, us = 0, 0, []
    for data, target in test_loader:
        for v in range(len(data)):
            data[v] = data[v].cuda()
        n += target.size(0)
        with torch.no_grad():
            target = target.long().cuda()
            _, evidence_a, _ = model(data, target, epoch)
            _, pred = torch.max(evidence_a.data, 1)
            correct += (pred == target).sum().item()
            us.append((10 / (evidence_a + 1).sum(1)).cpu().numpy())
    return {"acc": correct / n, "mean_u_test": float(np.concatenate(us).mean()), "n_test": n}


# ---------------------------------------------------------------- RCML protocol (main.py)
def rcml_handwritten(rcml_dir: Path, rcml_data):
    with chdir(rcml_dir):
        return rcml_data.HandWritten()


def build_rcml_split(rcml_dir: Path, rcml_data, seed: int, conflict: bool):
    """RCML main.py: shuffle, 80/20 split, optional postprocessing on the test indices."""
    set_seed(seed)
    dataset = rcml_handwritten(rcml_dir, rcml_data)
    index = np.arange(len(dataset))
    np.random.shuffle(index)
    n = len(dataset)
    train_index, test_index = index[: int(0.8 * n)], index[int(0.8 * n):]
    corrupted = np.zeros(n, dtype=bool)
    if conflict:
        before = {v: dataset.X[v].copy() for v in range(dataset.num_views)}
        dataset.postprocessing(test_index, addNoise=True, sigma=0.5, ratio_noise=0.1,
                               addConflict=True, ratio_conflict=0.4)
        for v in range(dataset.num_views):
            corrupted |= np.any(dataset.X[v] != before[v], axis=1)
    return dataset, train_index, test_index, corrupted


def evaluate(forward, loader, num_views, num_classes, device, corrupted):
    correct, n, u_all, idx_all = 0, 0, [], []
    for X, Y, indexes in loader:
        for v in range(num_views):
            X[v] = X[v].to(device)
        Y = Y.to(device)
        with torch.no_grad():
            evidence_a = forward(X, Y)
            _, pred = torch.max(evidence_a, dim=1)
            correct += (pred == Y).sum().item()
            n += Y.shape[0]
            u_all.append((num_classes / (evidence_a + 1).sum(1)).cpu().numpy())
            idx_all.append(indexes.numpy())
    u = np.concatenate(u_all)
    idx = np.concatenate(idx_all)
    c = corrupted[idx]
    out = {"acc": correct / n, "n_test": n, "mean_u_test": float(u.mean())}
    if c.any():
        out.update({"n_corrupted": int(c.sum()), "mean_u_clean_part": float(u[~c].mean()),
                    "mean_u_corrupted_part": float(u[c].mean())})
    return out


def run_rcml(rcml_dir: Path, seed: int, device: torch.device, conflict: bool) -> dict:
    rcml_data = load_module("rcml_data", rcml_dir / "data.py")
    rcml_model = load_module("rcml_model", rcml_dir / "model.py")
    rcml_loss = load_module("rcml_loss", rcml_dir / "loss_function.py")
    dataset, train_index, test_index, corrupted = build_rcml_split(rcml_dir, rcml_data, seed, conflict)

    batch_size, epochs, annealing_step, lr, gamma = 200, 500, 50, 0.003, 1
    nv, K, dims = dataset.num_views, dataset.num_classes, dataset.dims
    train_loader = DataLoader(Subset(dataset, train_index), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_index), batch_size=batch_size, shuffle=False)

    model = rcml_model.RCML(nv, dims, K)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.to(device)
    model.train()
    for epoch in range(1, epochs + 1):
        for X, Y, _ in train_loader:
            for v in range(nv):
                X[v] = X[v].to(device)
            Y = Y.to(device)
            evidences, evidence_a = model(X)
            loss = rcml_loss.get_loss(evidences, evidence_a, Y, epoch, K, annealing_step, gamma, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return evaluate(lambda X, Y: model(X)[1], test_loader, nv, K, device, corrupted)


def run_tmc_in_rcml_protocol(tmc_dir: Path, rcml_dir: Path, seed: int, device: torch.device, conflict: bool) -> dict:
    """TMC model + TMC train.py hyperparameters, on RCML's data pipeline (as in RCML Tables 2/3)."""
    tmc_model = load_module("tmc_model", tmc_dir / "TMC ICLR" / "model.py")
    rcml_data = load_module("rcml_data", rcml_dir / "data.py")
    dataset, train_index, test_index, corrupted = build_rcml_split(rcml_dir, rcml_data, seed, conflict)

    batch_size, epochs, lambda_epochs, lr = 200, 500, 50, 0.0003
    nv, K = dataset.num_views, dataset.num_classes
    dims = [list(d) for d in dataset.dims]
    train_loader = DataLoader(Subset(dataset, train_index), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_index), batch_size=batch_size, shuffle=False)

    model = tmc_model.TMC(K, nv, dims, lambda_epochs)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.cuda()
    for epoch in range(1, epochs + 1):
        model.train()
        for X, Y, _ in train_loader:
            for v in range(nv):
                X[v] = X[v].cuda()
            Y = Y.long().cuda()
            optimizer.zero_grad()
            _, _, loss = model(X, Y, epoch)
            loss.backward()
            optimizer.step()
    model.eval()
    return evaluate(lambda X, Y: model(X, Y.long(), epochs)[1], test_loader, nv, K, device, corrupted)


def summarize(values: list[float]) -> dict:
    a = np.asarray(values) * 100
    return {"mean_pct": round(float(a.mean()), 2), "std_pct": round(float(a.std(ddof=0)), 2),
            "per_seed_pct": [round(float(x), 2) for x in a]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tmc-dir", required=True, type=Path)
    p.add_argument("--rcml-dir", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--out-dir", type=Path, default=Path("results/raw_logs/phase1"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    redirect_cuda(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    experiments = {
        "TMC_own_setup_clean": lambda s: run_tmc_own_setup(args.tmc_dir, s, device),
        "TMC_clean": lambda s: run_tmc_in_rcml_protocol(args.tmc_dir, args.rcml_dir, s, device, False),
        "RCML_clean": lambda s: run_rcml(args.rcml_dir, s, device, False),
        "TMC_conflict": lambda s: run_tmc_in_rcml_protocol(args.tmc_dir, args.rcml_dir, s, device, True),
        "RCML_conflict": lambda s: run_rcml(args.rcml_dir, s, device, True),
    }

    results = {}
    for name, fn in experiments.items():
        runs = []
        for s in args.seeds:
            t0 = time.perf_counter()
            r = fn(s)
            r.update({"seed": s, "seconds": round(time.perf_counter() - t0, 1)})
            runs.append(r)
            print(f"{name:22s} seed={s} acc={r['acc']*100:.2f}% u={r['mean_u_test']:.4f} ({r['seconds']}s)", flush=True)
        summ = summarize([r["acc"] for r in runs])
        pub_key = name if name in PUBLISHED else ("TMC_clean" if name == "TMC_own_setup_clean" else None)
        if pub_key:
            pm, ps = PUBLISHED[pub_key]
            summ.update({"published_mean_pct": pm, "published_std_pct": ps,
                         "gap_pct_points": round(summ["mean_pct"] - pm, 2)})
        results[name] = {"summary": summ, "runs": runs}
        print(f"==> {name}: {summ}", flush=True)

    out = {
        "phase": "P1.2", "dataset": "DS1 HandWritten",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repos": {"TMC": {"url": "https://github.com/Han-Zongbo/TMC", "commit": git_commit(args.tmc_dir)},
                  "RCML": {"url": "https://github.com/jiajunsi/RCML", "commit": git_commit(args.rcml_dir)}},
        "published_source": "RCML/ECML paper (AAAI 2024), Table 2 (normal) and Table 3 (conflictive), HandWritten row",
        "deviations_from_author_code": [
            "Seeds fixed (authors' scripts are unseeded).",
            f"`.cuda()` redirected to {device} (TMC hard-codes CUDA and CUDA_VISIBLE_DEVICES=1).",
            "RCML conflict() recipe applied to HandWritten instead of PIE (main.py hard-codes PIE).",
            "TMC_clean/TMC_conflict use RCML's data pipeline with TMC's own model and train.py hyperparameters.",
            "TMC data.py MinMaxScaler([0, 1]) list converted to a tuple for sklearn>=1.2 (identical scaling).",
        ],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "device": str(device)},
        "results": results,
    }
    out_path = args.out_dir / "phase1_tmc_rcml_ds1.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("Saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
