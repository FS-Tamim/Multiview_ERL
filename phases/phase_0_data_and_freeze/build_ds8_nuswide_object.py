"""Build DS8 (NUS-WIDE-OBJECT, 5 views) from the official NUS-WIDE-OBJECT release text files.

Source: NUS-WIDE-OBJECT "low level features" + "ground truth" folders (official NUS release, mirrored in the
Awesome-Multi-View-Learning-Datasets Google Drive). Train (17,928) and Test (12,072) parts are concatenated
(30,000 images, 31 classes); our own 60/10/10/20 splits are generated later by generate_splits.py.

Feature files have one trailing all-zero column (65/226/145/74/129 columns); it is dropped, giving the
official descriptor sizes. View order follows configs/datasets.yaml: CH 64, CORR 144, EDH 73, WT 128, CM55 225.

Labels: 23,953 images have exactly one object label; 6,047 have 2-4. Rule (as in the 30,000-sample NUS-WIDE-OBJECT
multi-view benchmark): label = first positive class in alphabetical class order. `is_multilabel` is stored so
the rule can be audited or the single-label subset used instead (--single-label-only).

Usage: python phases/phase_0_data_and_freeze/build_ds8_nuswide_object.py --src <NUS-WIDE-OBJECT dir> [--out data_raw/NUSWIDE.npz]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

VIEWS = ("CH", "CORR", "EDH", "WT", "CM55")
DIMS = (64, 144, 73, 128, 225)


def build(src: Path, single_label_only: bool = False) -> dict[str, np.ndarray]:
    gt_dir, ft_dir = src / "ground truth", src / "low level features"
    classes = sorted(p.name[: -len("Train.txt")] for p in gt_dir.glob("*Train.txt"))
    if len(classes) != 31:
        raise ValueError(f"expected 31 classes, found {len(classes)}")
    L = np.concatenate([np.stack([np.loadtxt(gt_dir / f"{c}{part}.txt", dtype=np.int64) for c in classes], 1)
                        for part in ("Train", "Test")])
    views = []
    for v, d in zip(VIEWS, DIMS):
        X = np.concatenate([np.loadtxt(ft_dir / f"{part}_{v}.txt", dtype=np.float64) for part in ("Train", "Test")])
        if X.shape[1] != d + 1 or np.any(X[:, -1] != 0):
            raise ValueError(f"{v}: expected {d} features + one all-zero column, got shape {X.shape}")
        views.append(X[:, :d].astype(np.float32))
    n_pos = L.sum(1)
    if np.any(n_pos == 0):
        raise ValueError(f"{int((n_pos == 0).sum())} images have no label")
    y = L.argmax(1)                                   # first positive class (alphabetical)
    multi = n_pos > 1
    keep = ~multi if single_label_only else np.ones(len(y), bool)
    out = {f"view_{i}": x[keep] for i, x in enumerate(views)}
    out.update(y=y[keep], is_multilabel=multi[keep], class_names=np.array(classes),
               source_index=np.arange(len(y))[keep])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data_raw" / "NUSWIDE.npz")
    ap.add_argument("--single-label-only", action="store_true")
    args = ap.parse_args()
    data = build(args.src, args.single_label_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    info = {"file": args.out.name, "sha256": sha, "n": int(len(data["y"])), "classes": int(len(data["class_names"])),
            "view_names": list(VIEWS), "view_dims": list(DIMS), "n_multilabel": int(data["is_multilabel"].sum()),
            "label_rule": "single-label only" if args.single_label_only else "first positive class (alphabetical)"}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
