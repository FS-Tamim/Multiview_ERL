"""Per-view scalers fitted strictly on the training split.

- `standard`: z-score (equal-budget audit arm).
- `minmax`:  [0, 1] min-max, the TMC/RCML repo normalization (authors' defaults arm), but
  fitted on train only. Both author repos fit it on other data (see P1_1_inspection_notes.md).

Constant features (zero variance or zero range in train) are left centred and unscaled,
like sklearn's behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KINDS = ("standard", "minmax")


@dataclass
class TrainOnlyScaler:
    kind: str = "standard"
    offsets_: list[np.ndarray] = field(default_factory=list, repr=False)
    scales_: list[np.ndarray] = field(default_factory=list, repr=False)
    n_fit_: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")

    def fit(self, views: list[np.ndarray], train_idx: np.ndarray) -> "TrainOnlyScaler":
        train_idx = np.asarray(train_idx, dtype=np.int64)
        if train_idx.size == 0:
            raise ValueError("train_idx is empty")
        self.offsets_, self.scales_ = [], []
        for x in views:
            xt = np.asarray(x, dtype=np.float64)[train_idx]
            if self.kind == "standard":
                off, sc = xt.mean(axis=0), xt.std(axis=0)
            else:
                off = xt.min(axis=0)
                sc = xt.max(axis=0) - off
            sc = np.where(sc > 0, sc, 1.0)
            self.offsets_.append(off)
            self.scales_.append(sc)
        self.n_fit_ = int(train_idx.size)
        return self

    def transform(self, views: list[np.ndarray]) -> list[np.ndarray]:
        if not self.offsets_:
            raise RuntimeError("Scaler is not fitted")
        if len(views) != len(self.offsets_):
            raise ValueError(f"Expected {len(self.offsets_)} views, got {len(views)}")
        return [((np.asarray(x, dtype=np.float64) - o) / s).astype(np.float32)
                for x, o, s in zip(views, self.offsets_, self.scales_)]

    def fit_transform(self, views: list[np.ndarray], train_idx: np.ndarray) -> list[np.ndarray]:
        return self.fit(views, train_idx).transform(views)
