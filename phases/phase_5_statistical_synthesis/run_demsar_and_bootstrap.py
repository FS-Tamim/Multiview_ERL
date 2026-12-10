"""P5.2: pre-registered confirmatory inference (RQ1, RQ2, RQ4 Holm-Wilcoxon + bootstrap; RQ3 Kendall/Spearman).

Everything comes from configs/preregistration.yaml: status must be FROZEN, and each RQ's endpoint, pairs and
margin must be filled in, otherwise that RQ is refused (never defaulted). DS1-DS8 are the primary datasets
(>= 6 required); DS9 is summarised separately. Input: results/tables/all_runs.csv from aggregate_logs.py.
Output: results/tables/confirmatory_<RQ>.json, rq3_rank_agreement.json, external_DS9_summary.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.evaluation import synthesis  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402

RQ_MARGINS = {"RQ1_clean": ("equivalence", "H1_equivalence_delta"),
              "RQ2_conflict": ("non_inferiority", "H2_non_inferiority_margin"),
              "RQ4_risk_80": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", type=Path, default=EXP_ROOT / "results" / "tables" / "all_runs.csv")
    ap.add_argument("--out-dir", type=Path, default=EXP_ROOT / "results" / "tables")
    ap.add_argument("--datasets", nargs="+", default=list(synthesis.PRIMARY_DATASETS))
    args = ap.parse_args(argv)

    prereg = load_all_configs(EXP_ROOT)["preregistration"]
    if prereg["status"] != "FROZEN":
        raise SystemExit(f"Pre-registration status is {prereg['status']!r}; confirmatory inference needs FROZEN.")
    fallback = prereg["statistical_plan"]["minimum_statistical_fallback"]
    if len(args.datasets) < fallback:
        raise SystemExit(f"{len(args.datasets)} datasets < pre-registered minimum {fallback}")
    df = pd.read_csv(args.table)
    integ = synthesis.integrity_report(df)
    if not (integ["all_frozen"] and integ["single_known_commit"]):
        raise SystemExit(f"Integrity check failed: {integ}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    margins = prereg["frozen_hypotheses_margins"]
    failed = []
    for rq, mspec in RQ_MARGINS.items():
        try:
            margin = None
            if mspec is not None:
                val = margins[mspec[1]]
                if not synthesis._is_frozen(val):
                    raise ValueError(f"{mspec[1]} not frozen")
                margin = (mspec[0], float(val))
            res = synthesis.confirmatory_rq(df, prereg, rq, args.datasets, margin=margin)
        except ValueError as e:
            failed.append(f"{rq}: {e}")
            continue
        (args.out_dir / f"confirmatory_{rq}.json").write_text(json.dumps(res, indent=2, default=float))
        for r in res["holm_wilcoxon"]:
            print(f"{rq} {r['A']} vs {r['B']}: median diff {r['median_diff']:+.4f}, p={r['p']:.4g}, "
                  f"p_holm={r['p_holm']:.4g}, wins {r['wins_A']}-{r['wins_B']}")
    try:
        r3 = synthesis.rq3_rank_agreement(df, prereg, args.datasets)
        (args.out_dir / "rq3_rank_agreement.json").write_text(json.dumps(r3, indent=2, default=float))
    except ValueError as e:
        failed.append(f"RQ3: {e}")
    ext = synthesis.external_summary(df)
    if len(ext):
        ext.to_csv(args.out_dir / f"external_{synthesis.EXTERNAL_DATASET}_summary.csv", index=False)
    for f in failed:
        print("REFUSED", f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
