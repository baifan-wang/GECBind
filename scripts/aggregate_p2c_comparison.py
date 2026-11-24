#!/usr/bin/env python
"""Aggregate 5-seed comparison: Baseline vs P2b (AHAS-only) vs P2c (AHAS + 507 non-AHAS)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.aggregate_five_seeds import METRIC_PATHS, SEEDS, _collect_group, _extract


def _summarize(recs: list[dict]) -> dict:
    out = {}
    for m in METRIC_PATHS:
        vals = [v for r in recs if (v := _extract(r, m)) is not None]
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[m] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "values": [round(float(x), 4) for x in arr],
            }
    return out


def _paired_deltas(plus_recs: list[dict], base_recs: list[dict]) -> dict:
    by_seed_plus = {r["seed"]: r for r in plus_recs}
    by_seed_base = {r["seed"]: r for r in base_recs}
    out = {}
    for m in METRIC_PATHS:
        diffs = []
        for s in SEEDS:
            vp = _extract(by_seed_plus[s], m)
            vb = _extract(by_seed_base[s], m)
            if vp is not None and vb is not None:
                diffs.append(float(vp) - float(vb))
        if diffs:
            arr = np.asarray(diffs, dtype=float)
            out[m] = {
                "delta_mean": round(float(arr.mean()), 4),
                "delta_std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "deltas": [round(float(x), 4) for x in arr],
            }
    return out


def main() -> None:
    groups = [
        ("baseline_geometry", "baseline"),
        ("p2b_p1a_m05", "v2"),
        ("p2c_p1a_m05_nonahas", "v2"),
        ("p2b_p1b_feat4_m0_clean", "v2"),
        ("p2c_p1b_feat4_m0_nonahas", "v2"),
    ]
    by_group: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    flat_rows: list[dict] = []

    for name, mode in groups:
        recs = _collect_group(name, mode)
        by_group[name] = recs
        summary[name] = _summarize(recs)
        for r in recs:
            row = {"model": name, "seed": r["seed"]}
            for m in METRIC_PATHS:
                row[m] = _extract(r, m)
            flat_rows.append(row)

    paired = {
        "p1a_nonahas_minus_ahas": _paired_deltas(by_group["p2c_p1a_m05_nonahas"], by_group["p2b_p1a_m05"]),
        "p1b_nonahas_minus_ahas": _paired_deltas(by_group["p2c_p1b_feat4_m0_nonahas"], by_group["p2b_p1b_feat4_m0_clean"]),
    }

    payload = {"summary": summary, "paired_deltas": paired}
    (ROOT / "runs" / "p2c_nonahas_five_seed_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame(flat_rows).to_csv(ROOT / "runs" / "p2c_nonahas_per_seed.csv", index=False)

    print("=== 5-Seed AHAS-only vs +non-AHAS Summary ===")
    key_metrics = [
        "best_epoch",
        "val.overall.rmse", "val.overall.r2",
        "val.exact.rmse", "val.exact.r2",
        "test.overall.rmse", "test.overall.r2", "test.overall.pearson_r", "test.overall.ci",
        "test.exact.rmse", "test.exact.r2", "test.exact.pearson_r",
        "test_exact_calibrated.val_exact_bias_shift", "test_exact_calibrated.cal_rmse", "test_exact_calibrated.cal_r2",
        "test.pseudo_censor_check.bound_satisfied_frac", "test.pseudo_censor_check.mean_violation",
        "test.within_ligand_mutant.weighted_pearson_r", "test.within_ligand_mutant.median_pearson_r",
        "ind35.overall.rmse", "ind35.overall.r2", "ind35.overall.pearson_r", "ind35.overall.spearman_r", "ind35.overall.ci",
        "ind35.seen_ligands.rmse", "ind35.seen_ligands.pearson_r",
        "ind35.unseen_ligands.rmse", "ind35.within_ligand_mutant.median_pearson_r",
    ]
    for m in key_metrics:
        b = summary["baseline_geometry"].get(m, {})
        a1 = summary["p2b_p1a_m05"].get(m, {})
        n1 = summary["p2c_p1a_m05_nonahas"].get(m, {})
        a2 = summary["p2b_p1b_feat4_m0_clean"].get(m, {})
        n2 = summary["p2c_p1b_feat4_m0_nonahas"].get(m, {})
        print(
            f"{m:48s} | base={b.get('mean','NA')}+/-{b.get('std','NA')} "
            f"| p1a={a1.get('mean','NA')}+/-{a1.get('std','NA')} -> +na={n1.get('mean','NA')}+/-{n1.get('std','NA')} "
            f"| p1b={a2.get('mean','NA')}+/-{a2.get('std','NA')} -> +na={n2.get('mean','NA')}+/-{n2.get('std','NA')}"
        )


if __name__ == "__main__":
    main()
