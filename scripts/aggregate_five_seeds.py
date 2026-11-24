#!/usr/bin/env python
"""Aggregate 5-seed (20261112..20261116) breakdown metrics across Baseline, P2b_P1a_m05, and P2b_P1b_feat4_m0_clean."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_ahas_breakdown import evaluate_prediction_csv

SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]
BASE_GEOM_DIR = Path(r"d:\ml\gecbind\runs\herbicide_kdki_ahas_full_geometry_20261113")


def _val_calibrated_test_exact(val_pred_csv: Path, test_pred_csv: Path) -> dict:
    vdf = pd.read_csv(val_pred_csv, low_memory=False)
    tdf = pd.read_csv(test_pred_csv, low_memory=False)
    vex = vdf[vdf["label_kind"].astype(str).eq("exact")]
    tex = tdf[tdf["label_kind"].astype(str).eq("exact")]
    shift = float(vex["Affinity"].astype(float).mean() - vex["Prediction"].astype(float).mean())
    y = tex["Affinity"].to_numpy(dtype=float)
    p_raw = tex["Prediction"].to_numpy(dtype=float)
    p_cal = p_raw + shift
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    raw_rmse = float(np.sqrt(np.mean((y - p_raw) ** 2)))
    cal_rmse = float(np.sqrt(np.mean((y - p_cal) ** 2)))
    raw_r2 = float(1.0 - np.sum((y - p_raw) ** 2) / ss_tot)
    cal_r2 = float(1.0 - np.sum((y - p_cal) ** 2) / ss_tot)
    return {
        "val_exact_bias_shift": round(shift, 4),
        "raw_rmse": round(raw_rmse, 4),
        "raw_r2": round(raw_r2, 4),
        "cal_rmse": round(cal_rmse, 4),
        "cal_r2": round(cal_r2, 4),
    }


def _collect_group(name: str, mode: str) -> list[dict]:
    per_seed = []
    for s in SEEDS:
        if mode == "baseline":
            sdir = BASE_GEOM_DIR / f"seed_{s}"
            tr_csv = ROOT / "assets" / "ahas_2448" / "splits" / f"seed_{s}" / "train_geometry.csv"
            val_csv = sdir / "predictions" / "val_predictions.csv"
            test_csv = sdir / "predictions" / "test_predictions.csv"
            ind_csv = sdir / "predictions" / "independent35_predictions.csv"
            best_epoch = None
            rep_json = sdir / "reports" / "training_report.json"
            if rep_json.is_file():
                best_epoch = json.loads(rep_json.read_text(encoding="utf-8")).get("best_epoch")
        else:
            sdir = ROOT / "runs" / name / f"seed_{s}"
            tr_root = "splits_cleaned" if "clean" in name else "splits"
            tr_csv = ROOT / "assets" / "ahas_2448" / tr_root / f"seed_{s}" / "train_geometry.csv"
            val_csv = sdir / "reports" / "val_predictions.csv"
            test_csv = sdir / "reports" / "test_predictions.csv"
            ind_csv = sdir / "reports" / "independent35_predictions.csv"
            rep_json = sdir / "reports" / "training_report.json"
            best_epoch = json.loads(rep_json.read_text(encoding="utf-8")).get("best_epoch")

        b_val = evaluate_prediction_csv(str(val_csv), train_csv=str(tr_csv))
        b_test = evaluate_prediction_csv(str(test_csv), train_csv=str(tr_csv))
        b_ind = evaluate_prediction_csv(str(ind_csv), train_csv=str(tr_csv))
        cal = _val_calibrated_test_exact(val_csv, test_csv)
        per_seed.append({
            "model": name,
            "seed": s,
            "best_epoch": best_epoch,
            "val": b_val,
            "test": b_test,
            "ind35": b_ind,
            "test_exact_calibrated": cal,
        })
    return per_seed


def _extract(rec: dict, dotted: str):
    cur = rec
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


METRIC_PATHS = [
    "best_epoch",
    "val.overall.rmse", "val.overall.mae", "val.overall.r2", "val.overall.pearson_r", "val.overall.spearman_r", "val.overall.ci",
    "val.exact.rmse", "val.exact.mae", "val.exact.r2", "val.exact.pearson_r", "val.exact.spearman_r",
    "val.pseudo.rmse", "val.pseudo_censor_check.bound_satisfied_frac", "val.pseudo_censor_check.mean_violation",
    "val.within_ligand_mutant.weighted_pearson_r", "val.within_ligand_mutant.median_pearson_r",
    "test.overall.rmse", "test.overall.mae", "test.overall.r2", "test.overall.pearson_r", "test.overall.spearman_r", "test.overall.ci",
    "test.exact.rmse", "test.exact.mae", "test.exact.r2", "test.exact.pearson_r", "test.exact.spearman_r",
    "test_exact_calibrated.val_exact_bias_shift", "test_exact_calibrated.cal_rmse", "test_exact_calibrated.cal_r2",
    "test.pseudo.rmse", "test.pseudo_censor_check.bound_satisfied_frac", "test.pseudo_censor_check.mean_violation",
    "test.within_ligand_mutant.weighted_pearson_r", "test.within_ligand_mutant.median_pearson_r",
    "ind35.overall.rmse", "ind35.overall.mae", "ind35.overall.r2", "ind35.overall.pearson_r", "ind35.overall.spearman_r", "ind35.overall.ci", "ind35.overall.p_mean",
    "ind35.seen_ligands.rmse", "ind35.seen_ligands.mae", "ind35.seen_ligands.r2", "ind35.seen_ligands.pearson_r", "ind35.seen_ligands.spearman_r", "ind35.seen_ligands.ci",
    "ind35.unseen_ligands.rmse", "ind35.unseen_ligands.mae", "ind35.unseen_ligands.pearson_r",
    "ind35.within_ligand_mutant.weighted_pearson_r", "ind35.within_ligand_mutant.median_pearson_r",
]


def main() -> None:
    groups = [
        ("baseline_geometry", "baseline"),
        ("p2b_p1a_m05", "v2"),
        ("p2b_p1b_feat4_m0_clean", "v2"),
    ]
    all_summary = {}
    flat_rows = []
    for name, mode in groups:
        recs = _collect_group(name, mode)
        agg = {}
        for m in METRIC_PATHS:
            vals = [float(v) for v in (_extract(r, m) for r in recs) if v is not None and not np.isnan(v)]
            if vals:
                agg[m] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "per_seed": [round(x, 4) for x in vals],
                }
        all_summary[name] = agg
        for r in recs:
            row = {"model": name, "seed": r["seed"]}
            for m in METRIC_PATHS:
                row[m] = _extract(r, m)
            flat_rows.append(row)

    out_json = ROOT / "runs" / "p2b_five_seed_summary.json"
    out_csv = ROOT / "runs" / "p2b_five_seed_per_seed.csv"
    out_json.write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(flat_rows).to_csv(out_csv, index=False)

    print("=== 5-SEED SUMMARY (mean +/- std) ===")
    for m in METRIC_PATHS:
        parts = []
        for name, _ in groups:
            d = all_summary[name].get(m)
            parts.append(f"{d['mean']:.4f}+/-{d['std']:.4f}" if d else "n/a")
        print(f"{m:48s} | base: {parts[0]:16s} | p1a_m05: {parts[1]:16s} | p1b_f4_clean: {parts[2]:16s}")
    print(f"\nSaved: {out_json}\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
