#!/usr/bin/env python
"""IC50 unified breakdown evaluator: exact vs censored, family, target_relevance, mutants, and within-ligand."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_common as tc


def _metrics_block(df: pd.DataFrame, pred_col: str = "Prediction", label_col: str = "Affinity") -> dict:
    if len(df) == 0:
        return {"n": 0}
    y = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64).reshape(-1, 1)
    p = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=np.float64).reshape(-1, 1)
    m = tc.run_metrics(y, p)
    out = {"n": int(len(df))}
    for k in ("rmse", "mae", "pearson_r", "spearman_r", "r2", "ci"):
        v = m.get(k)
        out[k] = round(float(v), 4) if v is not None and np.isfinite(v) else None
    out["y_mean"] = round(float(y.mean()), 4)
    out["p_mean"] = round(float(p.mean()), 4)
    out["bias"] = round(float((p - y).mean()), 4)
    return out


def _censor_block(df: pd.DataFrame, pred_col: str = "Prediction") -> dict:
    if len(df) == 0:
        return {"n": 0}
    bcol = "pKi_value_or_bound" if "pKi_value_or_bound" in df.columns else "p_activity_bound"
    bounds = pd.to_numeric(df[bcol], errors="coerce").to_numpy(dtype=np.float64)
    preds = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=np.float64)
    viol = np.maximum(0.0, preds - bounds)
    return {
        "n": int(len(df)),
        "bound_satisfied_frac": round(float(np.mean(preds <= bounds)), 4),
        "bound_satisfied_tol05_frac": round(float(np.mean(preds <= bounds + 0.5)), 4),
        "mean_violation": round(float(np.mean(viol)), 4),
        "max_violation": round(float(np.max(viol)), 4),
        "bound_mean": round(float(np.mean(bounds)), 4),
        "pred_mean": round(float(np.mean(preds)), 4),
    }


def _within_ligand_exact_corr(df: pd.DataFrame, min_group_size: int = 4) -> dict:
    """Only exact ('=') measurements grouped by (Ligand, target_family) to avoid pseudo-label & cross-target artifacts."""
    rel = df["pKi_relation"].fillna("=").astype(str).str.strip() if "pKi_relation" in df.columns else pd.Series("=", index=df.index)
    ex = df[rel != "<"]
    pearsons, spearmans, weights = [], [], []
    for (_, _), grp in ex.groupby(["Ligand", "target_family"]):
        if grp["UniProt"].nunique() < 2 or len(grp) < min_group_size:
            continue
        y = grp["Affinity"].to_numpy(dtype=np.float64)
        p = grp["Prediction"].to_numpy(dtype=np.float64)
        if np.std(y) < 1e-8 or np.std(p) < 1e-8:
            continue
        pr = np.corrcoef(y, p)[0, 1]
        sr = pd.Series(y).corr(pd.Series(p), method="spearman")
        if np.isfinite(pr):
            pearsons.append(float(pr))
            spearmans.append(float(sr) if np.isfinite(sr) else 0.0)
            weights.append(len(grp))
    if not pearsons:
        return {"n_groups": 0}
    w = np.asarray(weights, dtype=np.float64)
    return {
        "n_groups": len(pearsons),
        "total_rows": int(w.sum()),
        "weighted_pearson_r": round(float(np.average(pearsons, weights=w)), 4),
        "median_pearson_r": round(float(np.median(pearsons)), 4),
        "weighted_spearman_r": round(float(np.average(spearmans, weights=w)), 4),
    }


def evaluate_prediction_csv(pred_csv: str) -> dict:
    df = pd.read_csv(pred_csv, low_memory=False)
    rel_col = "pKi_relation" if "pKi_relation" in df.columns else "p_activity_relation"
    rel = df[rel_col].fillna("=").astype(str).str.strip() if rel_col in df.columns else pd.Series("=", index=df.index)
    exact_df = df[rel != "<"].copy()
    cens_df = df[rel == "<"].copy()

    res = {
        "overall_all_rows": _metrics_block(df),
        "exact": _metrics_block(exact_df),
    }
    if len(cens_df) > 0:
        res["censored_check"] = _censor_block(cens_df)

    # Breakdowns strictly on exact measurements
    res["exact_by_family"] = {}
    for fam, grp in exact_df.groupby("target_family"):
        res["exact_by_family"][str(fam)] = _metrics_block(grp)

    if len(cens_df) > 0:
        res["censored_by_family"] = {}
        for fam, grp in cens_df.groupby("target_family"):
            res["censored_by_family"][str(fam)] = _censor_block(grp)

    res["exact_by_relevance"] = {}
    if "target_relevance" in exact_df.columns:
        for relv, grp in exact_df.groupby("target_relevance", dropna=False):
            key = "unclassified_mutant" if pd.isna(relv) else str(relv)
            res["exact_by_relevance"][key] = _metrics_block(grp)

        plant_mask = exact_df["target_relevance"].isin(["plant_target", "plant_mutant_target"]) | exact_df["is_mutant"].astype(bool)
        mamm_mask = exact_df["target_relevance"].eq("mammalian_homolog")
        res["exact_plant_and_mutants"] = _metrics_block(exact_df[plant_mask])
        res["exact_mammalian_homologs"] = _metrics_block(exact_df[mamm_mask])

    if "is_mutant" in exact_df.columns:
        mut_df = exact_df[exact_df["is_mutant"].astype(bool)]
        wt_df = exact_df[~exact_df["is_mutant"].astype(bool)]
        res["exact_mutants"] = _metrics_block(mut_df)
        res["exact_non_mutants"] = _metrics_block(wt_df)
        res["exact_mutants_by_family"] = {
            str(fam): _metrics_block(grp) for fam, grp in mut_df.groupby("target_family")
        }

    res["within_ligand_exact"] = _within_ligand_exact_corr(df)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True, help="name=pred_csv pairs")
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    summary = {}
    for item in args.files:
        name, path = item.split("=", 1)
        summary[name] = evaluate_prediction_csv(path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
