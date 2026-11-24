#!/usr/bin/env python
"""AHAS 统一细分评测：整体 / exact vs pseudo / ind35 seen vs cold / 同配体突变内相关。"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import train_common as tc


def _metrics_block(df: pd.DataFrame, pred_col: str = "Prediction", label_col: str = "Affinity") -> dict:
    if len(df) == 0:
        return {"n": 0}
    y = df[label_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    p = df[pred_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    m = tc.run_metrics(y, p)
    out = {"n": int(len(df))}
    for k in ("rmse", "mae", "pearson_r", "spearman_r", "r2", "ci"):
        v = m.get(k)
        out[k] = round(float(v), 4) if v is not None and np.isfinite(v) else None
    out["y_mean"] = round(float(y.mean()), 4)
    out["p_mean"] = round(float(p.mean()), 4)
    out["p_std"] = round(float(p.std()), 4)
    return out


def _within_ligand_mutant_corr(df: pd.DataFrame, min_group_size: int = 5) -> dict:
    pearsons, spearmans, weights = [], [], []
    for lig, grp in df.groupby("Ligand"):
        if len(grp) < min_group_size:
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
        return {"n_ligands": 0}
    w = np.asarray(weights, dtype=np.float64)
    return {
        "n_ligands": len(pearsons),
        "weighted_pearson_r": round(float(np.average(pearsons, weights=w)), 4),
        "median_pearson_r": round(float(np.median(pearsons)), 4),
        "weighted_spearman_r": round(float(np.average(spearmans, weights=w)), 4),
    }


def evaluate_prediction_csv(pred_csv: str, train_csv: str = None) -> dict:
    df = pd.read_csv(pred_csv)
    res = {"overall": _metrics_block(df)}
    if "pKi_relation" in df.columns:
        rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
        if (rel == "<").any():
            res["exact"] = _metrics_block(df[rel != "<"])
            res["pseudo"] = _metrics_block(df[rel == "<"])
            # Censor-aware check on pseudo rows: fraction where pred <= pKi_value_or_bound
            if "pKi_value_or_bound" in df.columns:
                pseudo_df = df[rel == "<"]
                bounds = pseudo_df["pKi_value_or_bound"].to_numpy(dtype=np.float64)
                preds = pseudo_df["Prediction"].to_numpy(dtype=np.float64)
                viol = np.maximum(0.0, preds - bounds)
                res["pseudo_censor_check"] = {
                    "n": int(len(pseudo_df)),
                    "bound_satisfied_frac": round(float(np.mean(preds <= bounds)), 4),
                    "mean_violation": round(float(np.mean(viol)), 4),
                }
    if len(df) >= 10:
        res["within_ligand_mutant"] = _within_ligand_mutant_corr(df)
    if "source_table" in df.columns:
        res["by_source_table"] = {}
        for st, grp in df.groupby("source_table"):
            res["by_source_table"][str(st)] = _metrics_block(grp)
    if "is_multipoint_mutant" in df.columns:
        res["multipoint_mutants"] = _metrics_block(df[df["is_multipoint_mutant"] == 1])
        res["wt_and_single_mutants"] = _metrics_block(df[df["is_multipoint_mutant"] == 0])
    if train_csv and os.path.exists(train_csv):
        tr = pd.read_csv(train_csv, usecols=["Ligand"])
        seen_ligs = set(tr["Ligand"].astype(str))
        seen_mask = df["Ligand"].astype(str).isin(seen_ligs)
        if not seen_mask.all() and seen_mask.any():
            res["seen_ligands"] = _metrics_block(df[seen_mask])
            res["unseen_ligands"] = _metrics_block(df[~seen_mask])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True, help="name=pred_csv pairs")
    p.add_argument("--train_csv", default=None)
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    summary = {}
    for item in args.files:
        name, path = item.split("=", 1)
        summary[name] = evaluate_prediction_csv(path, train_csv=args.train_csv)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
