#!/usr/bin/env python
"""BindingNetv2-Kd-Ki 微调统一评测与基线对照脚本。"""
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
    for k in ("rmse", "mae", "mape", "pearson_r", "spearman_r", "r2", "ci"):
        v = m.get(k)
        out[k] = round(float(v), 4) if v is not None and np.isfinite(v) else None
    out["y_mean"] = round(float(y.mean()), 4)
    out["p_mean"] = round(float(p.mean()), 4)
    out["p_std"] = round(float(p.std()), 4)
    return out


def evaluate_prediction_csv(pred_csv: str) -> dict:
    df = pd.read_csv(pred_csv)
    res = {"overall": _metrics_block(df)}
    if "standard_type" in df.columns:
        by_type = {}
        for st, grp in df.groupby("standard_type", sort=True):
            by_type[str(st)] = _metrics_block(grp)
        res["by_standard_type"] = by_type
    return res


def _load_baseline_test(baseline_json: str) -> dict | None:
    if not baseline_json or not os.path.exists(baseline_json):
        return None
    with open(baseline_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    tm = data.get("test_metrics") or {}
    out = {"best_epoch": data.get("best_epoch"), "elapsed_s": data.get("elapsed_s")}
    for k in ("rmse", "mae", "mape", "pearson_r", "spearman_r", "r2", "ci"):
        v = tm.get(k)
        out[k] = round(float(v), 4) if v is not None else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True, help="name=pred_csv pairs")
    p.add_argument("--training_report", default=None)
    p.add_argument("--baseline_json", default=None)
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    summary = {"splits": {}}
    for item in args.files:
        name, path = item.split("=", 1)
        summary["splits"][name] = evaluate_prediction_csv(path)

    if args.training_report and os.path.exists(args.training_report):
        with open(args.training_report, "r", encoding="utf-8") as f:
            rep = json.load(f)
        summary["training"] = {
            "best_epoch": rep.get("best_epoch"),
            "alt_best_epoch": rep.get("alt_best_epoch"),
            "epochs_ran": len(rep.get("history") or []),
            "n_params": rep.get("n_params"),
            "peak_gpu_mem_gb": rep.get("peak_gpu_mem_gb"),
            "elapsed_s": rep.get("elapsed_s"),
        }

    baseline = _load_baseline_test(args.baseline_json)
    if baseline is not None:
        summary["baseline_from_scratch_test"] = baseline
        test_overall = (summary["splits"].get("test") or {}).get("overall") or {}
        deltas = {}
        for k in ("rmse", "mae", "pearson_r", "spearman_r", "r2", "ci"):
            if test_overall.get(k) is not None and baseline.get(k) is not None:
                deltas[k] = round(test_overall[k] - baseline[k], 4)
        summary["delta_vs_baseline_test"] = deltas

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
