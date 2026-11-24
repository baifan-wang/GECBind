#!/usr/bin/env python
"""Aggregate 5-seed Track B IC50 results (mean +- std, ddof=1) and paired seed deltas."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "runs" / "ic50_track_b"
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def _get_nested(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"n": int(len(arr)), "mean": round(mean, 4), "std": round(std, 4)}


def main() -> None:
    configs = sorted(
        d.name for d in RUNS_ROOT.iterdir()
        if d.is_dir() and all((d / f"seed_{s}" / "reports" / "breakdown.json").is_file() for s in SEEDS)
    )
    if not configs:
        raise RuntimeError(f"No complete 5-seed configs found in {RUNS_ROOT}")

    metric_paths = [
        "train.exact.rmse", "train.exact.pearson_r", "train.exact.r2",
        "train.censored_check.bound_satisfied_frac", "train.censored_check.mean_violation",
        "val.exact.rmse", "val.exact.pearson_r", "val.exact.r2",
        "test.exact.rmse", "test.exact.mae", "test.exact.pearson_r", "test.exact.spearman_r",
        "test.exact.r2", "test.exact.ci", "test.exact.bias",
        "test.censored_check.bound_satisfied_frac", "test.censored_check.bound_satisfied_tol05_frac",
        "test.censored_check.mean_violation", "test.censored_check.max_violation",
        "test.exact_plant_and_mutants.rmse", "test.exact_plant_and_mutants.pearson_r", "test.exact_plant_and_mutants.r2",
        "test.exact_mammalian_homologs.rmse", "test.exact_mammalian_homologs.pearson_r", "test.exact_mammalian_homologs.r2",
        "test.exact_mutants.rmse", "test.exact_mutants.pearson_r", "test.exact_mutants.spearman_r", "test.exact_mutants.r2",
        "test.exact_by_family.accase.rmse", "test.exact_by_family.accase.pearson_r",
        "test.exact_by_family.hppd.rmse", "test.exact_by_family.hppd.pearson_r",
        "test.exact_by_family.pds.rmse", "test.exact_by_family.pds.pearson_r",
        "test.exact_by_family.psii_d1.rmse", "test.exact_by_family.psii_d1.pearson_r",
        "test.exact_by_family.ppo.rmse", "test.exact_by_family.ppo.pearson_r",
        "test.exact_by_family.glutamine_synthetase.rmse", "test.exact_by_family.glutamine_synthetase.pearson_r",
        "test.exact_by_family.als_ahas.rmse", "test.exact_by_family.als_ahas.pearson_r",
        "test.exact_by_family.epsps.rmse", "test.exact_by_family.epsps.pearson_r",
        "test.within_ligand_exact.weighted_pearson_r", "test.within_ligand_exact.median_pearson_r",
    ]

    per_seed_data = {c: {} for c in configs}
    per_seed_rows = []
    for c in configs:
        for s in SEEDS:
            bd = json.loads((RUNS_ROOT / c / f"seed_{s}" / "reports" / "breakdown.json").read_text(encoding="utf-8"))
            rep = json.loads((RUNS_ROOT / c / f"seed_{s}" / "reports" / "training_report.json").read_text(encoding="utf-8"))
            bd["best_epoch"] = rep.get("best_epoch")
            per_seed_data[c][s] = bd
            row = {"config": c, "seed": s, "best_epoch": rep.get("best_epoch")}
            for mp in metric_paths:
                row[mp] = _get_nested(bd, mp)
            per_seed_rows.append(row)

    summary = {"configs": configs, "seeds": SEEDS, "mean_std": {}, "paired_deltas": {}}
    for c in configs:
        c_stats = {"best_epoch": _stats([per_seed_data[c][s]["best_epoch"] for s in SEEDS])}
        for mp in metric_paths:
            vals = [_get_nested(per_seed_data[c][s], mp) for s in SEEDS]
            vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
            c_stats[mp] = _stats(vals)
        summary["mean_std"][c] = c_stats

    pairs = []
    if "B0_legacy_pseudo" in configs:
        for c in configs:
            if c != "B0_legacy_pseudo":
                pairs.append((c, "B0_legacy_pseudo"))
    if "B1_pocket1280_censor_m0" in configs and "B2_delta2560_censor_m0" in configs:
        pairs.append(("B1_pocket1280_censor_m0", "B2_delta2560_censor_m0"))
    if "B1_pocket1280_censor_m0" in configs and "B3_pocket1280_exact" in configs:
        pairs.append(("B1_pocket1280_censor_m0", "B3_pocket1280_exact"))

    for ca, cb in pairs:
        pname = f"{ca}_minus_{cb}"
        pdict = {}
        for mp in metric_paths:
            diffs = []
            for s in SEEDS:
                va = _get_nested(per_seed_data[ca][s], mp)
                vb = _get_nested(per_seed_data[cb][s], mp)
                if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                    diffs.append(float(va) - float(vb))
            if diffs:
                st = _stats(diffs)
                st["lt_zero_count"] = int(sum(d < 0 for d in diffs))
                st["gt_zero_count"] = int(sum(d > 0 for d in diffs))
                pdict[mp] = st
        summary["paired_deltas"][pname] = pdict

    pd.DataFrame(per_seed_rows).to_csv(RUNS_ROOT / "track_b_per_seed.csv", index=False)
    (RUNS_ROOT / "track_b_five_seed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Aggregated {len(configs)} configs across {len(SEEDS)} seeds -> {RUNS_ROOT / 'track_b_five_seed_summary.json'}")
    for c in configs:
        ms = summary["mean_std"][c]
        print(
            f"  {c:26s} | test.exact: RMSE={ms['test.exact.rmse']['mean']:.4f}+-{ms['test.exact.rmse']['std']:.4f}, "
            f"r={ms['test.exact.pearson_r']['mean']:.4f}+-{ms['test.exact.pearson_r']['std']:.4f}, "
            f"R2={ms['test.exact.r2']['mean']:.4f}+-{ms['test.exact.r2']['std']:.4f} | "
            f"censor_sat={ms['test.censored_check.bound_satisfied_frac']['mean']:.4f} | "
            f"plant_mut_rmse={ms['test.exact_plant_and_mutants.rmse']['mean']:.4f} | "
            f"mut_rmse={ms['test.exact_mutants.rmse']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
