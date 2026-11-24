"""汇总 p4a 各 rank 权重与 p3a 对照臂的配对对比（未见配体 17 行为主指标）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
ASSETS = ROOT / "assets" / "ahas_2448"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)


def dig(block, *path, default=None):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def unseen_stats(pred_csv: Path, train_csv: Path) -> dict:
    pred = pd.read_csv(pred_csv)
    seen = set(pd.read_csv(train_csv)["Ligand"].astype(str))
    sub = pred[~pred["Ligand"].astype(str).isin(seen)]
    y = sub["Affinity"].to_numpy(float)
    p = sub["Prediction"].to_numpy(float)
    bias = float(np.mean(p - y))
    return {
        "unseen_bias": bias,
        "unseen_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "unseen_rmse_nobias": float(np.sqrt(np.mean((p - bias - y) ** 2))),
        "unseen_pearson": float(np.corrcoef(y, p)[0, 1]),
        "unseen_spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
    }


def collect(seed_dirs, seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        directory = seed_dirs(seed)
        if directory is None:
            continue
        directory = Path(directory)
        br_path = directory / "breakdown.json"
        pred_path = directory / "exp2_85_predictions.csv"
        if not (br_path.is_file() and pred_path.is_file()):
            continue
        br = json.loads(br_path.read_text(encoding="utf-8"))
        row = {
            "seed": seed,
            "test_overall_rmse": dig(br, "test", "overall", "rmse"),
            "test_exact_rmse": dig(br, "test", "exact", "rmse"),
            "test_exact_pearson": dig(br, "test", "exact", "pearson_r"),
            "test_bound_satisfied": dig(br, "test", "pseudo_censor_check", "bound_satisfied_frac"),
            "test_wl_weighted_r": dig(br, "test", "within_ligand_mutant", "weighted_pearson_r"),
            "exp2_85_rmse": dig(br, "exp2_85", "overall", "rmse"),
            "exp2_85_pearson": dig(br, "exp2_85", "overall", "pearson_r"),
            "exp2_85_wl_weighted_r": dig(br, "exp2_85", "within_ligand_mutant", "weighted_pearson_r"),
        }
        row.update(unseen_stats(
            pred_path, ASSETS / "splits" / f"seed_{seed}" / "train_geometry.csv"))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="0.1,0.5")
    parser.add_argument("--tags", default="")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    arms = {
        "control(p3a val_rmse)": collect(
            lambda s: ROOT / "runs" / "p3a_docking_selection" / f"seed_{s}" / "reports" / "val_rmse",
            seeds,
        )
    }
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if not tags:
        tags = [f"p4a_rank_w{float(x):g}" for x in args.weights.split(",") if x.strip()]
    for tag in tags:
        arms[tag] = collect(lambda s, t=tag: ROOT / "runs" / t / f"seed_{s}" / "reports", seeds)

    metrics = [
        "unseen_spearman", "unseen_pearson", "unseen_rmse", "unseen_rmse_nobias", "unseen_bias",
        "exp2_85_rmse", "exp2_85_pearson", "exp2_85_wl_weighted_r",
        "test_overall_rmse", "test_exact_rmse", "test_exact_pearson",
        "test_bound_satisfied", "test_wl_weighted_r",
    ]
    header = [f"{name} (n={len(frame)})" for name, frame in arms.items()]
    lines = ["| 指标 | " + " | ".join(header) + " |", "|---" * (len(arms) + 1) + "|"]
    for m in metrics:
        cells = []
        for frame in arms.values():
            if frame.empty:
                cells.append("—")
                continue
            vals = pd.to_numeric(frame[m], errors="coerce").dropna()
            cells.append(f"{vals.mean():.4f} ± {vals.std(ddof=0):.4f}" if len(vals) else "—")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    out = ROOT / "runs" / "p4a_rank_comparison.md"
    out.write_text(table + "\n", encoding="utf-8")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

