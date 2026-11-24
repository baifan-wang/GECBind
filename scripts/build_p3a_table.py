"""汇总 p3a 双选模臂 + p2b 参考臂的统一对照表（5 seeds，mean ± std）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
P3A = ROOT / "runs" / "p3a_docking_selection"
P2B = ROOT / "runs" / "p2b_p1a_m05"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

KEYS = {
    "test.overall RMSE": ("test", "overall", "rmse"),
    "test.overall Pearson": ("test", "overall", "pearson_r"),
    "test.overall R2": ("test", "overall", "r2"),
    "test.exact RMSE": ("test", "exact", "rmse"),
    "test.exact MAE": ("test", "exact", "mae"),
    "test.exact Pearson": ("test", "exact", "pearson_r"),
    "test.exact R2": ("test", "exact", "r2"),
    "test.bound satisfied": ("test", "pseudo_censor_check", "bound_satisfied_frac"),
    "test.mean violation": ("test", "pseudo_censor_check", "mean_violation"),
    "test.wl weighted r": ("test", "within_ligand_mutant", "weighted_pearson_r"),
    "test.wl median r": ("test", "within_ligand_mutant", "median_pearson_r"),
    "ind35.overall RMSE": ("ind35", "overall", "rmse"),
    "ind35.overall Pearson": ("ind35", "overall", "pearson_r"),
    "ind35.wl median r": ("ind35", "within_ligand_mutant", "median_pearson_r"),
    "exp2_85.overall RMSE": ("exp2_85", "overall", "rmse"),
    "exp2_85.overall Pearson": ("exp2_85", "overall", "pearson_r"),
    "exp2_85.exact RMSE": ("exp2_85", "exact", "rmse"),
    "exp2_85.wl weighted r": ("exp2_85", "within_ligand_mutant", "weighted_pearson_r"),
    "exp2_85.unseen ligand RMSE": ("exp2_85", "unseen_ligands", "rmse"),
}


def dig(block, path):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return np.nan
        cur = cur[key]
    return cur


def arm_values(seed: int, arm: str) -> dict:
    br = json.loads((P3A / f"seed_{seed}" / "reports" / arm / "breakdown.json").read_text(encoding="utf-8"))
    return {label: dig(br, path) for label, path in KEYS.items()}


def p2b_values(seed: int) -> dict:
    br = json.loads((P2B / f"seed_{seed}" / "reports" / "breakdown.json").read_text(encoding="utf-8"))
    extra = json.loads(
        (ROOT / "runs" / "p2b_p1a_m05_exp2_85_eval" / f"seed_{seed}" / "reports" / "breakdown_exp2_85.json")
        .read_text(encoding="utf-8")
    )
    br = dict(br)
    br["exp2_85"] = extra["exp2_85"]
    return {label: dig(br, path) for label, path in KEYS.items()}


def fmt(values):
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    return f"{arr.mean():.4f} ± {arr.std(ddof=0):.4f}"


columns = {
    "p2b_p1a_m05 (ki_kd init, val_rmse)": {s: p2b_values(s) for s in SEEDS},
    "p3a val_rmse (docking init)": {s: arm_values(s, "val_rmse") for s in SEEDS},
    "p3a val_exact_rmse (docking init)": {s: arm_values(s, "val_exact_rmse") for s in SEEDS},
}

rows = []
for label in KEYS:
    row = {"metric": label}
    for name, per_seed in columns.items():
        row[name] = fmt([per_seed[s][label] for s in SEEDS])
    a = np.array([columns["p3a val_rmse (docking init)"][s][label] for s in SEEDS], dtype=float)
    b = np.array([columns["p3a val_exact_rmse (docking init)"][s][label] for s in SEEDS], dtype=float)
    diff = b - a
    row["Δ exact−rmse"] = f"{np.nanmean(diff):+.4f} ± {np.nanstd(diff):.4f}"
    row["seeds better(worse for err)"] = f"{int(np.nansum(diff < 0))}/{int(np.isfinite(diff).sum())}"
    rows.append(row)

frame = pd.DataFrame(rows)
out = P3A / "comparison_table.csv"
frame.to_csv(out, index=False, encoding="utf-8-sig")

md = ["| 指标 | " + " | ".join(columns) + " | Δ(exact−rmse) | Δ<0 的种子 |",
      "|---" * (len(columns) + 3) + "|"]
for row in rows:
    md.append("| " + row["metric"] + " | " + " | ".join(row[c] for c in columns)
              + f" | {row['Δ exact−rmse']} | {row['seeds better(worse for err)']} |")
text = "\n".join(md)
(P3A / "comparison_table.md").write_text(text + "\n", encoding="utf-8")
print(text)

