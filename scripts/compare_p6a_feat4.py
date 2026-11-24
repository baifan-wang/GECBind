"""p6a（docking + 70 维 feat4）与两个参照臂的对照表。

- p2b_p1b_feat4_m0_clean : ki_kd 初始化 + 70 维 feat4，同划分 / 同缓存 → 只差初始化的严格配对
- p3a val_rmse           : docking 初始化 + 66 维，原始 splits → 参考列（划分与特征维度都不同）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

P6A = ROOT / "runs" / "p6a_feat4_docking"
P2B = ROOT / "runs" / "p2b_p1b_feat4_m0_clean"
P2B_EXTRA = ROOT / "runs" / "p2b_p1b_feat4_m0_clean_exp2_eval"
P3A = ROOT / "runs" / "p3a_docking_selection"

KEYS = {
    "test overall RMSE": ("test", "overall", "rmse"),
    "test exact RMSE": ("test", "exact", "rmse"),
    "test exact Pearson": ("test", "exact", "pearson_r"),
    "test bound satisfied": ("test", "pseudo_censor_check", "bound_satisfied_frac"),
    "test wl weighted r": ("test", "within_ligand_mutant", "weighted_pearson_r"),
    "ind35 RMSE": ("ind35", "overall", "rmse"),
    "ind35 Pearson": ("ind35", "overall", "pearson_r"),
    "exp2_68 RMSE": ("exp2_68_no_imz", "overall", "rmse"),
    "exp2_68 Pearson": ("exp2_68_no_imz", "overall", "pearson_r"),
    "exp2_68 wl weighted": ("exp2_68_no_imz", "within_ligand_mutant", "weighted_pearson_r"),
    "exp2_85 RMSE": ("exp2_85", "overall", "rmse"),
}


def dig(block, path):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return np.nan
        cur = cur[key]
    return np.nan if cur is None else cur


def collect(getter, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        payload = getter(seed)
        if payload is None:
            continue
        rows.append({"seed": seed,
                     **{label: dig(payload, path) for label, path in KEYS.items()}})
    return pd.DataFrame(rows)


def p6a_payload(seed):
    p = P6A / f"seed_{seed}" / "reports" / "breakdown.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def p2b_payload(seed):
    base = P2B / f"seed_{seed}" / "reports" / "breakdown.json"
    extra = P2B_EXTRA / f"seed_{seed}" / "reports" / "breakdown_exp2.json"
    if not base.is_file() or not extra.is_file():
        return None
    payload = json.loads(base.read_text(encoding="utf-8"))
    payload.update(json.loads(extra.read_text(encoding="utf-8")))
    return payload


def p3a_payload(seed):
    p = P3A / f"seed_{seed}" / "reports" / "val_rmse" / "breakdown.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main() -> None:
    arms = {
        "p6a docking+70d": collect(p6a_payload),
        "p2b ki_kd+70d": collect(p2b_payload),
        "p3a docking+66d (ref)": collect(p3a_payload),
    }
    header = [f"{n} (n={len(f)})" for n, f in arms.items()]
    lines = ["| 指标 | " + " | ".join(header) + " |", "|---" * (len(header) + 1) + "|"]
    for label in KEYS:
        cells = []
        for frame in arms.values():
            vals = pd.to_numeric(frame[label], errors="coerce").dropna() if not frame.empty else pd.Series([])
            cells.append(f"{vals.mean():.4f} ± {vals.std(ddof=0):.4f}" if len(vals) else "—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    a = pd.to_numeric(arms["p6a docking+70d"]["exp2_68 RMSE"], errors="coerce")
    b = pd.to_numeric(arms["p2b ki_kd+70d"]["exp2_68 RMSE"], errors="coerce")
    if len(a) == len(b) and len(a):
        diff = (a - b).to_numpy()
        lines.append(f"\n配对差（p6a − p2b）exp2_68 RMSE：{diff.mean():+.4f} ± {diff.std(ddof=0):.4f}，"
                     f"{int((diff < 0).sum())}/{len(diff)} 个 seed 更低")

    table = "\n".join(lines)
    print(table)
    out = ROOT / "runs" / "p6a_feat4_comparison.md"
    out.write_text(table + "\n", encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
