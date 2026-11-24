#!/usr/bin/env python3
"""docking 初始化（p3a val_rmse 臂）在 exp2_68_no_imazapyr 上的预测-实验对照图。

5 个 seed 各一格 + 五 seed 合并一格；沿用 plot_parity_exp2_85.py 的配色与画布约定。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_parity_exp2_85 import (
    C_DIAG, C_EXACT, C_FIT, C_PSEUDO, OUT_DIR, compute_stats,
)

ROOT = Path(r"d:\ml\gecbind_v2")
RUNS = ROOT / "runs" / "p3a_docking_selection"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)
DATASET = "exp2_68_no_imz"


def load(seed: int) -> pd.DataFrame:
    path = RUNS / f"seed_{seed}" / "reports" / "val_rmse" / f"{DATASET}_predictions.csv"
    return pd.read_csv(path)


def is_pseudo(df: pd.DataFrame) -> pd.Series:
    return df["pKi_relation"].fillna("=").astype(str).str.strip().eq("<")


def draw_panel(ax, df: pd.DataFrame, title: str, lo: float, hi: float) -> None:
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(xs, np.clip(xs - 1.0, lo, hi), np.clip(xs + 1.0, lo, hi),
                    color="#888888", alpha=0.10, zorder=1, label="±1.0 pKi")
    ax.plot(xs, xs, linestyle="--", color=C_DIAG, linewidth=1.2, zorder=2, label="y = x")

    y = df["Affinity"].to_numpy(float)
    p = df["Prediction"].to_numpy(float)
    slope, intercept = np.polyfit(y, p, 1)
    ax.plot(xs, slope * xs + intercept, color=C_FIT, linewidth=1.1, zorder=3,
            label=f"fit (slope {slope:.2f})")

    pseudo = is_pseudo(df).to_numpy()
    ax.scatter(y[~pseudo], p[~pseudo], s=22, color=C_EXACT, alpha=0.85,
               edgecolor="white", linewidth=0.4, zorder=4, label="exact (=)")
    if pseudo.any():
        ax.scatter(y[pseudo], p[pseudo], s=26, color=C_PSEUDO, alpha=0.9,
                   marker="^", edgecolor="white", linewidth=0.4, zorder=5,
                   label="censored (<)")

    stats = compute_stats(df)
    ax.text(0.03, 0.97,
            f"n = {stats['n']}\nRMSE = {stats['rmse']:.3f}\nMAE = {stats['mae']:.3f}\n"
            f"r = {stats['r']:.3f}\nρ = {stats['rho']:.3f}\nR² = {stats['r2']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.82,
                      edgecolor="#cccccc"))

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.75, zorder=0)
    ax.set_xlabel("Experimental pKi")
    ax.set_ylabel("Predicted pKi")
    ax.set_title(title)


def main() -> None:
    frames = {seed: load(seed) for seed in SEEDS}
    pooled = pd.concat(frames.values(), ignore_index=True)

    all_y = pd.concat([f["Affinity"] for f in frames.values()])
    lo = float(np.floor(all_y.min() - 0.3))
    hi = float(np.ceil(all_y.max() + 0.3))

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.8))
    for ax, (seed, df) in zip(axes.flat, frames.items()):
        draw_panel(ax, df, f"seed {seed}", lo, hi)
    draw_panel(axes.flat[5], pooled, f"5 seeds pooled (n={len(pooled)})", lo, hi)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.004))
    fig.suptitle(
        "Docking-initialized fine-tune · Exp2-68 (imazapyr excluded) · predicted vs experimental pKi",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"p3a_docking_{DATASET}_parity"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {stem}.png / .pdf")
    for seed, df in frames.items():
        s = compute_stats(df)
        print(f"seed {seed}: n={s['n']} RMSE={s['rmse']:.4f} MAE={s['mae']:.4f} "
              f"r={s['r']:.4f} rho={s['rho']:.4f} R2={s['r2']:.4f}")
    s = compute_stats(pooled)
    print(f"pooled: n={s['n']} RMSE={s['rmse']:.4f} MAE={s['mae']:.4f} "
          f"r={s['r']:.4f} rho={s['rho']:.4f} R2={s['r2']:.4f}")


if __name__ == "__main__":
    main()
