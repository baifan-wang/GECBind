#!/usr/bin/env python3
"""Generate parity, pretraining-comparison, and 5-seed summary figures for
Docking-pretrained fine-tuning runs on Experiment 2 (n=85, zero leakage).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_parity_exp2_85 import (  # noqa: E402
    OUT_DIR,
    ROOT,
    draw_exp2_all85_panel,
    draw_exp2_no_imz_per_ligand_panel,
    make_figures,
)


def make_pretrain_comparison_figure(seed: int = 20261112) -> Path:
    """2x2 comparison: Ki/Kd vs Docking pretraining under identical p1b_feat4_m0 fine-tuning."""
    kikd_csv = (
        ROOT / "runs" / "p2e_p1b_feat4_m0_exp2_85" / f"seed_{seed}" / "reports" / "independent_exp2_85_predictions.csv"
    )
    dock_csv = (
        ROOT / "runs" / "p2f_docking_p1b_feat4_m0_exp2_85" / f"seed_{seed}" / "reports" / "independent_exp2_85_predictions.csv"
    )
    df_kikd = pd.read_csv(kikd_csv)
    df_dock = pd.read_csv(dock_csv)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 12.2), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.06, top=0.915, wspace=0.20, hspace=0.23)

    draw_exp2_all85_panel(axes[0, 0], df_kikd, "(A) Ki/Kd 预训练 — 实验2 全量 (n = 85)")
    draw_exp2_all85_panel(axes[0, 1], df_dock, "(B) Docking 预训练 — 实验2 全量 (n = 85)")
    draw_exp2_no_imz_per_ligand_panel(axes[1, 0], df_kikd, "(C) Ki/Kd 预训练 — 去 Imazapyr 细分 (n = 68)")
    draw_exp2_no_imz_per_ligand_panel(axes[1, 1], df_dock, "(D) Docking 预训练 — 去 Imazapyr 细分 (n = 68)")

    fig.suptitle(
        f"同一微调配置 (70D 特征 + m=0.0, seed {seed}) 预训练对比: Ki/Kd vs Docking",
        y=0.965,
    )
    out_png = OUT_DIR / f"p2f_docking_vs_kikd_exp2_85_seed{seed}_comparison.png"
    out_pdf = OUT_DIR / f"p2f_docking_vs_kikd_exp2_85_seed{seed}_comparison.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def make_five_seed_summary_figure() -> Path:
    """1x4 bar + individual seed points comparing all 5-seed groups on exp2_85."""
    summary_path = ROOT / "runs" / "p2f_docking_exp2_85_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    group_specs = [
        ("ki_kd_p1a_m05", "Ki/Kd\n66D+m0.5", "#6baed6"),
        ("ki_kd_p1b_feat4_m0", "Ki/Kd\n70D+m0", "#2171b5"),
        ("docking_pg_p1a_m05", "Docking_pg\n66D+m0.5", "#fd8d3c"),
        ("docking_p1a_m05", "Docking\n66D+m0.5", "#74c476"),
        ("docking_p1b_feat4_m0", "Docking\n70D+m0", "#1b7837"),
    ]
    panels = [
        ("exp2_85.overall.rmse", "(A) 实验2 全量 (n=85) RMSE ↓", "RMSE (pKi)", (0.0, 1.68), True),
        ("exp2_85.overall.pearson_r", "(B) 实验2 全量 (n=85) Pearson r ↑", "Pearson r", (0.0, 0.96), False),
        ("exp2_85.overall.r2", "(C) 实验2 全量 (n=85) R² ↑", "R²", (-0.42, 0.78), False),
        ("exp2_68_no_imz.within_ligand_mutant.median_pearson_r", "(D) 去 Imazapyr 配体内突变中位 r ↑", "Median Within-Ligand r", (0.0, 0.92), False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.2, 5.2), dpi=300)
    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.17, top=0.82, wspace=0.28)

    xs = np.arange(len(group_specs), dtype=float)
    seed_offsets = np.linspace(-0.14, 0.14, 5)

    for ax, (metric_key, title, ylabel, ylim, lower_is_better) in zip(axes, panels):
        means, stds, all_pts, colors, labels = [], [], [], [], []
        for gkey, glabel, col in group_specs:
            m = summary[gkey]["metrics"][metric_key]
            means.append(float(m["mean"]))
            stds.append(float(m["std"]))
            all_pts.append([float(v) for v in m["per_seed"]])
            colors.append(col)
            labels.append(glabel)

        best_idx = int(np.argmin(means) if lower_is_better else np.argmax(means))
        ax.bar(
            xs, means, width=0.58, color=colors, alpha=0.84,
            edgecolor="#222222", linewidth=0.8, zorder=2,
        )
        ax.errorbar(
            xs, means, yerr=stds, fmt="none", ecolor="#222222",
            elinewidth=1.2, capsize=3.5, capthick=1.1, zorder=4,
        )
        for i, pts in enumerate(all_pts):
            ax.scatter(
                xs[i] + seed_offsets, pts, s=20, color="#111111",
                alpha=0.72, edgecolors="white", linewidths=0.35, zorder=5,
            )

        if ylim[0] < 0 < ylim[1]:
            ax.axhline(0.0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)

        span = ylim[1] - ylim[0]
        for i, (mu, sd, pts) in enumerate(zip(means, stds, all_pts)):
            top_anchor = max(mu + sd, max(pts)) if mu >= 0 else max(mu + sd, max(pts), 0.0)
            y_txt = min(top_anchor + 0.035 * span, ylim[1] - 0.08 * span)
            weight = "bold" if i == best_idx else "normal"
            ax.text(
                xs[i], y_txt, f"{mu:.3f}\n±{sd:.3f}",
                ha="center", va="bottom", fontsize=7.8, fontweight=weight,
                color="#111111", linespacing=1.12, zorder=6,
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.8)
        ax.set_title(title, fontsize=10.6, pad=9)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.8, zorder=0)

    fig.suptitle(
        "实验1 微调 → 实验2 拟南芥零泄漏独立验证 (5-Seed Mean ± SD, 含 5 个随机种子单点)",
        y=0.955, fontsize=13.5, fontweight="bold",
    )
    out_png = OUT_DIR / "p2f_docking_exp2_85_five_seed_summary.png"
    out_pdf = OUT_DIR / "p2f_docking_exp2_85_five_seed_summary.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def main() -> None:
    targets = [
        ("p2f_docking_p1b_feat4_m0_exp2_85", 20261112, "Docking预训练+70D特征+m0 最优RMSE/R²"),
        ("p2f_docking_p1b_feat4_m0_exp2_85", 20261115, "Docking预训练+70D特征+m0 最优Pearson r/去Imazapyr"),
        ("p2f_docking_p1a_m05_exp2_85", 20261116, "Docking预训练+66D几何+m0.5 最优Seed"),
    ]
    for tag, seed, label in targets:
        stats = make_figures(tag, seed, label)
        print(f"Parity+Detail {tag} seed {seed}:", stats["exp2_85"], "| no_imz:", stats["exp2_68_no_imz"])

    cmp_png = make_pretrain_comparison_figure(20261112)
    print("Saved comparison:", cmp_png)
    sum_png = make_five_seed_summary_figure()
    print("Saved summary:", sum_png)


if __name__ == "__main__":
    main()
