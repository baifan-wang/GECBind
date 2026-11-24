#!/usr/bin/env python3
"""Generate 4-panel publication-grade parity plots (Train / Val / Test / Independent Extra106)
for the leak-free fine-tuning runs evaluated on `ahas-额外的数据.xlsx` (n=106).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(r"d:\ml\gecbind_v2")
OUT_DIR = ROOT / "reports" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "figure.titlesize": 14.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "savefig.dpi": 300,
})

C_EXACT = "#1f77b4"      # 精确测量 (=) 蓝
C_PSEUDO = "#e6550d"     # 左删失 (<) 橙
C_SP_WT = "#2b8cbe"      # 表一：跨种属 WT (n=21)
C_MUT_SINGLE = "#31a354" # 表二：拟南芥 WT + 单突变 (exact, n=37)
C_MUT_MULTI = "#756bb1"  # 表二：双/三点突变 (exact, n=45: 含 Seen 31 + Cold Flucarbazone 14)
C_FIT = "#111111"        # 拟合线
C_DIAG = "#666666"       # y = x 理想对角线
C_BAND = "#888888"       # ±1.0 pKi 误差带


def compute_stats(df: pd.DataFrame) -> dict:
    y = df["Affinity"].to_numpy(dtype=float)
    p = df["Prediction"].to_numpy(dtype=float)
    diff = p - y
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    r = float(pearsonr(y, p)[0]) if len(y) > 1 else np.nan
    rho = float(spearmanr(y, p).statistic) if len(y) > 1 else np.nan
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {"n": len(df), "rmse": rmse, "mae": mae, "r": r, "rho": rho, "r2": r2}


def draw_common_canvas(ax: plt.Axes, lo: float = 0.4, hi: float = 9.0) -> None:
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(
        xs,
        np.clip(xs - 1.0, lo, hi),
        np.clip(xs + 1.0, lo, hi),
        color=C_BAND,
        alpha=0.10,
        zorder=1,
        label="±1.0 pKi 误差带",
    )
    ax.plot(xs, xs, linestyle="--", color=C_DIAG, linewidth=1.3, zorder=2, label="理想线 y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.75, zorder=0)
    ax.set_xlabel("实验值 Experimental pKi")
    ax.set_ylabel("预测值 Predicted pKi")


def draw_split_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    panel_title: str,
    is_extra106: bool = False,
    seen_ligs: set[str] | None = None,
) -> None:
    lo, hi = 0.4, 9.0
    draw_common_canvas(ax, lo=lo, hi=hi)

    rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
    is_pseudo = rel == "<"
    df_exact = df[~is_pseudo]
    df_pseudo = df[is_pseudo]

    all_stats = compute_stats(df)
    exact_stats = compute_stats(df_exact)

    if not is_extra106:
        n_total = len(df)
        pt_size = 18 if n_total > 500 else 30
        alpha_ex = 0.50 if n_total > 500 else 0.72
        alpha_ps = 0.55 if n_total > 500 else 0.78

        ax.scatter(
            df_exact["Affinity"],
            df_exact["Prediction"],
            s=pt_size,
            c=C_EXACT,
            alpha=alpha_ex,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
            label=f"精确值 Exact '=' (n={len(df_exact)})",
        )
        if len(df_pseudo) > 0:
            ax.scatter(
                df_pseudo["Affinity"],
                df_pseudo["Prediction"],
                s=pt_size + 4,
                c=C_PSEUDO,
                marker="^",
                alpha=alpha_ps,
                edgecolors="white",
                linewidths=0.35,
                zorder=4,
                label=f"删失伪标签 '<' (n={len(df_pseudo)})",
            )

        y_all = df["Affinity"].to_numpy(dtype=float)
        p_all = df["Prediction"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(y_all, p_all, 1)
        x_fit = np.array([y_all.min(), y_all.max()])
        ax.plot(
            x_fit,
            slope * x_fit + intercept,
            color=C_FIT,
            linewidth=1.5,
            linestyle="-",
            zorder=5,
            label=f"线性拟合 (y={slope:.2f}x+{intercept:.2f})",
        )

        stats_text = (
            f"Overall (n = {all_stats['n']})\n"
            f"  RMSE = {all_stats['rmse']:.3f}   MAE = {all_stats['mae']:.3f}\n"
            f"  Pearson r = {all_stats['r']:.3f}   Spearman ρ = {all_stats['rho']:.3f}\n"
            f"  R² = {all_stats['r2']:.3f}\n"
            f"Exact '=' only (n = {exact_stats['n']})\n"
            f"  RMSE = {exact_stats['rmse']:.3f}   Pearson r = {exact_stats['r']:.3f}"
        )
    else:
        # Subdivide Extra106 into:
        # 1) Table 1 species WT (n=21, all exact)
        # 2) Table 2 WT + single mutants (exact n=39)
        # 3) Table 2 double/triple mutants (exact n=43)
        # 4) Table 2 censored '< 3.00' (imazapyr, n=3)
        st = df["source_table"].fillna("").astype(str)
        mp = df["variant_as_source"].fillna("WT").astype(str).str.contains("-")

        df_sp = df[(st == "species_table") & (~is_pseudo)]
        df_sng = df[(st == "mutant_table") & (~mp) & (~is_pseudo)]
        df_mul = df[(st == "mutant_table") & mp & (~is_pseudo)]

        ax.scatter(
            df_sp["Affinity"],
            df_sp["Prediction"],
            s=44,
            c=C_SP_WT,
            marker="s",
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
            label=f"表一：跨种属 WT '=' (n={len(df_sp)})",
        )
        ax.scatter(
            df_sng["Affinity"],
            df_sng["Prediction"],
            s=46,
            c=C_MUT_SINGLE,
            marker="o",
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
            label=f"表二：WT+单突变 '=' (n={len(df_sng)})",
        )
        ax.scatter(
            df_mul["Affinity"],
            df_mul["Prediction"],
            s=50,
            c=C_MUT_MULTI,
            marker="D",
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
            label=f"表二：双/三点突变 '=' (n={len(df_mul)})",
        )
        if len(df_pseudo) > 0:
            ax.scatter(
                df_pseudo["Affinity"],
                df_pseudo["Prediction"],
                s=58,
                c=C_PSEUDO,
                marker="^",
                alpha=0.92,
                edgecolors="#222222",
                linewidths=0.6,
                zorder=6,
                label=f"表二：删失 '<3.0' (n={len(df_pseudo)})",
            )

        y_ex = df_exact["Affinity"].to_numpy(dtype=float)
        p_ex = df_exact["Prediction"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(y_ex, p_ex, 1)
        x_fit = np.array([y_ex.min(), y_ex.max()])
        ax.plot(
            x_fit,
            slope * x_fit + intercept,
            color=C_FIT,
            linewidth=1.5,
            linestyle="-",
            zorder=7,
            label=f"Exact 拟合 (y={slope:.2f}x+{intercept:.2f})",
        )

        # Seen ligands (n=89) vs Unseen ligand (n=17: flucarbazone HBLIG03504, absent from training pool)
        seen_mask = df["Ligand"].astype(str).isin(seen_ligs) if seen_ligs else (df["Ligand"].astype(str) != "HBLIG03504")
        seen_stats = compute_stats(df[seen_mask])
        sp_stats = compute_stats(df_sp)
        mut_stats = compute_stats(df[st == "mutant_table"])

        stats_text = (
            f"Overall (n = {all_stats['n']}) / Exact '=' (n = {exact_stats['n']})\n"
            f"  Overall: RMSE = {all_stats['rmse']:.3f}  r = {all_stats['r']:.3f}  ρ = {all_stats['rho']:.3f}\n"
            f"  Exact '=': RMSE = {exact_stats['rmse']:.3f}  MAE = {exact_stats['mae']:.3f}  r = {exact_stats['r']:.3f}\n"
            f"Subgroups:\n"
            f"  Seen Ligands (n=89): RMSE = {seen_stats['rmse']:.3f}  r = {seen_stats['r']:.3f}\n"
            f"  表一跨种属 (n=21): r = {sp_stats['r']:.3f} | 表二突变体 (n=85): r = {mut_stats['r']:.3f}"
        )

    ax.text(
        0.035,
        0.965,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.35,
        linespacing=1.32,
        bbox=dict(
            boxstyle="round,pad=0.42",
            facecolor="white",
            edgecolor="#bbbbbb",
            alpha=0.92,
            linewidth=0.8,
        ),
        zorder=10,
    )

    ax.set_title(panel_title, pad=8)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.92,
        borderpad=0.4,
        handletextpad=0.4,
    )


def generate_four_panel_figure(
    run_tag: str,
    seed: int,
    suptitle: str,
    out_png: Path,
    out_pdf: Path,
) -> dict:
    rep_dir = ROOT / "runs" / run_tag / f"seed_{seed}" / "reports"
    df_train = pd.read_csv(rep_dir / "train_predictions.csv")
    df_val = pd.read_csv(rep_dir / "val_predictions.csv")
    df_test = pd.read_csv(rep_dir / "test_predictions.csv")
    df_ind = pd.read_csv(rep_dir / "independent_extra106_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.4), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92, wspace=0.22, hspace=0.24)

    draw_split_panel(
        axes[0, 0],
        df_train,
        f"(A) 训练集 Train (n = {len(df_train)}, 0 泄漏)",
        is_extra106=False,
    )
    draw_split_panel(
        axes[0, 1],
        df_val,
        f"(B) 验证集 Validation (n = {len(df_val)}, 0 泄漏)",
        is_extra106=False,
    )
    draw_split_panel(
        axes[1, 0],
        df_test,
        f"(C) 内部测试集 Test (n = {len(df_test)}, 0 泄漏)",
        is_extra106=False,
    )
    draw_split_panel(
        axes[1, 1],
        df_ind,
        f"(D) 独立外部验证集 ahas-额外的数据.xlsx (n = {len(df_ind)})",
        is_extra106=True,
        seen_ligs=set(df_train["Ligand"].astype(str)),
    )

    fig.suptitle(suptitle, y=0.968)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)

    return {
        "train": compute_stats(df_train),
        "val": compute_stats(df_val),
        "test": compute_stats(df_test),
        "extra106": compute_stats(df_ind),
        "extra103_exact": compute_stats(df_ind[df_ind["pKi_relation"] == "="]),
    }


def main() -> None:
    # 1. Best Independent Extra106 generalization run: p2d_p1a_m05_extra106 (seed_20261114)
    m1 = generate_four_panel_figure(
        run_tag="p2d_p1a_m05_extra106",
        seed=20261114,
        suptitle="GECBind 最优外部验证微调模型 (p2d_p1a_m05_extra106, seed 20261114) — 实验值 vs 预测值",
        out_png=OUT_DIR / "p2d_p1a_m05_extra106_seed20261114_parity.png",
        out_pdf=OUT_DIR / "p2d_p1a_m05_extra106_seed20261114_parity.pdf",
    )
    print("Saved p2d_p1a_m05_extra106_seed20261114_parity.png:", m1)

    # 2. Best Internal Test run: p2d_p1b_feat4_m0_extra106 (seed_20261116) and best Extra106 feat4 run (seed_20261112)
    m2 = generate_four_panel_figure(
        run_tag="p2d_p1b_feat4_m0_extra106",
        seed=20261112,
        suptitle="GECBind 4D节点特征微调模型 (p2d_p1b_feat4_m0_extra106, seed 20261112) — 实验值 vs 预测值",
        out_png=OUT_DIR / "p2d_p1b_feat4_m0_extra106_seed20261112_parity.png",
        out_pdf=OUT_DIR / "p2d_p1b_feat4_m0_extra106_seed20261112_parity.pdf",
    )
    print("Saved p2d_p1b_feat4_m0_extra106_seed20261112_parity.png:", m2)

    m3 = generate_four_panel_figure(
        run_tag="p2d_p1b_feat4_m0_extra106",
        seed=20261116,
        suptitle="GECBind 最佳内部测试集微调模型 (p2d_p1b_feat4_m0_extra106, seed 20261116) — 实验值 vs 预测值",
        out_png=OUT_DIR / "p2d_p1b_feat4_m0_extra106_seed20261116_parity.png",
        out_pdf=OUT_DIR / "p2d_p1b_feat4_m0_extra106_seed20261116_parity.pdf",
    )
    print("Saved p2d_p1b_feat4_m0_extra106_seed20261116_parity.png:", m3)


if __name__ == "__main__":
    main()
