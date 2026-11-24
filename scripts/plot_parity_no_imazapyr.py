#!/usr/bin/env python3
"""Generate parity plots for the leak-free fine-tuning runs with Imazapyr (HBLIG01788)
removed from the independent external validation set (`ahas-额外的数据.xlsx`, n=89, all exact '=').
Also generates a detailed 2-panel breakdown of the n=89 independent validation set:
  - Panel A: Grouped by Table / Mutant Type (Table 1 Cross-Species WT vs Table 2 Single/WT vs Table 2 Double/Triple Mutants)
  - Panel B: Grouped by Herbicide Ligand (Chlorsulfuron, Bispyribac, Flumetsulam, Flucarbazone, Chlorimuron-ethyl)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
C_MUT_SINGLE = "#31a354" # 表二：拟南芥 WT + 单突变 (n=32)
C_MUT_MULTI = "#756bb1"  # 表二：双/三点突变 (n=36)
C_FIT = "#111111"        # 拟合线
C_FIT_MUT = "#54278f"    # 表二拟合线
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


def draw_split_panel_no_imz(
    ax: plt.Axes,
    df: pd.DataFrame,
    panel_title: str,
    is_extra_no_imz: bool = False,
) -> None:
    if not is_extra_no_imz:
        lo, hi = 0.4, 9.0
        draw_common_canvas(ax, lo=lo, hi=hi)
        rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
        is_pseudo = rel == "<"
        df_exact = df[~is_pseudo]
        df_pseudo = df[is_pseudo]

        all_stats = compute_stats(df)
        exact_stats = compute_stats(df_exact)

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
        lo, hi = 2.4, 8.8
        draw_common_canvas(ax, lo=lo, hi=hi)
        df_no_imz = df[df["Ligand"] != "HBLIG01788"].copy()
        st = df_no_imz["source_table"].fillna("").astype(str)
        mp = df_no_imz["variant_as_source"].fillna("WT").astype(str).str.contains("-")

        df_sp = df_no_imz[st == "species_table"]
        df_sng = df_no_imz[(st == "mutant_table") & (~mp)]
        df_mul = df_no_imz[(st == "mutant_table") & mp]
        df_mut = df_no_imz[st == "mutant_table"]

        ax.scatter(
            df_sp["Affinity"],
            df_sp["Prediction"],
            s=48,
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
            s=50,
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
            s=54,
            c=C_MUT_MULTI,
            marker="D",
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
            label=f"表二：双/三点突变 '=' (n={len(df_mul)})",
        )

        y_all = df_no_imz["Affinity"].to_numpy(dtype=float)
        p_all = df_no_imz["Prediction"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(y_all, p_all, 1)
        x_fit = np.array([y_all.min(), y_all.max()])
        ax.plot(
            x_fit,
            slope * x_fit + intercept,
            color=C_FIT,
            linewidth=1.5,
            linestyle="-",
            zorder=6,
            label=f"整体拟合 (y={slope:.2f}x+{intercept:.2f})",
        )

        y_mut = df_mut["Affinity"].to_numpy(dtype=float)
        p_mut = df_mut["Prediction"].to_numpy(dtype=float)
        s_m, i_m = np.polyfit(y_mut, p_mut, 1)
        x_m = np.array([y_mut.min(), y_mut.max()])
        ax.plot(
            x_m,
            s_m * x_m + i_m,
            color=C_FIT_MUT,
            linewidth=1.5,
            linestyle="-.",
            zorder=7,
            label=f"表二突变体拟合 (y={s_m:.2f}x+{i_m:.2f})",
        )

        all_stats = compute_stats(df_no_imz)
        mut_stats = compute_stats(df_mut)
        sp_stats = compute_stats(df_sp)

        stats_text = (
            f"Overall 无 Imazapyr (n = {all_stats['n']}, 全部 Exact '=')\n"
            f"  RMSE = {all_stats['rmse']:.3f}   MAE = {all_stats['mae']:.3f}\n"
            f"  Pearson r = {all_stats['r']:.3f}   Spearman ρ = {all_stats['rho']:.3f}   R² = {all_stats['r2']:.3f}\n"
            f"分表指标 (Subgroups):\n"
            f"  表二拟南芥突变体 (n={mut_stats['n']}): RMSE = {mut_stats['rmse']:.3f}  MAE = {mut_stats['mae']:.3f}\n"
            f"    Pearson r = {mut_stats['r']:.3f}   Spearman ρ = {mut_stats['rho']:.3f}   R² = {mut_stats['r2']:.3f}\n"
            f"  表一跨种属 WT (n={sp_stats['n']}): RMSE = {sp_stats['rmse']:.3f}  r = {sp_stats['r']:.3f}"
        )

    ax.text(
        0.035,
        0.965,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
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


def generate_four_panel_no_imz(
    run_tag: str,
    seed: int,
    suptitle: str,
    out_png: Path,
    out_pdf: Path,
) -> None:
    rep_dir = ROOT / "runs" / run_tag / f"seed_{seed}" / "reports"
    df_train = pd.read_csv(rep_dir / "train_predictions.csv")
    df_val = pd.read_csv(rep_dir / "val_predictions.csv")
    df_test = pd.read_csv(rep_dir / "test_predictions.csv")
    df_ind = pd.read_csv(rep_dir / "independent_extra106_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.4), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92, wspace=0.22, hspace=0.24)

    draw_split_panel_no_imz(axes[0, 0], df_train, f"(A) 训练集 Train (n = {len(df_train)}, 0 泄漏)", is_extra_no_imz=False)
    draw_split_panel_no_imz(axes[0, 1], df_val, f"(B) 验证集 Validation (n = {len(df_val)}, 0 泄漏)", is_extra_no_imz=False)
    draw_split_panel_no_imz(axes[1, 0], df_test, f"(C) 内部测试集 Test (n = {len(df_test)}, 0 泄漏)", is_extra_no_imz=False)
    draw_split_panel_no_imz(
        axes[1, 1],
        df_ind,
        "(D) 独立外部验证集 (剔除 Imazapyr, n = 89)",
        is_extra_no_imz=True,
    )

    fig.suptitle(suptitle, y=0.968)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def generate_two_panel_zoom_no_imz(
    run_tag: str,
    seed: int,
    suptitle: str,
    out_png: Path,
    out_pdf: Path,
) -> None:
    rep_dir = ROOT / "runs" / run_tag / f"seed_{seed}" / "reports"
    df_ind = pd.read_csv(rep_dir / "independent_extra106_predictions.csv")
    df_no_imz = df_ind[df_ind["Ligand"] != "HBLIG01788"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.4), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.11, top=0.88, wspace=0.20)

    # Panel A: By Table & Mutant Type (n=89)
    draw_split_panel_no_imz(
        axes[0],
        df_ind,
        "(A) 按表与突变类型分组 (剔除 Imazapyr, n = 89)",
        is_extra_no_imz=True,
    )

    # Panel B: By Herbicide Ligand (5 ligands, n=89)
    ax = axes[1]
    lo, hi = 2.4, 8.8
    draw_common_canvas(ax, lo=lo, hi=hi)

    lig_specs = [
        ("HBLIG03812", "氯磺隆 Chlorsulfuron", "#1f77b4", "o"),
        ("HBLIG02040", "双草醚 Bispyribac", "#2ca02c", "s"),
        ("HBLIG02474", "阔草清 Flumetsulam", "#ff7f0e", "^"),
        ("HBLIG03504", "氟唑磺隆 Flucarbazone", "#9467bd", "D"),
        ("HBLIG07918", "氯嘧磺隆 Chlorimuron-ethyl", "#d62728", "P"),
    ]
    per_lig_lines = []
    for lig_id, lig_label, col, mk in lig_specs:
        sub = df_no_imz[df_no_imz["Ligand"] == lig_id]
        st_l = compute_stats(sub)
        ax.scatter(
            sub["Affinity"],
            sub["Prediction"],
            s=52,
            c=col,
            marker=mk,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
            label=f"{lig_label} (n={st_l['n']}, r={st_l['r']:.2f})",
        )
        per_lig_lines.append(f"  {lig_label.split()[0]} (n={st_l['n']}): RMSE={st_l['rmse']:.2f}, r={st_l['r']:.2f}")

    # Plot Table 2 Mutant subset (n=68) vs Overall (n=89) fit lines
    y_all = df_no_imz["Affinity"].to_numpy(dtype=float)
    p_all = df_no_imz["Prediction"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(y_all, p_all, 1)
    x_fit = np.array([y_all.min(), y_all.max()])
    ax.plot(
        x_fit,
        slope * x_fit + intercept,
        color=C_FIT,
        linewidth=1.5,
        linestyle="-",
        zorder=6,
        label=f"整体拟合 (y={slope:.2f}x+{intercept:.2f})",
    )

    stats_text_b = "各除草剂配体独立验证表现 (Per-Ligand):\n" + "\n".join(per_lig_lines)
    ax.text(
        0.035,
        0.965,
        stats_text_b,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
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
    ax.set_title("(B) 按除草剂配体分组 (5 种配体, n = 89)", pad=8)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.92,
        borderpad=0.4,
        handletextpad=0.4,
    )

    fig.suptitle(suptitle, y=0.965)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    generate_four_panel_no_imz(
        run_tag="p2d_p1a_m05_extra106",
        seed=20261114,
        suptitle="GECBind 微调模型 (p2d_p1a_m05_extra106, seed 20261114) — 剔除 Imazapyr 后四合一对比图",
        out_png=OUT_DIR / "p2d_p1a_m05_extra89_no_imazapyr_seed20261114_parity.png",
        out_pdf=OUT_DIR / "p2d_p1a_m05_extra89_no_imazapyr_seed20261114_parity.pdf",
    )
    generate_two_panel_zoom_no_imz(
        run_tag="p2d_p1a_m05_extra106",
        seed=20261114,
        suptitle="独立外部验证集 ahas-额外的数据.xlsx (剔除 Imazapyr, n = 89) — 实验值 vs 预测值细分图",
        out_png=OUT_DIR / "p2d_p1a_m05_extra89_no_imazapyr_seed20261114_detail.png",
        out_pdf=OUT_DIR / "p2d_p1a_m05_extra89_no_imazapyr_seed20261114_detail.pdf",
    )
    print("Generated no-Imazapyr parity figures successfully.")


if __name__ == "__main__":
    main()
