#!/usr/bin/env python3
"""Generate 4-panel parity plots and 2-panel Exp2 zoomed detail plots for
Experiment 1 -> Train, Experiment 2 (n=85 Arabidopsis P17597) -> Independent Validation.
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
    "legend.fontsize": 8.5,
    "figure.titlesize": 14.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "savefig.dpi": 300,
})

C_EXACT = "#1f77b4"      # 精确测量 (=) 蓝
C_PSEUDO = "#e6550d"     # 左删失 (<) 橙
C_MUT_SINGLE = "#31a354" # 拟南芥 WT + 单突变 (4 ligands, n=32)
C_MUT_MULTI = "#756bb1"  # 拟南芥 双/三点突变 (4 ligands, n=36)
C_IMZ_EXACT = "#e78ac3"  # 灭草烟 Imazapyr '=' (n=14)
C_IMZ_CENS = "#e6550d"   # 灭草烟 Imazapyr '<3.0' (n=3)
C_FIT = "#111111"        # 拟合线
C_FIT_NOIMZ = "#54278f"  # 去 Imazapyr 拟合线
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


def draw_common_canvas(ax: plt.Axes, lo: float, hi: float) -> None:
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


def draw_internal_panel(ax: plt.Axes, df: pd.DataFrame, panel_title: str) -> None:
    draw_common_canvas(ax, lo=0.4, hi=9.0)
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


def draw_exp2_all85_panel(ax: plt.Axes, df: pd.DataFrame, panel_title: str) -> None:
    lo, hi = 1.4, 8.2
    draw_common_canvas(ax, lo=lo, hi=hi)

    rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
    is_imz = df["Ligand"].astype(str) == "HBLIG01788"
    mp = df["variant_as_source"].fillna("WT").astype(str).str.contains("-")

    df_sng = df[(~is_imz) & (~mp)]
    df_mul = df[(~is_imz) & mp]
    df_imz_ex = df[is_imz & (rel == "=")]
    df_imz_ps = df[is_imz & (rel == "<")]
    df_no_imz = df[~is_imz]
    df_exact = df[rel == "="]

    ax.scatter(
        df_sng["Affinity"], df_sng["Prediction"],
        s=50, c=C_MUT_SINGLE, marker="o", alpha=0.88, edgecolors="white", linewidths=0.45, zorder=3,
        label=f"WT+单突变(非Imazapyr) n={len(df_sng)}",
    )
    ax.scatter(
        df_mul["Affinity"], df_mul["Prediction"],
        s=52, c=C_MUT_MULTI, marker="D", alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4,
        label=f"双/三突变(非Imazapyr) n={len(df_mul)}",
    )
    ax.scatter(
        df_imz_ex["Affinity"], df_imz_ex["Prediction"],
        s=48, c=C_IMZ_EXACT, marker="v", alpha=0.90, edgecolors="#444444", linewidths=0.45, zorder=5,
        label=f"Imazapyr '=' (冷配体) n={len(df_imz_ex)}",
    )
    ax.scatter(
        df_imz_ps["Affinity"], df_imz_ps["Prediction"],
        s=58, c=C_IMZ_CENS, marker="^", alpha=0.92, edgecolors="#222222", linewidths=0.55, zorder=6,
        label=f"Imazapyr '<3.0' (删失) n={len(df_imz_ps)}",
    )

    y_ex = df_exact["Affinity"].to_numpy(dtype=float)
    p_ex = df_exact["Prediction"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(y_ex, p_ex, 1)
    x_fit = np.array([y_ex.min(), y_ex.max()])
    ax.plot(
        x_fit, slope * x_fit + intercept,
        color=C_FIT, linewidth=1.5, linestyle="-", zorder=7,
        label=f"Exact 拟合 (y={slope:.2f}x+{intercept:.2f})",
    )

    y_ni = df_no_imz["Affinity"].to_numpy(dtype=float)
    p_ni = df_no_imz["Prediction"].to_numpy(dtype=float)
    s_ni, i_ni = np.polyfit(y_ni, p_ni, 1)
    x_ni = np.array([y_ni.min(), y_ni.max()])
    ax.plot(
        x_ni, s_ni * x_ni + i_ni,
        color=C_FIT_NOIMZ, linewidth=1.5, linestyle="-.", zorder=8,
        label=f"无Imazapyr拟合 (y={s_ni:.2f}x+{i_ni:.2f})",
    )

    all_s = compute_stats(df)
    ex_s = compute_stats(df_exact)
    ni_s = compute_stats(df_no_imz)

    stats_text = (
        f"Exp2 全量 (n = {all_s['n']}, 拟南芥 P17597):\n"
        f"  Overall: RMSE = {all_s['rmse']:.3f}  MAE = {all_s['mae']:.3f}  r = {all_s['r']:.3f}  ρ = {all_s['rho']:.3f}\n"
        f"  Exact '=' (n={ex_s['n']}): RMSE = {ex_s['rmse']:.3f}  MAE = {ex_s['mae']:.3f}  r = {ex_s['r']:.3f}\n"
        f"剔除冷配体 Imazapyr (n = {ni_s['n']}, 全部 Exact '='):\n"
        f"  RMSE = {ni_s['rmse']:.3f}  MAE = {ni_s['mae']:.3f}  r = {ni_s['r']:.3f}  ρ = {ni_s['rho']:.3f}  R² = {ni_s['r2']:.3f}"
    )
    ax.text(
        0.035, 0.965, stats_text, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.1, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor="#bbbbbb", alpha=0.92, linewidth=0.8),
        zorder=10,
    )
    ax.set_title(panel_title, pad=8)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc",
        framealpha=0.92, borderpad=0.35, handletextpad=0.35, fontsize=8.0,
    )


def draw_exp2_no_imz_per_ligand_panel(ax: plt.Axes, df: pd.DataFrame, panel_title: str) -> None:
    df_ni = df[df["Ligand"] != "HBLIG01788"].copy()
    lo, hi = 2.6, 8.2
    draw_common_canvas(ax, lo=lo, hi=hi)

    lig_specs = [
        ("HBLIG03812", "氯磺隆 Chlorsulfuron", "#1f77b4", "o"),
        ("HBLIG02040", "双草醚 Bispyribac", "#2ca02c", "s"),
        ("HBLIG02474", "阔草清 Flumetsulam", "#ff7f0e", "^"),
        ("HBLIG03504", "氟唑磺隆 Flucarbazone", "#9467bd", "D"),
    ]
    per_lig_lines = []
    for lig_id, lig_label, col, mk in lig_specs:
        sub = df_ni[df_ni["Ligand"] == lig_id]
        st_l = compute_stats(sub)
        ax.scatter(
            sub["Affinity"], sub["Prediction"],
            s=56, c=col, marker=mk, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4,
            label=f"{lig_label} (n={st_l['n']}, r={st_l['r']:.2f})",
        )
        per_lig_lines.append(
            f"  {lig_label.split()[0]} (n={st_l['n']}): RMSE={st_l['rmse']:.3f}, MAE={st_l['mae']:.3f}, r={st_l['r']:.3f}"
        )

    y_ni = df_ni["Affinity"].to_numpy(dtype=float)
    p_ni = df_ni["Prediction"].to_numpy(dtype=float)
    s_ni, i_ni = np.polyfit(y_ni, p_ni, 1)
    x_ni = np.array([y_ni.min(), y_ni.max()])
    ax.plot(
        x_ni, s_ni * x_ni + i_ni,
        color=C_FIT_NOIMZ, linewidth=1.6, linestyle="-", zorder=6,
        label=f"线性拟合 (y={s_ni:.2f}x+{i_ni:.2f})",
    )

    ni_s = compute_stats(df_ni)
    stats_text = (
        f"Exp2 拟南芥突变体无 Imazapyr (n = {ni_s['n']}):\n"
        f"  RMSE = {ni_s['rmse']:.3f}  MAE = {ni_s['mae']:.3f}  r = {ni_s['r']:.3f}  ρ = {ni_s['rho']:.3f}  R² = {ni_s['r2']:.3f}\n"
        f"分除草剂表现:\n" + "\n".join(per_lig_lines)
    )
    ax.text(
        0.035, 0.965, stats_text, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.1, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor="#bbbbbb", alpha=0.92, linewidth=0.8),
        zorder=10,
    )
    ax.set_title(panel_title, pad=8)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc",
        framealpha=0.92, borderpad=0.38, handletextpad=0.4, fontsize=8.2,
    )


def make_figures(run_tag: str, seed: int, label: str) -> dict:
    rep_dir = ROOT / "runs" / run_tag / f"seed_{seed}" / "reports"
    df_train = pd.read_csv(rep_dir / "train_predictions.csv")
    df_val = pd.read_csv(rep_dir / "val_predictions.csv")
    df_test = pd.read_csv(rep_dir / "test_predictions.csv")
    df_ind = pd.read_csv(rep_dir / "independent_exp2_85_predictions.csv")

    # 1. 4-panel parity plot
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.4), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92, wspace=0.22, hspace=0.24)
    draw_internal_panel(axes[0, 0], df_train, f"(A) 训练集 Train (n = {len(df_train)}, 含实验1)")
    draw_internal_panel(axes[0, 1], df_val, f"(B) 验证集 Validation (n = {len(df_val)}, 0 泄漏)")
    draw_internal_panel(axes[1, 0], df_test, f"(C) 内部测试集 Test (n = {len(df_test)}, 0 泄漏)")
    draw_exp2_all85_panel(axes[1, 1], df_ind, f"(D) 独立外部验证集 实验2 拟南芥 (n = {len(df_ind)})")

    fig.suptitle(f"GECBind 微调模型 ({label}, seed {seed}) — 实验值 vs 预测值", y=0.968)
    out_p_png = OUT_DIR / f"{run_tag}_seed{seed}_parity.png"
    out_p_pdf = OUT_DIR / f"{run_tag}_seed{seed}_parity.pdf"
    fig.savefig(out_p_png, dpi=300)
    fig.savefig(out_p_pdf)
    plt.close(fig)

    # 2. 2-panel zoomed Exp2 detail plot (n=85 vs no-Imazapyr n=68)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.4, 6.4), dpi=300)
    fig2.subplots_adjust(left=0.065, right=0.975, bottom=0.11, top=0.88, wspace=0.20)
    draw_exp2_all85_panel(axes2[0], df_ind, f"(A) 独立外部验证集 全量实验2 (n = {len(df_ind)})")
    draw_exp2_no_imz_per_ligand_panel(axes2[1], df_ind, "(B) 剔除 Imazapyr 后按除草剂细分 (n = 68)")
    fig2.suptitle(f"独立外部验证集 实验2 拟南芥 ({label}, seed {seed}) — 全量 vs 去 Imazapyr 细分对比", y=0.965)
    out_d_png = OUT_DIR / f"{run_tag}_seed{seed}_exp2_detail.png"
    out_d_pdf = OUT_DIR / f"{run_tag}_seed{seed}_exp2_detail.pdf"
    fig2.savefig(out_d_png, dpi=300)
    fig2.savefig(out_d_pdf)
    plt.close(fig2)

    return {
        "train": compute_stats(df_train),
        "val": compute_stats(df_val),
        "test": compute_stats(df_test),
        "exp2_85": compute_stats(df_ind),
        "exp2_68_no_imz": compute_stats(df_ind[df_ind["Ligand"] != "HBLIG01788"]),
    }


def main() -> None:
    print("seed 20261114:", make_figures("p2e_p1b_feat4_m0_exp2_85", 20261114, "4D特征 最优全量Exp2"))
    print("seed 20261112:", make_figures("p2e_p1b_feat4_m0_exp2_85", 20261112, "4D特征 均衡/最优去Imazapyr"))
    print("seed 20261116:", make_figures("p2e_p1a_m05_exp2_85", 20261116, "66D几何+m0.5 最优内部Test"))


if __name__ == "__main__":
    main()
