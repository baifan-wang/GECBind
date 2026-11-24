#!/usr/bin/env python
"""绘制最佳 AHAS 模型在 Train / Val / Test / Independent35 上的实验值 vs 预测值散点图。"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Okabe-Ito colorblind-safe palette
COLOR_EXACT = "#0072B2"
COLOR_PSEUDO = "#E69F00"
COLOR_SEEN = "#009E73"
COLOR_UNSEEN = "#D55E00"
COLOR_DIAG = "#222222"


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = len(y_true)
    if n < 2:
        return float("nan")
    order = np.argsort(y_pred, kind="mergesort")
    yp = y_pred[order]
    yt = y_true[order]
    uniq = np.unique(y_true)
    rank = np.searchsorted(uniq, yt)
    bit = np.zeros(n + 1, dtype=np.int64)

    def update(i: int, delta: int) -> None:
        i += 1
        while i <= n:
            bit[i] += delta
            i += i & (-i)

    def query(i: int) -> int:
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & (-i)
        return s

    concordant = 0.0
    total = 0
    start = 0
    seen = 0
    while start < n:
        end = start + 1
        while end < n and yp[end] == yp[start]:
            end += 1
        for i in range(start, end):
            less = query(rank[i])
            equal = query(rank[i] + 1) - less
            permissible = seen - equal
            concordant += less
            total += permissible
        group_ranks = rank[start:end]
        group_size = end - start
        _, counts = np.unique(group_ranks, return_counts=True)
        within = group_size * (group_size - 1) // 2
        within -= int(np.sum(counts * (counts - 1) // 2))
        concordant += 0.5 * within
        total += within
        for i in range(start, end):
            update(rank[i], 1)
        seen += group_size
        start = end
    return concordant / total if total else float("nan")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    mae = float(np.mean(np.abs(y - p)))
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    pr = float(pearsonr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else float("nan")
    sr = float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else float("nan")
    ci = float(concordance_index(y, p))
    return {"n": len(y), "rmse": rmse, "mae": mae, "r2": r2, "pearson_r": pr, "spearman_r": sr, "ci": ci}


def _configure_matplotlib() -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    mpl.rcParams["font.size"] = 9.5
    mpl.rcParams["axes.labelsize"] = 10.5
    mpl.rcParams["axes.titlesize"] = 11.5
    mpl.rcParams["xtick.labelsize"] = 9
    mpl.rcParams["ytick.labelsize"] = 9
    mpl.rcParams["legend.fontsize"] = 8.5
    mpl.rcParams["axes.linewidth"] = 1.0


def _draw_identity_and_band(ax: plt.Axes, lo: float, hi: float) -> None:
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(xs, xs - 1.0, xs + 1.0, color="#888888", alpha=0.09, zorder=0, label=r"$\pm 1.0\ \mathrm{p}K_i$")
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=COLOR_DIAG, lw=1.25, zorder=1, label=r"$y = x$")
    ax.plot([lo, hi], [lo + 1.0, hi + 1.0], linestyle=":", color="#666666", lw=0.85, zorder=1)
    ax.plot([lo, hi], [lo - 1.0, hi - 1.0], linestyle=":", color="#666666", lw=0.85, zorder=1)


def _format_parity_axes(ax: plt.Axes, lo: float, hi: float, title: str, panel_letter: str) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ticks = np.arange(np.ceil(lo), np.floor(hi) + 0.1, 1.0)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.35, color="#AAAAAA")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("实验值 Experimental $\\mathrm{p}K_i$")
    ax.set_ylabel("预测值 Predicted $\\mathrm{p}K_i$")
    ax.set_title(title, pad=8, fontweight="bold")
    ax.text(
        -0.13, 1.06, panel_letter,
        transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left",
    )


def _add_stats_box(ax: plt.Axes, lines: list[str]) -> None:
    ax.text(
        0.032, 0.968, "\n".join(lines),
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=7.9,
        linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor="#CCCCCC", alpha=0.92, lw=0.8),
        zorder=5,
    )


def plot_split_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    panel_letter: str,
    lo: float = 0.4,
    hi: float = 9.0,
) -> None:
    _draw_identity_and_band(ax, lo, hi)
    rel = df["pKi_relation"].fillna("=").astype(str).str.strip() if "pKi_relation" in df.columns else pd.Series("=", index=df.index)
    is_pseudo = rel == "<"
    exact_df = df[~is_pseudo]
    pseudo_df = df[is_pseudo]

    s_size = 16 if len(df) > 500 else 28
    s_alpha = 0.45 if len(df) > 500 else 0.72
    if len(pseudo_df) > 0:
        ax.scatter(
            pseudo_df["Affinity"], pseudo_df["Prediction"],
            s=s_size, marker="v", color=COLOR_PSEUDO, alpha=min(0.65, s_alpha + 0.05),
            edgecolors="none", zorder=2, label=f"Pseudo (< bound, n={len(pseudo_df)})",
        )
    ax.scatter(
        exact_df["Affinity"], exact_df["Prediction"],
        s=s_size, marker="o", color=COLOR_EXACT, alpha=s_alpha,
        edgecolors="white" if len(df) <= 500 else "none", linewidths=0.35,
        zorder=3, label=f"Exact (=, n={len(exact_df)})",
    )

    m_all = compute_metrics(df["Affinity"], df["Prediction"])
    m_ex = compute_metrics(exact_df["Affinity"], exact_df["Prediction"])
    lines = [
        f"Overall (n={m_all['n']}): RMSE={m_all['rmse']:.3f}, R²={m_all['r2']:.3f}",
        f"  r={m_all['pearson_r']:.3f}, CI={m_all['ci']:.3f}",
        f"Exact (n={m_ex['n']}): RMSE={m_ex['rmse']:.3f}, MAE={m_ex['mae']:.3f}",
        f"  R²={m_ex['r2']:.3f}, r={m_ex['pearson_r']:.3f}",
    ]
    if len(pseudo_df) > 0 and "pKi_value_or_bound" in pseudo_df.columns:
        bounds = pseudo_df["pKi_value_or_bound"].to_numpy(dtype=np.float64)
        preds = pseudo_df["Prediction"].to_numpy(dtype=np.float64)
        sat = float(np.mean(preds <= bounds)) * 100.0
        lines.append(f"Pseudo (< bound, n={len(pseudo_df)}): 界满足率={sat:.1f}%")

    _format_parity_axes(ax, lo, hi, title, panel_letter)
    _add_stats_box(ax, lines)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)


def plot_ind35_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    title: str,
    panel_letter: str,
    lo: float = 2.2,
    hi: float = 7.4,
) -> None:
    _draw_identity_and_band(ax, lo, hi)
    seen_ligs = set(train_df["Ligand"].astype(str))
    seen_mask = df["Ligand"].astype(str).isin(seen_ligs)
    seen_df = df[seen_mask]
    unseen_df = df[~seen_mask]

    ax.scatter(
        seen_df["Affinity"], seen_df["Prediction"],
        s=48, marker="o", color=COLOR_SEEN, alpha=0.88,
        edgecolors="white", linewidths=0.6, zorder=3,
        label=f"Seen ligands (n={len(seen_df)})",
    )
    ax.scatter(
        unseen_df["Affinity"], unseen_df["Prediction"],
        s=54, marker="D", color=COLOR_UNSEEN, alpha=0.90,
        edgecolors="white", linewidths=0.6, zorder=4,
        label=f"Unseen: Imazapyr (n={len(unseen_df)})",
    )

    m_all = compute_metrics(df["Affinity"], df["Prediction"])
    m_seen = compute_metrics(seen_df["Affinity"], seen_df["Prediction"])
    m_unseen = compute_metrics(unseen_df["Affinity"], unseen_df["Prediction"])
    lines = [
        f"Overall (n={m_all['n']}): RMSE={m_all['rmse']:.3f}, MAE={m_all['mae']:.3f}, R²={m_all['r2']:.3f}",
        f"  Pearson r={m_all['pearson_r']:.3f}, Spearman ρ={m_all['spearman_r']:.3f}, CI={m_all['ci']:.3f}",
        f"Seen (n={m_seen['n']}): RMSE={m_seen['rmse']:.3f}, r={m_seen['pearson_r']:.3f}",
        f"Unseen (n={m_unseen['n']}): RMSE={m_unseen['rmse']:.3f}",
    ]
    _format_parity_axes(ax, lo, hi, title, panel_letter)
    _add_stats_box(ax, lines)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)


def make_figure(
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    ind_csv: Path,
    suptitle: str,
    out_prefix: Path,
) -> None:
    _configure_matplotlib()
    df_tr = pd.read_csv(train_csv, low_memory=False)
    df_va = pd.read_csv(val_csv, low_memory=False)
    df_te = pd.read_csv(test_csv, low_memory=False)
    df_in = pd.read_csv(ind_csv, low_memory=False)

    fig = plt.figure(figsize=(11.2, 10.2), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.24, top=0.91, bottom=0.07, left=0.08, right=0.97)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_split_panel(ax_a, df_tr, "训练集 Train（Eval 模式）", "A")
    plot_split_panel(ax_b, df_va, "验证集 Validation", "B")
    plot_split_panel(ax_c, df_te, "内部测试集 Test", "C")
    plot_ind35_panel(ax_d, df_in, df_tr, "独立外部测试集 Independent35（全双/三突变）", "D")

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.968)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train_pred", type=Path, required=True)
    p.add_argument("--val_pred", type=Path, required=True)
    p.add_argument("--test_pred", type=Path, required=True)
    p.add_argument("--ind_pred", type=Path, required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--out_prefix", type=Path, required=True)
    args = p.parse_args()
    make_figure(args.train_pred, args.val_pred, args.test_pred, args.ind_pred, args.title, args.out_prefix)


if __name__ == "__main__":
    main()
