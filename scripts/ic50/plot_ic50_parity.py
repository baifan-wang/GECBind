#!/usr/bin/env python3
"""Generate 300 DPI PNG and PDF parity & 5-seed comparison figures for IC50 fine-tuning."""
from __future__ import annotations

import json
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
    "legend.fontsize": 8.4,
    "figure.titlesize": 14.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "savefig.dpi": 300,
})

C_EXACT = "#1f77b4"
C_CENSOR = "#e6550d"
C_PLANT = "#2ca02c"
C_MUTANT = "#d62728"
C_MAMMAL = "#7f8c8d"
C_OTHER = "#9467bd"
C_FIT = "#111111"
C_DIAG = "#666666"
C_BAND = "#888888"


def _stats(y: np.ndarray, p: np.ndarray) -> dict:
    diff = p - y
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    r = float(pearsonr(y, p)[0]) if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0 else np.nan
    rho = float(spearmanr(y, p).statistic) if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0 else np.nan
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(diff ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return {"n": len(y), "rmse": rmse, "mae": mae, "r": r, "rho": rho, "r2": r2}


def _censor_stats(bound: np.ndarray, pred: np.ndarray) -> dict:
    viol = np.maximum(0.0, pred - bound)
    return {
        "n": len(bound),
        "sat": float(np.mean(pred <= bound)),
        "tol05": float(np.mean(pred <= bound + 0.5)),
        "mean_viol": float(np.mean(viol)),
    }


def _draw_canvas(ax: plt.Axes, lo: float = 0.3, hi: float = 10.4) -> None:
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(
        xs, np.clip(xs - 1.0, lo, hi), np.clip(xs + 1.0, lo, hi),
        color=C_BAND, alpha=0.10, zorder=1, label="±1.0 pIC50 误差带",
    )
    ax.plot(xs, xs, linestyle="--", color=C_DIAG, linewidth=1.3, zorder=2, label="理想线 y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.75, zorder=0)
    ax.set_xlabel("实验值 / 上界 Experimental pIC50 (或 '<' 上界)")
    ax.set_ylabel("预测值 Predicted pIC50")


def _draw_split_panel(ax: plt.Axes, df: pd.DataFrame, title: str) -> None:
    _draw_canvas(ax)
    rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
    is_cens = rel == "<"
    df_ex = df[~is_cens]
    df_ce = df[is_cens]

    pt_size = 14 if len(df) > 2000 else 24
    alpha_ex = 0.42 if len(df) > 2000 else 0.65

    y_ex = df_ex["pKi_value_or_bound"].to_numpy(dtype=float)
    p_ex = df_ex["Prediction"].to_numpy(dtype=float)
    ax.scatter(
        y_ex, p_ex, s=pt_size, c=C_EXACT, alpha=alpha_ex,
        edgecolors="white", linewidths=0.25, zorder=3,
        label=f"精确值 '=' (n={len(df_ex)})",
    )
    if len(df_ce) > 0:
        y_ce = df_ce["pKi_value_or_bound"].to_numpy(dtype=float)
        p_ce = df_ce["Prediction"].to_numpy(dtype=float)
        ax.scatter(
            y_ce, p_ce, s=pt_size + 6, c=C_CENSOR, marker="^", alpha=0.75,
            edgecolors="white", linewidths=0.3, zorder=4,
            label=f"左删失上界 '<' (n={len(df_ce)})",
        )

    slope, intercept = np.polyfit(y_ex, p_ex, 1)
    x_fit = np.array([y_ex.min(), y_ex.max()])
    ax.plot(
        x_fit, slope * x_fit + intercept, color=C_FIT, linewidth=1.5, zorder=5,
        label=f"Exact 拟合 (y={slope:.2f}x{intercept:+.2f})",
    )

    es = _stats(y_ex, p_ex)
    lines = [
        f"Exact '=' (n = {es['n']}):",
        f"  RMSE = {es['rmse']:.3f}   MAE = {es['mae']:.3f}",
        f"  Pearson r = {es['r']:.3f}   Spearman ρ = {es['rho']:.3f}",
        f"  R² = {es['r2']:.3f}",
    ]
    if len(df_ce) > 0:
        cs = _censor_stats(df_ce["pKi_value_or_bound"].to_numpy(dtype=float), df_ce["Prediction"].to_numpy(dtype=float))
        lines.append(f"Censored '<' (n = {cs['n']}, x = 上界):")
        lines.append(f"  ≤ bound: {cs['sat']*100:.1f}%  ≤ bound+0.5: {cs['tol05']*100:.1f}%  均违约: {cs['mean_viol']:.3f}")

    ax.text(
        0.035, 0.965, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
        fontsize=8.1, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor="#bbbbbb", alpha=0.93, linewidth=0.8),
        zorder=10,
    )
    ax.set_title(title, pad=8)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc",
        framealpha=0.93, borderpad=0.38, handletextpad=0.4, fontsize=8.0,
    )


def _draw_test_subgroup_panel(ax: plt.Axes, df_test: pd.DataFrame, title: str) -> None:
    _draw_canvas(ax)
    rel = df_test["pKi_relation"].fillna("=").astype(str).str.strip()
    ex = df_test[rel != "<"].copy()
    ex["is_mutant_b"] = ex["is_mutant"].astype(str).str.lower().isin(["true", "1"])

    is_mut = ex["is_mutant_b"]
    is_plant_wt = (~is_mut) & (ex["target_relevance"] == "plant_target")
    is_mam = (~is_mut) & (ex["target_relevance"] == "mammalian_homolog")
    is_other = (~is_mut) & (~is_plant_wt) & (~is_mam)

    specs = [
        (ex[is_mam], f"哺乳动物同源物 (n={is_mam.sum()})", C_MAMMAL, "o", 18, 0.42, 3),
        (ex[is_other], f"其他同源靶标 (n={is_other.sum()})", C_OTHER, "s", 22, 0.65, 4),
        (ex[is_plant_wt], f"植物野生型靶标 (n={is_plant_wt.sum()})", C_PLANT, "o", 26, 0.78, 5),
        (ex[is_mut], f"植物靶标突变体 Mutants (n={is_mut.sum()})", C_MUTANT, "D", 54, 0.95, 6),
    ]
    for sub, lbl, col, mk, sz, alp, zo in specs:
        ax.scatter(
            sub["pKi_value_or_bound"], sub["Prediction"],
            s=sz, c=col, marker=mk, alpha=alp, edgecolors="white", linewidths=0.35, zorder=zo, label=lbl,
        )

    pm = ex[is_plant_wt | is_mut]
    mam = ex[is_mam]
    mut = ex[is_mut]
    s_pm = _stats(pm["pKi_value_or_bound"].to_numpy(float), pm["Prediction"].to_numpy(float))
    s_mam = _stats(mam["pKi_value_or_bound"].to_numpy(float), mam["Prediction"].to_numpy(float))
    s_mut = _stats(mut["pKi_value_or_bound"].to_numpy(float), mut["Prediction"].to_numpy(float))

    stats_text = (
        f"Test Exact 关键亚组表现:\n"
        f"  植物+突变体 (n={s_pm['n']}): RMSE={s_pm['rmse']:.3f}, r={s_pm['r']:.3f}, R²={s_pm['r2']:.3f}\n"
        f"  哺乳动物同源 (n={s_mam['n']}): RMSE={s_mam['rmse']:.3f}, r={s_mam['r']:.3f}, R²={s_mam['r2']:.3f}\n"
        f"  纯突变体 Mutants (n={s_mut['n']}): RMSE={s_mut['rmse']:.3f}, r={s_mut['r']:.3f}"
    )
    ax.text(
        0.035, 0.965, stats_text, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.1, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor="#bbbbbb", alpha=0.93, linewidth=0.8),
        zorder=10,
    )
    ax.set_title(title, pad=8)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc",
        framealpha=0.93, borderpad=0.38, handletextpad=0.4, fontsize=8.0,
    )


def make_b1_parity_figure(seed: int = 20261115) -> None:
    rep = ROOT / "runs" / "ic50_track_b" / "B1_pocket1280_censor_m0" / f"seed_{seed}" / "reports"
    df_tr = pd.read_csv(rep / "train_predictions.csv", low_memory=False)
    df_va = pd.read_csv(rep / "val_predictions.csv", low_memory=False)
    df_te = pd.read_csv(rep / "test_predictions.csv", low_memory=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92, wspace=0.22, hspace=0.24)
    _draw_split_panel(axes[0, 0], df_tr, f"(A) 训练集 Train (n = {len(df_tr)})")
    _draw_split_panel(axes[0, 1], df_va, f"(B) 验证集 Validation (n = {len(df_va)}, 0 组件泄漏)")
    _draw_split_panel(axes[1, 0], df_te, f"(C) 测试集 Test (n = {len(df_te)}, 0 组件泄漏)")
    _draw_test_subgroup_panel(axes[1, 1], df_te, "(D) 测试集精确值关键亚组细分 (植物/突变体/哺乳动物)")

    fig.suptitle(f"IC50 微调最优均衡模型 B1 (Pocket ESM-2 1280 + 截尾铰链损失 m=0, 中位 seed {seed})", y=0.968)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"ic50_b1_seed{seed}_parity.{ext}", dpi=300)
    plt.close(fig)


def make_five_seed_comparison_figure() -> None:
    summary = json.load(open(ROOT / "runs" / "ic50_track_b" / "track_b_five_seed_summary.json", encoding="utf-8"))
    per_seed = pd.read_csv(ROOT / "runs" / "ic50_track_b" / "track_b_per_seed.csv")

    cfgs = [
        ("B0_legacy_pseudo", "B0 旧伪标签基线", "#7f8c8d"),
        ("B1_pocket1280_censor_m0", "B1 Pocket1280 + 截尾m=0", "#1f77b4"),
        ("B2_delta2560_censor_m0", "B2 Delta2560 + 截尾m=0", "#2ca02c"),
        ("B3_pocket1280_exact", "B3 Pocket1280 纯精确", "#ff7f0e"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.19, top=0.86, wspace=0.22)

    slices = [
        ("test.exact.rmse", "全部 Exact\n(n≈970)"),
        ("test.exact_plant_and_mutants.rmse", "植物+突变体\n(n≈240)"),
        ("test.exact_mammalian_homologs.rmse", "哺乳动物同源\n(n≈680)"),
        ("test.exact_mutants.rmse", "纯突变体\n(n=7)"),
    ]
    x = np.arange(len(slices))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    rng = np.random.default_rng(42)

    for idx, (cfg_key, cfg_lbl, col) in enumerate(cfgs):
        means = [summary["mean_std"][cfg_key][k]["mean"] for k, _ in slices]
        stds = [summary["mean_std"][cfg_key][k]["std"] for k, _ in slices]
        bars = ax1.bar(x + offsets[idx], means, width=w, yerr=stds, capsize=3, color=col, alpha=0.85, label=cfg_lbl, zorder=3)
        sub_df = per_seed[per_seed["config"] == cfg_key]
        for j, (k, _) in enumerate(slices):
            vals = sub_df[k].to_numpy(dtype=float)
            jx = x[j] + offsets[idx] + rng.uniform(-0.03, 0.03, size=len(vals))
            ax1.scatter(jx, vals, s=16, c="#111111", alpha=0.65, zorder=4)
            y_txt = max(means[j] + stds[j], float(np.max(vals))) + 0.035
            ax1.text(x[j] + offsets[idx], y_txt, f"{means[j]:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in slices])
    ax1.set_ylabel("测试集精确值 RMSE (越低越好)")
    ax1.set_ylim(0.0, 1.88)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color="#cccccc", zorder=0)
    ax1.set_title("(A) 5-seed 主测试集与关键亚组 RMSE 对比 (含单 seed 散点)", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2)

    fams = [
        ("accase", "ACCase"),
        ("hppd", "HPPD"),
        ("pds", "PDS"),
        ("psii_d1", "PSII-D1"),
        ("ppo", "PPO"),
        ("glutamine_synthetase", "GS"),
        ("als_ahas", "ALS/AHAS"),
        ("epsps", "EPSPS"),
    ]
    xf = np.arange(len(fams))
    for idx, (cfg_key, cfg_lbl, col) in enumerate(cfgs):
        means = [summary["mean_std"][cfg_key][f"test.exact_by_family.{fk}.rmse"]["mean"] for fk, _ in fams]
        stds = [summary["mean_std"][cfg_key][f"test.exact_by_family.{fk}.rmse"]["std"] for fk, _ in fams]
        ax2.bar(xf + offsets[idx], means, width=w, yerr=stds, capsize=2.5, color=col, alpha=0.85, label=cfg_lbl, zorder=3)

    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl for _, lbl in fams], rotation=22, ha="right")
    ax2.set_ylabel("测试集精确值 RMSE (越低越好)")
    ax2.set_ylim(0.0, 1.90)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color="#cccccc", zorder=0)
    ax2.set_title("(B) 8 个靶标蛋白家族 5-seed Test RMSE 对比", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2)

    fig.suptitle("IC50 5-seed 独立重复实验对比 (B0 旧基线 vs B1/B2/B3 新方案, mean ± std)", y=0.965)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"ic50_5seed_comparison.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    make_b1_parity_figure(20261115)
    make_five_seed_comparison_figure()
    print("Generated parity & 5-seed comparison figures in", OUT_DIR)


if __name__ == "__main__":
    main()
