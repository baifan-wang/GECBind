#!/usr/bin/env python3
"""p3a（docking 初始化）五 seed 集成：只在固定评估集 ind35 与 exp2_68_no_imz 上做。

test/val 每个 seed 是不同随机划分，行不对应，不能逐行平均，因此不参与集成。
产出：
  runs/p3a_docking_selection/ensemble_fixed_evalsets.md / .csv
  runs/p3a_docking_selection/ensemble_predictions/{ind35,exp2_68_no_imz}.csv
  reports/figures/p3a_docking_ensemble_parity.png / .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_parity_exp2_85 import C_DIAG, C_EXACT, C_PSEUDO, C_BAND, OUT_DIR

ROOT = Path(r"d:\ml\gecbind_v2")
RUNS = ROOT / "runs" / "p3a_docking_selection"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

DATASETS = {
    "ind35": {"title": "independent35 (double/triple mutants)", "censor_col": "is_censored"},
    "exp2_68_no_imz": {"title": "Exp2-68 (imazapyr excluded)", "censor_col": "pKi_relation"},
}


def load(seed: int, dataset: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / f"seed_{seed}" / "reports" / "val_rmse" / f"{dataset}_predictions.csv")


def censored_mask(df: pd.DataFrame, spec: dict) -> np.ndarray:
    col = spec["censor_col"]
    if col == "pKi_relation" and col in df.columns:
        return df[col].fillna("=").astype(str).str.strip().eq("<").to_numpy()
    if col in df.columns:
        return df[col].astype(str).str.lower().isin({"true", "1", "1.0", "yes", "y"}).to_numpy()
    return np.zeros(len(df), dtype=bool)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    d = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    slope, intercept = np.polyfit(y, p, 1)
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "mae": float(np.mean(np.abs(d))),
        "pearson": float(np.corrcoef(y, p)[0, 1]),
        "spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
        "r2": float(1 - np.sum(d ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "bias": float(np.mean(d)),
        "slope": float(slope),
    }


def check_alignment(frames: list[pd.DataFrame]) -> None:
    first = frames[0]
    for other in frames[1:]:
        if len(other) != len(first):
            raise ValueError("row count differs across seeds")
        if not np.allclose(first["Affinity"].to_numpy(float), other["Affinity"].to_numpy(float)):
            raise ValueError("Affinity column differs across seeds: rows are not aligned")
        if "ml_sample_id" in first.columns and "ml_sample_id" in other.columns:
            if (first["ml_sample_id"].astype(str).to_numpy()
                    != other["ml_sample_id"].astype(str).to_numpy()).any():
                raise ValueError("ml_sample_id differs across seeds: rows are not aligned")


def draw_panel(ax, frames, ensemble: pd.DataFrame, censor: np.ndarray, spec, lo, hi):
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(xs, np.clip(xs - 1.0, lo, hi), np.clip(xs + 1.0, lo, hi),
                    color=C_BAND, alpha=0.10, zorder=1, label="±1.0 pKi")
    ax.plot(xs, xs, linestyle="--", color=C_DIAG, linewidth=1.2, zorder=2, label="y = x")

    for index, frame in enumerate(frames):
        ax.scatter(frame["Affinity"], frame["Prediction"], s=13, color="#b0b0b0",
                   alpha=0.55, linewidth=0, zorder=3,
                   label="single seed (5 seeds)" if index == 0 else "_nolegend_")

    y = ensemble["Affinity"].to_numpy(float)
    p = ensemble["Prediction"].to_numpy(float)
    ax.scatter(y[~censor], p[~censor], s=34, color=C_EXACT, alpha=0.92,
               edgecolor="white", linewidth=0.5, zorder=4, label="ensemble (exact)")
    if censor.any():
        ax.scatter(y[censor], p[censor], s=40, color=C_PSEUDO, alpha=0.95, marker="^",
                   edgecolor="white", linewidth=0.5, zorder=5, label="ensemble (censored)")

    m = metrics(y, p)
    per_seed_rmse = [metrics(f["Affinity"].to_numpy(float), f["Prediction"].to_numpy(float))["rmse"]
                     for f in frames]
    ax.text(0.03, 0.97,
            f"ensemble n = {m['n']}\nRMSE = {m['rmse']:.3f}\nMAE = {m['mae']:.3f}\n"
            f"r = {m['pearson']:.3f}\nρ = {m['spearman']:.3f}\nR² = {m['r2']:.3f}\n"
            f"single-seed RMSE\n  {np.mean(per_seed_rmse):.3f} ± {np.std(per_seed_rmse):.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85,
                      edgecolor="#cccccc"))

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.75, zorder=0)
    ax.set_xlabel("Experimental pKi")
    ax.set_ylabel("Predicted pKi")
    ax.set_title(spec["title"], fontsize=11.5)


def main() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 10.5,
        "axes.titlesize": 12.0, "axes.titleweight": "bold", "axes.labelsize": 11.0,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    })

    out_dir = RUNS / "ensemble_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    ensembles = {}
    censors = {}
    frames_by_ds = {}

    for dataset, spec in DATASETS.items():
        frames = [load(seed, dataset) for seed in SEEDS]
        check_alignment(frames)
        censor = censored_mask(frames[0], spec)
        pred_matrix = np.stack([f["Prediction"].to_numpy(float) for f in frames])
        ensemble = frames[0][["Affinity"]].copy()
        for col in ("ml_sample_id", "variant_as_source", "Ligand", "pKi_relation", "is_censored"):
            if col in frames[0].columns:
                ensemble[col] = frames[0][col]
        ensemble["Prediction"] = pred_matrix.mean(axis=0)
        ensemble["Prediction_std"] = pred_matrix.std(axis=0)
        ensemble.to_csv(out_dir / f"{dataset}.csv", index=False, encoding="utf-8-sig")

        y = ensemble["Affinity"].to_numpy(float)
        p = ensemble["Prediction"].to_numpy(float)
        ens = metrics(y, p)
        per_seed = [metrics(f["Affinity"].to_numpy(float), f["Prediction"].to_numpy(float))
                    for f in frames]
        rows.append({
            "dataset": dataset,
            "arm": "single-seed mean (n=5)",
            "n": per_seed[0]["n"],
            **{k: float(np.mean([m[k] for m in per_seed])) for k in ens if k != "n"},
            "rmse_std": float(np.std([m["rmse"] for m in per_seed])),
        })
        rows.append({"dataset": dataset, "arm": "5-seed ensemble", **ens, "rmse_std": float("nan")})

        ensembles[dataset] = ensemble
        censors[dataset] = censor
        frames_by_ds[dataset] = frames
        print(f"[{dataset}] single-seed RMSE {rows[-2]['rmse']:.4f} -> ensemble {ens['rmse']:.4f} "
              f"(r {rows[-2]['pearson']:.4f} -> {ens['pearson']:.4f})")

    table = pd.DataFrame(rows)
    table.to_csv(RUNS / "ensemble_fixed_evalsets.csv", index=False, encoding="utf-8-sig")

    cols = ["dataset", "arm", "n", "rmse", "rmse_std", "mae", "pearson", "spearman", "r2", "bias", "slope"]
    lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for _, r in table.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "arm" or c == "dataset":
                cells.append(str(v))
            elif c == "n":
                cells.append("—" if pd.isna(v) else str(int(v)))
            elif isinstance(v, float) and np.isnan(v):
                cells.append("—")
            else:
                cells.append(f"{float(v):.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (RUNS / "ensemble_fixed_evalsets.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)

    # 图
    all_y = np.concatenate([e["Affinity"].to_numpy(float) for e in ensembles.values()])
    lo = float(np.floor(all_y.min() - 0.3))
    hi = float(np.ceil(all_y.max() + 0.3))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4))
    for ax, (dataset, spec) in zip(axes, DATASETS.items()):
        draw_panel(ax, frames_by_ds[dataset], ensembles[dataset], censors[dataset], spec, lo, hi)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Docking-initialized fine-tune · 5-seed ensemble vs single seed",
                 y=0.98, fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "p3a_docking_ensemble_parity"
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {stem}.png / .pdf")
    print(f"wrote {RUNS / 'ensemble_fixed_evalsets.md'}")


if __name__ == "__main__":
    main()
