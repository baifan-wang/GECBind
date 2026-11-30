#!/usr/bin/env python
"""Generate v4 publication-grade figures:
1. fig3_ahas_ablation_v4.png/.pdf: Clean architectural ablation on AHAS pKi
   (replacing legacy troubleshooting/non-AHAS narrative per user review).
2. fig5_cross_species_blind_v4.png/.pdf: Strict zero-species-overlap cross-kingdom
   and field weed/crop AHAS blind evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_GREY = "#6C757D"
C_DARK = "#222222"

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
BLIND_DIR = RUNS / "cross_species_blind"
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax, label, x=-0.16, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="top", ha="left", color=C_DARK)


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=6.9):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.9, c=C_DARK)
    ax.text((x1 + x2) / 2, y + h + h * 0.16, text, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color=C_DARK)


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf")


# =============================================================================
# FIGURE 3 (v4): Clean Architectural Ablation on Internal AHAS pKi
# =============================================================================
def make_fig3_ablation_v4():
    p2c_df = pd.read_csv(RUNS / "p2c_nonahas_per_seed.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45))
    plt.subplots_adjust(wspace=0.50)

    # Panel A: Representation & fusion ablation (seed 20261112)
    axA = axes[0]
    steps = [
        "Standard\nFusion",
        "Balanced\nFull-Seq",
        "Pocket\n8 Å",
        "+ Clustered\n$\\Delta$-ESM",
        "+ Hinge\nMSE",
    ]
    exact_rmse = [1.2612, 1.1232, 1.0214, 0.8715, 0.8606]
    exact_r2 = [0.0450, 0.2426, 0.3737, 0.5440, 0.5554]
    x = np.arange(len(steps))
    l1 = axA.plot(x, exact_rmse, "-o", color=C_VERM, lw=1.8, ms=5.4, label="Exact RMSE ($\\downarrow$)")
    axA.set_ylabel("Exact Test RMSE (p$K_i$)", color=C_VERM)
    axA.tick_params(axis="y", labelcolor=C_VERM)
    axA.set_ylim(0.75, 1.38)
    axA2 = axA.twinx()
    l2 = axA2.plot(x, exact_r2, "--s", color=C_BLUE, lw=1.7, ms=4.8, label="Exact $R^2$ ($\\uparrow$)")
    axA2.set_ylabel("Exact Test $R^2$", color=C_BLUE, labelpad=4)
    axA2.tick_params(axis="y", labelcolor=C_BLUE)
    axA2.set_ylim(-0.02, 0.68)
    axA.spines["top"].set_visible(False)
    axA2.spines["top"].set_visible(False)
    axA.set_xticks(x)
    axA.set_xticklabels(steps, fontsize=6.6)
    axA.set_title("Component Ablation Trajectory", pad=8)
    lines = l1 + l2
    axA.legend(lines, [l.get_label() for l in lines], frameon=False, loc="lower left", fontsize=6.6)
    add_panel_label(axA, "A", x=-0.22, y=1.12)

    # Panel B: Outer-LayerNorm linear probe & pocket-cutoff / censoring trade-off
    axB = axes[1]
    labels_b = [
        "Raw LM\n(Ridge)",
        "Fusion\nInput",
        "Outer-LN\nFusion",
        "Balanced\nFusion",
    ]
    vals_b = [0.556, 0.466, 0.352, 0.593]
    cols_b = [C_SKY, C_SKY, C_VERM, C_BLUE]
    bars = axB.bar(range(len(labels_b)), vals_b, color=cols_b, width=0.56, edgecolor=C_DARK, lw=0.6)
    for b, v in zip(bars, vals_b):
        axB.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axB.annotate("$-$24.5% signal\nacross outer LN", xy=(2, 0.385), xytext=(1.65, 0.60),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
                 fontsize=6.6, color=C_VERM, fontweight="bold", ha="center")
    axB.set_xticks(range(len(labels_b)))
    axB.set_xticklabels(labels_b, fontsize=6.9)
    axB.set_ylabel("Linearly Recoverable Test $R^2$")
    axB.set_ylim(0, 0.72)
    axB.set_title("Fusion Variance Preservation", pad=7)
    despine(axB)
    add_panel_label(axB, "B", x=-0.20, y=1.12)

    # Panel C: 5-seed paired internal AHAS comparison (clean, no non-AHAS or ind35)
    axC = axes[2]
    arms = [
        ("baseline_geometry", "Standard\nMultimodal", C_GREY),
        ("p2b_p1a_m05", "GECBind\n(66D, m=0.5)", C_BLUE),
        ("p2b_p1b_feat4_m0_clean", "GECBind\n(70D, m=0.0)", C_GREEN),
    ]
    means, stds, all_pts = [], [], []
    for key, _, _ in arms:
        vals = p2c_df[p2c_df["model"] == key].sort_values("seed")["test.exact.rmse"].values
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals, ddof=1)))
        all_pts.append(vals)
    xs = np.arange(len(arms))
    axC.bar(xs, means, yerr=stds, capsize=3.5, width=0.52, color=[a[2] for a in arms],
            alpha=0.86, edgecolor=C_DARK, lw=0.7, error_kw=dict(lw=1.0, ecolor=C_DARK))
    rng = np.random.default_rng(42)
    for i, pts in enumerate(all_pts):
        jit = rng.uniform(-0.08, 0.08, size=len(pts))
        axC.scatter(np.full(len(pts), i) + jit, pts, s=17, color=C_DARK, zorder=5, alpha=0.85)
    for i, m in enumerate(means):
        axC.text(i, m - 0.11, f"{m:.2f}", ha="center", va="top", fontsize=7.4, fontweight="bold", color="white")
    add_sig_bracket(axC, 0, 1, 1.35, 0.025, "*** p=7.9e-4", fontsize=6.6)
    add_sig_bracket(axC, 0, 2, 1.47, 0.025, "*** p=5.7e-4", fontsize=6.6)
    axC.set_xticks(xs)
    axC.set_xticklabels([a[1] for a in arms], fontsize=7.0)
    axC.set_ylabel("5-Seed Internal Exact RMSE (p$K_i$)")
    axC.set_ylim(0.65, 1.62)
    axC.set_title("Internal AHAS Benchmark (5 Seeds)", pad=7)
    despine(axC)
    add_panel_label(axC, "C", x=-0.22, y=1.12)

    save_fig(fig, "fig3_ahas_ablation_v4")


# =============================================================================
# FIGURE 5 (v4): Strict Zero-Species-Overlap Cross-Species AHAS Blind Evaluation
# =============================================================================
def make_fig5_cross_species_v4():
    bs = json.loads((BLIND_DIR / "blind_summary.json").read_text(encoding="utf-8"))
    ps = pd.read_csv(BLIND_DIR / "per_seed_blind_metrics.csv")
    ms = pd.read_csv(BLIND_DIR / "primary_matched_shifts_21.csv")
    ki = pd.read_csv(BLIND_DIR / "primary_purified_Ki_26.csv")
    scr_pred = pd.read_csv(BLIND_DIR / "GECBind_70D_FromScratch" / "predictions_5seed.csv")
    scr_map = dict(zip(zip(scr_pred["Protein"], scr_pred["Ligand"]), scr_pred["pred_ens"]))
    ki["pred_scratch"] = [scr_map[(t, h)] for t, h in zip(ki["target_id"], ki["herbicide_id"])]

    fig = plt.figure(figsize=(9.2, 6.8))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.33)

    # Panel A: Matched field weed & crop mutational resistance shifts (21 pairs)
    axA = fig.add_subplot(gs[0, 0])
    sp_style = {
        "Lolium rigidum": (C_BLUE, "o", "L. rigidum (P197S/L)"),
        "Cyperus difformis": (C_GREEN, "s", "C. difformis (D376E)"),
        "Raphanus raphanistrum": (C_VERM, "<", "R. raphanistrum (A122Y, cens.)"),
        "Oryza sativa": (C_PURPLE, "D", "O. sativa (W574L+S653I)"),
        "Triticum aestivum": (C_ORANGE, "^", "T. aestivum (S653N)"),
        "Echinochloa crus-galli": (C_GREY, "P", "E. crus-galli (P197H)"),
    }
    axA.axhline(0, color="#BBBBBB", lw=0.8, ls=":")
    axA.axvline(0, color="#BBBBBB", lw=0.8, ls=":")
    axA.axvline(-1.0, color=C_VERM, lw=0.8, ls="--", alpha=0.55)
    axA.plot([-4.5, 1.3], [-4.5, 1.3], "--", color="#AAAAAA", lw=0.9)

    for sp, (col, mk, lbl) in sp_style.items():
        sub = ms[ms["species"] == sp]
        if sub.empty:
            continue
        is_cens = sub["is_censored_mut"].values == 1
        if np.any(~is_cens):
            s_ex = sub[~is_cens]
            axA.scatter(s_ex["delta_exp"], s_ex["delta_pred_ens"], c=col, marker=mk,
                        s=42, edgecolor=C_DARK, lw=0.55, label=lbl, zorder=5)
        if np.any(is_cens):
            s_c = sub[is_cens]
            axA.scatter(s_c["delta_exp"], s_c["delta_pred_ens"], facecolors="none", edgecolors=col,
                        marker=mk, s=48, lw=1.25, label=lbl, zorder=5)

    # Annotate key biological cases cleanly with zero overlap
    axA.annotate("L. rigidum P197S", xy=(-1.72, -1.57), xytext=(-1.45, -2.38),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75), fontsize=6.3, color=C_BLUE)
    axA.annotate("T. aestivum S653N\n(IMI compressed)", xy=(-1.92, -0.02), xytext=(-4.25, 0.22),
                 arrowprops=dict(arrowstyle="->", color="#B36B00", lw=0.75), fontsize=6.2, color="#B36B00")
    axA.annotate("E. crus-galli P197H\n(hypersensitive)", xy=(1.00, -1.13), xytext=(-0.60, -1.85),
                 arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.75), fontsize=6.1, color=C_GREY)
    axA.text(-1.06, 0.98, "RF $\\geq$ 10", fontsize=6.3, color=C_VERM, ha="right", fontweight="bold")
    axA.text(0.03, 0.97, "AUROC (RF $\\geq$ 10) = 0.833\nDir. acc. ($|\\Delta|\\geq 0.5$) = 90.0%",
             transform=axA.transAxes, fontsize=6.6, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7FAFD", ec="#B8CDE0", lw=0.7))
    axA.set_xlim(-4.5, 1.45)
    axA.set_ylim(-2.68, 1.25)
    axA.set_xlabel("Experimental $\\Delta$pI$_{50}$ (Mutant $-$ WT)")
    axA.set_ylabel("Frozen GECBind (70D, Docking) $\\Delta$p$K_i$")
    axA.set_title("Field Weed & Crop Mutational Shifts (n = 21)", pad=7)
    axA.legend(frameon=False, loc="lower left", fontsize=5.9, ncol=1, handletextpad=0.3, borderpad=0.15)
    despine(axA)
    add_panel_label(axA, "A", x=-0.16, y=1.09)

    # Panel B: Cross-species discrimination AUROC across 3 blind tasks (5-seed bars + ensemble diamonds)
    axB = fig.add_subplot(gs[0, 1])
    model_specs = [
        ("GECBind_70D_Docking", "70D Docking", C_BLUE),
        ("GECBind_66D_Docking_m05", "66D Docking (m=0.5)", C_SKY),
        ("GECBind_70D_BindingNet", "70D BindingNet", C_VERM),
        ("GECBind_70D_FromScratch", "70D Scratch", C_GREEN),
        ("GECBind_IC50_1280D_Docking", "IC50 1280D (no $\\Delta$-ESM)", C_GREY),
    ]
    tasks = [
        ("Weed+Crop Shift\n(RF $\\geq$ 10, n=21)", "matched_shifts_5seed", "auroc_RF10", "matched_shifts_21_ens_auroc_RF10"),
        ("In Vivo Plant\nTarget (n=21)", "level2_plant_target_unseen_5seed", None, "level2_plant_target_unseen_auroc"),
        ("In Vivo Microbial\nMIC (n=23)", "level2_microbial_unseen_5seed", None, "level2_microbial_unseen_auroc"),
    ]
    x_g = np.arange(len(tasks))
    w = 0.155
    for mi, (mkey, mlbl, mcol) in enumerate(model_specs):
        means, sds, enss = [], [], []
        for _, k5, subk, kens in tasks:
            if subk is not None:
                means.append(bs[mkey][k5][subk]["mean"])
                sds.append(bs[mkey][k5][subk]["sd"])
            else:
                means.append(bs[mkey][k5]["mean"])
                sds.append(bs[mkey][k5]["sd"])
            enss.append(bs[mkey][kens])
        offs = x_g + (mi - 2) * w
        axB.bar(offs, means, yerr=sds, width=w * 0.90, color=mcol, alpha=0.86,
                edgecolor=C_DARK, lw=0.55, capsize=2.0, error_kw=dict(lw=0.75), label=mlbl)
        axB.scatter(offs, enss, marker="D", s=16, color="white", edgecolor=C_DARK, lw=0.7, zorder=6)

    # Significance bracket on Task 0: 70D Docking vs 70D BindingNet (p=0.049)
    add_sig_bracket(axB, 0 - 2 * w, 0 + 0 * w, 0.875, 0.018, "* p=0.049", fontsize=6.5)
    axB.axhline(0.5, color="#999999", ls=":", lw=0.8)
    axB.set_xticks(x_g)
    axB.set_xticklabels([t[0] for t in tasks], fontsize=7.0)
    axB.set_ylabel("Blind Discrimination AUROC ($\\uparrow$)")
    axB.set_ylim(0.45, 1.15)
    axB.set_title("Zero-Species-Overlap AUROC (5 Seeds & Ens.)", pad=7)
    axB.legend(frameon=False, loc="upper center", fontsize=6.0, ncol=2, columnspacing=0.75, handletextpad=0.35)
    despine(axB)
    add_panel_label(axB, "B", x=-0.16, y=1.09)

    # Panel C: Necessity of Δ-ESM-2 & Docking init on Wheat S653N ranking and Radish A122Y censored shifts
    axC = fig.add_subplot(gs[1, 0])
    m_c = [
        ("GECBind_70D_Docking", "70D\nDocking", C_BLUE),
        ("GECBind_66D_Docking_m05", "66D\nDocking", C_SKY),
        ("GECBind_70D_BindingNet", "70D\nBindingNet", C_VERM),
        ("GECBind_70D_FromScratch", "70D\nScratch", C_GREEN),
        ("GECBind_IC50_1280D_Docking", "IC50 1280D\n(no $\\Delta$)", C_GREY),
    ]
    xc = np.arange(len(m_c))
    rad_shift = [bs[k]["matched_shifts_6cens_mean_delta_pred"] for k, _, _ in m_c]
    w_r = [bs[k]["Wheat_S653N_7_ens"]["r"] for k, _, _ in m_c]

    b1 = axC.bar(xc - 0.19, [-v for v in rad_shift], width=0.35, color=[c for _, _, c in m_c],
                 alpha=0.88, edgecolor=C_DARK, lw=0.6, label="R. raphanistrum A122Y $-\\overline{\\Delta pK_i}$ (6 cens.)")
    for bar, v in zip(b1, rad_shift):
        axC.text(bar.get_x() + bar.get_width() / 2, -v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    axC.set_ylabel("Mean Censored Resistance Drop ($-\\Delta$p$K_i$)", color=C_DARK)
    axC.set_ylim(0, 2.75)
    axC2 = axC.twinx()
    l_wr = axC2.plot(xc + 0.19, w_r, "o-", color=C_PURPLE, lw=1.6, ms=5.5, markeredgecolor=C_DARK,
                     label="Wheat S653N 7-drug Pearson $r$ ($\\uparrow$)")
    for xi, rv in zip(xc + 0.19, w_r):
        axC2.text(xi, rv + 0.04, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.4, color="#7A2E62", fontweight="bold")
    axC2.set_ylabel("Wheat S653N Multi-Family $r$", color="#7A2E62")
    axC2.tick_params(axis="y", labelcolor="#7A2E62")
    axC2.set_ylim(0, 1.18)
    axC.spines["top"].set_visible(False)
    axC2.spines["top"].set_visible(False)
    axC.set_xticks(xc)
    axC.set_xticklabels([lbl for _, lbl, _ in m_c], fontsize=6.8)
    axC.set_title("Censored Resistance Shift & Wheat Ranking", pad=7)
    # Unified non-overlapping legend
    h1, l1_txt = axC.get_legend_handles_labels()
    h2, l2_txt = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1_txt + l2_txt, loc="upper center", frameon=False, fontsize=6.1, ncol=1)
    add_panel_label(axC, "C", x=-0.16, y=1.09)

    # Panel D: Cross-kingdom distant fungal/bacterial purified Ki boundary (n=26)
    axD = fig.add_subplot(gs[1, 1])
    axD.plot([2.0, 9.5], [2.0, 9.5], "--", color="#888888", lw=0.9)
    axD.fill_between([2.0, 9.5], [1.0, 8.5], [3.0, 10.5], color="#EEEEEE", alpha=0.6, zorder=0)
    axD.scatter(ki["pActivity_exp"], ki["pred_ens"], c=C_BLUE, marker="o", s=34, alpha=0.88,
                edgecolor=C_DARK, lw=0.45,
                label=f"70D Docking (RMSE={bs['GECBind_70D_Docking']['purified_Ki_26_ens']['rmse']:.2f}, AUROC={bs['GECBind_70D_Docking']['purified_Ki_26_ens']['auroc_pKi6']:.2f})")
    axD.scatter(ki["pActivity_exp"], ki["pred_scratch"], c=C_GREEN, marker="^", s=34, alpha=0.82,
                edgecolor=C_DARK, lw=0.45,
                label=f"70D Scratch (RMSE={bs['GECBind_70D_FromScratch']['purified_Ki_26_ens']['rmse']:.2f}, AUROC={bs['GECBind_70D_FromScratch']['purified_Ki_26_ens']['auroc_pKi6']:.2f})")
    axD.annotate("Dynamic-range\ncompression\n(Metosulam, p$K_i$=9.1)", xy=(9.10, 5.14), xytext=(5.55, 3.15),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85), fontsize=6.3, color=C_BLUE)
    axD.set_xlim(2.0, 9.5)
    axD.set_ylim(2.0, 9.5)
    axD.set_xlabel("Experimental Purified Enzyme p$K_i$ (n = 26)")
    axD.set_ylabel("Frozen 5-Seed Ensemble Predicted p$K_i$")
    axD.set_title("Cross-Kingdom Fungal/Bacterial Boundary", pad=7)
    axD.legend(frameon=False, loc="upper left", fontsize=6.2)
    despine(axD)
    add_panel_label(axD, "D", x=-0.16, y=1.09)

    save_fig(fig, "fig5_cross_species_blind_v4")


if __name__ == "__main__":
    make_fig3_ablation_v4()
    make_fig5_cross_species_v4()
