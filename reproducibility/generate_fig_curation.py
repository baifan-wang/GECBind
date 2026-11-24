from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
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

FIG_DIR = Path(r"D:\ml\gecbind_v2\manuscript\figures")
CORE_CSV = Path(r"D:\ml\2d-BindingNetv2\herbicide_affinity\processed\ml_affinity_dataset_v1\ml_affinity_core.csv")


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax, label, x=-0.18, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=C_DARK)


def main():
    df = pd.read_csv(CORE_CSV, low_memory=False)

    fig = plt.figure(figsize=(8.4, 6.2))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.34)

    # Panel A: Pre-deduplication multi-source counts (n = 24,960)
    axA = fig.add_subplot(gs[0, 0])
    sources = ["HTD\n(HPPD)", "Local AHAS\nKinetics", "BindingDB", "ChEMBL", "PubChem\nBioAssay"]
    counts = [1969, 2398, 6615, 6982, 6996]
    cols_a = [C_ORANGE, C_VERM, C_GREEN, C_BLUE, C_SKY]
    y_pos = np.arange(len(sources))
    bars = axA.barh(y_pos, counts, height=0.60, color=cols_a, alpha=0.88, edgecolor=C_DARK, lw=0.65)
    for b, c in zip(bars, counts):
        axA.text(c + 140, b.get_y() + b.get_height() / 2, f"{c:,}", va="center", ha="left",
                 fontsize=7.3, fontweight="bold", color=C_DARK)
    axA.set_yticks(y_pos)
    axA.set_yticklabels(sources, fontsize=7.4)
    axA.set_xlim(0, 8400)
    axA.set_xlabel("Input Records Before Deduplication (Total = 24,960)")
    axA.set_title("Multi-Source Data Collection", pad=6)
    despine(axA)
    add_panel_label(axA, "A", x=-0.24, y=1.10)

    # Panel B: Two-stage cleaning & deduplication funnel + modeled linkage
    axB = fig.add_subplot(gs[0, 1])
    stages = ["Raw\nInput", "Valid\nMut/SMILES", "Group\nRep.", "Master\nCorpus", "Modeled\npIC$_{50}$", "Modeled\nAHAS+Non"]
    vals_b = [24960, 24946, 13634, 13386, 10328, 2955]  # 2,448 AHAS + 507 non-AHAS = 2,955
    cols_b = [C_GREY, "#8E9AAF", C_SKY, C_BLUE, C_GREEN, C_VERM]
    xb = np.arange(len(stages))
    bars_b = axB.bar(xb, vals_b, width=0.58, color=cols_b, alpha=0.88, edgecolor=C_DARK, lw=0.65)
    notes_b = [
        "24,960",
        "24,946\n(-14)",
        "13,634\n(-11,312)",
        "13,386\n(-248)",
        "10,328\n(tr~8,267)",
        "2,402/2,413 int.\n+85 ext.+507 non",
    ]
    for b, ntxt in zip(bars_b, notes_b):
        h = b.get_height()
        axB.text(b.get_x() + b.get_width() / 2, h + 450, ntxt, ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=C_DARK, linespacing=1.08)
    axB.axvline(3.5, color="#888888", ls=":", lw=1.0)
    axB.text(4.5, 21500, "Modeled\nBranches", ha="center", va="center", fontsize=7.2,
             style="italic", color="#444444",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FAFBFD", ec="#CCCCCC"))
    axB.set_xticks(xb)
    axB.set_xticklabels(stages, fontsize=6.7)
    axB.set_ylabel("Number of Records")
    axB.set_ylim(0, 29500)
    axB.set_title("Curation Funnel & Modeled Dataset Linkage", pad=6)
    despine(axB)
    add_panel_label(axB, "B", x=-0.18, y=1.10)

    # Panel C: Master corpus (n = 13,386) target family x endpoint breakdown
    axC = fig.add_subplot(gs[1, 0])
    fams = [
        ("ACCase", 6817, 0, 5, 12),
        ("AHAS/ALS", 96, 2498, 0, 0),
        ("HPPD", 2068, 104, 1, 0),
        ("PDS", 609, 0, 0, 0),
        ("PPO", 246, 292, 0, 0),
        ("PSII-D1", 333, 0, 0, 0),
        ("GS", 110, 46, 0, 8),
        ("EPSPS", 81, 43, 17, 0),
    ]
    fams = fams[::-1]
    yf = np.arange(len(fams))
    ic50_v = np.array([f[1] for f in fams])
    ki_v = np.array([f[2] for f in fams])
    kd_v = np.array([f[3] for f in fams])
    ec50_v = np.array([f[4] for f in fams])
    axC.barh(yf, ic50_v, height=0.62, color=C_ORANGE, edgecolor="white", lw=0.4, label="IC$_{50}$ (10,360)")
    axC.barh(yf, ki_v, left=ic50_v, height=0.62, color=C_PURPLE, edgecolor="white", lw=0.4, label="$K_i$ (2,983)")
    axC.barh(yf, kd_v, left=ic50_v + ki_v, height=0.62, color=C_GREEN, edgecolor="white", lw=0.4, label="$K_d$ (23)")
    axC.barh(yf, ec50_v, left=ic50_v + ki_v + kd_v, height=0.62, color=C_BLUE, edgecolor="white", lw=0.4, label="EC$_{50}$ (20)")
    totals = ic50_v + ki_v + kd_v + ec50_v
    for i, tot in enumerate(totals):
        axC.text(tot + 110, yf[i], f"{tot:,}", va="center", ha="left", fontsize=6.9, color=C_DARK)
    axC.set_yticks(yf)
    axC.set_yticklabels([f[0] for f in fams], fontsize=7.4)
    axC.set_xlim(0, 7950)
    axC.set_xlabel("Curated Master Records (Total = 13,386)")
    axC.set_title("Target-Family & Assay Endpoint Composition", pad=6)
    axC.legend(frameon=False, loc="lower right", fontsize=6.9)
    despine(axC)
    add_panel_label(axC, "C", x=-0.24, y=1.10)

    # Panel D: Exact vs Left-Censored (<) pActivity distributions (ml_affinity_core.csv)
    axD = fig.add_subplot(gs[1, 1])
    bins = np.linspace(1.0, 10.5, 36)
    ic50_ex = df[(df["measurement_type"] == "IC50") & (df["p_activity_relation"] == "=")]["p_activity"].dropna()
    ki_ex = df[(df["measurement_type"] == "KI") & (df["p_activity_relation"] == "=")]["p_activity"].dropna()
    ki_ce = df[(df["measurement_type"] == "KI") & (df["p_activity_relation"] == "<")]["p_activity_bound"].dropna()
    ic50_ce = df[(df["measurement_type"] == "IC50") & (df["p_activity_relation"] == "<")]["p_activity_bound"].dropna()

    axD.hist(ic50_ex, bins=bins, density=True, histtype="step", lw=1.6, color=C_BLUE,
             label=f"IC$_{{50}}$ exact (=, n={len(ic50_ex):,})")
    axD.hist(ki_ex, bins=bins, density=True, histtype="step", lw=1.6, color=C_ORANGE,
             label=f"$K_i$ exact (=, n={len(ki_ex):,})")
    axD.hist(ki_ce, bins=bins, density=True, histtype="stepfilled", alpha=0.28, color=C_VERM,
             edgecolor=C_VERM, lw=1.1, label=f"$K_i$ censored (<, n={len(ki_ce):,})")
    axD.hist(ic50_ce, bins=bins, density=True, histtype="step", ls="--", lw=1.3, color=C_GREEN,
             label=f"IC$_{{50}}$ censored (<, n={len(ic50_ce):,})")

    axD.set_xlabel("pActivity ($-\\log_{10}$ M; Exact Value or $<$ Upper Bound)")
    axD.set_ylabel("Probability Density")
    axD.set_xlim(1.0, 10.5)
    axD.set_ylim(0.0, 1.62)
    axD.set_title("Exact vs. Censored Affinity Distributions", pad=6)
    axD.legend(frameon=False, loc="upper right", fontsize=6.5)
    despine(axD)
    add_panel_label(axD, "D", x=-0.18, y=1.10)

    fig.savefig(FIG_DIR / "fig1_data_curation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_data_curation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_data_curation.png / .pdf")


if __name__ == "__main__":
    main()
