#!/usr/bin/env python
"""Generate publication-grade English Figure 6 for JAFC Manuscript v4:
Cross-Kingdom AHAS Targetome Selectivity Profiling (65 Targets x 27 Commercial Herbicides).
Layout:
  - Panel A (top, full width): 65 x 27 selectivity heatmap grouped by 6 biological tiers
    and 5 contiguous HRAC Group 2 herbicide families, with Level-1 experimental overlay,
    27-herbicide mean ΔpKi bar chart vs. A. thaliana WT, and colorbar.
  - Panel B (bottom left): 6-tier predicted pKi distributions across all 27 herbicides.
  - Panel C (bottom right): Key molecular selectivity switches across 10 representative
    targets and 4 commercial herbicides (SU, PTB, TP).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "targetome_65x27"
ATLAS_DIR = ROOT / "runs" / "targetome_65x27_atlas" if (ROOT / "runs" / "targetome_65x27_atlas").exists() else ROOT / "data" / "targetome_65x27" / "matrices"
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TIER_ORDER = ["Weed_WT", "Weed_Res", "Crop_WT", "Crop_Res", "Fungi", "Bacteria"]
TIER_META = {
    "Weed_WT": ("Weed WT", "Weed WT\n(n=12)", "#2E8B57"),
    "Weed_Res": ("Weed Res", "Weed Res\n(n=8)", "#D55E00"),
    "Crop_WT": ("Crop WT", "Crop WT\n(n=16)", "#0072B2"),
    "Crop_Res": ("Crop Res", "Crop Res\n(n=5)", "#E69F00"),
    "Fungi": ("Fungi", "Fungi\n(n=5)", "#7B3F9E"),
    "Bacteria": ("Bacteria", "Bacteria\n(n=19)", "#5C6B73"),
}
FAM_ORDER = ["SU", "TP", "PTB", "SCT", "IMI"]
FAM_COLORS = {
    "SU": "#0B4F6C",
    "TP": "#1B998B",
    "PTB": "#E07A5F",
    "SCT": "#8F2D56",
    "IMI": "#C57B00",
}

TARGET_EN_LABELS = {
    "TGT_W01": "A. thaliana WT",
    "TGT_W02": "A. fatua WT",
    "TGT_W03": "H. annuus WT",
    "TGT_W04": "Xanthium sp. WT",
    "TGT_W05": "C. album WT",
    "TGT_W06": "A. retroflexus WT",
    "TGT_W07": "C. difformis WT",
    "TGT_W08": "E. crus-galli WT",
    "TGT_W09": "L. rigidum WT",
    "TGT_W10": "R. raphanistrum WT",
    "TGT_W11": "M. truncatula WT",
    "TGT_W12": "S. asper WT",
    "TGT_WR1": "R. raphanistrum A122Y",
    "TGT_WR2": "L. rigidum P197S",
    "TGT_WR3": "L. rigidum P197L",
    "TGT_WR4": "H. annuus P197L",
    "TGT_WR5": "E. crus-galli P197H",
    "TGT_WR6": "C. difformis D376E",
    "TGT_WR7": "A. tuberculatus W574L",
    "TGT_WR8": "E. heterophylla S653N",
    "TGT_C01": "O. sativa OsALS1 WT",
    "TGT_C02": "T. aestivum TaALS WT",
    "TGT_C03": "H. vulgare HvALS WT",
    "TGT_C04": "Z. mays ZmALS1 WT",
    "TGT_C05": "G. max GmALS1 WT",
    "TGT_C06": "B. napus BnALS1 WT",
    "TGT_C07": "B. napus BnALS3 WT",
    "TGT_C08": "B. napus BnALS2 WT",
    "TGT_C09": "N. tabacum NtALS1 WT",
    "TGT_C10": "N. tabacum NtALS2 WT",
    "TGT_C11": "G. hirsutum GhALS WT",
    "TGT_C12": "S. tuberosum StALS WT",
    "TGT_C13": "S. bicolor SbALS WT",
    "TGT_C14": "P. vulgaris PvALS WT",
    "TGT_C15": "P. sativum PsALS WT",
    "TGT_C16": "R. communis RcALS WT",
    "TGT_CR1": "T. aestivum S653N",
    "TGT_CR2": "O. sativa S653I",
    "TGT_CR3": "O. sativa W574L+S653I",
    "TGT_CR4": "G. max P180S [P197S]",
    "TGT_CR5": "A. thaliana P197F/G654D/G655S",
    "TGT_F01": "S. cerevisiae Ilv2",
    "TGT_F02": "C. albicans Ilv2",
    "TGT_F03": "S. pombe Ilv1",
    "TGT_F04": "C. neoformans Ilv2",
    "TGT_F05": "C. gattii Ilv2",
    "TGT_B01": "E. coli AHAS II (IlvG)",
    "TGT_B02": "E. coli AHAS I (IlvB)",
    "TGT_B03": "E. coli AHAS III (IlvI)",
    "TGT_B04": "S. typhimurium IlvI",
    "TGT_B05": "H. influenzae IlvI",
    "TGT_B06": "P. aeruginosa IlvB",
    "TGT_B07": "B. aphidicola (Ap) IlvI",
    "TGT_B08": "B. aphidicola (Sg) IlvI",
    "TGT_B09": "B. aphidicola (Bp) IlvI",
    "TGT_B10": "B. aphidicola (Sc) IlvI",
    "TGT_B11": "B. subtilis IlvB",
    "TGT_B12": "L. lactis IlvB",
    "TGT_B13": "C. glutamicum IlvB",
    "TGT_B14": "M. tuberculosis IlvB1",
    "TGT_B15": "M. bovis IlvB1",
    "TGT_B16": "M. leprae IlvB",
    "TGT_B17": "M. avium IlvB",
    "TGT_B18": "B. subtilis AlsS (catabolic)",
    "TGT_B19": "M. tuberculosis IlvG",
}

SHORT_HERB_EN = {
    "Chlorimuron-ethyl": "Chlorimuron-Et",
    "Cinosulfuron": "Cinosulfuron",
    "Nicosulfuron": "Nicosulfuron",
    "Sulfosulfuron": "Sulfosulfuron",
    "Metsulfuron-methyl": "Metsulfuron-Me",
    "Ethametsulfuron-methyl": "Ethametsulfuron-Me",
    "Pyrazosulfuron-ethyl": "Pyrazosulfuron-Et",
    "Chlorsulfuron": "Chlorsulfuron",
    "Ethoxysulfuron": "Ethoxysulfuron",
    "Sulfometuron-acid": "Sulfometuron-acid",
    "Tribenuron-methyl": "Tribenuron-Me",
    "Sulfometuron-methyl": "Sulfometuron-Me",
    "Amidosulfuron": "Amidosulfuron",
    "Bensulfuron-methyl": "Bensulfuron-Me",
    "Florasulam": "Florasulam",
    "Penoxsulam": "Penoxsulam",
    "Flumetsulam": "Flumetsulam",
    "Metosulam": "Metosulam",
    "Bispyribac-sodium": "Bispyribac-Na",
    "Pyrithiobac-sodium": "Pyrithiobac-Na",
    "Flucarbazone-sodium": "Flucarbazone-Na",
    "Propoxycarbazone-sodium": "Propoxycarbazone-Na",
    "Imazaquin": "Imazaquin",
    "Imazethapyr": "Imazethapyr",
    "Imazamox": "Imazamox",
    "Imazapic": "Imazapic",
    "Imazapyr": "Imazapyr",
}


def main():
    mat = pd.read_csv(ATLAS_DIR / "gecbind_targetome_65x27_pKi.csv")
    if "target_id" not in mat.columns:
        mat = mat.rename(columns={mat.columns[0]: "target_id"})
    dmat = pd.read_csv(ATLAS_DIR / "gecbind_targetome_65x27_delta_vs_AtWT.csv")
    if "target_id" not in dmat.columns:
        dmat = dmat.rename(columns={dmat.columns[0]: "target_id"})
    herbs = pd.read_csv(DATA_ROOT / "manifests" / "herbicide_catalog_27.csv")
    v1 = pd.read_csv(DATA_ROOT / "validation" / "validation_level1_enzymatic.csv")

    # Sort herbicides strictly into 5 contiguous families, descending WT plant mean pKi inside each family
    wt_plant = mat[mat["tier"].isin(["Weed_WT", "Crop_WT"])]
    herbs = herbs.copy()
    herbs["fam_rank"] = herbs["chem_family"].map({f: i for i, f in enumerate(FAM_ORDER)})
    herbs["wt_mean"] = [float(wt_plant[en].astype(float).mean()) for en in herbs["name_en"]]
    herbs = herbs.sort_values(["fam_rank", "wt_mean"], ascending=[True, False]).reset_index(drop=True)

    herb_cols = herbs["name_en"].tolist()
    herb_fams = herbs["chem_family"].tolist()
    hid_to_en = dict(zip(herbs["herbicide_id"], herbs["name_en"]))

    # Order rows by biological tier and descending 27-herbicide mean predicted pKi
    mat = mat.copy()
    mat["mean27"] = mat[herb_cols].astype(float).mean(axis=1)
    dmat_idx = dmat.set_index("target_id")
    mat["mean_delta27"] = [float(dmat_idx.loc[tid, herb_cols].astype(float).mean()) for tid in mat["target_id"]]
    mat["tier_rank"] = mat["tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    mat = mat.sort_values(["tier_rank", "mean27"], ascending=[True, False]).reset_index(drop=True)
    disp_labels = [TARGET_EN_LABELS[tid] for tid in mat["target_id"]]

    Z = mat[herb_cols].values.astype(float)
    n_rows, n_cols = Z.shape
    exp_set = {(r["target_id"], hid_to_en.get(r["herbicide_id"], "")) for _, r in v1.iterrows()}

    # Composite portrait-friendly figure (~14.2 x 15.6 in -> ratio ~1.10, fits 1 US Letter page with caption)
    fig = plt.figure(figsize=(14.4, 15.6))

    # Top block: Panel A (heatmap + tier strip + top family bar + ΔpKi bar + colorbar)
    gs_top = GridSpec(
        2, 4,
        left=0.175, right=0.945, top=0.965, bottom=0.285,
        width_ratios=[0.44, 10.6, 2.35, 0.34],
        height_ratios=[0.38, 13.6],
        wspace=0.045, hspace=0.012,
    )
    ax_top = fig.add_subplot(gs_top[0, 1])
    ax_left = fig.add_subplot(gs_top[1, 0])
    ax_hm = fig.add_subplot(gs_top[1, 1])
    ax_bar = fig.add_subplot(gs_top[1, 2], sharey=ax_hm)
    ax_cb = fig.add_subplot(gs_top[1, 3])

    # Panel A label
    fig.text(0.015, 0.968, "A", fontsize=13.5, fontweight="bold", va="top", color="#111111")
    ax_top.set_title(
        "Cross-Kingdom AHAS Targetome Selectivity Atlas (65 Targets × 27 Commercial Herbicides; Frozen 5-Seed GECBind 70D Vina Docking)",
        fontsize=9.8, fontweight="bold", pad=6, loc="left", color="#0D2B4E",
    )

    # Top family strip
    for j, fam in enumerate(herb_fams):
        ax_top.add_patch(plt.Rectangle((j - 0.5, 0), 1.0, 1.0, facecolor=FAM_COLORS[fam], edgecolor="white", lw=0.6))
    j0 = 0
    while j0 < n_cols:
        fam = herb_fams[j0]
        j1 = j0
        while j1 + 1 < n_cols and herb_fams[j1 + 1] == fam:
            j1 += 1
        ax_top.text((j0 + j1) / 2, 0.5, f"{fam} ({j1 - j0 + 1})", ha="center", va="center",
                    color="white", fontsize=8.3, fontweight="bold")
        j0 = j1 + 1
    ax_top.set_xlim(-0.5, n_cols - 0.5)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    # Left tier strip + English target names
    for i, tier in enumerate(mat["tier"]):
        ax_left.add_patch(plt.Rectangle((0, i - 0.5), 1.0, 1.0, facecolor=TIER_META[tier][2], edgecolor="none"))
    tier_bounds = []
    i0 = 0
    while i0 < n_rows:
        t = mat.loc[i0, "tier"]
        i1 = i0
        while i1 + 1 < n_rows and mat.loc[i1 + 1, "tier"] == t:
            i1 += 1
        tier_bounds.append((i0, i1, t))
        if i0 > 0:
            ax_left.axhline(i0 - 0.5, color="white", lw=1.6)
        ax_left.text(0.5, (i0 + i1) / 2, TIER_META[t][0], ha="center", va="center",
                     rotation=90, color="white", fontsize=7.6, fontweight="bold")
        i0 = i1 + 1
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(n_rows - 0.5, -0.5)
    ax_left.set_xticks([])
    ax_left.set_yticks(np.arange(n_rows))
    ax_left.set_yticklabels(disp_labels, fontsize=6.9, color="#1F2937")
    ax_left.tick_params(axis="y", length=2.2, width=0.55, pad=3, color="#6B7280")
    for sp in ("top", "right", "bottom", "left"):
        ax_left.spines[sp].set_visible(False)

    # Main heatmap
    im = ax_hm.imshow(Z, aspect="auto", cmap="RdYlBu_r", vmin=2.2, vmax=7.3, interpolation="nearest")
    for j in range(1, n_cols):
        if herb_fams[j] != herb_fams[j - 1]:
            ax_hm.axvline(j - 0.5, color="white", lw=1.8)
    for i0, i1, _ in tier_bounds:
        if i0 > 0:
            ax_hm.axhline(i0 - 0.5, color="#111111", lw=1.2)
            ax_bar.axhline(i0 - 0.5, color="#CCCCCC", lw=0.75, ls="--")

    # Overlay Level-1 experimental measurements as crisp hollow black circles
    ex_x, ex_y = [], []
    for i, tid in enumerate(mat["target_id"]):
        for j, hname in enumerate(herb_cols):
            if (tid, hname) in exp_set:
                ex_x.append(j)
                ex_y.append(i)
    ax_hm.scatter(ex_x, ex_y, s=11, facecolors="none", edgecolors="#111111", lw=0.75, zorder=5)

    xlabels = [SHORT_HERB_EN[en] for en in herb_cols]
    ax_hm.set_xticks(np.arange(n_cols))
    ax_hm.set_xticklabels(xlabels, rotation=42, ha="right", fontsize=7.5)
    ax_hm.set_yticks(np.arange(n_rows))
    ax_hm.set_yticklabels([])
    ax_hm.tick_params(axis="y", length=0)

    # Right bar chart: 27-herbicide mean ΔpKi vs A. thaliana WT
    deltas = mat["mean_delta27"].values
    bar_cols = [TIER_META[t][2] for t in mat["tier"]]
    ax_bar.axvline(0.0, color="#222222", lw=0.9)
    ax_bar.axvline(-1.0, color="#D55E00", lw=0.8, ls=":", alpha=0.85)
    ax_bar.barh(np.arange(n_rows), deltas, height=0.72, color=bar_cols, alpha=0.88, edgecolor="none")
    ax_bar.set_xlim(-3.55, 0.55)
    ax_bar.set_xlabel("Mean $\\Delta \\mathrm{p}K_i$ vs. AtWT\n(27 Herbicides)", fontsize=8.0)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.text(-1.06, 0.7, "−1.0\n(10×)", color="#D55E00", fontsize=6.9, ha="right", va="top", fontweight="bold")

    # Colorbar
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label("Predicted p$K_i$ (GECBind 70D, Vina Docking)", fontsize=8.4, fontweight="bold")
    cb.ax.tick_params(labelsize=7.6)

    # Subtle legend note for open circles right below top heatmap right corner
    fig.text(
        0.79, 0.215,
        "○ Level-1 enzymatic assay record (n = 122)",
        fontsize=7.3, color="#333333", ha="left",
    )

    # ---------------- Bottom Row: Panel B (Tier Boxplots) + Panel C (Representative Switches) ----------------
    gs_bot = GridSpec(
        1, 2,
        left=0.065, right=0.965, top=0.195, bottom=0.045,
        width_ratios=[1.0, 1.38],
        wspace=0.22,
    )
    axB = fig.add_subplot(gs_bot[0, 0])
    axC = fig.add_subplot(gs_bot[0, 1])

    fig.text(0.015, 0.205, "B", fontsize=13.5, fontweight="bold", va="top", color="#111111")
    fig.text(0.455, 0.205, "C", fontsize=13.5, fontweight="bold", va="top", color="#111111")

    # Panel B: 6-tier boxplots
    tier_data, tier_lbls, tier_cols = [], [], []
    for t in TIER_ORDER:
        sub = mat[mat["tier"] == t][herb_cols].values.astype(float).ravel()
        tier_data.append(sub)
        tier_lbls.append(TIER_META[t][1])
        tier_cols.append(TIER_META[t][2])

    bp = axB.boxplot(
        tier_data, patch_artist=True, widths=0.54, showfliers=False,
        medianprops=dict(color="#111111", lw=1.35),
        whiskerprops=dict(color="#444444", lw=0.85),
        capprops=dict(color="#444444", lw=0.85),
    )
    for patch, c in zip(bp["boxes"], tier_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.8)

    means = [float(np.mean(v)) for v in tier_data]
    axB.scatter(np.arange(1, len(TIER_ORDER) + 1), means, marker="D", s=24, color="white", edgecolor="#111111", lw=0.9, zorder=6)
    for idx, m in enumerate(means, start=1):
        axB.text(idx, m + 0.17, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")

    axB.axhline(4.5, color="#D55E00", ls="--", lw=0.85, alpha=0.8)
    axB.text(6.48, 4.58, "p$K_i$ = 4.5", color="#D55E00", fontsize=7.0, ha="right")
    axB.set_xticks(np.arange(1, len(TIER_ORDER) + 1))
    axB.set_xticklabels(tier_lbls, fontsize=7.5)
    axB.set_ylabel("Predicted p$K_i$ (All 27 Herbicides)", fontsize=8.3)
    axB.set_ylim(1.8, 7.6)
    axB.set_title("Biological-Tier Selectivity Distribution", fontsize=9.5, pad=6, color="#0D2B4E")
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Panel C: Key molecular selectivity switches across 10 representative targets x 4 commercial herbicides
    key_tids = [
        ("TGT_W01", "A. thaliana\nWT"),
        ("TGT_C02", "T. aestivum\nWT"),
        ("TGT_WR1", "R. raph.\nA122Y"),
        ("TGT_WR2", "L. rigidum\nP197S"),
        ("TGT_WR6", "C. diff.\nD376E"),
        ("TGT_CR5", "A. thal.\nTriple"),
        ("TGT_F02", "C. albicans\nIlv2"),
        ("TGT_B14", "M. tuberc.\nIlvB1"),
        ("TGT_B19", "M. tuberc.\nIlvG"),
        ("TGT_B02", "E. coli\nAHAS I"),
        ("TGT_B18", "B. subtilis\nAlsS"),
    ]
    mat_idx = mat.set_index("target_id")
    drugs_show = [
        ("Chlorsulfuron", "Chlorsulfuron (SU)", "#0072B2"),
        ("Chlorimuron-ethyl", "Chlorimuron-Et (SU)", "#009E73"),
        ("Bispyribac-sodium", "Bispyribac-Na (PTB)", "#E69F00"),
        ("Florasulam", "Florasulam (TP)", "#CC79A7"),
    ]
    x = np.arange(len(key_tids))
    w = 0.19
    for di, (dcol, dlbl, dcolor) in enumerate(drugs_show):
        vals = [float(mat_idx.loc[tid, dcol]) for tid, _ in key_tids]
        axC.bar(x + (di - 1.5) * w, vals, width=w * 0.90, color=dcolor, alpha=0.88, edgecolor="#222222", lw=0.45, label=dlbl)
    axC.axhline(4.5, color="#D55E00", ls=":", lw=0.85, alpha=0.8)
    axC.set_xticks(x)
    axC.set_xticklabels([lbl for _, lbl in key_tids], fontsize=7.0)
    axC.set_ylabel("Predicted p$K_i$", fontsize=8.3)
    axC.set_ylim(1.5, 8.25)
    axC.set_title("Representative Resistance Switches and Cross-Kingdom Isozyme Selectivity", fontsize=9.5, pad=6, color="#0D2B4E")
    axC.legend(frameon=False, loc="upper right", fontsize=7.1, ncol=2, columnspacing=0.8)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    out_png = FIG_DIR / "fig6_targetome_selectivity_v4.png"
    out_pdf = FIG_DIR / "fig6_targetome_selectivity_v4.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
