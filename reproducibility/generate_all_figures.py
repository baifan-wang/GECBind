import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Publication-grade global styling (JAFC / ACS standard)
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
    "legend.fontsize": 7.3,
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

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_GREY = "#6C757D"
C_DARK = "#222222"

RUNS = Path(r"D:\ml\gecbind_v2\runs")
TBL_DIR = Path(r"D:\ml\gecbind_v2\manuscript\tables")
FIG_DIR = Path(r"D:\ml\gecbind_v2\manuscript\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf")


def add_panel_label(ax, label, x=-0.16, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=C_DARK)


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=7.0):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.9, c=C_DARK)
    ax.text((x1 + x2) / 2, y + h + h * 0.15, text, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color=C_DARK)


# =============================================================================
# FIGURE 2 (file: fig1_architecture): GECBind Multimodal Architecture & Pipeline
# =============================================================================
def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#0072B2", lw=1.3,
             title_size=8.0, body_size=6.4, title_color=C_DARK, title_y=0.78, body_y=0.34):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                         facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_size, color="#2B2B2B", linespacing=1.24)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.2)


def draw_arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.25, style="-|>"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                          mutation_scale=10.5, color=color, linewidth=lw,
                          connectionstyle="arc3,rad=0.0")
    ax.add_patch(arr)


def make_fig1():
    fig, ax = plt.subplots(figsize=(8.6, 5.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.01, 0.985, "A", fontsize=12, fontweight="bold", va="top", color=C_DARK)
    ax.text(0.036, 0.982, "GECBind Architecture: Graph (G) – ESM (E) – ChemBERTa (C) Fusion for Binding Affinity (Bind)",
            fontsize=9.1, fontweight="bold", va="top", color=C_DARK)

    bgA = FancyBboxPatch((0.01, 0.315), 0.98, 0.63, boxstyle="round,pad=0.006,rounding_size=0.014",
                         facecolor="#FAFBFD", edgecolor="#D0D7DE", linewidth=0.9, zorder=0)
    ax.add_patch(bgA)

    draw_box(ax, 0.022, 0.74, 0.263, 0.18,
             "[G] 2D/3D Complex Graph (66D/70D)",
             "8 Å pocket C$\\alpha$ + ligand heavy atoms\n66D non-pose (pretrain & pIC$_{50}$) or\n70D 3D-pose (+4 local/mut feats, AHAS)",
             fc="#EAF4FB", ec=C_BLUE, title_size=7.6, title_color=C_BLUE, title_y=0.78, body_y=0.34)

    draw_box(ax, 0.022, 0.535, 0.263, 0.175,
             "[E] Frozen ESM-2 650M Cache",
             "Pocket-pool 1280D (pIC$_{50}$)\nor Pocket 1280D $\\parallel$ Clustered\n$\\pm$20 aa $\\Delta$ESM 1280D (2560D, AHAS)",
             fc="#E9F7F2", ec=C_GREEN, title_size=7.7, title_color=C_GREEN, title_y=0.78, body_y=0.34)

    draw_box(ax, 0.022, 0.345, 0.263, 0.16,
             "[C] Frozen ChemBERTa-2 Cache",
             "100M-MLM (RoBERTa, 12 layers)\nCanonical isomeric SMILES\nMean-pooled 768D embedding",
             fc="#FFF5E6", ec=C_ORANGE, title_size=7.7, title_color="#B36B00", title_y=0.77, body_y=0.33)

    draw_box(ax, 0.320, 0.74, 0.195, 0.18,
             "MyEncoderComplex",
             "8-layer edge-updated GCL\n(64D, SiLU) $\\rightarrow$ mean pool\n5$\\times$ ResidualBlock $\\rightarrow$ 512D",
             fc="#FFFFFF", ec=C_BLUE, title_color=C_BLUE, title_y=0.78, body_y=0.34)

    draw_box(ax, 0.320, 0.535, 0.195, 0.175,
             "Protein Projection",
             "LN $\\rightarrow$ Linear(1280/2560$\\rightarrow$512)\nSiLU $\\rightarrow$ Dropout(0.1)\n($lr_{\\mathrm{proj}} = 5\\times 10^{-4}$)",
             fc="#FFFFFF", ec=C_GREEN, title_color=C_GREEN, title_y=0.78, body_y=0.34)

    draw_box(ax, 0.320, 0.345, 0.195, 0.16,
             "Ligand Projection",
             "LN $\\rightarrow$ Linear(768$\\rightarrow$512)\nSiLU $\\rightarrow$ Dropout(0.1)\n($lr_{\\mathrm{proj}} = 5\\times 10^{-4}$)",
             fc="#FFFFFF", ec=C_ORANGE, title_color="#B36B00", title_y=0.77, body_y=0.33)

    draw_arrow(ax, 0.289, 0.83, 0.316, 0.83, C_BLUE)
    draw_arrow(ax, 0.289, 0.622, 0.316, 0.622, C_GREEN)
    draw_arrow(ax, 0.289, 0.425, 0.316, 0.425, C_ORANGE)

    draw_box(ax, 0.548, 0.43, 0.212, 0.41,
             "BalancedFusionMLP",
             "Branch-wise LN(512)\n$\\times$ learnable scale $s_k / \\sqrt{3}$\nConcat $\\rightarrow$ 1536D\n\nLinear shortcut (1536$\\rightarrow$512)\n$+\\, \\gamma \\odot$ Bottleneck(256$\\rightarrow$512)\n(no outer LN compression)",
             fc="#F4EFFA", ec=C_PURPLE, lw=1.5, title_color="#7A2E62",
             title_size=8.2, body_size=6.6, title_y=0.86, body_y=0.40)

    draw_arrow(ax, 0.519, 0.83, 0.544, 0.72, C_BLUE)
    draw_arrow(ax, 0.519, 0.622, 0.544, 0.635, C_GREEN)
    draw_arrow(ax, 0.519, 0.425, 0.544, 0.53, C_ORANGE)

    draw_box(ax, 0.790, 0.54, 0.188, 0.255,
             "[Bind] Affinity Head",
             "Linear skip (512$\\rightarrow$1)\n+ LN$\\rightarrow$128$\\rightarrow$SiLU$\\rightarrow$1\nexact_mean bias init\nOutput: p$K_i$ / pIC$_{50}$",
             fc="#FDEEE7", ec=C_VERM, lw=1.5, title_color=C_VERM,
             title_size=7.6, body_size=6.5, title_y=0.81, body_y=0.37)

    draw_arrow(ax, 0.764, 0.645, 0.786, 0.665, C_PURPLE)

    draw_box(ax, 0.790, 0.345, 0.188, 0.16,
             "Censored Hinge-MSE",
             "Exact: $(\\hat{y} - y)^2$\nLeft-censored ($< b$):\n$\\max(0,\\, \\hat{y} - (b - m))^2$",
             fc="#FFF9F0", ec=C_VERM, lw=1.1, title_size=7.6, body_size=6.4,
             title_color=C_VERM, title_y=0.77, body_y=0.32)
    draw_arrow(ax, 0.884, 0.536, 0.884, 0.509, C_VERM)

    # Section B: Transfer Learning Pipeline with distinct overlap hygiene per pretraining source
    ax.text(0.01, 0.29, "B", fontsize=12, fontweight="bold", va="top", color=C_DARK)
    ax.text(0.036, 0.287, "Pretraining Overlap Hygiene, Downstream Fine-Tuning, and Herbicide Evaluation Boundaries",
            fontsize=9.3, fontweight="bold", va="top", color=C_DARK)

    bgB = FancyBboxPatch((0.01, 0.015), 0.98, 0.24, boxstyle="round,pad=0.006,rounding_size=0.014",
                         facecolor="#FAFBFD", edgecolor="#D0D7DE", linewidth=0.9, zorder=0)
    ax.add_patch(bgB)

    draw_box(ax, 0.022, 0.032, 0.300, 0.205,
             "Stage 1: Pretraining & Hygiene",
             "• Docking (~450k, non-pose 66D): $-912$ rows\n  $\\rightarrow$ 0% UniProt, 8-mer & SMILES overlap\n• BindingNet $K_d/K_i$ (155k): $-186$ ChEMBL rows\n• BindingNet IC$_{50}$ (374k): $-2,344$ ChEMBL rows\n  (16 residual pairs [0.16%] audited in Track B)",
             fc="#EAF4FB", ec=C_BLUE, title_size=7.7, body_size=6.0, title_color=C_BLUE, title_y=0.83, body_y=0.38)

    draw_box(ax, 0.348, 0.032, 0.298, 0.205,
             "Stage 2: Downstream Fine-Tuning",
             "• Frozen ESM-2 & ChemBERTa-2 caches\n• Joint GCL + proj + fusion + head (freeze=0)\n• Discriminative LR ($10^{-4}$ / $5\\times 10^{-4}$), clip=5.0\n• Partial warm-start (66D$\\rightarrow$70D) + BN recalib.",
             fc="#E9F7F2", ec=C_GREEN, title_size=7.7, body_size=6.1, title_color=C_GREEN, title_y=0.82, body_y=0.38)

    draw_box(ax, 0.672, 0.032, 0.306, 0.205,
             "Stage 3: Herbicide Evaluation Scope",
             "• AHAS p$K_i$: 2,402 int. + exp2_85 dev. panel\n  (82 exact + 3 $<3.0$; contains ind35 [35 pairs];\n  9 unseen AHAS variants, 1 cold ligand imazapyr)\n• 8-Family pIC$_{50}$ (10,328): pair/group-disjoint\n  5-seed splits; plant vs. mammalian stratified",
             fc="#FDEEE7", ec=C_VERM, title_size=7.7, body_size=6.0, title_color=C_VERM, title_y=0.83, body_y=0.38)

    draw_arrow(ax, 0.324, 0.135, 0.345, 0.135, C_DARK)
    draw_arrow(ax, 0.648, 0.135, 0.669, 0.135, C_DARK)

    save_fig(fig, "fig1_architecture")


# =============================================================================
# FIGURE 3 (file: fig2_ahas_diagnosis_remediation): AHAS Diagnosis & Remediation
# =============================================================================
def make_fig2():
    p2c_df = pd.read_csv(RUNS / "p2c_nonahas_per_seed.csv")

    fig = plt.figure(figsize=(8.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.46, wspace=0.34)

    # Panel A: Layer-wise linear probe R^2 collapse vs baselines (seed_20261112)
    axA = fig.add_subplot(gs[0, 0])
    stages = [
        "Raw LM\n(Ridge)", "Fusion\nInput", "Legacy\nFusion", "Legacy\nHead",
        "HistGBDT\n(FP+Mut)", "GECBind\n(Overall)"
    ]
    r2_vals = [0.556, 0.466, 0.352, 0.282, 0.582, 0.593]
    colors_a = [C_SKY, C_SKY, C_VERM, C_VERM, C_GREY, C_BLUE]
    bars = axA.bar(range(len(stages)), r2_vals, color=colors_a, width=0.58, edgecolor="white", lw=0.6)
    for b, v in zip(bars, r2_vals):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    # Fix Concrete Comment 2: 0.466 -> 0.352 is -24.5% relative drop (-36.7% vs raw LM 0.556)
    axA.annotate("$-$24.5% probe $R^2$\nin legacy fusion", xy=(2, 0.405), xytext=(2.48, 0.53),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
                 fontsize=6.7, color=C_VERM, fontweight="bold", ha="center")
    axA.set_xticks(range(len(stages)))
    axA.set_xticklabels(stages, fontsize=6.9)
    axA.set_ylabel("Test $R^2$ (seed 20261112)")
    axA.set_ylim(0, 0.70)
    axA.set_title("Layer-Wise Probe $R^2$ Collapse", pad=6)
    despine(axA)
    add_panel_label(axA, "A", x=-0.18, y=1.12)

    # Panel B: Progressive single-seed remediation trajectory (seed_20261112)
    # Fix Concrete Comment 2: use seed_20261112 true starting values (1.2612 / 0.0450)
    axB = fig.add_subplot(gs[0, 1])
    steps = [
        "Baseline\n(s1112)", "P0-A\nOpt Fix", "P0-B\nPkt1280", "P0-B\n$\\Delta$2560",
        "P1a\nm=0.5", "P1b\n70D m=0"
    ]
    exact_rmse = [1.2612, 1.1232, 1.0214, 0.8715, 0.8606, 0.8885]
    exact_r2 = [0.0450, 0.2426, 0.3737, 0.5440, 0.5554, 0.5261]
    x = np.arange(len(steps))
    l1 = axB.plot(x, exact_rmse, "-o", color=C_VERM, lw=1.8, ms=5.5, label="Test Exact RMSE ($\\downarrow$)")
    axB.set_ylabel("Test Exact RMSE (p$K_i$)", color=C_VERM)
    axB.tick_params(axis="y", labelcolor=C_VERM)
    axB.set_ylim(0.76, 1.36)
    axB2 = axB.twinx()
    l2 = axB2.plot(x, exact_r2, "--s", color=C_BLUE, lw=1.8, ms=5.0, label="Test Exact $R^2$ ($\\uparrow$)")
    axB2.set_ylabel("Test Exact $R^2$", color=C_BLUE)
    axB2.tick_params(axis="y", labelcolor=C_BLUE)
    axB2.set_ylim(-0.04, 0.66)
    axB2.spines["top"].set_visible(False)
    axB.spines["top"].set_visible(False)
    axB.set_xticks(x)
    axB.set_xticklabels(steps, fontsize=6.7)
    axB.set_title("Single-Seed Trajectory (seed 20261112)", pad=6)
    lines = l1 + l2
    axB.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right", fontsize=7.0)
    add_panel_label(axB, "B", x=-0.18, y=1.12)

    # Panels C & D: 5-seed paired results (P2b & P2c)
    axC1 = fig.add_subplot(gs[1, 0])
    axC2 = fig.add_subplot(gs[1, 1])

    arms = [
        ("baseline_geometry", "Legacy\nBaseline", C_GREY),
        ("p2b_p1a_m05", "GECBind\n(66D, m=0.5)", C_BLUE),
        ("p2b_p1b_feat4_m0_clean", "GECBind\n(70D, m=0.0)", C_GREEN),
        ("p2c_p1b_feat4_m0_nonahas", "GECBind (70D)\n+507 non-AHAS", C_ORANGE),
    ]

    def plot_5seed_bars(ax, metric, ylabel, ylim, title, sigs):
        means, stds, all_pts = [], [], []
        for key, lbl, col in arms:
            vals = p2c_df[p2c_df["model"] == key].sort_values("seed")[metric].values
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1))
            all_pts.append(vals)
        xs = np.arange(len(arms))
        cols = [a[2] for a in arms]
        ax.bar(xs, means, yerr=stds, capsize=3.5, width=0.54, color=cols, alpha=0.84,
               edgecolor=C_DARK, lw=0.7, error_kw=dict(lw=1.0, ecolor=C_DARK))
        rng = np.random.default_rng(42)
        for i, pts in enumerate(all_pts):
            jit = rng.uniform(-0.09, 0.09, size=len(pts))
            ax.scatter(np.full(len(pts), i) + jit, pts, s=16, color=C_DARK, zorder=5, alpha=0.85)
        for x1, x2, y, h, txt in sigs:
            add_sig_bracket(ax, x1, x2, y, h, txt, fontsize=6.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([a[1] for a in arms], fontsize=7.1)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=6)
        despine(ax)

    plot_5seed_bars(
        axC1, "test.exact.rmse", "Internal Test Exact RMSE (p$K_i$)", (0.65, 1.54),
        "AHAS Internal Test Exact RMSE (5 Seeds)",
        [(0, 1, 1.35, 0.025, "*** p=0.00079"), (0, 2, 1.44, 0.025, "*** p=0.00057")]
    )
    add_panel_label(axC1, "C", x=-0.18, y=1.10)

    plot_5seed_bars(
        axC2, "ind35.overall.rmse", "Dev. Subset ind35 RMSE (p$K_i$)", (0.85, 1.66),
        "Dev. Subset ind35 (35 Pairs in exp2_85)",
        [(0, 1, 1.40, 0.025, "* p=0.038"), (2, 3, 1.51, 0.025, "* p=0.023 (5/5 worse)")]
    )
    add_panel_label(axC2, "D", x=-0.18, y=1.10)

    save_fig(fig, "fig2_ahas_diagnosis_remediation")


# =============================================================================
# FIGURE 4 (file: fig3_docking_exp2_85): External Development Panel exp2_85
# =============================================================================
def make_fig3():
    p2f = json.loads((RUNS / "p2f_docking_exp2_85_summary.json").read_text(encoding="utf-8"))
    p2g_df = pd.read_csv(RUNS / "p2g_docking_kdki_exp2_85_summary.csv")
    scr = json.loads((TBL_DIR / "scratch_70d_exp2_85.json").read_text(encoding="utf-8"))
    tab = json.loads((TBL_DIR / "tabular_baselines_exp2_85.json").read_text(encoding="utf-8"))
    rev = json.loads((TBL_DIR / "review_recomputed_metrics.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(8.4, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.43, wspace=0.32)

    # Panel A: 5-seed Exact-82 RMSE across baselines and pretraining arms (per-run average)
    axA = fig.add_subplot(gs[0, 0])
    seed_keys = sorted(p2f["docking_p1b_feat4_m0"]["per_seed"].keys())

    arm_specs = [
        ("HistGBDT\n(Exact)", tab["HistGBDT_Morgan512_Mut (exact_train)"]["exact82_rmse"]["per_seed"], "#B0B7C0"),
        ("Ki/Kd\n70D", [p2f["ki_kd_p1b_feat4_m0"]["per_seed"][s]["exp2_85_exact_rmse"] for s in seed_keys], C_GREY),
        ("Dock$\\rightarrow$\nKd/Ki", p2g_df[p2g_df["arm"] == "dkdki_keep_p1b_feat4_m0"].sort_values("seed")["exp2_85_exact_rmse"].values, C_ORANGE),
        ("Scratch\n70D", scr["exact82_rmse"]["per_seed"], C_PURPLE),
        ("Ridge\n(Exact)", tab["Ridge_FullSeq1280_CB (exact_train)"]["exact82_rmse"]["per_seed"], C_SKY),
        ("Docking\n66D", [p2f["docking_p1a_m05"]["per_seed"][s]["exp2_85_exact_rmse"] for s in seed_keys], C_BLUE),
        ("Docking\n70D", [p2f["docking_p1b_feat4_m0"]["per_seed"][s]["exp2_85_exact_rmse"] for s in seed_keys], C_GREEN),
    ]
    xs = np.arange(len(arm_specs))
    means = [np.mean(v) for _, v, _ in arm_specs]
    stds = [np.std(v, ddof=1) for _, v, _ in arm_specs]
    cols = [c for _, _, c in arm_specs]
    axA.bar(xs, means, yerr=stds, capsize=2.8, width=0.58, color=cols, alpha=0.86,
            edgecolor=C_DARK, lw=0.7, error_kw=dict(lw=0.95, ecolor=C_DARK))
    rng = np.random.default_rng(7)
    for i, (_, vals, _) in enumerate(arm_specs):
        jit = rng.uniform(-0.09, 0.09, size=len(vals))
        axA.scatter(np.full(len(vals), i) + jit, vals, s=14, color=C_DARK, zorder=5)
    add_sig_bracket(axA, 1, 6, 1.38, 0.03, "*** p=0.00074 (5/5)", fontsize=6.7)
    add_sig_bracket(axA, 3, 6, 1.24, 0.03, "* p=0.014 vs Scratch", fontsize=6.6)
    axA.set_xticks(xs)
    axA.set_xticklabels([n for n, _, _ in arm_specs], fontsize=6.4)
    axA.set_ylabel("Exact-82 RMSE (p$K_i$, 5-Run Mean)")
    axA.set_ylim(0.50, 1.56)
    axA.set_title("External Panel Exact-82 RMSE (5 Seeds)", pad=6)
    despine(axA)
    add_panel_label(axA, "A", x=-0.18, y=1.10)

    # Panel B: Per-herbicide Exact RMSE & within-drug Pearson r (Ki/Kd 70D vs Docking 70D)
    axB = fig.add_subplot(gs[0, 1])
    herbs = ["Imazapyr\n(Cold, n=14)", "Bispyribac\n(n=17)", "Chlorsulf.\n(n=17)", "Flucarb.\n(n=17)", "Flumets.\n(n=17)"]
    hkeys = ["灭草烟 / imazapyr", "双草醚 / bispyribac", "氯磺隆 / chlorsulfuron", "氟唑磺隆 / flucarbazone", "阔草清 / flumetsulam"]
    hk_d = rev["ahas_exp2_85"]["delta_pki_by_herbicide"]["ki_kd_70d"]
    hd_d = rev["ahas_exp2_85"]["delta_pki_by_herbicide"]["docking_70d"]
    kikd_h_rmse = [hk_d[k]["exact_rmse_mean"] for k in hkeys]
    dock_h_rmse = [hd_d[k]["exact_rmse_mean"] for k in hkeys]
    kikd_h_r = [hk_d[k]["exact_r_mean"] for k in hkeys]
    dock_h_r = [hd_d[k]["exact_r_mean"] for k in hkeys]

    xh = np.arange(len(herbs))
    w = 0.35
    axB.bar(xh - w / 2, kikd_h_rmse, width=w, color="#9AA5B1", edgecolor=C_DARK, lw=0.6, label="Ki/Kd Init (70D)")
    axB.bar(xh + w / 2, dock_h_rmse, width=w, color=C_GREEN, edgecolor=C_DARK, lw=0.6, label="Docking Init (70D)")
    for i in range(len(herbs)):
        axB.text(xh[i] - w / 2, kikd_h_rmse[i] + 0.04, f"r={kikd_h_r[i]:.2f}", ha="center", va="bottom",
                 fontsize=6.0, color="#444444", rotation=90)
        axB.text(xh[i] + w / 2, dock_h_rmse[i] + 0.04, f"r={dock_h_r[i]:.2f}", ha="center", va="bottom",
                 fontsize=6.0, color=C_GREEN, fontweight="bold", rotation=90)
    axB.set_xticks(xh)
    axB.set_xticklabels(herbs, fontsize=6.6)
    axB.set_ylabel("5-Seed Mean Exact RMSE (p$K_i$)")
    axB.set_ylim(0, 2.35)
    axB.set_title("Per-Herbicide Exact Error & Ranking", pad=6)
    axB.legend(frameon=False, loc="upper right", fontsize=7.1)
    despine(axB)
    add_panel_label(axB, "B", x=-0.18, y=1.10)

    # Panels C & D: 5-seed ensemble-averaged parity scatter on exp2_85 (Ki/Kd 70D vs Docking 70D)
    def load_5seed_mean_preds(run_dir_name):
        dfs = []
        for s in seed_keys:
            p = RUNS / run_dir_name / f"seed_{s}" / "reports" / "independent_exp2_85_predictions.csv"
            dfs.append(pd.read_csv(p))
        base = dfs[0].copy()
        preds = np.mean([d["Prediction"].values for d in dfs], axis=0)
        base["Pred_5seed_mean"] = preds
        return base

    df_kikd = load_5seed_mean_preds("p2e_p1b_feat4_m0_exp2_85")
    df_dock = load_5seed_mean_preds("p2f_docking_p1b_feat4_m0_exp2_85")

    herb_map = [
        ("chlorsulfuron", "Chlorsulfuron", C_BLUE, "o"),
        ("bispyribac", "Bispyribac", C_GREEN, "s"),
        ("flucarbazone", "Flucarbazone", C_ORANGE, "^"),
        ("flumetsulam", "Flumetsulam", C_PURPLE, "D"),
        ("imazapyr", "Imazapyr (cold)", C_VERM, "P"),
    ]

    def plot_parity(ax, df, title, panel_lbl, show_legend=False):
        y_true = df["pKi_value_or_bound"].values
        y_pred = df["Pred_5seed_mean"].values
        is_cens = (df["pKi_relation"].astype(str).str.strip() == "<").values
        lig_col = df["ligand_as_source"].astype(str).str.lower()

        ax.plot([2.2, 9.8], [2.2, 9.8], "--", color="#555555", lw=1.0, zorder=1)
        ax.fill_between([2.2, 9.8], [1.2, 8.8], [3.2, 10.8], color="#E9ECEF", alpha=0.55, zorder=0)

        for key_sub, eng_name, col, mk in herb_map:
            m_base = lig_col.str.contains(key_sub, na=False).values
            m_ex = m_base & (~is_cens)
            m_ce = m_base & is_cens
            if np.any(m_ex):
                ax.scatter(y_true[m_ex], y_pred[m_ex], c=col, marker=mk, s=30, alpha=0.88,
                           edgecolors="white", lw=0.45, label=eng_name, zorder=3)
            if np.any(m_ce):
                ax.scatter(y_true[m_ce], y_pred[m_ce], facecolors="none", marker="<", s=50,
                           edgecolors=col, lw=1.4, label=f"{eng_name} (<3.0)", zorder=4)

        ex_m = ~is_cens
        rmse_ex = float(np.sqrt(np.mean((y_pred[ex_m] - y_true[ex_m]) ** 2)))
        r_ex = float(np.corrcoef(y_true[ex_m], y_pred[ex_m])[0, 1])
        h_err = np.where(is_cens, np.maximum(0.0, y_pred - y_true), y_pred - y_true)
        rmse_hinge = float(np.sqrt(np.mean(h_err ** 2)))
        c_viol = float(np.mean(np.maximum(0.0, y_pred[is_cens] - y_true[is_cens])))
        ax.text(0.04, 0.95,
                f"5-Seed Ensemble Predictions:\nExact (n=82): RMSE={rmse_ex:.3f}, r={r_ex:.3f}\n"
                f"Hinge (n=85): RMSE={rmse_hinge:.3f}\nCensored (<3.0, n=3): 0/3 sat, viol={c_viol:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.92))
        ax.set_xlim(2.3, 9.7)
        ax.set_ylim(2.3, 9.7)
        ax.set_xlabel("Experimental p$K_i$ (or $<$3.00 Upper Bound)")
        ax.set_ylabel("Ensemble-Averaged Predicted p$K_i$")
        ax.set_title(title, pad=6)
        if show_legend:
            ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right",
                      fontsize=6.2, ncol=1, handletextpad=0.3, borderpad=0.35)
        despine(ax)
        add_panel_label(ax, panel_lbl, x=-0.18, y=1.10)

    axC = fig.add_subplot(gs[1, 0])
    plot_parity(axC, df_kikd, "Ki/Kd Init (5-Seed Ensemble Parity)", "C", show_legend=False)

    axD = fig.add_subplot(gs[1, 1])
    plot_parity(axD, df_dock, "Docking Init (5-Seed Ensemble Parity)", "D", show_legend=True)

    save_fig(fig, "fig3_docking_exp2_85")


# =============================================================================
# FIGURE 5 (file: fig4_ic50_multitarget): Multi-Target Herbicide pIC50 Track B
# =============================================================================
def make_fig4():
    tb_df = pd.read_csv(RUNS / "ic50_track_b" / "track_b_per_seed.csv")
    ic50d = json.loads((RUNS / "ic50_track_b_docking" / "docking_vs_bindingnet_ic50_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(8.4, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], hspace=0.45, wspace=0.30)

    # Panel A: 5-seed Track B progression
    axA = fig.add_subplot(gs[0, 0])
    b0_rmse = tb_df[tb_df["config"] == "B0_legacy_pseudo"].sort_values("seed")["test.exact.rmse"].values
    b3_rmse = tb_df[tb_df["config"] == "B3_pocket1280_exact"].sort_values("seed")["test.exact.rmse"].values
    b2_rmse = tb_df[tb_df["config"] == "B2_delta2560_censor_m0"].sort_values("seed")["test.exact.rmse"].values
    b1_rmse = tb_df[tb_df["config"] == "B1_pocket1280_censor_m0"].sort_values("seed")["test.exact.rmse"].values
    dock_deltas = np.array(ic50d["metrics"]["test.exact.rmse"]["delta_docking_minus_ic50"]["per_seed"])
    dock_rmse = b1_rmse + dock_deltas

    labels_a = ["B0\nLegacy", "B3\nExact", "B2\n$\\Delta$2560", "B1\nBN-IC50", "B1\nDocking"]
    vals_a = [b0_rmse, b3_rmse, b2_rmse, b1_rmse, dock_rmse]
    cols_a = [C_GREY, C_SKY, C_ORANGE, C_BLUE, C_GREEN]
    xs = np.arange(len(labels_a))
    axA.bar(xs, [np.mean(v) for v in vals_a], yerr=[np.std(v, ddof=1) for v in vals_a],
            capsize=3, width=0.56, color=cols_a, alpha=0.86, edgecolor=C_DARK, lw=0.7)
    rng = np.random.default_rng(11)
    for i, v in enumerate(vals_a):
        axA.scatter(np.full(len(v), i) + rng.uniform(-0.09, 0.09, len(v)), v, s=14, color=C_DARK, zorder=5)
    add_sig_bracket(axA, 0, 3, 0.655, 0.012, "*** p=0.00022", fontsize=6.9)
    add_sig_bracket(axA, 3, 4, 0.585, 0.012, "** p=0.0015 (5/5)", fontsize=6.7)
    axA.set_xticks(xs)
    axA.set_xticklabels(labels_a, fontsize=7.1)
    axA.set_ylabel("Test Exact RMSE (pIC$_{50}$)")
    axA.set_ylim(0.42, 0.72)
    axA.set_title("Pair/Group-Disjoint Track B (5 Seeds)", pad=6)
    despine(axA)
    add_panel_label(axA, "A", x=-0.18, y=1.10)

    # Panel B: Median-seed test parity plot (Docking B1, seed 20261115) with distinct markers
    axB = fig.add_subplot(gs[0, 1])
    pred_df = pd.read_csv(RUNS / "ic50_track_b_docking" / "B1_pocket1280_censor_m0" / "seed_20261115" / "reports" / "test_predictions.csv")
    is_cens = (pred_df["pKi_relation"].astype(str).str.strip() == "<").values
    is_mut = pred_df["is_mutant"].astype(bool).values
    ex_wt_df = pred_df[(~is_cens) & (~is_mut)]
    ex_mut_df = pred_df[(~is_cens) & is_mut]
    ce_df = pred_df[is_cens]

    fam_colors = {
        "accase": ("ACCase", C_BLUE),
        "hppd": ("HPPD", C_GREEN),
        "pds": ("PDS", C_ORANGE),
        "psii_d1": ("PSII-D1", C_PURPLE),
        "ppo": ("PPO", C_VERM),
        "glutamine_synthetase": ("GS", "#8C564B"),
        "als_ahas": ("AHAS", C_SKY),
        "epsps": ("EPSPS", "#17BECF"),
    }
    axB.plot([2.5, 11.2], [2.5, 11.2], "--", color="#555555", lw=1.0, zorder=1)
    axB.fill_between([2.5, 11.2], [1.5, 10.2], [3.5, 12.2], color="#E9ECEF", alpha=0.5, zorder=0)
    for fk, (fn, fc) in fam_colors.items():
        sub = ex_wt_df[ex_wt_df["target_family"] == fk]
        if len(sub):
            axB.scatter(sub["pKi_value_or_bound"], sub["Prediction"], s=10, c=fc, alpha=0.56,
                        edgecolors="none", label=fn, zorder=2)
    if len(ex_mut_df):
        axB.scatter(ex_mut_df["pKi_value_or_bound"], ex_mut_df["Prediction"], s=34, marker="D",
                    c=C_VERM, edgecolors=C_DARK, lw=0.75, label="Exact Mut (n=7)", zorder=5)
    axB.scatter(ce_df["pKi_value_or_bound"], ce_df["Prediction"], s=24, marker="<",
                facecolors="none", edgecolors=C_DARK, lw=0.85, alpha=0.85, label="Censored (<, n=50)", zorder=4)

    ex_df = pred_df[~is_cens]
    y_ex, p_ex = ex_df["pKi_value_or_bound"].values, ex_df["Prediction"].values
    rmse_s = float(np.sqrt(np.mean((p_ex - y_ex) ** 2)))
    r_s = float(np.corrcoef(y_ex, p_ex)[0, 1])
    axB.text(0.04, 0.95, f"Docking B1 (Median Seed 20261115)\nExact n={len(ex_df)}: RMSE={rmse_s:.3f}, r={r_s:.3f}\nCensored (<) n={len(ce_df)}",
             transform=axB.transAxes, va="top", ha="left", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.92))
    axB.set_xlim(2.7, 11.2)
    axB.set_ylim(2.7, 11.2)
    axB.set_xlabel("Experimental pIC$_{50}$ (or $<$ Upper Bound)")
    axB.set_ylabel("Predicted pIC$_{50}$")
    axB.set_title("Median-Seed Test Parity (seed 20261115)", pad=6)
    axB.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right",
               fontsize=5.8, ncol=3, handletextpad=0.2, columnspacing=0.55, markerscale=1.2)
    despine(axB)
    add_panel_label(axB, "B", x=-0.18, y=1.10)

    # Panel C: Per-family & relevance-stratum Docking vs BindingNet-IC50 (5 seeds, mean ± SD)
    axC = fig.add_subplot(gs[1, :])
    fams = [
        ("ACCase\n(test~661)", 0.5050, 0.0205, 0.4683, 0.0228, "5/5"),
        ("HPPD\n(test~189)", 0.4750, 0.0455, 0.4738, 0.0413, "2/5"),
        ("PDS\n(test~52)", 0.8348, 0.0642, 0.8185, 0.0697, "4/5"),
        ("PPO\n(test~22)", 0.7105, 0.1541, 0.6271, 0.0751, "3/5"),
        ("EPSPS\n(test~6)", 0.6700, 0.1462, 0.4765, 0.2666, "4/5"),
        ("PSII-D1\n(test~28)", 0.6287, 0.1253, 0.7014, 0.1758, "1/5"),
        ("GS\n(test~8)", 0.7909, 0.2901, 0.8702, 0.3572, "1/5"),
        ("AHAS\n(test~9)", 0.8838, 0.2117, 0.9806, 0.4060, "2/5"),
        ("Mammalian\n(test~690)", 0.5173, 0.0229, 0.4796, 0.0263, "5/5"),
        ("Plant+Mut\n(test~244)", 0.5265, 0.0575, 0.5463, 0.0742, "1/5"),
        ("Pure Mut.\n(test=7)", 0.4735, 0.1379, 0.4883, 0.0992, "1/5"),
    ]
    xf = np.arange(len(fams))
    wf = 0.36
    axC.bar(xf - wf / 2, [f[1] for f in fams], yerr=[f[2] for f in fams], capsize=2.3, width=wf,
            color=C_BLUE, alpha=0.85, edgecolor=C_DARK, lw=0.65, label="BindingNet-IC50 Init (B1)")
    axC.bar(xf + wf / 2, [f[3] for f in fams], yerr=[f[4] for f in fams], capsize=2.3, width=wf,
            color=C_GREEN, alpha=0.85, edgecolor=C_DARK, lw=0.65, label="Docking Init (B1)")
    axC.axvline(7.5, color="#888888", ls=":", lw=1.1)
    for i, f in enumerate(fams):
        top_y = max(f[1] + f[2], f[3] + f[4]) + 0.035
        col_t = C_GREEN if int(f[5][0]) >= 4 else (C_VERM if int(f[5][0]) <= 1 else "#555555")
        axC.text(xf[i], top_y, f[5], ha="center", va="bottom", fontsize=6.7,
                 fontweight="bold" if col_t != "#555555" else "normal", color=col_t)
    axC.text(9.0, 1.48, "Relevance & Mutant Strata", ha="center", fontsize=7.4, color="#444444", style="italic")
    axC.set_xticks(xf)
    axC.set_xticklabels([f[0] for f in fams], fontsize=6.5)
    axC.set_ylabel("5-Seed Test Exact RMSE (pIC$_{50}$)")
    axC.set_ylim(0, 1.63)
    axC.set_title("Per-Family & Stratum Test Exact RMSE (Mean $\\pm$ SD; Per-Fold Exact Test $n$ Shown)", pad=8)
    axC.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.4)
    despine(axC)
    add_panel_label(axC, "C", x=-0.08, y=1.10)

    save_fig(fig, "fig4_ic50_multitarget")


# =============================================================================
# FIGURE 6 (file: fig5_bindingnet_pretraining): BindingNet Cold Splits & Transfer
# =============================================================================
def make_fig5():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.2, 3.65), gridspec_kw={"wspace": 0.34})

    # Panel A: BindingNet v2 Kd/Ki modality ablation across splits (Pearson r)
    splits = ["Random\n(E01)", "Ligand\nCold", "Protein\nCold", "Double\nCold"]
    g_r = [0.6902, 0.6111, 0.3673, 0.3596]
    ge_r = [0.7152, 0.6307, 0.4400, 0.3818]
    gc_r = [0.7246, 0.6313, 0.4031, 0.3897]
    full_r = [0.7317, 0.6855, 0.4767, 0.4083]
    full_sd = [0.0, 0.0050, 0.0216, 0.0090]

    xs = np.arange(len(splits))
    w = 0.19
    axA.bar(xs - 1.5 * w, g_r, w, color=C_GREY, edgecolor=C_DARK, lw=0.5, label="Graph-only")
    axA.bar(xs - 0.5 * w, ge_r, w, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label="Graph+ESM-2")
    axA.bar(xs + 0.5 * w, gc_r, w, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Graph+ChemBERTa-2")
    axA.bar(xs + 1.5 * w, full_r, w, yerr=full_sd, capsize=2.2, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Full Multimodal")
    for i, v in enumerate(full_r):
        axA.text(xs[i] + 1.5 * w, v + full_sd[i] + 0.015, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=C_BLUE)
    axA.set_xticks(xs)
    axA.set_xticklabels(splits, fontsize=7.6)
    axA.set_ylabel("Test Pearson $r$")
    axA.set_ylim(0.20, 0.86)
    axA.set_title("BindingNet v2 Modality Ablation", pad=6)
    axA.legend(frameon=False, loc="upper right", fontsize=6.4, ncol=2, columnspacing=0.6)
    despine(axA)
    add_panel_label(axA, "A", x=-0.18, y=1.10)

    # Panel B: BindingNet v2 Kd/Ki full-scale Docking->Kd/Ki combined recipe transfer
    cats = ["Legacy Scratch\n(40 ep, n=18,917)", "Dock$\\rightarrow$Kd/Ki\n(50 ep, n=18,937)",
            "Dock$\\rightarrow$Kd/Ki\n$K_i$ (n=16,741)", "Dock$\\rightarrow$Kd/Ki\n$K_d$ (n=2,196)"]
    rmses = [0.8613, 0.8213, 0.7982, 0.9796]
    pearsons = [0.8064, 0.8296, 0.8364, 0.7633]
    xb = np.arange(len(cats))
    cols_b = [C_GREY, C_BLUE, C_GREEN, C_ORANGE]
    bars = axB.bar(xb, rmses, width=0.50, color=cols_b, alpha=0.82, edgecolor=C_DARK, lw=0.65)
    for b, v in zip(bars, rmses):
        axB.text(b.get_x() + b.get_width() / 2, 0.61, f"RMSE\n{v:.4f}", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color="white")
    axB.set_ylabel("Test RMSE (p$K_d$/p$K_i$)")
    axB.set_ylim(0.55, 1.12)
    axB2 = axB.twinx()
    axB2.plot(xb, pearsons, "-D", color=C_VERM, lw=1.7, ms=5.2, label="Pearson $r$", zorder=6)
    for i, r in enumerate(pearsons):
        y_off = 0.015 if i != 3 else 0.016
        axB2.text(xb[i], r + y_off, f"r={r:.3f}", ha="center", va="bottom", fontsize=6.8,
                  color=C_VERM, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axB2.set_ylabel("Test Pearson $r$", color=C_VERM)
    axB2.tick_params(axis="y", labelcolor=C_VERM)
    axB2.set_ylim(0.70, 0.90)
    axB2.spines["top"].set_visible(False)
    axB.spines["top"].set_visible(False)
    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=6.3)
    axB.set_title("Combined GECBind Transfer (seed 0)", pad=6)
    add_panel_label(axB, "B", x=-0.18, y=1.10)

    save_fig(fig, "fig5_bindingnet_pretraining")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 publication figures regenerated cleanly.")
