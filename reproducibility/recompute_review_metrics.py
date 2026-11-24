import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\ml\gecbind_v2")
RUNS = ROOT / "runs"
ASSETS = ROOT / "assets"
OUT_DIR = ROOT / "manuscript" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def c_index(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    diff_y = y_true[:, None] - y_true[None, :]
    mask = diff_y > 0
    total = np.sum(mask)
    if total == 0:
        return float("nan")
    diff_p = y_pred[:, None] - y_pred[None, :]
    concordant = np.sum((diff_p > 0) & mask) + 0.5 * np.sum((diff_p == 0) & mask)
    return float(concordant / total)


def exact_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if n > 2 and np.std(y_true) > 1e-9 and np.std(y_pred) > 1e-9 else float("nan")
    rho = float(stats.spearmanr(y_true, y_pred).correlation) if n > 2 and np.std(y_true) > 1e-9 and np.std(y_pred) > 1e-9 else float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else float("nan")
    ci = c_index(y_true, y_pred) if n > 2 else float("nan")
    return {
        "n": int(n),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "pearson_r": r,
        "spearman_r": rho,
        "r2": r2,
        "c_index": ci,
    }


def hinge_rmse(y_true_or_bound, y_pred, is_censored):
    y_b = np.asarray(y_true_or_bound, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    c = np.asarray(is_censored, dtype=bool).ravel()
    err = np.where(c, np.maximum(0.0, y_p - y_b), y_p - y_b)
    return float(np.sqrt(np.mean(err ** 2)))


def paired_t(a, b, lower_is_better=True):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = std_d / math.sqrt(n) if n > 1 else 0.0
    if std_d < 1e-12:
        t_val, p_val = 0.0, 1.0
        ci_lo, ci_hi = mean_d, mean_d
    else:
        res = stats.ttest_1samp(d, 0.0)
        t_val, p_val = float(res.statistic), float(res.pvalue)
        tc = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - tc * se, mean_d + tc * se
    wins = int(np.sum(d < 0)) if lower_is_better else int(np.sum(d > 0))
    return {
        "a_mean": float(np.mean(a)),
        "a_std": float(np.std(a, ddof=1)),
        "b_mean": float(np.mean(b)),
        "b_std": float(np.std(b, ddof=1)),
        "delta_mean": mean_d,
        "delta_std": std_d,
        "ci95": [ci_lo, ci_hi],
        "t_stat": t_val,
        "p_val": p_val,
        "wins": f"{wins}/{n}",
    }


def analyze_ahas_exp2_85():
    ind35_df = pd.read_csv(ASSETS / "ahas_2448" / "independent35" / "independent35_geometry.csv")
    exp2_df = pd.read_csv(ASSETS / "ahas_2448" / "independent_exp2_85" / "independent_exp2_85_geometry.csv")
    ind35_pairs = set(zip(ind35_df["protein_sequence"], ind35_df["canonical_smiles"]))

    # Check which sequences and ligands in exp2_85 appear in splits_exp2_85 train
    tr0 = pd.read_csv(ASSETS / "ahas_2448" / "splits_exp2_85" / "seed_20261112" / "train_geometry.csv", low_memory=False)
    train_seqs = set(tr0["protein_sequence"])
    train_ligs = set(tr0["canonical_smiles"])

    exp2_in_ind35 = np.array([
        (r["protein_sequence"], r["canonical_smiles"]) in ind35_pairs
        for _, r in exp2_df.iterrows()
    ], dtype=bool)
    exp2_seen_seq = np.array([r["protein_sequence"] in train_seqs for _, r in exp2_df.iterrows()], dtype=bool)
    exp2_seen_lig = np.array([r["canonical_smiles"] in train_ligs for _, r in exp2_df.iterrows()], dtype=bool)

    arms = {
        "ki_kd_66d": ("p2e_p1a_m05_exp2_85", "independent_exp2_85_predictions.csv"),
        "ki_kd_70d": ("p2e_p1b_feat4_m0_exp2_85", "independent_exp2_85_predictions.csv"),
        "dkdki_reinit_66d": ("p2g_dkdki_reinit_p1a_m05_exp2_85", "independent_exp2_85_predictions.csv"),
        "dkdki_keep_70d": ("p2g_dkdki_keep_p1b_feat4_m0_exp2_85", "independent_exp2_85_predictions.csv"),
        "docking_pg_66d": ("p2f_docking_pg_p1a_m05_exp2_85", "independent_exp2_85_predictions.csv"),
        "docking_66d": ("p2f_docking_p1a_m05_exp2_85", "independent_exp2_85_predictions.csv"),
        "docking_70d": ("p2f_docking_p1b_feat4_m0_exp2_85", "independent_exp2_85_predictions.csv"),
    }

    out = {
        "panel_overlap_facts": {
            "ind35_in_exp2_85": int(np.sum(exp2_in_ind35)),
            "exp2_not_in_ind35": int(np.sum(~exp2_in_ind35)),
            "seen_constructs_count": int(len(set(exp2_df[exp2_seen_seq]["variant_as_source"]))),
            "unseen_constructs_count": int(len(set(exp2_df[~exp2_seen_seq]["variant_as_source"]))),
            "seen_constructs_list": sorted(set(exp2_df[exp2_seen_seq]["variant_as_source"])),
            "unseen_constructs_list": sorted(set(exp2_df[~exp2_seen_seq]["variant_as_source"])),
        },
        "arms": {},
        "censored_3_details": {},
        "delta_pki_by_herbicide": {},
    }

    per_arm_seed_metrics = {k: [] for k in arms}
    per_arm_preds = {}

    for arm_key, (rdir, fname) in arms.items():
        preds_5 = []
        for s in SEEDS:
            p_csv = RUNS / rdir / f"seed_{s}" / "reports" / fname
            df_p = pd.read_csv(p_csv)
            y_bound = df_p["pKi_value_or_bound"].to_numpy(dtype=float)
            y_aff = df_p["Affinity"].to_numpy(dtype=float)
            y_pred = df_p["Prediction"].to_numpy(dtype=float)
            is_cens = (df_p["pKi_relation"].astype(str).str.strip() == "<").to_numpy()
            ex = ~is_cens
            preds_5.append(y_pred)

            m_ex82 = exact_metrics(y_bound[ex], y_pred[ex])
            m_hinge85 = hinge_rmse(y_bound, y_pred, is_cens)
            m_pseudo85 = float(np.sqrt(np.mean((y_pred - y_aff) ** 2)))

            # Subsets
            m_seen68 = exact_metrics(y_bound[exp2_seen_lig], y_pred[exp2_seen_lig])
            m_seen_seq_seen_lig32 = exact_metrics(
                y_bound[exp2_seen_lig & exp2_seen_seq],
                y_pred[exp2_seen_lig & exp2_seen_seq],
            )
            m_unseen_seq_seen_lig36 = exact_metrics(
                y_bound[exp2_seen_lig & (~exp2_seen_seq)],
                y_pred[exp2_seen_lig & (~exp2_seen_seq)],
            )
            # ind35 (33 exact, 2 censored) vs exp2_50 (49 exact, 1 censored)
            m_ind35_ex = exact_metrics(y_bound[exp2_in_ind35 & ex], y_pred[exp2_in_ind35 & ex])
            m_ind35_hinge = hinge_rmse(y_bound[exp2_in_ind35], y_pred[exp2_in_ind35], is_cens[exp2_in_ind35])
            m_exp2_50_ex = exact_metrics(y_bound[(~exp2_in_ind35) & ex], y_pred[(~exp2_in_ind35) & ex])
            m_exp2_50_hinge = hinge_rmse(y_bound[~exp2_in_ind35], y_pred[~exp2_in_ind35], is_cens[~exp2_in_ind35])

            # Cold imazapyr (14 exact, 3 censored)
            imz_mask = ~exp2_seen_lig
            m_imz_ex14 = exact_metrics(y_bound[imz_mask & ex], y_pred[imz_mask & ex])
            m_imz_hinge17 = hinge_rmse(y_bound[imz_mask], y_pred[imz_mask], is_cens[imz_mask])
            m_imz_pseudo17 = float(np.sqrt(np.mean((y_pred[imz_mask] - y_aff[imz_mask]) ** 2)))

            # Censored 3
            c_preds = y_pred[is_cens]
            c_bounds = y_bound[is_cens]
            c_viol = np.maximum(0.0, c_preds - c_bounds)

            # ΔpKi = pKi(mut) - pKi(WT) on exact mutants per herbicide
            dpki_errs_pred_wt = []
            dpki_errs_true_wt = []
            for lig_id, grp in df_p.groupby("Ligand"):
                wt_row = grp[grp["variant_as_source"] == "WT"]
                if len(wt_row) != 1:
                    continue
                y_wt = float(wt_row["pKi_value_or_bound"].iloc[0])
                p_wt = float(wt_row["Prediction"].iloc[0])
                mut_exact = grp[(grp["variant_as_source"] != "WT") & (grp["pKi_relation"].astype(str).str.strip() == "=")]
                for _, mr in mut_exact.iterrows():
                    dy_true = float(mr["pKi_value_or_bound"]) - y_wt
                    dy_pred = float(mr["Prediction"]) - p_wt
                    dy_pred_truewt = float(mr["Prediction"]) - y_wt
                    dpki_errs_pred_wt.append(dy_pred - dy_true)
                    dpki_errs_true_wt.append(dy_pred_truewt - dy_true)

            per_arm_seed_metrics[arm_key].append({
                "seed": s,
                "exact82_rmse": m_ex82["rmse"],
                "exact82_mae": m_ex82["mae"],
                "exact82_r": m_ex82["pearson_r"],
                "exact82_rho": m_ex82["spearman_r"],
                "exact82_r2": m_ex82["r2"],
                "exact82_ci": m_ex82["c_index"],
                "hinge85_rmse": m_hinge85,
                "pseudo85_rmse": m_pseudo85,
                "seen68_rmse": m_seen68["rmse"],
                "seen68_r": m_seen68["pearson_r"],
                "seen68_r2": m_seen68["r2"],
                "seen32_rmse": m_seen_seq_seen_lig32["rmse"],
                "seen32_r": m_seen_seq_seen_lig32["pearson_r"],
                "unseen36_rmse": m_unseen_seq_seen_lig36["rmse"],
                "unseen36_r": m_unseen_seq_seen_lig36["pearson_r"],
                "ind35_exact33_rmse": m_ind35_ex["rmse"],
                "ind35_exact33_r": m_ind35_ex["pearson_r"],
                "ind35_hinge35_rmse": m_ind35_hinge,
                "exp2_50_exact49_rmse": m_exp2_50_ex["rmse"],
                "exp2_50_exact49_r": m_exp2_50_ex["pearson_r"],
                "exp2_50_hinge50_rmse": m_exp2_50_hinge,
                "imz_exact14_rmse": m_imz_ex14["rmse"],
                "imz_exact14_bias": m_imz_ex14["bias"],
                "imz_exact14_r": m_imz_ex14["pearson_r"],
                "imz_hinge17_rmse": m_imz_hinge17,
                "imz_pseudo17_rmse": m_imz_pseudo17,
                "cens3_strict_sat": int(np.sum(c_preds <= c_bounds)),
                "cens3_tol05_sat": int(np.sum(c_preds <= c_bounds + 0.5)),
                "cens3_mean_viol": float(np.mean(c_viol)),
                "dpki_predwt_rmse": float(np.sqrt(np.mean(np.square(dpki_errs_pred_wt)))),
                "dpki_truewt_rmse": float(np.sqrt(np.mean(np.square(dpki_errs_true_wt)))),
            })
        per_arm_preds[arm_key] = np.stack(preds_5, axis=0)  # (5, 85)

        # Summarize mean±SD across 5 seeds
        df_m = pd.DataFrame(per_arm_seed_metrics[arm_key])
        summary_m = {}
        for col in df_m.columns:
            if col == "seed":
                continue
            summary_m[col] = {
                "mean": float(df_m[col].mean()),
                "std": float(df_m[col].std(ddof=1)),
            }
        out["arms"][arm_key] = summary_m

        # Censored 3 row details
        is_cens = (exp2_df["pKi_relation"].astype(str).str.strip() == "<").to_numpy()
        cens_rows = exp2_df[is_cens].copy()
        c_mat = per_arm_preds[arm_key][:, is_cens]  # (5, 3)
        c_list = []
        for j, (_, crow) in enumerate(cens_rows.iterrows()):
            vals = c_mat[:, j]
            b = float(crow["pKi_value_or_bound"])
            c_list.append({
                "variant": str(crow["variant_as_source"]),
                "ligand": str(crow["ligand_as_source"]),
                "bound": b,
                "pseudo_affinity_in_csv": float(crow["Affinity"]),
                "pred_mean": float(np.mean(vals)),
                "pred_std": float(np.std(vals, ddof=1)),
                "pred_min": float(np.min(vals)),
                "pred_max": float(np.max(vals)),
                "strict_sat_seeds": int(np.sum(vals <= b)),
                "tol05_sat_seeds": int(np.sum(vals <= b + 0.5)),
                "mean_violation": float(np.mean(np.maximum(0.0, vals - b))),
            })
        out["censored_3_details"][arm_key] = c_list

    # Detailed per-herbicide ΔpKi breakdown for ki_kd_70d vs docking_70d
    for arm_key in ["ki_kd_70d", "docking_70d", "docking_66d"]:
        p_mat = per_arm_preds[arm_key]  # (5, 85)
        herb_stats = {}
        for lig_id, grp in exp2_df.groupby("Ligand"):
            hname = str(grp["ligand_as_source"].iloc[0])
            idxs = grp.index.to_numpy()
            wt_idx = grp[grp["variant_as_source"] == "WT"].index[0]
            mut_exact_grp = grp[(grp["variant_as_source"] != "WT") & (grp["pKi_relation"].astype(str).str.strip() == "=")]
            mut_idxs = mut_exact_grp.index.to_numpy()

            y_wt = float(exp2_df.loc[wt_idx, "pKi_value_or_bound"])
            y_mut = exp2_df.loc[mut_idxs, "pKi_value_or_bound"].to_numpy(dtype=float)
            dy_true = y_mut - y_wt

            # Cold vs seen mutant constructs inside this herbicide
            mut_unseen_mask = ~exp2_seen_seq[mut_idxs]

            seed_rmses, seed_biases, seed_rs, seed_rhos = [], [], [], []
            seed_dpki_predwt_rmse, seed_dpki_predwt_mae = [], []
            seed_unseen_mut_rmse = []
            wt_preds = []

            for s_i in range(5):
                p_wt = float(p_mat[s_i, wt_idx])
                wt_preds.append(p_wt)
                p_mut = p_mat[s_i, mut_idxs]
                # Exact rows for this herbicide (WT + exact mutants)
                ex_idxs = np.concatenate([[wt_idx], mut_idxs])
                y_ex = exp2_df.loc[ex_idxs, "pKi_value_or_bound"].to_numpy(dtype=float)
                p_ex = p_mat[s_i, ex_idxs]

                seed_rmses.append(float(np.sqrt(np.mean((p_ex - y_ex) ** 2))))
                seed_biases.append(float(np.mean(p_ex - y_ex)))
                seed_rs.append(float(np.corrcoef(y_ex, p_ex)[0, 1]))
                seed_rhos.append(float(stats.spearmanr(y_ex, p_ex).correlation))

                dy_pred = p_mut - p_wt
                seed_dpki_predwt_rmse.append(float(np.sqrt(np.mean((dy_pred - dy_true) ** 2))))
                seed_dpki_predwt_mae.append(float(np.mean(np.abs(dy_pred - dy_true))))
                seed_unseen_mut_rmse.append(float(np.sqrt(np.mean((p_mut[mut_unseen_mask] - y_mut[mut_unseen_mask]) ** 2))))

            herb_stats[hname] = {
                "n_exact": int(len(mut_idxs) + 1),
                "wt_true": y_wt,
                "wt_pred_mean": float(np.mean(wt_preds)),
                "wt_pred_std": float(np.std(wt_preds, ddof=1)),
                "exact_rmse_mean": float(np.mean(seed_rmses)),
                "exact_rmse_std": float(np.std(seed_rmses, ddof=1)),
                "exact_bias_mean": float(np.mean(seed_biases)),
                "exact_r_mean": float(np.mean(seed_rs)),
                "exact_r_std": float(np.std(seed_rs, ddof=1)),
                "exact_rho_mean": float(np.mean(seed_rhos)),
                "dpki_rmse_mean": float(np.mean(seed_dpki_predwt_rmse)),
                "dpki_rmse_std": float(np.std(seed_dpki_predwt_rmse, ddof=1)),
                "dpki_mae_mean": float(np.mean(seed_dpki_predwt_mae)),
                "unseen_mut_exact_rmse_mean": float(np.mean(seed_unseen_mut_rmse)),
            }
        out["delta_pki_by_herbicide"][arm_key] = herb_stats

    # Paired comparisons Docking 70D vs Ki/Kd 70D
    df_d70 = pd.DataFrame(per_arm_seed_metrics["docking_70d"])
    df_k70 = pd.DataFrame(per_arm_seed_metrics["ki_kd_70d"])
    paired_comp = {}
    for col in df_d70.columns:
        if col == "seed":
            continue
        lib = any(w in col for w in ["rmse", "mae", "viol", "bias"])
        paired_comp[col] = paired_t(df_d70[col].values, df_k70[col].values, lower_is_better=lib)
    out["paired_docking70d_vs_kikd70d"] = paired_comp

    # Block bootstrap over the 17 constructs (10,000 replicates on 5-seed mean predictions)
    rng = np.random.default_rng(20261123)
    constructs = sorted(exp2_df["variant_as_source"].unique())
    idx_by_c = {c: exp2_df[exp2_df["variant_as_source"] == c].index.to_numpy() for c in constructs}
    p_dock_ens = np.mean(per_arm_preds["docking_70d"], axis=0)
    p_kikd_ens = np.mean(per_arm_preds["ki_kd_70d"], axis=0)
    y_bound = exp2_df["pKi_value_or_bound"].to_numpy(dtype=float)
    is_cens = (exp2_df["pKi_relation"].astype(str).str.strip() == "<").to_numpy()

    boot_diffs_ex82 = []
    boot_diffs_seen68 = []
    for _ in range(10000):
        sampled_c = rng.choice(constructs, size=len(constructs), replace=True)
        b_idx = np.concatenate([idx_by_c[c] for c in sampled_c])
        b_ex = b_idx[~is_cens[b_idx]]
        b_seen = b_idx[exp2_seen_lig[b_idx]]
        rmse_d_ex = np.sqrt(np.mean((p_dock_ens[b_ex] - y_bound[b_ex]) ** 2))
        rmse_k_ex = np.sqrt(np.mean((p_kikd_ens[b_ex] - y_bound[b_ex]) ** 2))
        boot_diffs_ex82.append(rmse_d_ex - rmse_k_ex)

        rmse_d_s = np.sqrt(np.mean((p_dock_ens[b_seen] - y_bound[b_seen]) ** 2))
        rmse_k_s = np.sqrt(np.mean((p_kikd_ens[b_seen] - y_bound[b_seen]) ** 2))
        boot_diffs_seen68.append(rmse_d_s - rmse_k_s)

    out["construct_block_bootstrap_10k"] = {
        "exact82_ens_delta_rmse_mean": float(np.mean(boot_diffs_ex82)),
        "exact82_ens_delta_rmse_ci95": [float(np.percentile(boot_diffs_ex82, 2.5)), float(np.percentile(boot_diffs_ex82, 97.5))],
        "seen68_ens_delta_rmse_mean": float(np.mean(boot_diffs_seen68)),
        "seen68_ens_delta_rmse_ci95": [float(np.percentile(boot_diffs_seen68, 2.5)), float(np.percentile(boot_diffs_seen68, 97.5))],
    }

    return out


def analyze_ic50_track_b():
    # 0. Identify the 16 residual overlapping (Sequence, canonical_smiles) pairs with BindingNetv2-IC50
    lig_map_df = pd.read_csv(r"D:\ml\gecbind\artifacts\manifests\d01_ic50_ligand_canonical.csv", low_memory=False)
    chembl_to_smi = dict(zip(lig_map_df["Ligand"].astype(str), lig_map_df["canonical_smiles"].astype(str)))
    bnet_pairs = set()
    for sp in ("train", "val", "test"):
        bdf = pd.read_csv(rf"D:\ml\gecbind\data\BindingNetv2-IC50_{sp}.csv", usecols=["Sequence", "Ligand"], low_memory=False)
        smis = bdf["Ligand"].astype(str).map(chembl_to_smi)
        valid = smis.notna()
        bnet_pairs.update(zip(bdf.loc[valid, "Sequence"].astype(str), smis[valid].astype(str)))

    # 1. Audit overlap between train and test proteins/ligands across 5 seeds
    overlap_stats = []
    for s in SEEDS:
        sdir = ASSETS / "ic50_10328" / "splits_5seed" / f"seed_{s}"
        tr = pd.read_csv(sdir / "train.csv", low_memory=False)
        te = pd.read_csv(sdir / "test.csv", low_memory=False)
        tr_seqs = set(tr["protein_sequence"])
        tr_ligs = set(tr["canonical_smiles"])
        te_seq_in_tr = int(te["protein_sequence"].isin(tr_seqs).sum())
        te_lig_in_tr = int(te["canonical_smiles"].isin(tr_ligs).sum())
        te_pairs = list(zip(te["protein_sequence"].astype(str), te["canonical_smiles"].astype(str)))
        te_pretrain_exp = int(sum(1 for p in te_pairs if p in bnet_pairs))
        overlap_stats.append({
            "seed": s,
            "test_total": len(te),
            "test_exact": int((te["pKi_relation"] == "=").sum()),
            "test_censored": int((te["pKi_relation"] == "<").sum()),
            "test_rows_with_train_protein": te_seq_in_tr,
            "test_rows_with_train_ligand": te_lig_in_tr,
            "test_rows_pretraining_exposed": te_pretrain_exp,
        })

    # 2. Evaluate B0, B3, B2, B1 (BN-IC50), B1 (Docking) across strata
    configs = {
        "B0_legacy_pseudo": RUNS / "ic50_track_b" / "B0_legacy_pseudo",
        "B3_pocket1280_exact": RUNS / "ic50_track_b" / "B3_pocket1280_exact",
        "B2_delta2560_censor_m0": RUNS / "ic50_track_b" / "B2_delta2560_censor_m0",
        "B1_BN_IC50": RUNS / "ic50_track_b" / "B1_pocket1280_censor_m0",
        "B1_Docking": RUNS / "ic50_track_b_docking" / "B1_pocket1280_censor_m0",
    }

    per_cfg_seeds = {k: [] for k in configs}
    for cfg_name, cfg_dir in configs.items():
        for s in SEEDS:
            pred_csv = cfg_dir / f"seed_{s}" / "reports" / "test_predictions.csv"
            df = pd.read_csv(pred_csv, low_memory=False)
            is_cens = (df["pKi_relation"].astype(str).str.strip() == "<").to_numpy()
            ex = df[~is_cens].copy()
            ce = df[is_cens].copy()

            y_ex = ex["pKi_value_or_bound"].to_numpy(dtype=float)
            p_ex = ex["Prediction"].to_numpy(dtype=float)

            # Pretraining exposed mask via actual (protein_sequence, canonical_smiles) match
            ex_pairs = list(zip(ex["protein_sequence"].astype(str), ex["canonical_smiles"].astype(str)))
            pre_exp = np.array([p in bnet_pairs for p in ex_pairs], dtype=bool)
            m_all = exact_metrics(y_ex, p_ex)
            m_no_pre = exact_metrics(y_ex[~pre_exp], p_ex[~pre_exp])

            # Macro-average across 8 families
            fam_rmses, fam_rs = [], []
            for fam, fgrp in ex.groupby("target_family"):
                fm = exact_metrics(fgrp["pKi_value_or_bound"].values, fgrp["Prediction"].values)
                fam_rmses.append(fm["rmse"])
                if not math.isnan(fm["pearson_r"]):
                    fam_rs.append(fm["pearson_r"])

            # Plant vs Mammalian vs Microbial/Other homologs
            is_mam = (ex["target_relevance"] == "mammalian_homolog").to_numpy()
            is_mut = ex["is_mutant"].astype(bool).to_numpy()
            is_plant_or_mut = (ex["target_relevance"].isin(["plant_target", "plant_mutant_target"]) | ex["is_mutant"].astype(bool)).to_numpy()
            is_microbe_other = (~is_mam) & (~is_plant_or_mut)

            m_plant_all = exact_metrics(y_ex[is_plant_or_mut], p_ex[is_plant_or_mut])
            m_plant_wt = exact_metrics(y_ex[is_plant_or_mut & (~is_mut)], p_ex[is_plant_or_mut & (~is_mut)])
            m_microbe_other = exact_metrics(y_ex[is_microbe_other], p_ex[is_microbe_other])
            m_mam = exact_metrics(y_ex[is_mam], p_ex[is_mam])
            m_mut = exact_metrics(y_ex[is_mut], p_ex[is_mut])

            # HPPD traceable vs C_user_default_no_pmid (1,725 HTD records)
            is_hppd = (ex["target_family"] == "hppd").to_numpy()
            is_htd_def = ex["species_evidence_grades_all"].astype(str).str.contains("C_user_default_no_pmid", na=False).to_numpy()
            m_hppd_all = exact_metrics(y_ex[is_hppd], p_ex[is_hppd])
            m_hppd_traceable = exact_metrics(y_ex[is_hppd & (~is_htd_def)], p_ex[is_hppd & (~is_htd_def)])
            m_hppd_default = exact_metrics(y_ex[is_hppd & is_htd_def], p_ex[is_hppd & is_htd_def])
            m_no_htd_default = exact_metrics(y_ex[~is_htd_def], p_ex[~is_htd_def])
            m_plant_no_htd_default = exact_metrics(y_ex[is_plant_or_mut & (~is_htd_def)], p_ex[is_plant_or_mut & (~is_htd_def)])

            # Censored checks
            c_b = ce["pKi_value_or_bound"].to_numpy(dtype=float)
            c_p = ce["Prediction"].to_numpy(dtype=float)
            c_viol = np.maximum(0.0, c_p - c_b)

            per_cfg_seeds[cfg_name].append({
                "seed": s,
                "exact_rmse": m_all["rmse"],
                "exact_mae": m_all["mae"],
                "exact_r": m_all["pearson_r"],
                "exact_rho": m_all["spearman_r"],
                "exact_r2": m_all["r2"],
                "exact_ci": m_all["c_index"],
                "no_pretrain_overlap_rmse": m_no_pre["rmse"],
                "no_pretrain_overlap_r": m_no_pre["pearson_r"],
                "macro_8fam_rmse": float(np.mean(fam_rmses)),
                "macro_8fam_r": float(np.mean(fam_rs)),
                "plant_plus_mut_rmse": m_plant_all["rmse"],
                "plant_plus_mut_r": m_plant_all["pearson_r"],
                "plant_wt_rmse": m_plant_wt["rmse"],
                "microbe_other_rmse": m_microbe_other["rmse"],
                "mammalian_rmse": m_mam["rmse"],
                "mammalian_r": m_mam["pearson_r"],
                "pure_mut_rmse": m_mut["rmse"],
                "pure_mut_r": m_mut["pearson_r"],
                "hppd_all_rmse": m_hppd_all["rmse"],
                "hppd_traceable_rmse": m_hppd_traceable["rmse"],
                "hppd_traceable_n": m_hppd_traceable["n"],
                "hppd_htd_default_rmse": m_hppd_default["rmse"],
                "hppd_htd_default_n": m_hppd_default["n"],
                "overall_no_htd_default_rmse": m_no_htd_default["rmse"],
                "plant_no_htd_default_rmse": m_plant_no_htd_default["rmse"],
                "cens_strict_sat": float(np.mean(c_p <= c_b)),
                "cens_tol05_sat": float(np.mean(c_p <= c_b + 0.5)),
                "cens_mean_viol": float(np.mean(c_viol)),
            })

    summary_cfg = {}
    for cfg_name, rows in per_cfg_seeds.items():
        df_c = pd.DataFrame(rows)
        s_dict = {}
        for col in df_c.columns:
            if col == "seed":
                continue
            s_dict[col] = {
                "mean": float(df_c[col].mean()),
                "std": float(df_c[col].std(ddof=1)),
            }
        summary_cfg[cfg_name] = s_dict

    # Key paired tests
    df_b1_bn = pd.DataFrame(per_cfg_seeds["B1_BN_IC50"])
    df_b1_dk = pd.DataFrame(per_cfg_seeds["B1_Docking"])
    df_b3 = pd.DataFrame(per_cfg_seeds["B3_pocket1280_exact"])
    df_b0 = pd.DataFrame(per_cfg_seeds["B0_legacy_pseudo"])

    paired_tests = {
        "Docking_vs_BN_IC50": {},
        "B1_BN_vs_B3_Exact": {},
        "B1_BN_vs_B0_Legacy": {},
    }
    for col in df_b1_bn.columns:
        if col in ("seed", "hppd_traceable_n", "hppd_htd_default_n"):
            continue
        lib = any(k in col for k in ["rmse", "mae", "viol"])
        paired_tests["Docking_vs_BN_IC50"][col] = paired_t(df_b1_dk[col].values, df_b1_bn[col].values, lower_is_better=lib)
        paired_tests["B1_BN_vs_B3_Exact"][col] = paired_t(df_b1_bn[col].values, df_b3[col].values, lower_is_better=lib)
        paired_tests["B1_BN_vs_B0_Legacy"][col] = paired_t(df_b1_bn[col].values, df_b0[col].values, lower_is_better=lib)

    return {
        "split_overlap_audit": overlap_stats,
        "configs": summary_cfg,
        "paired_tests": paired_tests,
    }


def main():
    ahas_res = analyze_ahas_exp2_85()
    ic50_res = analyze_ic50_track_b()
    full_out = {"ahas_exp2_85": ahas_res, "ic50_track_b": ic50_res}
    out_path = OUT_DIR / "review_recomputed_metrics.json"
    out_path.write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)

    # Print key highlights
    print("\n=== AHAS exp2_85 Key Numbers (Ki/Kd 70D vs Docking 70D) ===")
    for k in ["exact82_rmse", "exact82_r", "exact82_r2", "hinge85_rmse", "pseudo85_rmse",
              "seen68_rmse", "seen32_rmse", "unseen36_rmse", "ind35_exact33_rmse", "exp2_50_exact49_rmse",
              "imz_exact14_rmse", "imz_hinge17_rmse", "cens3_strict_sat", "cens3_mean_viol", "dpki_predwt_rmse"]:
        st = ahas_res["paired_docking70d_vs_kikd70d"][k]
        print(f"  {k:24s}: Ki/Kd={st['b_mean']:.4f}±{st['b_std']:.4f} -> Dock={st['a_mean']:.4f}±{st['a_std']:.4f} | Δ={st['delta_mean']:+.4f} (p={st['p_val']:.4g}, {st['wins']})")

    print("\n=== AHAS Per-Herbicide ΔpKi & Exact RMSE (Ki/Kd 70D vs Docking 70D) ===")
    for h in ahas_res["delta_pki_by_herbicide"]["docking_70d"]:
        hk = ahas_res["delta_pki_by_herbicide"]["ki_kd_70d"][h]
        hd = ahas_res["delta_pki_by_herbicide"]["docking_70d"][h]
        print(f"  {h:15s}: Exact RMSE {hk['exact_rmse_mean']:.4f}->{hd['exact_rmse_mean']:.4f} | Bias {hk['exact_bias_mean']:+.4f}->{hd['exact_bias_mean']:+.4f} | ΔpKi RMSE {hk['dpki_rmse_mean']:.4f}->{hd['dpki_rmse_mean']:.4f} | r {hk['exact_r_mean']:.4f}->{hd['exact_r_mean']:.4f}")

    print("\n=== IC50 Track B Stratified Key Numbers ===")
    for k in ["exact_rmse", "no_pretrain_overlap_rmse", "macro_8fam_rmse", "plant_plus_mut_rmse",
              "plant_wt_rmse", "mammalian_rmse", "pure_mut_rmse", "hppd_all_rmse",
              "hppd_traceable_rmse", "hppd_htd_default_rmse", "overall_no_htd_default_rmse",
              "plant_no_htd_default_rmse", "cens_strict_sat", "cens_tol05_sat", "cens_mean_viol"]:
        st = ic50_res["paired_tests"]["Docking_vs_BN_IC50"][k]
        b0 = ic50_res["configs"]["B0_legacy_pseudo"][k]["mean"]
        b3 = ic50_res["configs"]["B3_pocket1280_exact"][k]["mean"]
        print(f"  {k:28s}: B0={b0:.4f} | B3={b3:.4f} | BN-IC50={st['b_mean']:.4f}±{st['b_std']:.4f} | Dock={st['a_mean']:.4f}±{st['a_std']:.4f} (p={st['p_val']:.4g}, {st['wins']})")


if __name__ == "__main__":
    main()
