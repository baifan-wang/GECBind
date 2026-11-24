import json
import math
import pickle
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\ml\gecbind_v2")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manuscript.scripts.recompute_review_metrics import exact_metrics, hinge_rmse, paired_t

ASSETS = ROOT / "assets" / "ahas_2448"
OUT_DIR = ROOT / "manuscript" / "tables"
CACHE_PKL = OUT_DIR / "_ahas_baseline_feature_cache.pkl"
PYTORCH_PY = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def dump_features_via_pytorch():
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from my_dataset import load_embedding_cache, load_ligand_key_map, load_protein_key_map

    lig_map = load_ligand_key_map(str(ASSETS / "herb_assets" / "ligand_key_map.csv"))
    prot_map = load_protein_key_map(str(ASSETS / "herb_assets" / "protein_key_map.csv"))
    lig_embs, _ = load_embedding_cache(str(ASSETS / "embedding_cache" / "ligands"), 768, "ligand")
    pf_embs, _ = load_embedding_cache(str(ASSETS / "embedding_cache" / "proteins_fullseq_baseline"), 1280, "pf")
    pd_embs, _ = load_embedding_cache(str(ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"), 2560, "pd")

    lig_dict = {l: lig_embs[k].float().numpy() for l, k in lig_map.items() if k in lig_embs}
    pf_dict = {u: pf_embs[k].float().numpy() for u, k in prot_map.items() if k in pf_embs}
    pd_dict = {u: pd_embs[k].float().numpy() for u, k in prot_map.items() if k in pd_embs}

    # Collect all canonical SMILES across splits_exp2_85 and exp2_85
    all_smis = set()
    for csv_p in (ASSETS / "splits_exp2_85").rglob("*.csv"):
        df = pd.read_csv(csv_p, usecols=["canonical_smiles"])
        all_smis.update(df["canonical_smiles"].astype(str))
    exp2 = pd.read_csv(ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv", usecols=["canonical_smiles"])
    all_smis.update(exp2["canonical_smiles"].astype(str))

    morgan_dict = {}
    for smi in sorted(all_smis):
        mol = Chem.MolFromSmiles(smi)
        arr = np.zeros(512, dtype=np.float32)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=512)
            for bit in fp.GetOnBits():
                arr[bit] = 1.0
        morgan_dict[smi] = arr

    with CACHE_PKL.open("wb") as f:
        pickle.dump({
            "lig": lig_dict,
            "pf": pf_dict,
            "pd": pd_dict,
            "morgan512": morgan_dict,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Dumped feature cache:", CACHE_PKL)


def ridge_fit_predict(X_tr, y_tr, X_va, y_va, X_evals, alphas=(0.1, 1.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0)):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu
    N, D = Z_tr.shape
    best = None
    if D > N:
        K = Z_tr @ Z_tr.T
        Kv = Z_va @ Z_tr.T
        for a in alphas:
            dual_w = np.linalg.solve(K + a * np.eye(N), yc)
            pv = Kv @ dual_w + y_mu
            rmse = float(np.sqrt(np.mean((pv - y_va) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, a, dual_w)
        _, best_a, dual_w = best
        preds = [((X_e - mu) / sd @ Z_tr.T) @ dual_w + y_mu for X_e in X_evals]
    else:
        XtX = Z_tr.T @ Z_tr
        Xty = Z_tr.T @ yc
        for a in alphas:
            w = np.linalg.solve(XtX + a * np.eye(D), Xty)
            pv = Z_va @ w + y_mu
            rmse = float(np.sqrt(np.mean((pv - y_va) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, a, w)
        _, best_a, w = best
        preds = [((X_e - mu) / sd) @ w + y_mu for X_e in X_evals]
    return best_a, preds


def build_morgan_mut_features(dfs: list[pd.DataFrame], morgan_dict: dict) -> list[np.ndarray]:
    all_df = pd.concat(dfs, ignore_index=True)
    wt_by_tu = {}
    for tu, grp in all_df.groupby("target_uniprot"):
        wt_rows = grp[grp["variant_as_source"].astype(str).str.upper().isin(["WT", "WILDTYPE", "WILD-TYPE"])]
        if len(wt_rows) > 0:
            wt_by_tu[str(tu)] = str(wt_rows["protein_sequence"].iloc[0])
        else:
            wt_by_tu[str(tu)] = str(grp["protein_sequence"].iloc[0])

    all_tus = sorted(set(all_df["target_uniprot"].astype(str)))
    tu_to_idx = {tu: i for i, tu in enumerate(all_tus)}
    mut_sites = set()
    for _, r in all_df[["target_uniprot", "protein_sequence"]].drop_duplicates().iterrows():
        tu = str(r["target_uniprot"])
        seq = str(r["protein_sequence"])
        wt = wt_by_tu.get(tu, seq)
        if len(seq) == len(wt):
            for idx, (a, b) in enumerate(zip(wt, seq)):
                if a != b:
                    mut_sites.add((tu, idx, b))
    mut_sites_list = sorted(mut_sites)
    site_to_idx = {s: i for i, s in enumerate(mut_sites_list)}

    prot_cache = {}
    for _, r in all_df[["target_uniprot", "protein_sequence"]].drop_duplicates().iterrows():
        tu = str(r["target_uniprot"])
        seq = str(r["protein_sequence"])
        wt = wt_by_tu.get(tu, seq)
        v = np.zeros(len(all_tus) + len(mut_sites_list) + 1, dtype=np.float32)
        v[tu_to_idx[tu]] = 1.0
        n_mut = 0
        if len(seq) == len(wt):
            for idx, (a, b) in enumerate(zip(wt, seq)):
                if a != b:
                    n_mut += 1
                    if (tu, idx, b) in site_to_idx:
                        v[len(all_tus) + site_to_idx[(tu, idx, b)]] = 1.0
        v[-1] = float(n_mut)
        prot_cache[(tu, seq)] = v

    out_mats = []
    for df in dfs:
        rows = []
        for _, r in df.iterrows():
            fp = morgan_dict[str(r["canonical_smiles"])]
            pv = prot_cache[(str(r["target_uniprot"]), str(r["protein_sequence"]))]
            rows.append(np.concatenate([fp, pv]))
        out_mats.append(np.stack(rows, axis=0))
    return out_mats


def eval_on_exp2_85(exp2_df: pd.DataFrame, y_pred: np.ndarray, train_df: pd.DataFrame) -> dict:
    y_bound = exp2_df["pKi_value_or_bound"].to_numpy(dtype=float)
    is_cens = (exp2_df["pKi_relation"].astype(str).str.strip() == "<").to_numpy()
    ex = ~is_cens

    train_seqs = set(train_df["protein_sequence"])
    train_ligs = set(train_df["canonical_smiles"])
    seen_lig = np.array([r["canonical_smiles"] in train_ligs for _, r in exp2_df.iterrows()], dtype=bool)
    seen_seq = np.array([r["protein_sequence"] in train_seqs for _, r in exp2_df.iterrows()], dtype=bool)

    m_ex82 = exact_metrics(y_bound[ex], y_pred[ex])
    m_hinge85 = hinge_rmse(y_bound, y_pred, is_cens)
    m_seen68 = exact_metrics(y_bound[seen_lig], y_pred[seen_lig])
    m_seen32 = exact_metrics(y_bound[seen_lig & seen_seq], y_pred[seen_lig & seen_seq])
    m_unseen36 = exact_metrics(y_bound[seen_lig & (~seen_seq)], y_pred[seen_lig & (~seen_seq)])
    m_imz14 = exact_metrics(y_bound[(~seen_lig) & ex], y_pred[(~seen_lig) & ex])
    m_imz_hinge17 = hinge_rmse(y_bound[~seen_lig], y_pred[~seen_lig], is_cens[~seen_lig])

    pearsons, weights = [], []
    dpki_errs = []
    tmp = exp2_df.copy()
    tmp["_p"] = y_pred
    for lig_id, grp in tmp.groupby("Ligand"):
        wt_row = grp[grp["variant_as_source"] == "WT"]
        if len(wt_row) == 1:
            y_wt = float(wt_row["pKi_value_or_bound"].iloc[0])
            p_wt = float(wt_row["_p"].iloc[0])
            mut_ex = grp[(grp["variant_as_source"] != "WT") & (grp["pKi_relation"].astype(str).str.strip() == "=")]
            for _, mr in mut_ex.iterrows():
                dpki_errs.append((float(mr["_p"]) - p_wt) - (float(mr["pKi_value_or_bound"]) - y_wt))
        if grp["canonical_smiles"].iloc[0] in train_ligs:
            y_g = grp["pKi_value_or_bound"].to_numpy(dtype=float)
            p_g = grp["_p"].to_numpy(dtype=float)
            if np.std(y_g) > 1e-8 and np.std(p_g) > 1e-8:
                pearsons.append(float(np.corrcoef(y_g, p_g)[0, 1]))
                weights.append(len(grp))
    wl_r = float(np.average(pearsons, weights=weights)) if pearsons else 0.0
    dpki_rmse = float(np.sqrt(np.mean(np.square(dpki_errs))))

    c_preds = y_pred[is_cens]
    c_bounds = y_bound[is_cens]
    c_viol = float(np.mean(np.maximum(0.0, c_preds - c_bounds)))
    c_sat = int(np.sum(c_preds <= c_bounds))

    return {
        "exact82_rmse": m_ex82["rmse"],
        "exact82_r": m_ex82["pearson_r"],
        "exact82_r2": m_ex82["r2"],
        "exact82_ci": m_ex82["c_index"],
        "hinge85_rmse": m_hinge85,
        "seen68_rmse": m_seen68["rmse"],
        "seen68_r": m_seen68["pearson_r"],
        "seen68_wl_r": wl_r,
        "seen32_rmse": m_seen32["rmse"],
        "unseen36_rmse": m_unseen36["rmse"],
        "imz_exact14_rmse": m_imz14["rmse"],
        "imz_exact14_bias": m_imz14["bias"],
        "imz_hinge17_rmse": m_imz_hinge17,
        "dpki_predwt_rmse": dpki_rmse,
        "cens3_strict_sat": c_sat,
        "cens3_mean_viol": c_viol,
    }


def main():
    if "--dump-only" in sys.argv:
        dump_features_via_pytorch()
        return

    if not CACHE_PKL.is_file():
        subprocess.run([str(PYTORCH_PY), __file__, "--dump-only"], check=True)

    from sklearn.ensemble import HistGradientBoostingRegressor

    with CACHE_PKL.open("rb") as f:
        fc = pickle.load(f)
    lig_cache = fc["lig"]
    prot_full_cache = fc["pf"]
    prot_delta_cache = fc["pd"]
    morgan_dict = fc["morgan512"]

    def make_lm_feats(df: pd.DataFrame, pcache: dict) -> np.ndarray:
        P = np.stack([pcache[str(u)] for u in df["UniProt"]], axis=0)
        L = np.stack([lig_cache[str(l)] for l in df["Ligand"]], axis=0)
        return np.concatenate([P, L], axis=1)

    exp2_df = pd.read_csv(ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv", low_memory=False)

    models_per_seed = {
        "PerHerbicide_Mean": [],
        "Ridge_FullSeq1280_CB (all_train)": [],
        "Ridge_FullSeq1280_CB (exact_train)": [],
        "Ridge_Delta2560_CB (exact_train)": [],
        "HistGBDT_Morgan512_Mut (all_train)": [],
        "HistGBDT_Morgan512_Mut (exact_train)": [],
    }

    for s in SEEDS:
        sdir = ASSETS / "splits_exp2_85" / f"seed_{s}"
        tr = pd.read_csv(sdir / "train_geometry.csv", low_memory=False)
        va = pd.read_csv(sdir / "val_geometry.csv", low_memory=False)
        te = pd.read_csv(sdir / "test_geometry.csv", low_memory=False)

        tr_ex_mask = (tr["pKi_relation"].astype(str).str.strip() == "=").to_numpy()
        va_ex_mask = (va["pKi_relation"].astype(str).str.strip() == "=").to_numpy()
        te_ex_mask = (te["pKi_relation"].astype(str).str.strip() == "=").to_numpy()

        tr_ex = tr[tr_ex_mask].reset_index(drop=True)
        va_ex = va[va_ex_mask].reset_index(drop=True)
        te_ex = te[te_ex_mask].reset_index(drop=True)

        y_tr_all = tr["Affinity"].to_numpy(dtype=float)
        y_va_all = va["Affinity"].to_numpy(dtype=float)
        y_tr_ex = tr_ex["pKi_value_or_bound"].to_numpy(dtype=float)
        y_va_ex = va_ex["pKi_value_or_bound"].to_numpy(dtype=float)
        y_te_ex = te_ex["pKi_value_or_bound"].to_numpy(dtype=float)

        # 1. Per-Herbicide Training Exact Mean baseline
        herb_means = tr_ex.groupby("canonical_smiles")["pKi_value_or_bound"].mean().to_dict()
        global_mean = float(tr_ex["pKi_value_or_bound"].mean())
        p_te_mean = np.array([herb_means.get(str(smi), global_mean) for smi in te_ex["canonical_smiles"]], dtype=float)
        p_exp2_mean = np.array([herb_means.get(str(smi), global_mean) for smi in exp2_df["canonical_smiles"]], dtype=float)
        m_te = exact_metrics(y_te_ex, p_te_mean)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_mean, tr)
        models_per_seed["PerHerbicide_Mean"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

        # 2. Ridge FullSeq1280 + CB (all_train vs exact_train)
        X_tr_f_all = make_lm_feats(tr, prot_full_cache)
        X_va_f_all = make_lm_feats(va, prot_full_cache)
        X_te_f_ex = make_lm_feats(te_ex, prot_full_cache)
        X_exp2_f = make_lm_feats(exp2_df, prot_full_cache)
        _, (p_te_rf_all, p_exp2_rf_all) = ridge_fit_predict(X_tr_f_all, y_tr_all, X_va_f_all, y_va_all, [X_te_f_ex, X_exp2_f])
        m_te = exact_metrics(y_te_ex, p_te_rf_all)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_rf_all, tr)
        models_per_seed["Ridge_FullSeq1280_CB (all_train)"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

        _, (p_te_rf_ex, p_exp2_rf_ex) = ridge_fit_predict(X_tr_f_all[tr_ex_mask], y_tr_ex, X_va_f_all[va_ex_mask], y_va_ex, [X_te_f_ex, X_exp2_f])
        m_te = exact_metrics(y_te_ex, p_te_rf_ex)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_rf_ex, tr)
        models_per_seed["Ridge_FullSeq1280_CB (exact_train)"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

        # 3. Ridge Delta2560 + CB (exact_train)
        X_tr_d_ex = make_lm_feats(tr_ex, prot_delta_cache)
        X_va_d_ex = make_lm_feats(va_ex, prot_delta_cache)
        X_te_d_ex = make_lm_feats(te_ex, prot_delta_cache)
        X_exp2_d = make_lm_feats(exp2_df, prot_delta_cache)
        _, (p_te_rd_ex, p_exp2_rd_ex) = ridge_fit_predict(X_tr_d_ex, y_tr_ex, X_va_d_ex, y_va_ex, [X_te_d_ex, X_exp2_d])
        m_te = exact_metrics(y_te_ex, p_te_rd_ex)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_rd_ex, tr)
        models_per_seed["Ridge_Delta2560_CB (exact_train)"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

        # 4. HistGBDT Morgan512 + Mut (all_train and exact_train)
        X_tr_m, X_va_m, X_te_ex_m, X_exp2_m = build_morgan_mut_features([tr, va, te_ex, exp2_df], morgan_dict)
        gbdt_all = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=s)
        gbdt_all.fit(X_tr_m, y_tr_all)
        p_te_gb_all = gbdt_all.predict(X_te_ex_m)
        p_exp2_gb_all = gbdt_all.predict(X_exp2_m)
        m_te = exact_metrics(y_te_ex, p_te_gb_all)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_gb_all, tr)
        models_per_seed["HistGBDT_Morgan512_Mut (all_train)"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

        gbdt_ex = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=s)
        gbdt_ex.fit(X_tr_m[tr_ex_mask], y_tr_ex)
        p_te_gb_ex = gbdt_ex.predict(X_te_ex_m)
        p_exp2_gb_ex = gbdt_ex.predict(X_exp2_m)
        m_te = exact_metrics(y_te_ex, p_te_gb_ex)
        m_e2 = eval_on_exp2_85(exp2_df, p_exp2_gb_ex, tr)
        models_per_seed["HistGBDT_Morgan512_Mut (exact_train)"].append({"seed": s, "test_exact_rmse": m_te["rmse"], "test_exact_r": m_te["pearson_r"], "test_exact_r2": m_te["r2"], **m_e2})

    summary = {}
    print("=== 5-Seed Tabular & LM Baselines on splits_exp2_85 + exp2_85 ===")
    for mname, rows in models_per_seed.items():
        df_m = pd.DataFrame(rows)
        summary[mname] = {
            col: {"mean": float(df_m[col].mean()), "std": float(df_m[col].std(ddof=1)), "per_seed": [float(v) for v in df_m[col].tolist()]}
            for col in df_m.columns if col != "seed"
        }
        print(
            f"  {mname:38s} | TestExact RMSE={df_m['test_exact_rmse'].mean():.4f}±{df_m['test_exact_rmse'].std(ddof=1):.4f} (R2={df_m['test_exact_r2'].mean():.4f}) | "
            f"exp2_85 Exact82 RMSE={df_m['exact82_rmse'].mean():.4f}±{df_m['exact82_rmse'].std(ddof=1):.4f} (r={df_m['exact82_r'].mean():.4f}) | "
            f"Hinge85={df_m['hinge85_rmse'].mean():.4f} | Seen68 RMSE={df_m['seen68_rmse'].mean():.4f} (wl-r={df_m['seen68_wl_r'].mean():.4f}) | "
            f"Imz14 RMSE={df_m['imz_exact14_rmse'].mean():.4f} | ΔpKi RMSE={df_m['dpki_predwt_rmse'].mean():.4f}"
        )

    out_path = OUT_DIR / "tabular_baselines_exp2_85.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
