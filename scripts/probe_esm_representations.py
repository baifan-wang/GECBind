#!/usr/bin/env python
"""P0-B 探针：对比不同 ESM2 蛋白池化/突变聚焦表征的突变可区分度与 Ridge 探针精度。"""
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import train_common as tc
from my_dataset import load_embedding_cache, load_ligand_key_map, load_protein_key_map

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "MSE": "M", "CYX": "C",
}


def load_pt_cache(cache_dir: str, dim: int, label: str) -> dict:
    embs, _ = load_embedding_cache(cache_dir, dim, label)
    return {k: v.float().numpy() for k, v in embs.items()}


def parse_pdb_chains(pdb_path: str):
    chains = defaultdict(list)
    seen = set()
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21].strip() or "_"
                try:
                    num = int(line[22:26].strip())
                except ValueError:
                    continue
                if (ch, num) in seen:
                    continue
                seen.add((ch, num))
                chains[ch].append((num, AA3TO1.get(line[17:20].strip(), "X")))
    return chains


def collect_family_pocket_positions(assets_dir: str, seq_map: dict, tu_map: dict):
    """把每条样本 pocket_receptor_pdb 对齐回 protein_sequence 的 0-based 序列坐标集合。"""
    pm = pd.read_csv(os.path.join(assets_dir, "pose_manifest_2448_final.csv"))
    rec_offsets = {}
    for _, row in pm.drop_duplicates(subset=["Protein"]).iterrows():
        prot = row["Protein"]
        seq = seq_map[prot]
        chains = parse_pdb_chains(row["receptor_path"])
        ch_off = {}
        for ch, items in chains.items():
            cseq = "".join(aa for _, aa in items)
            pos = seq.find(cseq[:20])
            if pos >= 0:
                ch_off[ch] = (pos + 1) - items[0][0]
            else:
                mid = len(cseq) // 2
                pos2 = seq.find(cseq[mid : mid + 20])
                if pos2 >= 0:
                    ch_off[ch] = (pos2 + 1) - items[mid][0]
        rec_offsets[prot] = ch_off

    family_pocket = defaultdict(set)
    prot_pocket = defaultdict(set)
    for _, row in pm.iterrows():
        prot = row["Protein"]
        tu = tu_map[prot]
        seq = seq_map[prot]
        ch_off = rec_offsets[prot]
        chains = parse_pdb_chains(row["pocket_receptor_pdb"])
        for ch, items in chains.items():
            delta = ch_off[ch]
            for num, _ in items:
                idx0 = num + delta - 1
                if 0 <= idx0 < len(seq):
                    family_pocket[tu].add(idx0)
                    prot_pocket[prot].add(idx0)
    return {k: sorted(v) for k, v in family_pocket.items()}, {k: sorted(v) for k, v in prot_pocket.items()}


def identify_wt_and_mutations(u_df: pd.DataFrame):
    """在每个 target_uniprot 内确定 WT 序列和各蛋白的 0-based 突变位点。"""
    wt_seq = {}
    wt_prot = {}
    mut_pos = {}
    hotspot_pos = defaultdict(set)
    for tu, grp in u_df.groupby("target_uniprot"):
        seqs = grp["protein_sequence"].tolist()
        L = len(seqs[0])
        consensus = "".join(Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(L))
        matches = grp[grp["protein_sequence"] == consensus]
        assert len(matches) >= 1, f"no consensus WT found for {tu}"
        wt_seq[tu] = consensus
        wt_prot[tu] = matches.iloc[0]["UniProt"]
        for _, r in grp.iterrows():
            s = r["protein_sequence"]
            pos = [i for i in range(L) if s[i] != consensus[i]]
            mut_pos[r["UniProt"]] = pos
            hotspot_pos[tu].update(pos)
    return wt_seq, wt_prot, mut_pos, {k: sorted(v) for k, v in hotspot_pos.items()}


def ridge_fit_predict(X_tr, y_tr, X_va, y_va, X_evals, alphas=(0.1, 1.0, 10.0, 50.0, 200.0, 1000.0)):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu
    D = Z_tr.shape[1]
    N = Z_tr.shape[0]
    best = None
    # Dual ridge when D > N, primal otherwise
    if D > N:
        K = Z_tr @ Z_tr.T
        Kv = Z_va @ Z_tr.T
        for a in alphas:
            dual_w = np.linalg.solve(K + a * np.eye(N), yc)
            pv = Kv @ dual_w + y_mu
            rmse = float(np.sqrt(np.mean((pv - y_va) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, a, dual_w, "dual")
        _, best_a, dual_w, _ = best
        preds = [((X_e - mu) / sd @ Z_tr.T) @ dual_w + y_mu for X_e in X_evals]
    else:
        XtX = Z_tr.T @ Z_tr
        Xty = Z_tr.T @ yc
        for a in alphas:
            w = np.linalg.solve(XtX + a * np.eye(D), Xty)
            pv = Z_va @ w + y_mu
            rmse = float(np.sqrt(np.mean((pv - y_va) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, a, w, "primal")
        _, best_a, w, _ = best
        preds = [((X_e - mu) / sd) @ w + y_mu for X_e in X_evals]
    return best_a, preds


def within_ligand_pearson(df: pd.DataFrame, preds: np.ndarray, min_n: int = 5) -> float:
    tmp = df.copy()
    tmp["_p"] = preds
    rs, ws = [], []
    for _, g in tmp.groupby("Ligand"):
        if len(g) < min_n or g["Affinity"].std() < 1e-8 or g["_p"].std() < 1e-8:
            continue
        r = np.corrcoef(g["Affinity"], g["_p"])[0, 1]
        if np.isfinite(r):
            rs.append(float(r))
            ws.append(len(g))
    return float(np.average(rs, weights=ws)) if rs else float("nan")


def main():
    assets = os.path.join(ROOT, "assets", "ahas_2448")
    tr = pd.read_csv(os.path.join(assets, "splits", "seed_20261112", "train_geometry.csv"))
    va = pd.read_csv(os.path.join(assets, "splits", "seed_20261112", "val_geometry.csv"))
    te = pd.read_csv(os.path.join(assets, "splits", "seed_20261112", "test_geometry.csv"))
    ind = pd.read_csv(os.path.join(assets, "independent35", "independent35_geometry.csv"))
    all_df = pd.concat([tr, va, te, ind], ignore_index=True)

    p_df = all_df[["Protein", "UniProt", "target_uniprot", "protein_sequence"]].drop_duplicates(subset=["Protein"]).reset_index(drop=True)
    u_df = all_df[["Protein", "UniProt", "target_uniprot", "protein_sequence"]].drop_duplicates(subset=["UniProt"]).reset_index(drop=True)
    seq_by_prot = dict(zip(p_df["Protein"], p_df["protein_sequence"]))
    tu_by_prot = dict(zip(p_df["Protein"], p_df["target_uniprot"]))
    seq_by_u = dict(zip(u_df["UniProt"], u_df["protein_sequence"]))
    tu_by_u = dict(zip(u_df["UniProt"], u_df["target_uniprot"]))

    family_pocket, _ = collect_family_pocket_positions(assets, seq_by_prot, tu_by_prot)
    wt_seq, wt_u, mut_pos, hotspot_pos = identify_wt_and_mutations(u_df)

    # Load ligand ChemBERTa embeddings & baseline protein ESM2
    lig_map = load_ligand_key_map(os.path.join(assets, "herb_assets", "ligand_key_map.csv"))
    lig_cache = load_pt_cache(os.path.join(assets, "embedding_cache", "ligands"), 768, "ligand")

    prot_map = load_protein_key_map(os.path.join(assets, "herb_assets", "protein_key_map.csv"))
    base_prot_cache = load_pt_cache(os.path.join(assets, "embedding_cache", "proteins_fullseq_baseline"), 1280, "protein")

    # Extract full-sequence per-residue ESM2 representations once on GPU
    t0 = time.time()
    esm_dir = os.path.join(ROOT, "esm2_t33_650M_UR50D")
    tok = AutoTokenizer.from_pretrained(esm_dir, local_files_only=True)
    model = AutoModel.from_pretrained(esm_dir, local_files_only=True, torch_dtype=torch.float16).cuda().eval()

    per_res_emb = {}
    with torch.no_grad():
        for i in range(0, len(u_df), 8):
            chunk = u_df.iloc[i : i + 8]
            seqs = chunk["protein_sequence"].tolist()
            enc = tok(seqs, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc).last_hidden_state.float().cpu().numpy()
            for j, (_, row) in enumerate(chunk.iterrows()):
                L = len(row["protein_sequence"])
                # index 0 is <cls>, 1..L are residues
                per_res_emb[row["UniProt"]] = out[j, 1 : L + 1]
    print(f"Extracted per-residue ESM2 for {len(per_res_emb)} proteins in {time.time() - t0:.1f}s")

    # Also test T05 truncated +-20aa window forwarded independently through ESM2
    trunc_window_emb = {}
    with torch.no_grad():
        win_items = []
        for _, row in u_df.iterrows():
            u = row["UniProt"]
            tu = row["target_uniprot"]
            seq = row["protein_sequence"]
            pos_list = mut_pos[u]
            if pos_list:
                for p in pos_list:
                    lo = max(0, p - 20)
                    hi = min(len(seq), p + 21)
                    win_items.append((u, seq[lo:hi]))
            else:
                # WT: average over family pocket residues windows or pocket subseq
                pk = family_pocket[tu]
                win_items.append((u, "".join(seq[i] for i in pk)))
        agg = defaultdict(list)
        for i in range(0, len(win_items), 16):
            sub = win_items[i : i + 16]
            enc = tok([x[1] for x in sub], return_tensors="pt", padding=True)
            enc_gpu = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc_gpu).last_hidden_state.float()
            mask = enc["attention_mask"].cuda().clone()
            # exclude bos & eos
            mask[:, 0] = 0
            lengths = mask.sum(dim=1)
            for j, (u, s) in enumerate(sub):
                vec = out[j, 1 : 1 + len(s)].mean(dim=0).cpu().numpy()
                agg[u].append(vec)
        for u, vs in agg.items():
            trunc_window_emb[u] = np.mean(vs, axis=0)
    del model
    torch.cuda.empty_cache()

    # Build candidate representations
    reps = defaultdict(dict)
    for _, row in u_df.iterrows():
        u = row["UniProt"]
        tu = row["target_uniprot"]
        H = per_res_emb[u]
        H_wt = per_res_emb[wt_u[tu]]
        pk = family_pocket[tu]
        hs = hotspot_pos.get(tu, [])
        core_pk = sorted(set(pk) | set(hs))
        mpos = mut_pos[u]
        L = len(H)

        # V0: existing full-seq cache
        reps["V0_fullseq_cache_1280"][u] = base_prot_cache[prot_map[u]] if u in prot_map else H.mean(axis=0)
        # V1: family 8A pocket residues from full-seq ESM2 (1280)
        reps["V1_pocket_pool_1280"][u] = H[pk].mean(axis=0)
        # V2: pocket + mutation hotspots union (1280)
        reps["V2_pocket_hotspot_1280"][u] = H[core_pk].mean(axis=0)
        # V3: concat(pocket 1280, mut_local +-20aa or hotspot +-20aa 1280)
        if mpos:
            win_idx = sorted({idx for p in mpos for idx in range(max(0, p - 20), min(L, p + 21))})
        else:
            win_idx = sorted({idx for p in (hs if hs else pk) for idx in range(max(0, p - 5), min(L, p + 6))})
        reps["V3_pocket_plus_local20_2560"][u] = np.concatenate([H[pk].mean(axis=0), H[win_idx].mean(axis=0)])
        # V4: concat(pocket 1280, mut_site/pocket + scaled delta (H_mut - H_wt) at mut_pos+-10)
        dH = H - H_wt
        if mpos:
            d_idx = sorted({idx for p in mpos for idx in range(max(0, p - 10), min(L, p + 11))})
            delta_vec = dH[d_idx].mean(axis=0) * 10.0
            site_delta = dH[mpos].mean(axis=0)
        else:
            delta_vec = np.zeros(1280, dtype=np.float32)
            site_delta = np.zeros(1280, dtype=np.float32)
        reps["V4_pocket_plus_delta10_2560"][u] = np.concatenate([H[pk].mean(axis=0), delta_vec])
        reps["V4b_pocket_plus_site_delta_2560"][u] = np.concatenate([H[pk].mean(axis=0), site_delta])
        # V5: T05 independent truncated window ESM2
        reps["V5_pocket_plus_trunc20_2560"][u] = np.concatenate([H[pk].mean(axis=0), trunc_window_emb[u]])
        # V6: single 1280 pocket + normalized delta residual
        reps["V6_pocket_plus_norm_delta_1280"][u] = H[pk].mean(axis=0) + 5.0 * dH[core_pk].mean(axis=0)

    # Measure pairwise separability on P0DP90 (EcAHASII) single mutants & evaluate Ridge probes
    ec_singles = [u for _, u in zip(u_df["target_uniprot"], u_df["UniProt"]) if _ == "P0DP90" and len(mut_pos[u]) == 1][:40]

    def feat_mat(df, rep_dict):
        P = np.stack([rep_dict[str(u)] for u in df["UniProt"]], axis=0)
        L = np.stack([lig_cache[lig_map[str(l)]] for l in df["Ligand"]], axis=0)
        return np.concatenate([P, L], axis=1)

    y_tr = tr["Affinity"].to_numpy(dtype=np.float64)
    y_va = va["Affinity"].to_numpy(dtype=np.float64)
    y_te = te["Affinity"].to_numpy(dtype=np.float64)
    y_ind = ind["Affinity"].to_numpy(dtype=np.float64)
    seen_mask = ind["Ligand"].astype(str).isin(set(tr["Ligand"].astype(str))).to_numpy()

    print("\n=== ESM2 Representation Ablation (Ridge Probe, train->val->test/ind35) ===")
    for name, rdict in reps.items():
        # Separability among Ec singles
        E = np.stack([rdict[u] for u in ec_singles], axis=0)
        En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        cos_mat = En @ En.T
        tri = np.triu_indices(len(ec_singles), k=1)
        l2_mat = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
        med_cos = float(np.median(cos_mat[tri]))
        med_l2 = float(np.median(l2_mat[tri]))

        X_tr = feat_mat(tr, rdict)
        X_va = feat_mat(va, rdict)
        X_te = feat_mat(te, rdict)
        X_ind = feat_mat(ind, rdict)
        a, (p_va, p_te, p_ind) = ridge_fit_predict(X_tr, y_tr, X_va, y_va, [X_va, X_te, X_ind])
        m_te = tc.run_metrics(y_te.reshape(-1, 1), p_te.reshape(-1, 1))
        m_ind = tc.run_metrics(y_ind.reshape(-1, 1), p_ind.reshape(-1, 1))
        m_seen = tc.run_metrics(y_ind[seen_mask].reshape(-1, 1), p_ind[seen_mask].reshape(-1, 1))
        wl_r = within_ligand_pearson(te, p_te)
        print(
            f"{name:34s} | cos={med_cos:.5f} L2={med_l2:6.3f} | alpha={a:6.1f} | "
            f"test R2={float(m_te['r2']):.4f} r={float(m_te['pearson_r']):.4f} RMSE={float(m_te['rmse']):.4f} wl_r={wl_r:.4f} | "
            f"ind35 r={float(m_ind['pearson_r']):.4f} seen_r={float(m_seen['pearson_r']):.4f} RMSE={float(m_ind['rmse']):.4f}"
        )


if __name__ == "__main__":
    main()
