#!/usr/bin/env python
"""Build IC50 pocket-focused (1280d) and pocket+additive-mutant-delta (2560d) ESM-2 caches."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_dataset import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EMBEDDING_INDEX_SCHEMA_VERSION,
    EMBEDDING_SHARD_SCHEMA_VERSION,
    load_embedding_cache,
    load_protein_key_map,
    parse_protein_graph,
)

GECHIST_ROOT = Path(r"D:\ml\gecbind")
PREP_CSV = GECHIST_ROOT / "runs" / "herbicide_preparation" / "tp9_reference_correction" / "prepared" / "ic50_all_prepared_reference.csv"
GRAPH_DICT_PKL = ROOT / "assets" / "ic50_10328" / "herbicide_graph_dict_reference_augmented.pkl"
PROTEIN_KEY_MAP = ROOT / "assets" / "ahas_2448" / "herb_assets" / "protein_key_map.csv"
BASE_MANIFEST = ROOT / "assets" / "ahas_2448" / "embedding_cache" / "proteins_fullseq_baseline" / "manifest.json"
ESM_DIR = ROOT / "esm2_t33_650M_UR50D"
OUT_BASE = ROOT / "assets" / "ic50_10328" / "embedding_cache"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}


def resolve_structure_path(raw_path: str, protein: str) -> Path:
    if pd.isna(raw_path) or not str(raw_path).strip():
        if protein == "HBPROT00042":
            p = GECHIST_ROOT / "runs" / "herbicide_preparation" / "pdb" / "structures" / "1G6S.pdb"
            if p.is_file():
                return p
        raise FileNotFoundError(f"Missing graph_reference_structure for {protein}: {raw_path!r}")
    s = str(raw_path).strip()
    if s.startswith("/mnt/d/"):
        s = "D:/" + s[len("/mnt/d/"):]
    p = Path(s)
    if not p.is_absolute():
        p = GECHIST_ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"Structure PDB not found for {protein}: {p}")
    return p


def extract_aligned_pocket_positions(prep_df: pd.DataFrame, graph_dict: dict) -> tuple[dict[str, list[int]], dict]:
    """Map .graph nodes via PDB CA coords + SequenceMatcher back to 0-based indices in model_protein_sequence."""
    by_uniprot: dict[str, set[int]] = defaultdict(set)
    audit_rows = []

    prot_entries = prep_df.drop_duplicates(subset=["Protein", "graph_reference_structure"]).copy()
    for _, row in prot_entries.iterrows():
        prot = str(row["Protein"])
        up = str(row["UniProt"])
        seq = str(row["model_protein_sequence"] or row["protein_sequence"]).strip().upper()
        struct_path = resolve_structure_path(row["graph_reference_structure"], prot)

        ca_items = []
        seen_res = set()
        for line in struct_path.read_text(encoding="ascii", errors="replace").splitlines():
            if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A"):
                continue
            ch = line[21]
            rseq = int(line[22:26])
            icode = line[26].strip()
            if (ch, rseq, icode) in seen_res:
                continue
            seen_res.add((ch, rseq, icode))
            aa1 = AA3_TO_1.get(line[17:20].strip(), "X")
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            ca_items.append((ch, rseq, icode, aa1, xyz))

        by_ch: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for idx_ca, (ch, _, _, aa1, _) in enumerate(ca_items):
            by_ch[ch].append((idx_ca, aa1))

        # Align chains; retain only chains with strong identity to target sequence (filters hetero-partners like PSII-D2)
        ca_to_seq: dict[int, int] = {}
        chain_stats = {}
        for ch, items in by_ch.items():
            pseq = "".join(aa for _, aa in items)
            sm = SequenceMatcher(None, pseq, seq, autojunk=False)
            local_map = {}
            for blk in sm.get_matching_blocks():
                for k in range(blk.size):
                    local_map[items[blk.a + k][0]] = blk.b + k
            frac = len(local_map) / max(1, len(items))
            chain_stats[ch] = (len(local_map), len(items), frac)
            if frac >= 0.85 or len(local_map) >= 0.80 * len(seq):
                ca_to_seq.update(local_map)

        # Fallback if all chains were short fragments
        if not ca_to_seq:
            best_ch = max(chain_stats, key=lambda c: chain_stats[c][0])
            items = by_ch[best_ch]
            pseq = "".join(aa for _, aa in items)
            sm = SequenceMatcher(None, pseq, seq, autojunk=False)
            for blk in sm.get_matching_blocks():
                for k in range(blk.size):
                    ca_to_seq[items[blk.a + k][0]] = blk.b + k

        g = parse_protein_graph(graph_dict[f"{prot}_{row['Ligand']}.graph"])
        g_xyz = np.array([[nd["x"], nd["y"], nd["z"]] for nd in g.nodes], dtype=np.float64)
        ca_xyz = np.array([it[4] for it in ca_items], dtype=np.float64)
        dists = np.linalg.norm(g_xyz[:, None, :] - ca_xyz[None, :, :], axis=2)
        nn_idx = dists.argmin(axis=1)
        nn_dist = dists.min(axis=1)

        mapped_pos = []
        skipped = 0
        for i in range(len(g.nodes)):
            if nn_dist[i] <= 0.15 and int(nn_idx[i]) in ca_to_seq:
                pos0 = ca_to_seq[int(nn_idx[i])]
                mapped_pos.append(pos0)
                by_uniprot[up].add(pos0)
            else:
                skipped += 1

        if len(mapped_pos) < 15:
            raise ValueError(
                f"Too few aligned pocket nodes for {prot} ({up}): {len(mapped_pos)}/{len(g.nodes)}, "
                f"chain_stats={chain_stats}"
            )
        audit_rows.append({
            "Protein": prot,
            "UniProt": up,
            "target_family": str(row["target_family"]),
            "seq_len": len(seq),
            "n_graph_nodes": len(g.nodes),
            "n_aligned_nodes": len(mapped_pos),
            "n_skipped_hetero_or_unaligned": skipped,
            "max_nn_dist": round(float(nn_dist.max()), 5),
        })

    pocket_by_uniprot = {up: sorted(idxs) for up, idxs in by_uniprot.items()}
    return pocket_by_uniprot, {"entries": audit_rows, "n_uniprots": len(pocket_by_uniprot)}


def compute_esm_per_res(model, tok, seq: str, window: int = 1000, overlap: int = 100) -> np.ndarray:
    L = len(seq)
    if L <= 1022:
        enc = tok([seq], return_tensors="pt", padding=False, truncation=False)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc).last_hidden_state.float().cpu().numpy()
        return out[0, 1 : L + 1]

    stride = window - overlap
    acc = np.zeros((L, 1280), dtype=np.float64)
    cnt = np.zeros((L, 1), dtype=np.float64)
    starts = list(range(0, max(1, L - window + 1), stride))
    if not starts or starts[-1] + window < L:
        starts.append(max(0, L - window))
    for st in starts:
        ed = min(L, st + window)
        sub_seq = seq[st:ed]
        enc = tok([sub_seq], return_tensors="pt", padding=False, truncation=False)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc).last_hidden_state.float().cpu().numpy()[0, 1 : len(sub_seq) + 1]
        acc[st:ed] += out
        cnt[st:ed] += 1.0
    if (cnt <= 0).any():
        raise ValueError(f"Window coverage gap for seq len={L}")
    return (acc / cnt).astype(np.float32)


def write_compatible_cache(out_dir: Path, keys: list[str], tensor: torch.Tensor, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = tensor.detach().cpu().to(torch.float32).contiguous()
    shard_name = "shard_00000.pt"
    torch.save(
        {
            "schema_version": EMBEDDING_SHARD_SCHEMA_VERSION,
            "keys": list(keys),
            "embeddings": arr,
            "dtype": "float32",
        },
        out_dir / shard_name,
    )
    h = hashlib.sha256()
    h.update(json.dumps(list(keys), sort_keys=True).encode("utf-8"))
    h.update(arr.numpy().tobytes())
    index = {
        "schema_version": EMBEDDING_INDEX_SCHEMA_VERSION,
        "shards": [{"file": shard_name, "n": len(keys), "keys": list(keys), "sha256": h.hexdigest()}],
        "total_keys": len(keys),
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    t0 = time.time()
    prep_df = pd.read_csv(PREP_CSV, low_memory=False)
    prep_df["seq"] = prep_df["model_protein_sequence"].fillna(prep_df["protein_sequence"]).astype(str).str.strip().str.upper()
    with GRAPH_DICT_PKL.open("rb") as f:
        graph_dict = pickle.load(f)
    prot_map = load_protein_key_map(str(PROTEIN_KEY_MAP))
    base_manifest = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))

    pocket_by_up, align_audit = extract_aligned_pocket_positions(prep_df, graph_dict)

    u_df = (
        prep_df[["UniProt", "target_family", "is_mutant", "mutation", "seq"]]
        .drop_duplicates(subset=["UniProt"])
        .sort_values("UniProt")
        .reset_index(drop=True)
    )
    if len(u_df) != 59:
        raise ValueError(f"Expected 59 unique UniProts in IC50, got {len(u_df)}")

    # WT reference mapping for mutant families
    wt_by_family = {
        "ppo": u_df.loc[u_df["UniProt"] == "HBPROT00160", "seq"].iloc[0],
        "psii_d1": u_df.loc[u_df["UniProt"] == "HBPROT00050", "seq"].iloc[0],
    }

    mut_pos_by_up: dict[str, list[int]] = {}
    delta_pairs: list[tuple[str, str, str]] = []
    for _, row in u_df.iterrows():
        up = str(row["UniProt"])
        fam = str(row["target_family"])
        seq = str(row["seq"])
        if bool(row["is_mutant"]):
            wt_seq = wt_by_family[fam]
            if len(seq) != len(wt_seq):
                raise ValueError(f"Mutant {up} length {len(seq)} != WT length {len(wt_seq)}")
            pos_list = [i for i in range(len(seq)) if seq[i] != wt_seq[i]]
            if not pos_list:
                raise ValueError(f"Mutant {up} has zero sequence diffs from WT")
            mut_pos_by_up[up] = pos_list
            clusters = []
            for p in pos_list:
                if not clusters or p - clusters[-1][1] > 25:
                    clusters.append([p, p])
                else:
                    clusters[-1][1] = p
            for c_lo, c_hi in clusters:
                lo, hi = max(0, c_lo - 20), min(len(seq), c_hi + 21)
                delta_pairs.append((up, seq[lo:hi], wt_seq[lo:hi]))
        else:
            mut_pos_by_up[up] = []

    print(f"[ESM] Loading {ESM_DIR} on CUDA for {len(u_df)} proteins + {len(delta_pairs)} mutant delta windows...")
    tok = AutoTokenizer.from_pretrained(str(ESM_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(ESM_DIR), local_files_only=True, dtype=torch.float16).cuda().eval()

    per_res_emb: dict[str, np.ndarray] = {}
    for _, row in u_df.iterrows():
        up = str(row["UniProt"])
        per_res_emb[up] = compute_esm_per_res(model, tok, str(row["seq"]))

    delta_acc: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(1280, dtype=np.float32))
    if delta_pairs:
        all_seqs = []
        for _, ms, ws in delta_pairs:
            all_seqs.extend([ms, ws])
        vecs = []
        with torch.no_grad():
            for i in range(0, len(all_seqs), 32):
                sub = all_seqs[i : i + 32]
                enc = tok(sub, return_tensors="pt", padding=True)
                enc_gpu = {k: v.cuda() for k, v in enc.items()}
                out = model(**enc_gpu).last_hidden_state.float()
                for j, s in enumerate(sub):
                    vecs.append(out[j, 1 : 1 + len(s)].mean(dim=0).cpu().numpy())
        for idx, (up, _, _) in enumerate(delta_pairs):
            delta_acc[up] = delta_acc[up] + (vecs[2 * idx] - vecs[2 * idx + 1])

    del model
    torch.cuda.empty_cache()

    keys, vecs_1280, vecs_delta_2560 = [], [], []
    wt_nonzero_err = []
    mut_zero_err = []
    for _, row in u_df.iterrows():
        up = str(row["UniProt"])
        k = prot_map[up]
        pk = sorted(set(pocket_by_up[up]) | set(mut_pos_by_up[up]))
        v_pk = per_res_emb[up][pk].mean(axis=0).astype(np.float32)
        v_del = delta_acc[up] if up in delta_acc else np.zeros(1280, dtype=np.float32)
        if bool(row["is_mutant"]):
            if float(np.linalg.norm(v_del)) <= 1e-6:
                mut_zero_err.append(up)
        else:
            if float(np.linalg.norm(v_del)) != 0.0:
                wt_nonzero_err.append(up)
        keys.append(k)
        vecs_1280.append(v_pk)
        vecs_delta_2560.append(np.concatenate([v_pk, v_del], axis=0))

    if wt_nonzero_err or mut_zero_err:
        raise ValueError(f"Delta sanity check failed: wt_nonzero={wt_nonzero_err}, mut_zero={mut_zero_err}")

    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    common_meta = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "exclude_bos_eos": True,
        "generated_at": now,
        "lm": "esm",
        "max_length": base_manifest.get("max_length", 1022),
        "long_input_strategy": "windowed_mean_W1000_OV100_per_residue_pocket",
        "model_config_sha256": base_manifest.get("model_config_sha256"),
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": base_manifest.get("model_revision"),
        "tokenizer_revision": base_manifest.get("tokenizer_revision"),
        "sequence_normalization": "strip_keep_upper_no_rewrite",
        "smiles_normalization": "n/a",
        "script_version": "ic50_esm_cache_v1",
        "n_items": len(keys),
    }

    dir_1280 = OUT_BASE / "proteins_pocket_pool_1280"
    write_compatible_cache(
        dir_1280, keys, torch.from_numpy(np.stack(vecs_1280)),
        {**common_meta, "pooling": "ic50_8A_pocket_plus_mut_sites_mean_pool", "embedding_dim": 1280},
    )
    loaded_1280, _ = load_embedding_cache(str(dir_1280), 1280, "protein")

    dir_2560 = OUT_BASE / "proteins_pocket_delta20_2560"
    write_compatible_cache(
        dir_2560, keys, torch.from_numpy(np.stack(vecs_delta_2560)),
        {**common_meta, "pooling": "concat(ic50_8A_pocket_pool_1280, sum_cluster_pm20_wt_delta_1280)", "embedding_dim": 2560},
    )
    loaded_2560, _ = load_embedding_cache(str(dir_2560), 2560, "protein")

    align_audit["n_mutants"] = int(u_df["is_mutant"].sum())
    align_audit["n_gt1022"] = int((u_df["seq"].str.len() > 1022).sum())
    align_audit["mutant_delta_norms"] = {
        str(r["UniProt"]): round(float(np.linalg.norm(delta_acc[str(r["UniProt"])])), 5)
        for _, r in u_df[u_df["is_mutant"] == True].iterrows()
    }
    audit_path = OUT_BASE / "pocket_alignment_audit.json"
    audit_path.write_text(json.dumps(align_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ESM] Built & verified in {time.time() - t0:.1f}s: "
        f"1280={len(loaded_1280)}, delta2560={len(loaded_2560)}, "
        f"mut_norms={align_audit['mutant_delta_norms']}"
    )


if __name__ == "__main__":
    main()
