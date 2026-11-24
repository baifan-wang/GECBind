#!/usr/bin/env python
"""P0-B: 生成 AHAS 236 条蛋白的 ESM2 口袋聚焦缓存 (1280d) 与 口袋+局部突变窗口缓存 (2560d)。"""
import datetime
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from my_dataset import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EMBEDDING_INDEX_SCHEMA_VERSION,
    EMBEDDING_SHARD_SCHEMA_VERSION,
    load_embedding_cache,
    load_protein_key_map,
)
from scripts.probe_esm_representations import (
    collect_family_pocket_positions,
    identify_wt_and_mutations,
)


def write_compatible_cache(out_dir: str, keys: list, tensor: torch.Tensor, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    arr = tensor.detach().cpu().to(torch.float32).contiguous()
    shard_name = "shard_00000.pt"
    torch.save(
        {
            "schema_version": EMBEDDING_SHARD_SCHEMA_VERSION,
            "keys": list(keys),
            "embeddings": arr,
            "dtype": "float32",
        },
        os.path.join(out_dir, shard_name),
    )
    h = hashlib.sha256()
    h.update(json.dumps(list(keys), sort_keys=True).encode("utf-8"))
    h.update(arr.numpy().tobytes())
    shard_sha = h.hexdigest()

    index = {
        "schema_version": EMBEDDING_INDEX_SCHEMA_VERSION,
        "shards": [
            {
                "file": shard_name,
                "n": len(keys),
                "keys": list(keys),
                "sha256": shard_sha,
            }
        ],
        "total_keys": len(keys),
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)


def main():
    assets = os.path.join(ROOT, "assets", "ahas_2448")
    dfs = [
        pd.read_csv(os.path.join(assets, "splits", "seed_20261112", f"{s}_geometry.csv"))
        for s in ("train", "val", "test")
    ] + [pd.read_csv(os.path.join(assets, "independent35", "independent35_geometry.csv"))]
    extra106_csv = os.path.join(assets, "independent_extra106", "independent_extra106_geometry.csv")
    if os.path.exists(extra106_csv):
        dfs.append(pd.read_csv(extra106_csv))
    all_df = pd.concat(dfs, ignore_index=True)

    p_df = all_df[["Protein", "UniProt", "target_uniprot", "protein_sequence"]].drop_duplicates(subset=["Protein"]).reset_index(drop=True)
    u_df = all_df[["Protein", "UniProt", "target_uniprot", "protein_sequence"]].drop_duplicates(subset=["UniProt"]).reset_index(drop=True)
    seq_by_prot = dict(zip(p_df["Protein"], p_df["protein_sequence"]))
    tu_by_prot = dict(zip(p_df["Protein"], p_df["target_uniprot"]))

    family_pocket, _ = collect_family_pocket_positions(assets, seq_by_prot, tu_by_prot)
    wt_seq, _, mut_pos, _ = identify_wt_and_mutations(u_df)
    prot_map = load_protein_key_map(os.path.join(assets, "herb_assets", "protein_key_map.csv"))

    with open(os.path.join(assets, "embedding_cache", "proteins_fullseq_baseline", "manifest.json"), "r", encoding="utf-8") as f:
        base_manifest = json.load(f)

    t0 = time.time()
    esm_dir = os.path.join(ROOT, "esm2_t33_650M_UR50D")
    tok = AutoTokenizer.from_pretrained(esm_dir, local_files_only=True)
    model = AutoModel.from_pretrained(esm_dir, local_files_only=True, dtype=torch.float16).cuda().eval()

    per_res_emb = {}
    with torch.no_grad():
        for i in range(0, len(u_df), 8):
            chunk = u_df.iloc[i : i + 8]
            enc = tok(chunk["protein_sequence"].tolist(), return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc).last_hidden_state.float().cpu().numpy()
            for j, (_, row) in enumerate(chunk.iterrows()):
                L = len(row["protein_sequence"])
                per_res_emb[row["UniProt"]] = out[j, 1 : L + 1]

    # T05 truncated +-20aa window forwarded independently through ESM2 + cluster-additive WT delta
    trunc_window_emb = {}
    delta_window_emb = {}
    with torch.no_grad():
        win_items = []
        delta_pairs = []
        for _, row in u_df.iterrows():
            u = row["UniProt"]
            tu = row["target_uniprot"]
            seq = row["protein_sequence"]
            wt = wt_seq.get(tu, "")
            pos_list = sorted(mut_pos[u])
            if pos_list:
                for p in pos_list:
                    win_items.append((u, seq[max(0, p - 20) : min(len(seq), p + 21)]))
                if len(seq) == len(wt):
                    clusters = []
                    for p in pos_list:
                        if not clusters or p - clusters[-1][1] > 25:
                            clusters.append([p, p])
                        else:
                            clusters[-1][1] = p
                    for c_lo, c_hi in clusters:
                        lo, hi = max(0, c_lo - 20), min(len(seq), c_hi + 21)
                        delta_pairs.append((u, seq[lo:hi], wt[lo:hi]))
            else:
                win_items.append((u, "".join(seq[i] for i in family_pocket[tu])))
        agg = defaultdict(list)
        for i in range(0, len(win_items), 16):
            sub = win_items[i : i + 16]
            enc = tok([x[1] for x in sub], return_tensors="pt", padding=True)
            enc_gpu = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc_gpu).last_hidden_state.float()
            for j, (u, s) in enumerate(sub):
                agg[u].append(out[j, 1 : 1 + len(s)].mean(dim=0).cpu().numpy())
        for u, vs in agg.items():
            trunc_window_emb[u] = np.mean(vs, axis=0)

        delta_acc = defaultdict(lambda: np.zeros(1280, dtype=np.float32))
        all_delta_seqs = []
        for _, m_s, w_s in delta_pairs:
            all_delta_seqs.append(m_s)
            all_delta_seqs.append(w_s)
        delta_vecs = []
        for i in range(0, len(all_delta_seqs), 32):
            sub_s = all_delta_seqs[i : i + 32]
            enc = tok(sub_s, return_tensors="pt", padding=True)
            enc_gpu = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc_gpu).last_hidden_state.float()
            for j, s in enumerate(sub_s):
                delta_vecs.append(out[j, 1 : 1 + len(s)].mean(dim=0).cpu().numpy())
        for idx, (u, _, _) in enumerate(delta_pairs):
            delta_acc[u] = delta_acc[u] + (delta_vecs[2 * idx] - delta_vecs[2 * idx + 1])
        for _, row in u_df.iterrows():
            u = row["UniProt"]
            delta_window_emb[u] = delta_acc[u] if u in delta_acc else np.zeros(1280, dtype=np.float32)
    del model
    torch.cuda.empty_cache()

    keys = []
    vecs_1280 = []
    vecs_2560 = []
    vecs_delta_2560 = []
    for _, row in u_df.iterrows():
        u = str(row["UniProt"])
        tu = row["target_uniprot"]
        k = prot_map[u]
        pk = sorted(set(family_pocket[tu]) | set(mut_pos[u]))
        v_pk = per_res_emb[u][pk].mean(axis=0)
        v_loc = trunc_window_emb[u]
        v_del = delta_window_emb[u]
        keys.append(k)
        vecs_1280.append(v_pk)
        vecs_2560.append(np.concatenate([v_pk, v_loc], axis=0))
        vecs_delta_2560.append(np.concatenate([v_pk, v_del], axis=0))

    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    common_meta = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "exclude_bos_eos": True,
        "generated_at": now,
        "lm": "esm",
        "max_length": base_manifest.get("max_length", 1022),
        "long_input_strategy": "full_sequence_per_residue_index",
        "model_config_sha256": base_manifest.get("model_config_sha256"),
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": base_manifest.get("model_revision"),
        "tokenizer_revision": base_manifest.get("tokenizer_revision"),
        "sequence_normalization": "strip_keep_upper_no_rewrite",
        "smiles_normalization": "n/a",
        "script_version": "p0b_ahas_esm_cache_v2",
        "n_items": len(keys),
    }

    dir_1280 = os.path.join(assets, "embedding_cache", "proteins_pocket_pool_1280")
    write_compatible_cache(
        dir_1280, keys, torch.from_numpy(np.stack(vecs_1280)),
        {**common_meta, "pooling": "family_8A_pocket_plus_mut_sites_mean_pool", "embedding_dim": 1280},
    )
    loaded_1280, _ = load_embedding_cache(dir_1280, 1280, "protein")

    dir_2560 = os.path.join(assets, "embedding_cache", "proteins_pocket_local20_2560")
    write_compatible_cache(
        dir_2560, keys, torch.from_numpy(np.stack(vecs_2560)),
        {**common_meta, "pooling": "concat(family_8A_pocket_pool_1280, mut_local_pm20_esm_1280)", "embedding_dim": 2560},
    )
    loaded_2560, _ = load_embedding_cache(dir_2560, 2560, "protein")

    dir_delta = os.path.join(assets, "embedding_cache", "proteins_pocket_delta20_2560")
    write_compatible_cache(
        dir_delta, keys, torch.from_numpy(np.stack(vecs_delta_2560)),
        {**common_meta, "pooling": "concat(family_8A_pocket_pool_1280, sum_cluster_pm20_wt_delta_1280)", "embedding_dim": 2560},
    )
    loaded_delta, _ = load_embedding_cache(dir_delta, 2560, "protein")

    print(
        f"Built & verified ESM caches in {time.time() - t0:.1f}s: "
        f"1280={len(loaded_1280)}, local2560={len(loaded_2560)}, delta2560={len(loaded_delta)} ({dir_delta})"
    )


if __name__ == "__main__":
    main()
