#!/usr/bin/env python
"""Merge non-AHAS 507 herbicide Kd/Ki rows cleanly onto splits_exp2_85 (zero leakage).

Builds:
1. pose_graph_dict_exp2_85_with_nonahas.pkl (2,487 extra106 + 331 non-AHAS = 2,818 keys)
2. protein_graph_node_meta_exp2_85_with_nonahas.pkl (2,818 keys)
3. embedding_cache/proteins_pocket_delta20_2560_exp2_85_with_nonahas (238 authoritative AHAS + 17 non-AHAS = 255 keys)
4. splits_exp2_85_with_nonahas/seed_*/train_geometry_plus_nonahas.csv (with is_nonahas, sample_weight_w025)
5. Precomputed 66D and 70D train graph caches for requested seeds.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\ml\gecbind_v2")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_dataset import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EMBEDDING_INDEX_SCHEMA_VERSION,
    EMBEDDING_SHARD_SCHEMA_VERSION,
    load_embedding_cache,
    load_protein_key_map,
)

ASSETS = ROOT / "assets" / "ahas_2448"
PY = r"D:\anaconda3\envs\pytorch290\python.exe"
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]
NONAHAS_FAMILIES = {"ppo", "hppd", "epsps", "glutamine_synthetase", "accase"}

OUT_GDICT = ASSETS / "pose_graph_dict_exp2_85_with_nonahas.pkl"
OUT_NMETA = ASSETS / "protein_graph_node_meta_exp2_85_with_nonahas.pkl"
OUT_ESM_DIR = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560_exp2_85_with_nonahas"
OUT_SPLITS_DIR = ASSETS / "splits_exp2_85_with_nonahas"
OUT_CACHE_66D = ASSETS / "graph_cache_geometry_exp2_85_with_nonahas"
OUT_CACHE_70D = ASSETS / "graph_cache_feat4_8A_exp2_85_with_nonahas"


def _write_compatible_cache(out_dir: Path, keys: list[str], tensor: torch.Tensor, meta: dict[str, Any]) -> None:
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


def _merge_dict_assets() -> tuple[int, int]:
    if not (OUT_GDICT.is_file() and OUT_NMETA.is_file()):
        with (ASSETS / "pose_graph_dict_extra106.pkl").open("rb") as f:
            gd_e106 = pickle.load(f)
        with (ASSETS / "pose_graph_dict_with_nonahas.pkl").open("rb") as f:
            gd_na = pickle.load(f)
        for k in set(gd_e106) & set(gd_na):
            if gd_e106[k] != gd_na[k]:
                raise ValueError(f"Graph dict mismatch on shared key: {k}")
        gd_merged = dict(gd_e106)
        for k, v in gd_na.items():
            if k not in gd_merged:
                gd_merged[k] = v
        with OUT_GDICT.open("wb") as f:
            pickle.dump(gd_merged, f, protocol=pickle.HIGHEST_PROTOCOL)

        with (ASSETS / "protein_graph_node_meta_extra106.pkl").open("rb") as f:
            nm_e106 = pickle.load(f)
        with (ASSETS / "protein_graph_node_meta_with_nonahas.pkl").open("rb") as f:
            nm_na = pickle.load(f)
        for k in set(nm_e106) & set(nm_na):
            if not torch.equal(nm_e106[k], nm_na[k]):
                raise ValueError(f"Node meta mismatch on shared key: {k}")
        nm_merged = dict(nm_e106)
        for k, v in nm_na.items():
            if k not in nm_merged:
                nm_merged[k] = v
        with OUT_NMETA.open("wb") as f:
            pickle.dump(nm_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
        n_gd, n_nm = len(gd_merged), len(nm_merged)
    else:
        with OUT_GDICT.open("rb") as f:
            n_gd = len(pickle.load(f))
        with OUT_NMETA.open("rb") as f:
            n_nm = len(pickle.load(f))

    if not (OUT_ESM_DIR / "manifest.json").is_file():
        e_auth, m_auth = load_embedding_cache(
            str(ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"), 2560, "protein"
        )
        e_na, _ = load_embedding_cache(
            str(ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560_with_nonahas"), 2560, "protein"
        )
        merged = {k: v.cpu().numpy().astype(np.float32) for k, v in e_auth.items()}
        added = 0
        for k, v in e_na.items():
            if k not in merged:
                merged[k] = v.cpu().numpy().astype(np.float32)
                added += 1
        all_keys = sorted(merged.keys())
        all_tensor = torch.from_numpy(np.stack([merged[k] for k in all_keys], axis=0))
        meta_out = dict(m_auth)
        meta_out.pop("manifest_sha256", None)
        meta_out.update({
            "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
            "cache_dtype": "float32",
            "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "script_version": "prepare_exp2_85_nonahas_v1",
            "n_items": len(all_keys),
            "n_ahas_authoritative": len(e_auth),
            "n_nonahas_added": added,
        })
        _write_compatible_cache(OUT_ESM_DIR, all_keys, all_tensor, meta_out)
        chk, _ = load_embedding_cache(str(OUT_ESM_DIR), 2560, "protein")
        assert len(chk) == len(all_keys)
    return n_gd, n_nm


def _build_merged_splits(seeds: list[int]) -> dict[int, dict[str, int]]:
    na_src = pd.read_csv(
        ASSETS / "splits_with_nonahas" / "seed_20261112" / "train_cleaned_plus_nonahas.csv",
        dtype=str,
        keep_default_na=False,
    )
    nonahas = na_src[na_src["target_family"].isin(NONAHAS_FAMILIES)].copy().reset_index(drop=True)
    if len(nonahas) != 507:
        raise ValueError(f"Expected 507 non-AHAS rows, got {len(nonahas)}")
    if not nonahas["pKi_relation"].eq("=").all():
        raise ValueError("Expected all 507 non-AHAS rows to be exact '='")
    if (nonahas["ligand_pose_sdf"].astype(str).str.strip() == "").any():
        raise ValueError("Non-AHAS rows missing ligand_pose_sdf")

    exp2_df = pd.read_csv(
        ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv",
        dtype=str,
        keep_default_na=False,
    )
    exp2_pairs = set(zip(exp2_df["protein_sequence"], exp2_df["canonical_smiles"]))
    exp2_ligs = set(exp2_df["canonical_smiles"])
    exp2_prots = set(exp2_df["protein_sequence"])

    na_pairs = set(zip(nonahas["protein_sequence"], nonahas["canonical_smiles"]))
    na_ligs = set(nonahas["canonical_smiles"])
    na_prots = set(nonahas["protein_sequence"])
    if na_pairs & exp2_pairs or na_ligs & exp2_ligs or na_prots & exp2_prots:
        raise ValueError("Overlap detected between nonahas_507 and independent_exp2_85!")

    # Verify ESM key coverage
    pmap = load_protein_key_map(str(ASSETS / "herb_assets" / "protein_key_map.csv"))
    esm_emb, _ = load_embedding_cache(str(OUT_ESM_DIR), 2560, "protein")
    for u in nonahas["UniProt"].astype(str):
        k = pmap.get(u.strip())
        if not k or k not in esm_emb:
            raise ValueError(f"Missing merged ESM key for non-AHAS UniProt={u}")

    stats: dict[int, dict[str, int]] = {}
    for seed in seeds:
        sdir = ASSETS / "splits_exp2_85" / f"seed_{seed}"
        tr = pd.read_csv(sdir / "train_geometry.csv", dtype=str, keep_default_na=False)
        val = pd.read_csv(sdir / "val_geometry.csv", dtype=str, keep_default_na=False)
        te = pd.read_csv(sdir / "test_geometry.csv", dtype=str, keep_default_na=False)

        for sp_name, df_sp in [("val", val), ("test", te)]:
            sp_pairs = set(zip(df_sp["protein_sequence"], df_sp["canonical_smiles"]))
            sp_ligs = set(df_sp["canonical_smiles"])
            sp_prots = set(df_sp["protein_sequence"])
            if na_pairs & sp_pairs or na_ligs & sp_ligs or na_prots & sp_prots:
                raise ValueError(f"Overlap detected between nonahas_507 and seed_{seed} {sp_name}!")

        tr_out = tr.copy()
        tr_out["is_nonahas"] = "0"
        tr_out["sample_weight_w025"] = "1.0"

        na_out = nonahas[list(tr.columns)].copy()
        na_out["is_nonahas"] = "1"
        na_out["sample_weight_w025"] = "0.25"

        merged = pd.concat([tr_out, na_out], ignore_index=True)
        merged_pairs = set(zip(merged["protein_sequence"], merged["canonical_smiles"]))
        if merged_pairs & exp2_pairs:
            raise ValueError(f"Zero-leakage violated for seed_{seed} merged train vs exp2_85!")

        out_dir = OUT_SPLITS_DIR / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "train_geometry_plus_nonahas.csv"
        merged.to_csv(out_csv, index=False)
        stats[seed] = {
            "ahas_train_rows": len(tr_out),
            "nonahas_rows": len(na_out),
            "merged_train_rows": len(merged),
        }
    return stats


def _ensure_graph_cache(csv_path: Path, out_dir: Path, extra_feats: int) -> None:
    if (out_dir / "graph_cache_manifest.json").is_file():
        print(f"[cache] exists, skipping: {out_dir}", flush=True)
        return
    cmd = [
        PY, str(ROOT / "precompute_graphs.py"),
        "--csv_file", str(csv_path),
        "--mol_dict", str(ASSETS / "herb_assets" / "herbicide_mol_dict_with_nonahas.pkl"),
        "--graph_dict", str(OUT_GDICT),
        "--out_dir", str(out_dir),
        "--pocket_only", "0",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--ligand_pose_column", "ligand_pose_sdf",
        "--protein_extra_node_feats", str(extra_feats),
        "--num_workers", "8",
    ]
    if extra_feats > 0:
        cmd.extend(["--protein_node_meta_pkl", str(OUT_NMETA)])
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"precompute_graphs failed ({proc.returncode}) for {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="20261112")
    args = ap.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t0 = time.time()
    n_gd, n_nm = _merge_dict_assets()
    stats = _build_merged_splits(seeds)
    for s in seeds:
        csv_path = OUT_SPLITS_DIR / f"seed_{s}" / "train_geometry_plus_nonahas.csv"
        _ensure_graph_cache(csv_path, OUT_CACHE_66D / f"seed_{s}" / "train", 0)
        _ensure_graph_cache(csv_path, OUT_CACHE_70D / f"seed_{s}" / "train", 4)

    summary = {
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "graph_dict_keys": n_gd,
        "node_meta_keys": n_nm,
        "esm_cache": str(OUT_ESM_DIR),
        "per_seed": stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_SPLITS_DIR / "prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
