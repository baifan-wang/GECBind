#!/usr/bin/env python
"""Prepare Track A (20261107/20261109 exact & censored alignment) and Track B (5-seed stratified group splits)."""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
GECHIST_ROOT = Path(r"D:\ml\gecbind")
ASSETS = ROOT / "assets" / "ic50_10328"

RAW_IC50_CSV = GECHIST_ROOT / "data" / "herbicide_finetuning_unsplit" / "ic50.csv"
PREP_REF_CSV = GECHIST_ROOT / "runs" / "herbicide_preparation" / "tp9_reference_correction" / "prepared" / "ic50_all_prepared_reference.csv"
PSEUDO_POOL_CSV = GECHIST_ROOT / "runs" / "herbicide_finetuning_pseudolabel_20261109" / "data" / "ic50_exact_plus_all_pseudo_candidates.csv"

OLD_07_SPLITS = GECHIST_ROOT / "runs" / "herbicide_finetuning_20261107" / "splits"
OLD_09_SPLITS = GECHIST_ROOT / "runs" / "herbicide_finetuning_pseudolabel_20261109" / "splits"

SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def add_censor_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rel = out["p_activity_relation"].astype(str).str.strip()
    bad = sorted(set(rel) - {"=", "<"})
    if bad:
        raise ValueError(f"Unsupported p_activity_relation values: {bad}")
    bounds = pd.to_numeric(out["p_activity_bound"], errors="coerce")
    if bounds.isna().any():
        raise ValueError("Missing numeric p_activity_bound")
    out["pKi_relation"] = rel
    out["pKi_value_or_bound"] = bounds.astype(float)
    if "is_pseudo_label" not in out.columns:
        out["is_pseudo_label"] = rel.eq("<")
    # Ensure exact rows have identical Affinity and pKi_value_or_bound
    exact_mask = rel.eq("=")
    diff = np.abs(pd.to_numeric(out.loc[exact_mask, "Affinity"]) - out.loc[exact_mask, "pKi_value_or_bound"]).max()
    if diff > 1e-7:
        raise ValueError(f"Exact Affinity vs pKi_value_or_bound mismatch: max_diff={diff}")
    return out


def prepare_track_a() -> dict:
    out_dir = ASSETS / "splits_20261107"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_ex = add_censor_columns(pd.read_csv(OLD_07_SPLITS / "ic50_train.csv", low_memory=False))
    tr_pl = add_censor_columns(pd.read_csv(OLD_09_SPLITS / "ic50_train.csv", low_memory=False))
    va = add_censor_columns(pd.read_csv(OLD_07_SPLITS / "ic50_val.csv", low_memory=False))
    te = add_censor_columns(pd.read_csv(OLD_07_SPLITS / "ic50_test.csv", low_memory=False))

    tr_ex.to_csv(out_dir / "train_exact.csv", index=False)
    tr_pl.to_csv(out_dir / "train_plus_pseudo.csv", index=False)
    va.to_csv(out_dir / "val.csv", index=False)
    te.to_csv(out_dir / "test.csv", index=False)

    return {
        "train_exact_n": int(len(tr_ex)),
        "train_plus_pseudo_n": int(len(tr_pl)),
        "train_plus_pseudo_lt_n": int(tr_pl["pKi_relation"].eq("<").sum()),
        "val_n": int(len(va)),
        "test_n": int(len(te)),
    }


def _canonical_smiles_map(smiles_series: pd.Series) -> dict[str, str]:
    cache = {}
    for sm in smiles_series.unique():
        mol = Chem.MolFromSmiles(str(sm))
        if mol is None:
            raise ValueError(f"Invalid SMILES: {sm!r}")
        cache[str(sm)] = Chem.MolToSmiles(mol, isomericSmiles=True)
    return cache


def _build_components(df: pd.DataFrame) -> list[list[int]]:
    sm_map = _canonical_smiles_map(df["smiles"])
    parent = list(range(len(df)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    owners = {}
    seqs = df["model_protein_sequence"].fillna(df["protein_sequence"]).astype(str).str.replace(r"\s+", "", regex=True).str.upper().tolist()
    smiles_list = df["smiles"].astype(str).tolist()
    mgs_list = df["measurement_group_ids_all"].fillna("").astype(str).tolist()

    for idx in range(len(df)):
        pair = ("pair", (seqs[idx], sm_map[smiles_list[idx]]))
        keys = [pair]
        for g in filter(None, re.split(r"[|;,]", mgs_list[idx])):
            keys.append(("meas", g))
        for k in keys:
            if k in owners:
                union(idx, owners[k])
            else:
                owners[k] = idx

    comps = defaultdict(list)
    for idx in range(len(df)):
        comps[find(idx)].append(idx)
    return sorted(comps.values(), key=lambda ids: min(df.iloc[i]["ml_sample_id"] for i in ids))


def prepare_track_b() -> dict:
    pool = pd.read_csv(PSEUDO_POOL_CSV, low_memory=False)
    raw = pd.read_csv(RAW_IC50_CSV, low_memory=False)
    # Cross-verify raw p_activity_bound against raw ic50.csv p_activity
    merged_check = pool[["ml_sample_id", "p_activity_bound", "p_activity_relation"]].merge(
        raw[["ml_sample_id", "p_activity", "p_activity_relation"]], on="ml_sample_id", suffixes=("_pl", "_raw")
    )
    if len(merged_check) != len(pool):
        raise ValueError("Sample ID mismatch between pseudo pool and raw ic50.csv")
    if (merged_check["p_activity_relation_pl"] != merged_check["p_activity_relation_raw"]).any():
        raise ValueError("Relation mismatch between pseudo pool and raw ic50.csv")
    max_bound_diff = float(np.max(np.abs(merged_check["p_activity_bound"] - merged_check["p_activity"])))
    if max_bound_diff > 1e-7:
        raise ValueError(f"Bound mismatch vs raw ic50.csv: {max_bound_diff}")

    pool = add_censor_columns(pool)
    pool["_norm_seq"] = pool["model_protein_sequence"].fillna(pool["protein_sequence"]).astype(str).str.replace(r"\s+", "", regex=True).str.upper()
    sm_map = _canonical_smiles_map(pool["smiles"])
    pool["_canon_smi"] = pool["smiles"].astype(str).map(sm_map)

    groups = _build_components(pool)
    # Assign deterministic stratification key per component: (has_mutant, primary_family)
    strata: dict[tuple[bool, str], list[list[int]]] = defaultdict(list)
    for g_ids in groups:
        sub = pool.iloc[g_ids]
        has_mut = bool(sub["is_mutant"].astype(bool).any())
        fam = str(Counter(sub["target_family"]).most_common(1)[0][0])
        strata[(has_mut, fam)].append(g_ids)

    out_root = ASSETS / "splits_5seed"
    out_root.mkdir(parents=True, exist_ok=True)
    seed_summaries = {}

    for seed in SEEDS:
        rng = random.Random(seed)
        assignments = {}
        # Shuffle strata in fixed sorted order; rotate remainder across strata so val/test stay balanced
        rem_offset = seed % 10
        for s_idx, skey in enumerate(sorted(strata.keys())):
            g_list = list(strata[skey])
            rng.shuffle(g_list)
            n_g = len(g_list)
            n_val = max(1, int(round(n_g * 0.1))) if n_g >= 5 else (1 if n_g >= 3 else 0)
            n_test = max(1, int(round(n_g * 0.1))) if n_g >= 5 else (1 if n_g >= 3 else 0)
            if n_val + n_test >= n_g:
                n_val = min(1, n_g // 3)
                n_test = min(1, n_g // 3)
            for pos, g_ids in enumerate(g_list):
                fold = "val" if pos < n_val else ("test" if pos < n_val + n_test else "train")
                for row_idx in g_ids:
                    assignments[row_idx] = fold

        pool_seed = pool.copy()
        pool_seed["split"] = [assignments[i] for i in range(len(pool_seed))]

        # Audit zero pair overlap & zero measurement group overlap
        pair_folds = defaultdict(set)
        meas_folds = defaultdict(set)
        for i, r in pool_seed.iterrows():
            f = r["split"]
            pair_folds[(r["_norm_seq"], r["_canon_smi"])].add(f)
            for mg in filter(None, re.split(r"[|;,]", str(r["measurement_group_ids_all"] or ""))):
                meas_folds[mg].add(f)
        if any(len(fs) > 1 for fs in pair_folds.values()):
            raise ValueError(f"Seed {seed}: pair overlap across folds!")
        if any(len(fs) > 1 for fs in meas_folds.values()):
            raise ValueError(f"Seed {seed}: measurement group overlap across folds!")

        sdir = out_root / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        drop_cols = ["_norm_seq", "_canon_smi"]
        s_info = {}
        for fold in ("train", "val", "test"):
            fdf = pool_seed[pool_seed["split"] == fold].drop(columns=drop_cols).reset_index(drop=True)
            fdf_exact = fdf[fdf["pKi_relation"] == "="].reset_index(drop=True)
            fdf.to_csv(sdir / f"{fold}.csv", index=False)
            fdf_exact.to_csv(sdir / f"{fold}_exact.csv", index=False)
            s_info[fold] = {
                "n_total": int(len(fdf)),
                "n_exact": int(len(fdf_exact)),
                "n_censored": int((fdf["pKi_relation"] == "<").sum()),
                "n_mutants": int(fdf["is_mutant"].astype(bool).sum()),
                "by_family": {k: int(v) for k, v in Counter(fdf["target_family"]).items()},
            }
        seed_summaries[str(seed)] = s_info

    return {
        "pool_rows": int(len(pool)),
        "total_groups": int(len(groups)),
        "strata_group_counts": {f"{k[1]}__mut={k[0]}": len(v) for k, v in sorted(strata.items())},
        "max_bound_diff_vs_raw_ic50": max_bound_diff,
        "seeds": seed_summaries,
    }


def main() -> None:
    summary = {
        "track_a_20261107": prepare_track_a(),
        "track_b_5seed": prepare_track_b(),
    }
    out_json = ASSETS / "ic50_splits_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["track_a_20261107"], ensure_ascii=False))
    print("Track B seed 20261112:", json.dumps(summary["track_b_5seed"]["seeds"]["20261112"], ensure_ascii=False))


if __name__ == "__main__":
    main()
