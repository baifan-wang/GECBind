#!/usr/bin/env python3
"""Prepare strict zero-leakage splits for Experiment 1 -> Train and Experiment 2 -> Independent Validation.

Rules requested by the user:
1. From `d:\\ml\\gecbind\\ahas-额外的数据.xlsx` Experiment 1 (species_table):
   - Keep all 17 non-Arabidopsis WT measurements (`不同种属AHAS.xlsx` 13 rows + `E.coli AHAS II.xlsx` 4 rows)
     and ensure every one of them is placed in `train_geometry.csv` across all 5 seeds.
   - Add the new `(P17597 WT, Chlorimuron-ethyl = 7.50)` row (`AHAS_EXTRA_R3_CD`) to `train_geometry.csv`.
   - Exclude the remaining 3 Experiment 1 `P17597 WT` rows (`Chlorsulfuron 7.04`, `Bispyribac 6.09`, `Flumetsulam 6.30`)
     because those 3 `(protein_sequence, canonical_smiles)` pairs also appear in Experiment 2 row 13.
2. Independent validation set (`independent_exp2_85`):
   - Strictly the 85 Arabidopsis (`P17597`) measurements from Experiment 2 (`d:\\ml\\gecbind_v2\\ahas-额外的数据.xlsx`,
     17 protein variants x 5 ligands: 82 exact `=` + 3 `< 3.00` left-censored).
   - Remove all 14 rows from `splits_cleaned` (`拟南芥AHAS.xlsx`) that share any `(protein_sequence, canonical_smiles)`
     pair with Experiment 2 so `train / val / test` all have 0% overlap with `independent_exp2_85`.
"""
from __future__ import annotations

import json
import pickle
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(r"d:\ml\gecbind_v2")
ASSETS = ROOT / "assets" / "ahas_2448"
EXTRA106_CSV = ASSETS / "independent_extra106" / "independent_extra106_geometry.csv"
V2_XLSX = ROOT / "ahas-额外的数据.xlsx"
OUT_IND_DIR = ASSETS / "independent_exp2_85"
OUT_SPLITS_DIR = ASSETS / "splits_exp2_85"
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]

COL_TO_COMP = {
    "C": ("氯磺隆 / chlorsulfuron", "HBLIG03812"),
    "D": ("灭草烟 / imazapyr", "HBLIG01788"),
    "E": ("双草醚 / bispyribac", "HBLIG02040"),
    "F": ("阔草清 / flumetsulam", "HBLIG02474"),
    "G": ("氟唑磺隆 / flucarbazone", "HBLIG03504"),
}


def _read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path, "r") as zf:
        strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall(f"{ns}si"):
                strings.append("".join(t.text or "" for t in si.iter(f"{ns}t")))
        root_sh = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_out = []
        for row_el in root_sh.findall(f".//{ns}sheetData/{ns}row"):
            row_vals: dict[str, str] = {}
            for c_el in row_el.findall(f"{ns}c"):
                ref = c_el.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                t_attr = c_el.attrib.get("t", "")
                v_el = c_el.find(f"{ns}v")
                is_el = c_el.find(f"{ns}is")
                if t_attr == "s" and v_el is not None and v_el.text is not None:
                    val = strings[int(v_el.text)]
                elif t_attr == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter(f"{ns}t"))
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    continue
                row_vals[col] = val
            if row_vals:
                rows_out.append(row_vals)
        return rows_out


def verify_v2_xlsx_matches_exp2(exp2_df: pd.DataFrame) -> None:
    rows = _read_xlsx_rows(V2_XLSX)
    xlsx_records = []
    for rv in rows:
        acc = rv.get("A", "").strip()
        mut = rv.get("B", "").strip()
        if not acc.startswith("P17597") or not mut:
            continue
        mut_norm = "WT" if mut.lower() == "wild-type" else mut
        for col_let, (_, lig_id) in COL_TO_COMP.items():
            raw = rv[col_let].strip()
            if raw.startswith(">"):
                rel = "<"
                num = float(raw[1:])
            else:
                rel = "="
                num = float(raw)
            xlsx_records.append((acc, mut_norm, lig_id, rel, round(num, 4)))

    df_records = [
        (
            str(row["target_or_accession_as_source"]).strip(),
            str(row["variant_as_source"]).strip(),
            str(row["Ligand"]).strip(),
            str(row["pKi_relation"]).strip(),
            round(float(row["pKi_value_or_bound"]), 4),
        )
        for _, row in exp2_df.iterrows()
    ]
    assert len(xlsx_records) == 85, f"Expected 85 records in {V2_XLSX}, got {len(xlsx_records)}"
    assert sorted(xlsx_records) == sorted(df_records), "Mismatch between v2 xlsx and Exp2 subset!"


def main() -> None:
    ex106 = pd.read_csv(EXTRA106_CSV, low_memory=False)
    gd_path = ASSETS / "pose_graph_dict_extra106.pkl"
    nm_path = ASSETS / "protein_graph_node_meta_extra106.pkl"
    with gd_path.open("rb") as f:
        gd = pickle.load(f)
    with nm_path.open("rb") as f:
        nm = pickle.load(f)
    pmap = pd.read_csv(ASSETS / "herb_assets" / "protein_key_map.csv")
    sha_by_uniprot = dict(zip(pmap["UniProt"].astype(str), pmap["full_sequence_sha256"].astype(str)))

    # 1. Build Independent Validation Set: Experiment 2 (85 Arabidopsis rows)
    exp2_df = ex106[ex106["source_table"] == "mutant_table"].copy().reset_index(drop=True)
    verify_v2_xlsx_matches_exp2(exp2_df)
    exp2_df["split"] = "independent_exp2_85"
    for gkey in exp2_df["source_graph_id"]:
        assert gkey in gd and gkey in nm, f"Missing graph/meta for {gkey}"

    OUT_IND_DIR.mkdir(parents=True, exist_ok=True)
    exp2_csv = OUT_IND_DIR / "independent_exp2_85_geometry.csv"
    exp2_df.to_csv(exp2_csv, index=False)
    exp2_no_imz = exp2_df[exp2_df["Ligand"] != "HBLIG01788"].copy()
    exp2_no_imz.to_csv(OUT_IND_DIR / "independent_exp2_68_no_imazapyr_geometry.csv", index=False)

    # 2. Experiment 1 items to place in train
    exp1_df = ex106[ex106["source_table"] == "species_table"].copy().reset_index(drop=True)
    exp1_chlorimuron = exp1_df[
        (exp1_df["target_or_accession_as_source"] == "P17597")
        & (exp1_df["Ligand"] == "HBLIG07918")
    ].copy()
    assert len(exp1_chlorimuron) == 1, f"Expected 1 P17597+HBLIG07918 row, got {len(exp1_chlorimuron)}"
    exp1_chlorimuron["split"] = "train"
    exp1_chlorimuron["measurement_type"] = "KI"
    exp1_chlorimuron["source_graph_protein"] = exp1_chlorimuron["Protein"]
    exp1_chlorimuron["source_graph_ligand"] = exp1_chlorimuron["Ligand"]
    exp1_chlorimuron["model_protein_sequence"] = exp1_chlorimuron["protein_sequence"]
    exp1_chlorimuron["embedding_cache_key"] = exp1_chlorimuron["UniProt"].astype(str).map(sha_by_uniprot)
    exp1_chlorimuron["graph_ready"] = True
    exp1_chlorimuron["model_input_ready"] = True
    exp1_chlorimuron["graph_pair_ready"] = True
    exp1_chlorimuron["source_dataset"] = "ahas_exp1_extra"
    exp1_chlorimuron["label_origin"] = "AHAS_exp1_pKi_exact"

    exp1_non_at_pairs = set(
        zip(
            exp1_df[exp1_df["target_or_accession_as_source"] != "P17597"]["protein_sequence"],
            exp1_df[exp1_df["target_or_accession_as_source"] != "P17597"]["canonical_smiles"],
        )
    )
    assert len(exp1_non_at_pairs) == 17

    exp2_pairs = set(zip(exp2_df["protein_sequence"], exp2_df["canonical_smiles"]))
    assert len(exp2_pairs) == 85
    exp1_kept_pairs = exp1_non_at_pairs | set(
        zip(exp1_chlorimuron["protein_sequence"], exp1_chlorimuron["canonical_smiles"])
    )
    assert len(exp1_kept_pairs) == 18
    assert len(exp1_kept_pairs & exp2_pairs) == 0, "Kept Exp1 pairs must not intersect Exp2!"

    split_stats = {}
    for seed in SEEDS:
        src_dir = ASSETS / "splits_cleaned" / f"seed_{seed}"
        dst_dir = OUT_SPLITS_DIR / f"seed_{seed}"
        dst_dir.mkdir(parents=True, exist_ok=True)

        dfs_raw = {sp: pd.read_csv(src_dir / f"{sp}_geometry.csv", low_memory=False) for sp in ("train", "val", "test")}
        moved_to_train = []
        removed_exp2_counts = {}
        kept_by_sp = {}

        for sp, df_sp in dfs_raw.items():
            pairs = list(zip(df_sp["protein_sequence"], df_sp["canonical_smiles"]))
            mask_exp2 = pd.Series([p in exp2_pairs for p in pairs], index=df_sp.index)
            removed_exp2_counts[sp] = int(mask_exp2.sum())
            df_no_leak = df_sp[~mask_exp2].copy()

            if sp in ("val", "test"):
                pairs_nl = list(zip(df_no_leak["protein_sequence"], df_no_leak["canonical_smiles"]))
                mask_exp1 = pd.Series([p in exp1_non_at_pairs for p in pairs_nl], index=df_no_leak.index)
                if mask_exp1.any():
                    mv = df_no_leak[mask_exp1].copy()
                    mv["split"] = "train"
                    moved_to_train.append(mv)
                    df_no_leak = df_no_leak[~mask_exp1].copy()
            kept_by_sp[sp] = df_no_leak

        # Add moved Exp1 rows + new P17597 WT Chlorimuron-ethyl row to train
        train_parts = [kept_by_sp["train"]] + moved_to_train + [exp1_chlorimuron]
        kept_by_sp["train"] = pd.concat(train_parts, ignore_index=True)

        # Verify strict invariants
        total_rows = sum(len(kept_by_sp[sp]) for sp in ("train", "val", "test"))
        assert total_rows == 2402, f"Expected 2402 internal rows (2415 - 14 + 1), got {total_rows}"

        for sp, df_out in kept_by_sp.items():
            sp_pairs = set(zip(df_out["protein_sequence"], df_out["canonical_smiles"]))
            assert len(sp_pairs & exp2_pairs) == 0, f"Leakage with Exp2 found in seed {seed} {sp}"
            if sp == "train":
                assert exp1_kept_pairs.issubset(sp_pairs), f"Missing Exp1 kept pairs in seed {seed} train"
            else:
                assert len(sp_pairs & exp1_kept_pairs) == 0, f"Exp1 pairs remaining in {sp} for seed {seed}"
            df_out.to_csv(dst_dir / f"{sp}_geometry.csv", index=False)

        split_stats[str(seed)] = {
            "removed_exp2_overlap": removed_exp2_counts,
            "moved_exp1_to_train": int(sum(len(x) for x in moved_to_train)),
            "added_exp1_new_p17597_chlorimuron": 1,
            "final_counts": {sp: len(kept_by_sp[sp]) for sp in ("train", "val", "test")},
        }

    summary = {
        "independent_exp2_85_total": len(exp2_df),
        "independent_exp2_exact": int((exp2_df["pKi_relation"] == "=").sum()),
        "independent_exp2_pseudo": int((exp2_df["pKi_relation"] == "<").sum()),
        "independent_exp2_no_imazapyr": len(exp2_no_imz),
        "exp1_kept_in_train_unique_pairs": len(exp1_kept_pairs),
        "exp1_excluded_wt_overlap_rows": 3,
        "per_seed_split_counts": split_stats,
    }
    (OUT_IND_DIR / "exp2_85_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
