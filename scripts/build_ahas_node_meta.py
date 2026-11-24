#!/usr/bin/env python
"""生成 2,448 张 AHAS 口袋图的逐节点序列位置与突变位点元数据缓存。

输出 Dict[graph_key, FloatTensor[n_raw_nodes, 2]]:
  - col 0: norm_seq_pos = (seq_pos_1based - 1) / max(seq_len - 1, 1)
  - col 1: is_mutated (1.0 若该残基相对于所属物种 WT 为突变位点，否则 0.0)
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}


def norm_prot_name(value: str) -> str:
    prot = str(value)
    if prot.startswith("at_"):
        prot = "atAHAS_" + prot[3:]
    elif prot.startswith("ecII_"):
        prot = "ecAHASII_" + prot[5:]
    prot = prot.replace("-", "_")
    if prot.endswith("_wt") or prot.endswith("_WT"):
        prot = prot[:-3] + "_WT"
    return prot


def _read_pdb_ca(path: Path) -> list[tuple[str, str, int, np.ndarray]]:
    cas = []
    seen = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            chain = line[21]
            resseq = int(line[22:26])
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key not in seen:
                seen.add(key)
                aa = AA3TO1.get(line[17:20].strip(), "X")
                coord = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
                cas.append((aa, chain, resseq, coord))
    return cas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets_dir", default="assets/ahas_2448")
    parser.add_argument("--out", default="assets/ahas_2448/protein_graph_node_meta.pkl")
    args = parser.parse_args()

    assets = Path(args.assets_dir)
    pm = pd.read_csv(assets / "pose_manifest_2448_final.csv").fillna("")
    rm = pd.read_csv(assets / "receptor_manifest.csv").fillna("")
    with (assets / "pose_graph_dict.pkl").open("rb") as f:
        gd = pickle.load(f)
    pock_root = assets / "assets" / "pose_graphs" / "pockets"

    # Build sequence -> (target_family, seq_offset) lookup from receptor_manifest
    wt_seq_by_fam = {}
    for fam, grp in rm.groupby("target_family"):
        wts = grp[grp["sequence_mutation_signature"].isin(["WT", "not-derived"])]
        if len(wts) != 1:
            raise ValueError(f"Expected 1 WT for family {fam}, got {len(wts)}")
        wt_seq_by_fam[fam] = str(wts.iloc[0]["protein_sequence"])

    # Map protein_sequence -> target_family via receptor_manifest
    fam_by_seq = {}
    for row in rm.to_dict("records"):
        fam_by_seq[str(row["protein_sequence"])] = str(row["target_family"])

    # Derive exact (receptor_path, chain) -> 1-based sequence offset using the exact receptor_path used to build pose_graph_dict
    rpath_offsets: dict[str, dict[str, int]] = {}
    for row in pm.drop_duplicates(subset=["receptor_path"]).to_dict("records"):
        rpath_str = str(row["receptor_path"])
        seq = str(row["protein_sequence"])
        by_chain: dict[str, list[tuple[int, str]]] = {}
        for aa, ch, resseq, _ in _read_pdb_ca(Path(rpath_str)):
            by_chain.setdefault(ch, []).append((resseq, aa))
        chain_offsets: dict[str, int] = {}
        for ch, items in by_chain.items():
            pdb_seq = "".join(aa for _, aa in items)
            pos0 = seq.find(pdb_seq)
            if pos0 < 0:
                raise ValueError(f"Chain {ch} sequence not substring for {row['Protein']} ({rpath_str})")
            offset = pos0 - (items[0][0] - 1)
            for resseq, aa in items:
                if seq[resseq + offset - 1] != aa:
                    raise ValueError(f"Offset mismatch at {row['Protein']} chain={ch} res={resseq}")
            chain_offsets[ch] = offset
        rpath_offsets[rpath_str] = chain_offsets

    meta_dict = {}
    mut_hit_total = 0
    for row in pm.to_dict("records"):
        prot = str(row["Protein"])
        lig = str(row["Ligand"])
        seq = str(row["protein_sequence"])
        fam = fam_by_seq[seq]
        chain_offsets = rpath_offsets[str(row["receptor_path"])]
        wt_seq = wt_seq_by_fam[fam]
        if len(wt_seq) != len(seq):
            raise ValueError(f"WT/mutant length mismatch for {prot}: {len(wt_seq)} vs {len(seq)}")
        mut_positions_1b = {
            i + 1 for i, (a, b) in enumerate(zip(wt_seq, seq)) if a != b
        }

        gkey = f"{norm_prot_name(prot)}_{lig}.graph"
        if gkey not in gd:
            raise KeyError(f"Missing graph key in pose_graph_dict: {gkey}")
        g = utils.parse_protein_graph(gd[gkey])
        pdb_cas = _read_pdb_ca(pock_root / prot / f"{lig}.pdb")
        if len(pdb_cas) != len(g.nodes):
            raise ValueError(f"Node count mismatch for {gkey}: pdb={len(pdb_cas)} graph={len(g.nodes)}")

        feats = np.zeros((len(g.nodes), 2), dtype=np.float32)
        denom = float(max(len(seq) - 1, 1))
        for idx, ((aa, ch, resseq, coord), node) in enumerate(zip(pdb_cas, g.nodes)):
            node_coord = np.array([node["x"], node["y"], node["z"]], dtype=np.float64)
            if np.linalg.norm(node_coord - coord) > 1e-2:
                raise ValueError(f"CA coord mismatch at {gkey} idx={idx}")
            seq_pos_1b = resseq + chain_offsets[ch]
            if not (1 <= seq_pos_1b <= len(seq)) or seq[seq_pos_1b - 1] != aa:
                raise ValueError(f"AA mismatch at {gkey} ch={ch} resseq={resseq} -> {seq_pos_1b}")
            is_mut = 1.0 if seq_pos_1b in mut_positions_1b else 0.0
            mut_hit_total += int(is_mut)
            feats[idx, 0] = float(seq_pos_1b - 1) / denom
            feats[idx, 1] = is_mut

        t = torch.from_numpy(feats)
        meta_dict[gkey] = t
        # Also index under normalized/unnormalized alias keys if different
        raw_gkey = f"{prot}_{lig}.graph"
        if raw_gkey not in meta_dict:
            meta_dict[raw_gkey] = t

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(meta_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved node metadata for {len(pm)} graphs ({len(meta_dict)} keys), mut_hits={mut_hit_total} -> {out_path}")

    # Verify full coverage on all split CSVs and independent35
    csvs = list((assets / "splits").glob("seed_*/train_geometry.csv")) + \
           list((assets / "splits").glob("seed_*/val_geometry.csv")) + \
           list((assets / "splits").glob("seed_*/test_geometry.csv")) + \
           [assets / "independent35" / "independent35_geometry.csv"]
    for csv_path in csvs:
        df = pd.read_csv(csv_path, usecols=["Protein", "Ligand"])
        missing = [
            f"{p}_{l}.graph"
            for p, l in zip(df["Protein"], df["Ligand"])
            if f"{p}_{l}.graph" not in meta_dict
        ]
        if missing:
            raise KeyError(f"Missing keys in {csv_path}: {missing[:5]}")
    print(f"Verified 100% coverage across {len(csvs)} split/eval CSVs.")


if __name__ == "__main__":
    main()
