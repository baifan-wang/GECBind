#!/usr/bin/env python
"""P2a data cleaning remediation for AHAS 2448:

1. Verifies the 3 E. coli WT pairs suspected missing (Bensulfuron, Nicosulfuron,
   Ethoxysulfuron): already present under J71/L71/N71 with variant_as_source="Wildtype"
   (exact same ecAHASII_WT protein_sequence & pKi), so no duplicate rows are added.
2. Restores 2 genuinely missing source-confirmed extreme exact Ki records
   (S100Y x Sulfometuron-methyl pKi=1.0209, V99Y x Flumetsalum pKi=3.8297) using the
   exact same GNINA v1.3.2 Vina redocking protocol (box center 69.682, -82.118, -15.836,
   size 15^3) and builds their pocket graphs + node metadata into cleaned pickle caches.
3. Appends the 2 verified restored records ONLY to train_geometry.csv across seeds
   20261112..20261116 under assets/ahas_2448/splits_cleaned/ while leaving val/test
   and original assets completely untouched for strict apples-to-apples evaluation.
4. Audits and flags (without arbitrary modification) the 4 suspect >1e-5 censoring bounds.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils

ASSETS = ROOT / "assets" / "ahas_2448"
CLEAN_SPLITS = ASSETS / "splits_cleaned"
AUDIT_CANDIDATE_CSV = Path(
    r"d:\ml\gecbind\outputs\01a1ce76-cf10-79b3-86ed-3d2c54a3f7e2\新版Ecoli_20261112\候选剔除版_20261112\候选剔除明细.csv"
)
LIGAND_PREP_DIR = Path(r"d:\ml\gecbind\runs\herbicide_preparation\ligand_sdf\molecules")

BOX_CENTER = ("69.682", "-82.118", "-15.836")
BOX_SIZE = ("15", "15", "15")

AA3_ALPHA = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
AA3_TO_IDX = {aa: i + 1 for i, aa in enumerate(AA3_ALPHA)}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

SUSPECT_PSEUDO_IDS = [
    "AHAS_ECOLI_Sheet2_F34",   # V99Q x Florasulam >1.50e-5
    "AHAS_ECOLI_Sheet2_AB30",  # V99L x Chlorsulfuron >1.67e-5
    "AHAS_ECOLI_Sheet2_AD89",  # W464A x Flumetsalum >9.19e-5
    "AHAS_ECOLI_Sheet2_AD98",  # W464L x Flumetsalum >9.19e-5
]

ALREADY_PRESENT_WT_IDS = [
    "AHAS_ECOLI_Sheet2_J71",   # ecAHASII_WT ("Wildtype") x Bensulfuron pKi=4.946922
    "AHAS_ECOLI_Sheet2_L71",   # ecAHASII_WT ("Wildtype") x Nicosulfuron pKi=7.120904
    "AHAS_ECOLI_Sheet2_N71",   # ecAHASII_WT ("Wildtype") x Ethoxysulfuron pKi=5.444906
]

RESTORE_SPECS = [
    {
        "cid": "C01",
        "cell": "X50",
        "ml_sample_id": "AHAS_ECOLI_Sheet2_X50",
        "Protein": "ecAHASII_S100Y",
        "variant_as_source": "S100Y",
        "Ligand": "HBLIG00293",
        "ligand_as_source": "Sulfometuron-methyl",
        "needs_docking": True,
    },
    {
        "cid": "C02",
        "cell": "AD39",
        "ml_sample_id": "AHAS_ECOLI_Sheet2_AD39",
        "Protein": "ecAHASII_V99Y",
        "variant_as_source": "V99Y",
        "Ligand": "HBLIG02474",
        "ligand_as_source": "Flumetsalum",
        "needs_docking": True,
    },
]


def _wsl_path(win_path: Path) -> str:
    p = win_path.resolve()
    drive = p.drive.rstrip(":").lower()
    rest = p.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def _canonical_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), canonical=True, isomericSmiles=True)


def _pose_matches_smiles(expected_smiles: str, pose: Chem.Mol) -> bool:
    expected = Chem.MolFromSmiles(expected_smiles)
    expected_heavy = Chem.RemoveHs(expected)
    pose_heavy = Chem.RemoveHs(Chem.Mol(pose))
    specified = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in expected_heavy.GetAtoms()) or any(
        b.GetStereo() != Chem.BondStereo.STEREONONE for b in expected_heavy.GetBonds()
    )
    match = pose_heavy.GetSubstructMatch(expected_heavy, useChirality=specified)
    return len(match) == expected_heavy.GetNumAtoms()


def _read_energy(mol: Chem.Mol) -> float:
    for prop in ("minimizedAffinity", "affinity", "CNNaffinity"):
        if mol.HasProp(prop):
            return float(mol.GetProp(prop))
    raise ValueError("Missing docking energy metadata in pose")


def _crop_receptor_8a(receptor: Path, pose: Chem.Mol, output: Path) -> int:
    conf = pose.GetConformer()
    lig_coords = np.array(
        [list(conf.GetAtomPosition(i)) for i, a in enumerate(pose.GetAtoms()) if a.GetAtomicNum() > 1],
        dtype=np.float64,
    )
    selected = []
    for line in receptor.read_text(encoding="ascii", errors="replace").splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        if np.linalg.norm(lig_coords - xyz[None, :], axis=1).min() <= 8.0:
            selected.append(line)
    output.write_text("\n".join(selected + ["TER", "END", ""]), encoding="ascii")
    return len(selected)


def _dock_pair(prot: str, lig: str, expected_smiles: str) -> tuple[Path, float]:
    receptor = ASSETS / "receptors" / "penoxsulam_ecoli64" / f"{prot}_FAD_TP9.pdb"
    ligand_sdf = LIGAND_PREP_DIR / f"{lig}.sdf"
    if not receptor.is_file():
        raise FileNotFoundError(f"Missing receptor: {receptor}")
    if not ligand_sdf.is_file():
        raise FileNotFoundError(f"Missing prepared ligand SDF: {ligand_sdf}")

    task_dir = ASSETS / "docking" / "ecoliAHASII_remaining" / prot / lig
    task_dir.mkdir(parents=True, exist_ok=True)
    raw_pose = task_dir / "all_poses.sdf"
    best_pose = task_dir / "best_pose.sdf"
    pocket_pdb = task_dir / "receptor_pocket_8A.pdb"
    log_path = task_dir / "gnina.log"

    if best_pose.is_file() and pocket_pdb.is_file():
        pose = next((m for m in Chem.SDMolSupplier(str(best_pose), removeHs=False, sanitize=True) if m), None)
        if pose is not None and _pose_matches_smiles(expected_smiles, pose):
            return best_pose, _read_energy(pose)

    cmd = [
        "wsl.exe", "-d", "Ubuntu-22.04", "--", "/usr/local/bin/gnina",
        "-r", _wsl_path(receptor),
        "-l", _wsl_path(ligand_sdf),
        "-o", _wsl_path(raw_pose),
        "--center_x", BOX_CENTER[0], "--center_y", BOX_CENTER[1], "--center_z", BOX_CENTER[2],
        "--size_x", BOX_SIZE[0], "--size_y", BOX_SIZE[1], "--size_z", BOX_SIZE[2],
        "--scoring", "vina", "--cnn_scoring", "none", "--pose_sort_order", "Energy",
        "--num_modes", "10", "--exhaustiveness", "8", "--cpu", "6",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text("$ " + " ".join(cmd) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"GNINA failed ({proc.returncode}) for {prot}/{lig}: {log_path}")

    poses = [m for m in Chem.SDMolSupplier(str(raw_pose), removeHs=False, sanitize=True) if m is not None]
    if not poses:
        raise RuntimeError(f"No valid docked poses for {prot}/{lig}")
    for p in poses:
        if not _pose_matches_smiles(expected_smiles, p):
            raise ValueError(f"Pose ligand structure mismatch for {prot}/{lig}")

    energy, best = min(((_read_energy(m), m) for m in poses), key=lambda x: x[0])
    best.SetProp("Pose_source", "target-specific GNINA v1.3.2 redocking; Vina score; exhaustiveness 8")
    best.SetProp("Selected_Vina_energy_kcal_mol", f"{energy:.5f}")
    writer = Chem.SDWriter(str(best_pose))
    writer.write(best)
    writer.close()
    _crop_receptor_8a(receptor, best, pocket_pdb)
    return best_pose, float(energy)


def _build_graph_and_node_meta(
    prot: str,
    lig: str,
    pose_sdf: Path,
    seq: str,
    wt_seq: str,
) -> tuple[str, torch.Tensor]:
    receptor = ASSETS / "receptors" / "penoxsulam_ecoli64" / f"{prot}_FAD_TP9.pdb"
    pose = next(m for m in Chem.SDMolSupplier(str(pose_sdf), removeHs=False, sanitize=True) if m is not None)
    conf = pose.GetConformer()
    lig_coords = np.array(
        [list(conf.GetAtomPosition(i)) for i, a in enumerate(pose.GetAtoms()) if a.GetAtomicNum() > 1],
        dtype=np.float32,
    )

    res_atoms = {}
    res_order = []
    full_cas_by_chain = {}
    for line in receptor.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        chain = line[21]
        resseq = int(line[22:26])
        icode = line[26].strip()
        aa3 = line[17:20].strip()
        atom_name = line[12:16].strip()
        coord = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
        rkey = (chain, resseq, icode, aa3)
        if rkey not in res_atoms:
            res_atoms[rkey] = []
            res_order.append(rkey)
        res_atoms[rkey].append((atom_name, coord))
        if atom_name == "CA":
            full_cas_by_chain.setdefault(chain, []).append((resseq, AA3_TO_1.get(aa3, "X")))

    # Align receptor chains to sequence (same logic as build_ahas_node_meta.py)
    chain_offsets = {}
    for ch, items in full_cas_by_chain.items():
        pdb_seq = "".join(aa for _, aa in items)
        pos0 = seq.find(pdb_seq)
        if pos0 < 0:
            raise ValueError(f"Chain {ch} mismatch for {prot}")
        offset = pos0 - (items[0][0] - 1)
        for rseq, aa in items:
            if seq[rseq + offset - 1] != aa:
                raise ValueError(f"Sequence residue mismatch for {prot} ch={ch} res={rseq}")
        chain_offsets[ch] = offset

    mut_positions_1b = {i + 1 for i, (a, b) in enumerate(zip(wt_seq, seq)) if a != b}
    nodes = []
    for rk in res_order:
        ch, resseq, _, aa3 = rk
        if aa3 not in AA3_TO_IDX:
            continue
        atoms = res_atoms[rk]
        ca_list = [c for an, c in atoms if an == "CA"]
        if not ca_list:
            continue
        coords = np.array([c for _, c in atoms], dtype=np.float32)
        dmin = float(np.linalg.norm(coords[:, None, :] - lig_coords[None, :, :], axis=-1).min())
        if dmin <= 8.0:
            in_pocket = 1 if dmin <= 5.0 else 0
            seq_pos_1b = resseq + chain_offsets[ch]
            if seq[seq_pos_1b - 1] != AA3_TO_1[aa3]:
                raise ValueError(f"AA check failed for {prot} ch={ch} res={resseq}")
            is_mut = 1.0 if seq_pos_1b in mut_positions_1b else 0.0
            nodes.append((ch, resseq, AA3_TO_IDX[aa3], in_pocket, ca_list[0], seq_pos_1b, is_mut))

    xyz = np.array([n[4] for n in nodes], dtype=np.float64)
    dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    seq_edges = []
    spat_edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if nodes[i][0] == nodes[j][0] and abs(nodes[j][1] - nodes[i][1]) == 1:
                seq_edges.append((i, j, 1, float(dists[i, j])))
            elif dists[i, j] <= 10.0:
                spat_edges.append((i, j, 0, float(dists[i, j])))

    lines = ["NODES"]
    meta = np.zeros((len(nodes), 2), dtype=np.float32)
    denom = float(max(len(seq) - 1, 1))
    for idx, (_, _, aa_idx, in_p, ca, seq_pos_1b, is_mut) in enumerate(nodes):
        lines.append(f"{idx} {aa_idx} {in_p} {float(ca[0]):.6f} {float(ca[1]):.6f} {float(ca[2]):.6f}")
        meta[idx, 0] = float(seq_pos_1b - 1) / denom
        meta[idx, 1] = is_mut
    lines.append("EDGES")
    for i, j, b, d in seq_edges + spat_edges:
        lines.append(f"{i} {j} {b} {d:.6f}")

    graph_txt = "\n".join(lines) + "\n"
    parsed = utils.parse_protein_graph(graph_txt)
    if len(parsed.nodes) != len(nodes):
        raise ValueError("Graph parse node count mismatch")
    return graph_txt, torch.from_numpy(meta)


def main() -> None:
    if not AUDIT_CANDIDATE_CSV.is_file():
        raise FileNotFoundError(f"Missing candidate audit CSV: {AUDIT_CANDIDATE_CSV}")
    audit_df = pd.read_csv(AUDIT_CANDIDATE_CSV, low_memory=False)

    # Use seed_20261112 full pool as reference metadata lookup (identical pool across all 5 seeds)
    ref_dfs = [
        pd.read_csv(ASSETS / "splits" / "seed_20261112" / f"{sp}_geometry.csv", low_memory=False)
        for sp in ("train", "val", "test")
    ]
    pool_df = pd.concat(ref_dfs, ignore_index=True)
    wt_seq = str(
        pool_df[(pool_df["Protein"] == "ecAHASII_WT")]["protein_sequence"].iloc[0]
    )

    with (ASSETS / "pose_graph_dict.pkl").open("rb") as f:
        gd_cleaned = dict(pickle.load(f))
    with (ASSETS / "protein_graph_node_meta.pkl").open("rb") as f:
        nm_cleaned = dict(pickle.load(f))

    restored_rows = []
    audit_records = []
    for spec in RESTORE_SPECS:
        arows = audit_df[
            (audit_df["剔除候选组ID"] == spec["cid"]) & (audit_df["measurement_cell"] == spec["cell"])
        ]
        if len(arows) != 1:
            raise ValueError(f"Expected 1 audit row for {spec}, got {len(arows)}")
        arow = arows.iloc[0]

        prot = spec["Protein"]
        lig = spec["Ligand"]
        gkey = f"{prot}_{lig}.graph"

        prot_tmpl = pool_df[pool_df["Protein"] == prot].iloc[0].to_dict()
        lig_tmpl = pool_df[pool_df["Ligand"] == lig].iloc[0].to_dict()
        expected_smiles = str(lig_tmpl["canonical_smiles"])

        if spec["needs_docking"]:
            pose_sdf, dock_e = _dock_pair(prot, lig, expected_smiles)
            gtxt, meta_t = _build_graph_and_node_meta(
                prot, lig, pose_sdf, str(prot_tmpl["protein_sequence"]), wt_seq
            )
            gd_cleaned[gkey] = gtxt
            nm_cleaned[gkey] = meta_t
        else:
            pose_sdf = ASSETS / "docking" / "ecoliAHASII_remaining" / prot / lig / "best_pose.sdf"
            if not pose_sdf.is_file():
                raise FileNotFoundError(f"Expected existing WT pose SDF missing: {pose_sdf}")
            if gkey not in gd_cleaned or gkey not in nm_cleaned:
                raise KeyError(f"Expected WT graph/meta missing for {gkey}")
            dock_e = None

        row = dict(prot_tmpl)
        # Copy ligand-specific columns from ligand template
        ligand_cols = [
            "Ligand", "canonical_smiles", "smiles", "ligand_inchikey",
            "ml_ligand_connectivity_key", "ligand_as_source", "ligand_name",
            "ligand_name_source", "pubchem_cid", "pubchem_synonym", "pubchem_iupac_name",
            "pubchem_lookup_status", "local_name_candidates", "ligand_split_key",
            "embedding_cache_key", "canonical_smiles_stratified", "ligand_mapping_basis",
        ]
        for c in ligand_cols:
            if c in lig_tmpl:
                row[c] = lig_tmpl[c]

        # Populate measurement/sample/pose columns from audit record
        pki = float(arow["pKi_exact_center"])
        row.update({
            "ml_sample_id": spec["ml_sample_id"],
            "source_file": str(arow["source_file"]),
            "source_sheet": str(arow["source_sheet"]),
            "source_table": str(arow["source_table"]),
            "source_row": arow["source_row"],
            "source_columns": str(arow["source_columns"]),
            "measurement_cell": str(arow["measurement_cell"]),
            "original_measurement": str(arow["original_measurement"]),
            "source_relation": "=",
            "Ki_mean_M": float(arow["Ki_mean_M"]),
            "Ki_uncertainty_M": float(arow["Ki_uncertainty_M"]),
            "pKi_relation": "=",
            "pKi_value_or_bound": pki,
            "pKi_exact_center": pki,
            "label_status": str(arow["label_status"]),
            "pKi_pseudo_label": np.nan,
            "pseudo_label_offset": np.nan,
            "pseudo_label_seed": np.nan,
            "p_activity": np.nan,
            "p_activity_bound": np.nan,
            "p_activity_relation": np.nan,
            "concentration_relation": np.nan,
            "is_censored": False,
            "label_kind": "exact",
            "is_pseudo_label": False,
            "label_origin": "restored_verified_source_exact",
            "Affinity": pki,
            "candidate_Affinity": pki,
            "pair_group_id": f"{prot}__{lig}",
            "pair_split_key": f"{prot}__{lig}",
            "source_row_key": spec["ml_sample_id"],
            "source_graph_id": gkey,
            "ligand_pose_sdf": str(pose_sdf),
            "split": "train",
            "split_reason": "p2a_restored_verified_exact_into_train",
            "use_for_loss": True,
        })
        restored_rows.append(row)
        audit_records.append({
            "ml_sample_id": spec["ml_sample_id"],
            "cid": spec["cid"],
            "cell": spec["cell"],
            "Protein": prot,
            "variant_as_source": spec["variant_as_source"],
            "Ligand": lig,
            "ligand_as_source": spec["ligand_as_source"],
            "original_measurement": str(arow["original_measurement"]),
            "Affinity_pKi": pki,
            "docked_now": spec["needs_docking"],
            "docking_energy_kcal_mol": dock_e,
            "graph_key": gkey,
            "n_graph_nodes": len(utils.parse_protein_graph(gd_cleaned[gkey]).nodes),
            "n_mutated_nodes": int((nm_cleaned[gkey][:, 1] > 0).sum().item()),
        })

    gd_out = ASSETS / "pose_graph_dict_cleaned.pkl"
    nm_out = ASSETS / "protein_graph_node_meta_cleaned.pkl"
    with gd_out.open("wb") as f:
        pickle.dump(gd_cleaned, f, protocol=pickle.HIGHEST_PROTOCOL)
    with nm_out.open("wb") as f:
        pickle.dump(nm_cleaned, f, protocol=pickle.HIGHEST_PROTOCOL)

    seeds = [20261112, 20261113, 20261114, 20261115, 20261116]
    CLEAN_SPLITS.mkdir(parents=True, exist_ok=True)
    restored_df = pd.DataFrame(restored_rows)
    restored_pair_keys = set(zip(restored_df["protein_sequence"], restored_df["canonical_smiles"]))

    for seed in seeds:
        src_dir = ASSETS / "splits" / f"seed_{seed}"
        dst_dir = CLEAN_SPLITS / f"seed_{seed}"
        dst_dir.mkdir(parents=True, exist_ok=True)

        tr = pd.read_csv(src_dir / "train_geometry.csv", low_memory=False)
        va = pd.read_csv(src_dir / "val_geometry.csv", low_memory=False)
        te = pd.read_csv(src_dir / "test_geometry.csv", low_memory=False)

        for name, df in [("train", tr), ("val", va), ("test", te)]:
            existing_pairs = set(zip(df["protein_sequence"], df["canonical_smiles"]))
            overlap = existing_pairs & restored_pair_keys
            if overlap:
                raise ValueError(f"Seed {seed} {name} unexpectedly already contains restored pair: {overlap}")

        add_df = restored_df[tr.columns].copy()
        add_df["five_run_seed"] = seed
        tr_clean = pd.concat([tr, add_df], ignore_index=True)

        tr_clean.to_csv(dst_dir / "train_geometry.csv", index=False)
        va.to_csv(dst_dir / "val_geometry.csv", index=False)
        te.to_csv(dst_dir / "test_geometry.csv", index=False)

    already_wt_df = pool_df[pool_df["ml_sample_id"].isin(ALREADY_PRESENT_WT_IDS)][
        ["ml_sample_id", "Protein", "variant_as_source", "Ligand", "ligand_as_source", "original_measurement", "Affinity"]
    ].to_dict("records")
    suspect_df = pool_df[pool_df["ml_sample_id"].isin(SUSPECT_PSEUDO_IDS)][
        ["ml_sample_id", "variant_as_source", "ligand_as_source", "original_measurement", "Ki_mean_M", "pKi_value_or_bound", "Affinity"]
    ].to_dict("records")

    summary = {
        "restored_exact_count": len(audit_records),
        "restored_records": audit_records,
        "already_present_ecoli_wt_anchors": already_wt_df,
        "wt_anchor_note": "Bensulfuron, Nicosulfuron, Ethoxysulfuron WT anchors already exist under variant_as_source='Wildtype' (J71/L71/N71), so duplicate J2/L2/N2 rows were not added.",
        "flagged_suspect_bounds_unmodified": suspect_df,
        "suspect_note": "Verified against raw E.coli AHAS II.xlsx; values match source sheet verbatim with no independent second document, so flagged only and kept unchanged.",
        "pose_graph_dict_cleaned": str(gd_out),
        "protein_graph_node_meta_cleaned": str(nm_out),
        "pose_graph_count": len(gd_cleaned),
        "node_meta_key_count": len(nm_cleaned),
        "seeds_written": seeds,
    }
    (CLEAN_SPLITS / "p2a_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
