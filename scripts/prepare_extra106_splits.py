#!/usr/bin/env python
"""构建以 ahas-额外的数据.xlsx (106 条) 为独立外部验证集、且训练/验证/测试集完全无重叠的无泄漏微调数据集。

步骤：
1. 读取 ahas-额外的数据.xlsx 对照表 (106 条非空 pKi 测量：表一跨种属野生型 21 条 + 表二拟南芥 WT/单突变/双三突变 85 条)。
2. 补齐其中尚未在 pose_graph_dict_cleaned.pkl 中建图的 37 个 (Protein, Ligand) 配对：
   - 对全部缺失配对在对应靶标受体 (*_FAD_TP9.pdb) 上调用 GNINA v1.3.2 (Vina scoring, exhaustiveness=8, 15A box) 对接最佳构象；
   - 按 8A 口袋裁剪规则与序列位点对齐生成图文本和逐节点元数据 (norm_seq_pos, is_mutated)，保存至
     pose_graph_dict_extra106.pkl 与 protein_graph_node_meta_extra106.pkl。
3. 生成 assets/ahas_2448/independent_extra106/independent_extra106_geometry.csv (106 条：103 条精确 '=' + 3 条 '< 3.00' 删失伪标签)。
4. 从 splits_cleaned/seed_{20261112..20261116} 的 train / val / test 中剔除所有与独立验证集存在相同
   (protein_sequence, canonical_smiles) 配对的记录（共 31 条），写入 splits_extra106/seed_*/，并严格校验零泄漏。
"""
from __future__ import annotations

import concurrent.futures
import json
import pickle
import shutil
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
COMPARISON_CSV = Path(r"D:\ml\gecbind\runs\herbicide_preparation\ahas_extra_comparison\pki_cell_comparison.csv")
EXP2_MANIFEST_CSV = Path(r"D:\ml\gecbind\runs\herbicide_preparation\ahas_experiment2_graphs\data\sequence_variants_manifest15.csv")
EXP2_STRUCT_DIR = Path(r"D:\ml\gecbind\runs\herbicide_preparation\ahas_experiment2_graphs\structures")
LIGAND_SDF_DIR = Path(r"D:\ml\gecbind\runs\herbicide_preparation\ligand_sdf\molecules")

OUT_IND_DIR = ASSETS / "independent_extra106"
OUT_SPLITS_DIR = ASSETS / "splits_extra106"
DOCK_OUT_DIR = ASSETS / "docking" / "extra106_targets"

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

COMP_TO_LIG = {
    "chlorsulfuron": "HBLIG03812",
    "chlorimuron_ethyl": "HBLIG07918",
    "bispyribac": "HBLIG02040",
    "flumetsulam": "HBLIG02474",
    "imazapyr": "HBLIG01788",
    "flucarbazone": "HBLIG03504",
}

PSEUDO_IMPUTED = {
    ("P17597", "S653N", "HBLIG01788"): (2.06398920, 0.93601080),
    ("P17597", "P197F-G654D-G655S", "HBLIG01788"): (2.28929608, 0.71070392),
    ("P17597", "P197F-G654N-G655S", "HBLIG01788"): (1.99471810, 1.00528190),
}


def _wsl_path(win_path: Path) -> str:
    p = win_path.resolve()
    drive = p.drive.rstrip(":").lower()
    rest = p.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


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


def _dock_one_task(task: dict) -> dict:
    prot = task["Protein"]
    lig = task["Ligand"]
    receptor = Path(task["receptor_path"])
    ligand_sdf = LIGAND_SDF_DIR / f"{lig}.sdf"
    expected_smiles = task["canonical_smiles"]
    cx, cy, cz = task["box_center"]
    sx, sy, sz = task["box_size"]

    task_dir = DOCK_OUT_DIR / prot / lig
    task_dir.mkdir(parents=True, exist_ok=True)
    raw_pose = task_dir / "all_poses.sdf"
    best_pose = task_dir / "best_pose.sdf"
    pocket_pdb = task_dir / "receptor_pocket_8A.pdb"
    log_path = task_dir / "gnina.log"

    if best_pose.is_file() and pocket_pdb.is_file():
        pose = next((m for m in Chem.SDMolSupplier(str(best_pose), removeHs=False, sanitize=True) if m), None)
        if pose is not None and _pose_matches_smiles(expected_smiles, pose):
            return {**task, "pose_sdf": best_pose, "energy": _read_energy(pose)}

    cmd = [
        "wsl.exe", "-d", "Ubuntu-22.04", "--", "/usr/local/bin/gnina",
        "-r", _wsl_path(receptor),
        "-l", _wsl_path(ligand_sdf),
        "-o", _wsl_path(raw_pose),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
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
    return {**task, "pose_sdf": best_pose, "energy": float(energy)}


def _build_graph_and_node_meta(
    receptor: Path,
    pose_sdf: Path,
    seq: str,
    wt_seq: str,
    prot: str,
) -> tuple[str, torch.Tensor]:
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
    comp_df = pd.read_csv(COMPARISON_CSV)
    if len(comp_df) != 106:
        raise ValueError(f"Expected 106 cells in {COMPARISON_CSV}, got {len(comp_df)}")

    # Load existing cleaned splits (seed_20261112) + independent35 for templates
    tr0 = pd.read_csv(ASSETS / "splits_cleaned/seed_20261112/train_geometry.csv", low_memory=False)
    va0 = pd.read_csv(ASSETS / "splits_cleaned/seed_20261112/val_geometry.csv", low_memory=False)
    te0 = pd.read_csv(ASSETS / "splits_cleaned/seed_20261112/test_geometry.csv", low_memory=False)
    ind35 = pd.read_csv(ASSETS / "independent35/independent35_geometry.csv", low_memory=False)
    pool0 = pd.concat([tr0, va0, te0], ignore_index=True)

    with (ASSETS / "pose_graph_dict_cleaned.pkl").open("rb") as f:
        gd = dict(pickle.load(f))
    with (ASSETS / "protein_graph_node_meta_cleaned.pkl").open("rb") as f:
        nm = dict(pickle.load(f))

    ra_df = pd.read_csv(ASSETS / "assets/At-special/receptor_assets.csv")
    exp2_manifest = pd.read_csv(EXP2_MANIFEST_CSV)
    pmap_df = pd.read_csv(ASSETS / "herb_assets/protein_key_map.csv")

    # Copy the 2 missing triple-mutant receptors into assets/At-special/receptors/
    rec_dir = ASSETS / "assets/At-special/receptors"
    exp2_center = (
        float(ra_df[ra_df["Protein"] == "HBPROT_EXP2_P197S_G654D"]["box_center_x"].iloc[0]),
        float(ra_df[ra_df["Protein"] == "HBPROT_EXP2_P197S_G654D"]["box_center_y"].iloc[0]),
        float(ra_df[ra_df["Protein"] == "HBPROT_EXP2_P197S_G654D"]["box_center_z"].iloc[0]),
    )
    for m_var in ("P197F_G654D_G655S", "P197F_G654N_G655S"):
        src_pdb = EXP2_STRUCT_DIR / m_var / "receptor.pdb"
        dst_pdb = rec_dir / f"at_HBPROT_EXP2_{m_var}_FAD_TP9.pdb"
        if not dst_pdb.is_file():
            shutil.copy2(src_pdb, dst_pdb)

    # Build lookup for each (target_accession, mutation) -> metadata dict
    variant_info: dict[tuple[str, str], dict] = {}
    # 1. Non-At species
    for acc, prot_id in [
        ("P36620", "HBPROT_EXP1_P36620"),
        ("P00893", "HBPROT_EXP1_P00893"),
        ("P00892", "ecAHASII_WT"),
        ("P08142", "HBPROT_EXP1_P08142"),
        ("P37251", "HBPROT_EXP1_P37251"),
    ]:
        row_t = pool0[pool0["Protein"] == prot_id].iloc[0]
        variant_info[(acc, "WT")] = {
            "Protein_candidates": [prot_id],
            "default_Protein": prot_id,
            "UniProt": str(row_t["UniProt"]),
            "target_uniprot": acc if acc != "P00892" else "P00892",
            "protein_sequence": str(row_t["protein_sequence"]),
            "species_as_source": str(row_t.get("species_as_source", "")),
            "variant_as_source": "WT",
            "receptor_path": None,
            "box_center": None,
        }

    # 2. P17597 WT & single mutants
    at_wt_seq = str(pool0[pool0["Protein"] == "HBPROT00121"]["protein_sequence"].iloc[0])
    at_single_specs = [
        ("WT", ["HBPROT00121", "atAHAS_WT"], "HBPROT00121", "HBPROT00121"),
        ("P197L", ["HBPROT00034", "atAHAS_P197L"], "HBPROT00034", "HBPROT00034"),
        ("P197S", ["HBPROT00169", "atAHAS_P197S"], "HBPROT00169", "HBPROT00169"),
        ("P197F", ["atAHAS_P197F"], "atAHAS_P197F", "HBPROT00198"),
        ("S653N", ["atAHAS_S653N"], "atAHAS_S653N", "HBPROT00044"),
        ("G654D", ["atAHAS_G654D"], "atAHAS_G654D", "HBPROT00220"),
        ("G654N", ["atAHAS_G654N"], "atAHAS_G654N", "HBPROT00287"),
        ("G655S", ["atAHAS_G655S"], "atAHAS_G655S", "HBPROT00126"),
    ]
    for mut, cands, def_prot, uniprot_id in at_single_specs:
        row_t = pool0[pool0["Protein"] == def_prot].iloc[0]
        ra_row = ra_df[ra_df["Protein"] == def_prot].iloc[0]
        rec_p = rec_dir / f"at_{def_prot}_FAD_TP9.pdb"
        variant_info[("P17597", mut)] = {
            "Protein_candidates": cands,
            "default_Protein": def_prot,
            "UniProt": uniprot_id,
            "target_uniprot": "P17597",
            "protein_sequence": str(row_t["protein_sequence"]),
            "species_as_source": "拟南芥",
            "variant_as_source": mut,
            "receptor_path": rec_p,
            "box_center": (float(ra_row["box_center_x"]), float(ra_row["box_center_y"]), float(ra_row["box_center_z"])),
        }

    # 3. P17597 9 multipoint mutants
    for mut in [
        "P197S-G654D", "P197S-G655S", "P197F-G654N", "P197F-G654D",
        "P197F-G655S", "G654D-G655S", "P197S-G654D-G655S",
        "P197F-G654D-G655S", "P197F-G654N-G655S",
    ]:
        vkey = mut.replace("-", "_")
        prot_id = f"HBPROT_EXP2_{vkey}"
        em_row = exp2_manifest[exp2_manifest["mutation"] == mut].iloc[0]
        rec_p = rec_dir / f"at_{prot_id}_FAD_TP9.pdb"
        variant_info[("P17597", mut)] = {
            "Protein_candidates": [prot_id],
            "default_Protein": prot_id,
            "UniProt": prot_id,
            "target_uniprot": "P17597",
            "protein_sequence": str(em_row["protein_sequence"]),
            "species_as_source": "拟南芥",
            "variant_as_source": mut,
            "receptor_path": rec_p,
            "box_center": exp2_center,
        }

    # Ligand template lookup from pool0 + ind35
    comb_ref = pd.concat([pool0, ind35], ignore_index=True)
    pose_sdf_by_pair: dict[tuple[str, str], str] = {}
    for _, r_ref in comb_ref.iterrows():
        p_id = str(r_ref["Protein"])
        l_id = str(r_ref["Ligand"])
        sdf_p = str(r_ref.get("ligand_pose_sdf", "")).strip()
        if sdf_p and sdf_p != "nan":
            pose_sdf_by_pair[(p_id, l_id)] = sdf_p

    lig_templates = {}
    for lig_id in COMP_TO_LIG.values():
        sub = comb_ref[comb_ref["Ligand"] == lig_id].iloc[0]
        lig_templates[lig_id] = {
            "Ligand": lig_id,
            "canonical_smiles": str(sub["canonical_smiles"]),
            "smiles": str(sub.get("smiles") if pd.notna(sub.get("smiles")) else sub["canonical_smiles"]),
            "ligand_as_source": str(sub.get("ligand_as_source", lig_id)),
        }

    # Identify which (Protein, Ligand) pairs need docking
    dock_tasks_by_pair: dict[tuple[str, str], dict] = {}
    resolved_prot_for_cell: list[str] = []

    for idx, r in comp_df.iterrows():
        acc = str(r["target_accession"])
        mut = str(r["mutation"]).strip() if pd.notna(r["mutation"]) and str(r["mutation"]).strip() != "" else "WT"
        lig = COMP_TO_LIG[str(r["compound_key"])]
        vinfo = variant_info[(acc, mut)]

        chosen_prot = None
        for cand_p in vinfo["Protein_candidates"]:
            if f"{cand_p}_{lig}.graph" in gd:
                chosen_prot = cand_p
                break
        if chosen_prot is None:
            chosen_prot = vinfo["default_Protein"]
            pair_k = (chosen_prot, lig)
            if pair_k not in dock_tasks_by_pair:
                dock_tasks_by_pair[pair_k] = {
                    "Protein": chosen_prot,
                    "Ligand": lig,
                    "receptor_path": str(vinfo["receptor_path"]),
                    "protein_sequence": vinfo["protein_sequence"],
                    "canonical_smiles": lig_templates[lig]["canonical_smiles"],
                    "box_center": vinfo["box_center"],
                    "box_size": (15.0, 15.0, 15.0),
                }
        resolved_prot_for_cell.append(chosen_prot)

    print(f"Need to dock {len(dock_tasks_by_pair)} missing (Protein, Ligand) pairs with GNINA...")
    tasks_list = list(dock_tasks_by_pair.values())
    docked_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(_dock_one_task, t) for t in tasks_list]
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            docked_results.append(res)
            print(f"  Docked {res['Protein']} / {res['Ligand']}: E={res['energy']:.3f} kcal/mol")

    for res in docked_results:
        prot = res["Protein"]
        lig = res["Ligand"]
        gkey = f"{prot}_{lig}.graph"
        gtxt, meta_t = _build_graph_and_node_meta(
            Path(res["receptor_path"]),
            Path(res["pose_sdf"]),
            res["protein_sequence"],
            at_wt_seq,
            prot,
        )
        gd[gkey] = gtxt
        nm[gkey] = meta_t
        pose_sdf_by_pair[(prot, lig)] = str(Path(res["pose_sdf"]).resolve())

    gd_out = ASSETS / "pose_graph_dict_extra106.pkl"
    nm_out = ASSETS / "protein_graph_node_meta_extra106.pkl"
    with gd_out.open("wb") as f:
        pickle.dump(gd, f, protocol=pickle.HIGHEST_PROTOCOL)
    with nm_out.open("wb") as f:
        pickle.dump(nm, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {gd_out.name} ({len(gd)} graphs) and {nm_out.name} ({len(nm)} metas)")

    # Build 106-row independent_extra106_geometry.csv matching train_geometry.csv schema
    base_cols = list(tr0.columns)
    extra_rows = []
    for idx, r in comp_df.iterrows():
        acc = str(r["target_accession"])
        mut = str(r["mutation"]).strip() if pd.notna(r["mutation"]) and str(r["mutation"]).strip() != "" else "WT"
        comp_key = str(r["compound_key"])
        lig = COMP_TO_LIG[comp_key]
        chosen_prot = resolved_prot_for_cell[idx]
        vinfo = variant_info[(acc, mut)]
        linfo = lig_templates[lig]
        gkey = f"{chosen_prot}_{lig}.graph"
        assert gkey in gd and gkey in nm, f"Missing graph/meta for {gkey}"

        excel_row = int(r["source_excel_row"])
        col_letter = str(r["source_column"]).strip()
        sec = str(r["source_section"]).strip()
        sample_id = f"AHAS_EXTRA_R{excel_row}_C{col_letter}"

        raw_rel = str(r["source_relation"]).strip()
        raw_val = float(r["source_pki"])
        if raw_rel == "=":
            pki_rel = "="
            pki_bound = raw_val
            affinity = raw_val
            is_pseudo = False
            label_kind = "exact"
            offset = np.nan
        else:
            # 3 imazapyr >3.00 cells in Table 2 correspond to Ki > 1 mM (pKi < 3.00)
            pki_rel = "<"
            pki_bound = raw_val
            affinity, offset = PSEUDO_IMPUTED[(acc, mut, lig)]
            is_pseudo = True
            label_kind = "pseudo"

        row_dict = {c: np.nan for c in base_cols}
        row_dict.update({
            "ml_sample_id": sample_id,
            "source_file": "ahas-额外的数据.xlsx",
            "source_sheet": str(r["source_sheet"]),
            "source_table": sec,
            "source_row": excel_row,
            "source_columns": col_letter,
            "measurement_cell": f"{col_letter}{excel_row}",
            "species_as_source": vinfo["species_as_source"],
            "target_or_accession_as_source": acc,
            "variant_as_source": mut,
            "ligand_as_source": str(r["compound_display"]),
            "endpoint_as_source": "pKi",
            "source_unit_as_source": "pKi",
            "original_measurement": str(r["source_pki_raw"]),
            "source_relation": raw_rel,
            "pKi_relation": pki_rel,
            "pKi_value_or_bound": pki_bound,
            "pKi_exact_center": affinity if not is_pseudo else np.nan,
            "label_status": label_kind,
            "pKi_pseudo_label": affinity if is_pseudo else np.nan,
            "pseudo_label_offset": offset,
            "pseudo_label_seed": 20261112 if is_pseudo else np.nan,
            "Protein": chosen_prot,
            "UniProt": vinfo["UniProt"],
            "target_uniprot": vinfo["target_uniprot"],
            "target_family": "als_ahas",
            "protein_sequence": vinfo["protein_sequence"],
            "Sequence": vinfo["protein_sequence"],
            "Ligand": lig,
            "canonical_smiles": linfo["canonical_smiles"],
            "smiles": linfo["smiles"],
            "Affinity": affinity,
            "candidate_Affinity": affinity,
            "p_activity_relation": pki_rel,
            "p_activity_bound": pki_bound,
            "is_censored": is_pseudo,
            "label_kind": label_kind,
            "is_pseudo_label": is_pseudo,
            "source_graph_id": gkey,
            "ligand_pose_sdf": pose_sdf_by_pair[(chosen_prot, lig)],
            "is_multipoint_mutant": 1 if ("-" in mut or "_" in mut) else 0,
            "split": "independent_extra106",
            "use_for_loss": True,
        })
        extra_rows.append(row_dict)

    extra_df = pd.DataFrame(extra_rows, columns=base_cols)
    OUT_IND_DIR.mkdir(parents=True, exist_ok=True)
    ind_csv_path = OUT_IND_DIR / "independent_extra106_geometry.csv"
    extra_df.to_csv(ind_csv_path, index=False)
    extra_exact_df = extra_df[extra_df["pKi_relation"] == "="].copy()
    extra_exact_df.to_csv(OUT_IND_DIR / "independent_extra103_exact_geometry.csv", index=False)

    # Remove all overlapping (protein_sequence, canonical_smiles) pairs from train/val/test across all 5 seeds
    extra_pairs = set(zip(extra_df["protein_sequence"], extra_df["canonical_smiles"]))
    seeds = [20261112, 20261113, 20261114, 20261115, 20261116]
    split_stats = {}
    for seed in seeds:
        src_sdir = ASSETS / "splits_cleaned" / f"seed_{seed}"
        dst_sdir = OUT_SPLITS_DIR / f"seed_{seed}"
        dst_sdir.mkdir(parents=True, exist_ok=True)
        seed_stat = {}
        for sp in ("train", "val", "test"):
            df_sp = pd.read_csv(src_sdir / f"{sp}_geometry.csv", low_memory=False)
            mask_overlap = pd.Series(
                [(s, sm) in extra_pairs for s, sm in zip(df_sp["protein_sequence"], df_sp["canonical_smiles"])],
                index=df_sp.index,
            )
            df_clean = df_sp[~mask_overlap].copy()
            # Verify 0 overlap
            rem_pairs = set(zip(df_clean["protein_sequence"], df_clean["canonical_smiles"]))
            assert len(rem_pairs & extra_pairs) == 0, f"Leakage found in seed {seed} {sp}"
            df_clean.to_csv(dst_sdir / f"{sp}_geometry.csv", index=False)
            seed_stat[sp] = {
                "before": len(df_sp),
                "removed_overlap": int(mask_overlap.sum()),
                "after": len(df_clean),
            }
        split_stats[str(seed)] = seed_stat

    summary = {
        "independent_extra106_total": len(extra_df),
        "independent_extra106_exact": int((extra_df["pKi_relation"] == "=").sum()),
        "independent_extra106_pseudo": int((extra_df["pKi_relation"] == "<").sum()),
        "independent_unique_pairs": len(extra_pairs),
        "newly_docked_pairs": len(docked_results),
        "pose_graph_dict_extra106": str(gd_out),
        "protein_graph_node_meta_extra106": str(nm_out),
        "per_seed_split_counts": split_stats,
    }
    (OUT_IND_DIR / "extra106_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
