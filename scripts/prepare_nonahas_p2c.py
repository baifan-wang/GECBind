#!/usr/bin/env python
"""P2c: Prepare verified non-AHAS herbicide Kd/Ki data (507 exact rows / 331 pairs)
for gecbind_v2 pose-geometry + 2560d pocket-ESM2 + 66d/70d models.

Pipeline:
1. Audit & extract the 507 usable exact non-AHAS Kd/Ki rows from historical pool
   (zero sequence/ligand/InChIKey overlap with AHAS val/test/independent35).
2. Clean each of the 17 unique receptor structures (strip HOH, crystallization
   buffers, and co-crystallized inhibitors while preserving catalytic cofactors
   FAD/MN/ADP/FE2/CO; remove heterologous GlnK chains C/D in P0A9C5; convert
   45MA.cif -> PDB; strip GPJ/S3P/FMT in 1G6S so both S3P & bisubstrate EPSPS
   inhibitors dock cleanly).
3. Run parallel GNINA v1.3.2 Vina docking (--scoring vina --cnn_scoring none,
   exhaustiveness 8) for all 331 unique (Protein, Ligand) pairs, validate pose
   topology against desalted organic parent mol_dict via ComplexTensorConverter,
   crop 8A pockets, build `.graph` strings, and compute exact SequenceMatcher
   node metadata (`norm_seq_pos`, `is_mutated=0.0`).
4. Compute 2560d ESM-2 embeddings (`[pocket_mean_1280, zeros_1280]`, using
   overlap_window_avg W=1000 OV=100 for ACCase sequences > 1022 aa) and merge
   with existing 236 AHAS embeddings.
5. Write merged train splits under `assets/ahas_2448/splits_with_nonahas/seed_*`
   while leaving val/test/independent35 completely untouched.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_dataset import (
    ComplexTensorConverter,
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EMBEDDING_INDEX_SCHEMA_VERSION,
    EMBEDDING_SHARD_SCHEMA_VERSION,
    load_embedding_cache,
    load_protein_key_map,
)
import utils

ASSETS = ROOT / "assets" / "ahas_2448"
GECHIST_ROOT = Path(r"d:\ml\gecbind")
NONAHAS_SOURCE_CSV = (
    GECHIST_ROOT / "runs" / "herbicide_kdki_ahas_nonahas_20261112" / "data" / "train_loss_eligible.csv"
)
REF_MANIFEST_CSV = (
    GECHIST_ROOT / "runs" / "herbicide_preparation" / "missing_graph_build" / "reference_graph_manifest.csv"
)
LIGAND_SDF_DIR = GECHIST_ROOT / "runs" / "herbicide_preparation" / "ligand_sdf" / "molecules"

NONAHAS_REC_DIR = ASSETS / "nonahas_receptors"
NONAHAS_DOCK_DIR = ASSETS / "docking" / "nonahas"
OUT_SPLITS_DIR = ASSETS / "splits_with_nonahas"

SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]
TARGET_FAMILIES_NONAHAS = {"ppo", "hppd", "epsps", "glutamine_synthetase", "accase"}

# Per-receptor cleaning policy: which chains to retain (None = all AA chains) and
# which catalytic cofactors/metals to retain (all other HETATM ligands/solvents/HOH stripped).
RECEPTOR_POLICY: dict[str, dict[str, Any]] = {
    "HBPROT00022": {"keep_chains": None, "keep_hets": {"CO"}},
    "HBPROT00042": {"keep_chains": {"A"}, "keep_hets": set()},  # 1G6S: strip GPJ, S3P, FMT so all EPSPS ligand classes fit
    "HBPROT00043": {"keep_chains": None, "keep_hets": {"FE2"}},
    "HBPROT00045": {"keep_chains": None, "keep_hets": {"ADP", "MN"}},  # 9NM5: strip P3P, MPD, CL, CSO
    "HBPROT00070": {"keep_chains": None, "keep_hets": {"FAD"}},  # O24163: strip ACJ
    "HBPROT00077": {"keep_chains": None, "keep_hets": {"CO"}},
    "HBPROT00093": {"keep_chains": None, "keep_hets": {"CO"}},  # 6LGT: strip ED3, MPD
    "HBPROT00135": {"keep_chains": None, "keep_hets": {"FAD"}},  # 3NKS: strip ACJ, GOL
    "HBPROT00143": {"keep_chains": None, "keep_hets": {"ADP", "MN"}},
    "HBPROT00149": {"keep_chains": None, "keep_hets": {"CO"}},  # 8IM2: strip NTD, MPD
    "HBPROT00170": {"keep_chains": {"A", "B"}, "keep_hets": {"ADP", "MN"}},  # P0A9C5: strip GlnK chains C/D & distant AMP
    "HBPROT00192": {"keep_chains": None, "keep_hets": {"ADP", "MN"}},
    "HBPROT00229": {"keep_chains": None, "keep_hets": {"FAD"}},  # 45MA.cif: strip A1F/A1FF8, TON
    "HBPROT00231": {"keep_chains": None, "keep_hets": {"ADP", "MN"}},
    "HBPROT00242": {"keep_chains": None, "keep_hets": set()},  # 5KKN: strip 6U3
    "HBPROT00262": {"keep_chains": None, "keep_hets": {"FAD"}},  # 3I6D: strip ACJ, PO4
    "HBPROT00268": {"keep_chains": None, "keep_hets": set()},  # 2YL2 BC domain
}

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


def _wsl_path(win_path: Path) -> str:
    p = win_path.resolve()
    drive = p.drive.rstrip(":").lower()
    rest = p.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def _desalt_largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return Chem.Mol(mol)
    return Chem.Mol(max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms())))


def _convert_45ma_cif_to_pdb(cif_path: Path, out_pdb: Path, keep_hets: set[str]) -> None:
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    pdb_lines: list[str] = []
    i = 0
    serial = 1
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].strip().startswith("_atom_site."):
            cols = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip().split(".", 1)[1])
                j += 1
            idx_map = {c: k for k, c in enumerate(cols)}
            while j < len(lines):
                s = lines[j].strip()
                if not s or s.startswith("#") or s == "loop_" or s.startswith("_"):
                    break
                parts = s.split()
                j += 1
                if len(parts) < len(cols):
                    continue
                grp = parts[idx_map["group_PDB"]]
                alt = parts[idx_map["label_alt_id"]]
                if alt not in (".", "?", "A"):
                    continue
                atom = parts[idx_map["label_atom_id"]].strip('"')
                comp = parts[idx_map.get("auth_comp_id", idx_map["label_comp_id"])]
                chain = parts[idx_map.get("auth_asym_id", idx_map["label_asym_id"])]
                rseq_raw = parts[idx_map.get("auth_seq_id", idx_map["label_seq_id"])]
                if rseq_raw in (".", "?"):
                    continue
                rseq = int(rseq_raw)
                if grp == "ATOM":
                    pass
                elif grp == "HETATM":
                    if comp not in keep_hets:
                        continue
                else:
                    continue
                x = float(parts[idx_map["Cartn_x"]])
                y = float(parts[idx_map["Cartn_y"]])
                z = float(parts[idx_map["Cartn_z"]])
                occ = float(parts[idx_map.get("occupancy", -1)]) if "occupancy" in idx_map else 1.0
                bfac = float(parts[idx_map.get("B_iso_or_equiv", -1)]) if "B_iso_or_equiv" in idx_map else 0.0
                elem = parts[idx_map.get("type_symbol", -1)] if "type_symbol" in idx_map else atom[0]
                aname = f" {atom:<3s}" if len(atom) < 4 else f"{atom:4s}"
                pdb_lines.append(
                    f"{grp:<6s}{serial % 100000:5d} {aname:4s} {comp:>3s} {chain[0]:1s}{rseq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {elem:>2s}"
                )
                serial += 1
            break
        i += 1
    out_pdb.write_text("\n".join(pdb_lines + ["END", ""]), encoding="ascii")


def _clean_receptor_pdb(src_path: Path, out_pdb: Path, keep_chains: set[str] | None, keep_hets: set[str]) -> None:
    if src_path.suffix.lower() == ".cif":
        _convert_45ma_cif_to_pdb(src_path, out_pdb, keep_hets)
        return
    kept: list[str] = []
    for line in src_path.read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("ATOM  "):
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            if keep_chains is not None and line[21] not in keep_chains:
                continue
            kept.append(line[:16] + " " + line[17:])
        elif line.startswith("HETATM"):
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            if keep_chains is not None and line[21] not in keep_chains:
                continue
            resn = line[17:20].strip()
            if resn in keep_hets:
                kept.append(line[:16] + " " + line[17:])
    out_pdb.write_text("\n".join(kept + ["END", ""]), encoding="ascii")


def _chain_pos_maps(receptor_pdb: Path, seq: str, prot: str) -> dict[tuple[str, int, str], int]:
    """Map every CA (chain, resseq, icode) in cleaned receptor PDB to 1-based position in `seq`."""
    ch_items: dict[str, list[tuple[int, str, str]]] = {}
    seen = set()
    for line in receptor_pdb.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
            continue
        ch = line[21]
        rseq = int(line[22:26])
        icode = line[26].strip()
        aa3 = line[17:20].strip()
        if (ch, rseq, icode) in seen:
            continue
        seen.add((ch, rseq, icode))
        ch_items.setdefault(ch, []).append((rseq, icode, AA3_TO_1.get(aa3, "X")))

    pos_map: dict[tuple[str, int, str], int] = {}
    for ch, items in sorted(ch_items.items()):
        pseq = "".join(aa for _, _, aa in items)
        sm = SequenceMatcher(None, pseq, seq, autojunk=False)
        matched = 0
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                rseq, icode, aa = items[blk.a + k]
                pos_1b = blk.b + k + 1
                if seq[pos_1b - 1] != aa:
                    raise ValueError(f"AA mismatch {prot} ch={ch} res={rseq}: {aa} vs {seq[pos_1b - 1]}")
                pos_map[(ch, rseq, icode)] = pos_1b
                matched += 1
        if matched != len(items):
            unmatched = [items[i] for i in range(len(items)) if (ch, items[i][0], items[i][1]) not in pos_map]
            raise ValueError(f"Unaligned CA residues in {prot} ch={ch}: {len(items) - matched} ({unmatched[:5]})")
    return pos_map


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


def _prepare_ligand_sdf_for_gnina(lig_id: str, src_sdf: Path, dst_sdf: Path) -> Chem.Mol:
    """Read ligand SDF; if multi-fragment salt, extract largest heavy-atom fragment for docking."""
    mol = next((m for m in Chem.SDMolSupplier(str(src_sdf), removeHs=False, sanitize=True) if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Invalid ligand SDF: {src_sdf}")
    parent = _desalt_largest_fragment(mol)
    dst_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(dst_sdf))
    w.write(parent)
    w.close()
    return parent


def _read_energy(mol: Chem.Mol) -> float:
    for prop in ("minimizedAffinity", "affinity", "CNNaffinity"):
        if mol.HasProp(prop):
            return float(mol.GetProp(prop))
    raise ValueError("Missing docking energy metadata in pose")


def _dock_one_pair(task: dict[str, Any], cpu_per_job: int, force_redock: bool) -> dict[str, Any]:
    prot = task["Protein"]
    lig = task["Ligand"]
    rec_pdb = Path(task["receptor_pdb"])
    raw_lig_sdf = Path(task["raw_ligand_sdf"])
    expected_mol = task["expected_mol"]
    cx, cy, cz = task["box_center"]
    bs = task["box_size"]

    task_dir = NONAHAS_DOCK_DIR / prot / lig
    task_dir.mkdir(parents=True, exist_ok=True)
    in_lig_sdf = task_dir / "input_desalted.sdf"
    raw_pose = task_dir / "all_poses.sdf"
    best_pose = task_dir / "best_pose.sdf"
    pocket_pdb = task_dir / "receptor_pocket_8A.pdb"
    log_path = task_dir / "gnina.log"

    if not force_redock and best_pose.is_file() and pocket_pdb.is_file():
        try:
            # Verify topology & contact distance using the exact training validation logic!
            coords = ComplexTensorConverter._pose_coords_for_mol(str(best_pose), expected_mol)
            pose_m = next((m for m in Chem.SDMolSupplier(str(best_pose), removeHs=False, sanitize=True) if m), None)
            if pose_m is not None and coords.shape[0] > 0:
                return {
                    "Protein": prot,
                    "Ligand": lig,
                    "best_pose": str(best_pose),
                    "energy": _read_energy(pose_m),
                    "cached": True,
                }
        except Exception:
            pass

    _prepare_ligand_sdf_for_gnina(lig, raw_lig_sdf, in_lig_sdf)
    cmd = [
        "wsl.exe", "-d", "Ubuntu-22.04", "--", "/usr/local/bin/gnina",
        "-r", _wsl_path(rec_pdb),
        "-l", _wsl_path(in_lig_sdf),
        "-o", _wsl_path(raw_pose),
        "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
        "--size_x", f"{bs:.1f}", "--size_y", f"{bs:.1f}", "--size_z", f"{bs:.1f}",
        "--scoring", "vina", "--cnn_scoring", "none", "--pose_sort_order", "Energy",
        "--num_modes", "10", "--exhaustiveness", "8", "--cpu", str(cpu_per_job), "--seed", "20261114",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text("$ " + " ".join(cmd) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"GNINA failed ({proc.returncode}) for {prot}/{lig}: {log_path}")

    poses = [m for m in Chem.SDMolSupplier(str(raw_pose), removeHs=False, sanitize=True) if m is not None]
    if not poses:
        raise RuntimeError(f"GNINA produced 0 valid poses for {prot}/{lig}")

    # Pick lowest-energy pose that passes exact ComplexTensorConverter topology matching
    ranked = sorted(((_read_energy(m), m) for m in poses), key=lambda x: x[0])
    chosen = None
    chosen_e = None
    last_err = None
    for e, m in ranked:
        tmp_best = task_dir / "_cand.sdf"
        w = Chem.SDWriter(str(tmp_best))
        m.SetProp("Pose_source", "nonAHAS GNINA v1.3.2 docking; Vina score; exhaustiveness 8")
        m.SetProp("Selected_Vina_energy_kcal_mol", f"{e:.5f}")
        w.write(m)
        w.close()
        try:
            ComplexTensorConverter._pose_coords_for_mol(str(tmp_best), expected_mol)
            tmp_best.replace(best_pose)
            chosen = m
            chosen_e = float(e)
            break
        except Exception as exc:
            last_err = exc
            if tmp_best.exists():
                tmp_best.unlink()
    if chosen is None:
        raise RuntimeError(f"No GNINA pose matched topology for {prot}/{lig}: {last_err}")

    _crop_receptor_8a(rec_pdb, chosen, pocket_pdb)
    return {
        "Protein": prot,
        "Ligand": lig,
        "best_pose": str(best_pose),
        "energy": chosen_e,
        "cached": False,
    }


def _build_pair_graph_and_meta(
    prot: str,
    receptor_pdb: Path,
    pose_sdf: Path,
    seq: str,
    pos_map: dict[tuple[str, int, str], int],
) -> tuple[str, torch.Tensor, list[int]]:
    pose = next(m for m in Chem.SDMolSupplier(str(pose_sdf), removeHs=False, sanitize=True) if m is not None)
    conf = pose.GetConformer()
    lig_coords = np.array(
        [list(conf.GetAtomPosition(i)) for i, a in enumerate(pose.GetAtoms()) if a.GetAtomicNum() > 1],
        dtype=np.float32,
    )

    res_atoms: dict[tuple[str, int, str, str], list[tuple[str, np.ndarray]]] = {}
    res_order: list[tuple[str, int, str, str]] = []
    for line in receptor_pdb.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        ch = line[21]
        rseq = int(line[22:26])
        icode = line[26].strip()
        aa3 = line[17:20].strip()
        aname = line[12:16].strip()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
        rkey = (ch, rseq, icode, aa3)
        if rkey not in res_atoms:
            res_atoms[rkey] = []
            res_order.append(rkey)
        res_atoms[rkey].append((aname, xyz))

    nodes = []
    pocket_pos_0b: set[int] = set()
    for ch, rseq, icode, aa3 in res_order:
        if aa3 not in AA3_TO_IDX:
            continue
        atoms = res_atoms[(ch, rseq, icode, aa3)]
        ca_list = [c for an, c in atoms if an == "CA"]
        if not ca_list:
            continue
        coords = np.array([c for _, c in atoms], dtype=np.float32)
        dmin = float(np.linalg.norm(coords[:, None, :] - lig_coords[None, :, :], axis=-1).min())
        if dmin <= 8.0:
            in_pocket = 1 if dmin <= 5.0 else 0
            seq_pos_1b = pos_map[(ch, rseq, icode)]
            pocket_pos_0b.add(seq_pos_1b - 1)
            nodes.append((ch, rseq, AA3_TO_IDX[aa3], in_pocket, ca_list[0], seq_pos_1b))

    if not nodes:
        raise ValueError(f"Empty 8A pocket for {prot} with pose {pose_sdf}")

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
    for idx, (_, _, aa_idx, in_p, ca, seq_pos_1b) in enumerate(nodes):
        lines.append(f"{idx} {aa_idx} {in_p} {float(ca[0]):.6f} {float(ca[1]):.6f} {float(ca[2]):.6f}")
        meta[idx, 0] = float(seq_pos_1b - 1) / denom
        meta[idx, 1] = 0.0  # non-AHAS targets have no resistance mutation pairs
    lines.append("EDGES")
    for i, j, b, d in seq_edges + spat_edges:
        lines.append(f"{i} {j} {b} {d:.6f}")

    graph_txt = "\n".join(lines) + "\n"
    parsed = utils.parse_protein_graph(graph_txt)
    if len(parsed.nodes) != len(nodes):
        raise ValueError("Graph parse node count mismatch")
    return graph_txt, torch.from_numpy(meta), sorted(pocket_pos_0b)


def _compute_esm_per_res(model, tok, seq: str, window: int = 1000, overlap: int = 100) -> np.ndarray:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare_only", action="store_true", help="Only verify receptors, alignments, and box configs without docking.")
    ap.add_argument("--force_redock", action="store_true")
    ap.add_argument("--max_workers", type=int, default=5)
    ap.add_argument("--cpu_per_job", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    raw_df = pd.read_csv(NONAHAS_SOURCE_CSV, dtype=str, keep_default_na=False)
    nonahas = raw_df[raw_df["target_family"].isin(TARGET_FAMILIES_NONAHAS)].copy().reset_index(drop=True)
    if len(nonahas) != 507:
        raise ValueError(f"Expected 507 trainable non-AHAS exact rows, got {len(nonahas)}")
    if not (nonahas["p_activity_relation"].eq("=") & nonahas["label_kind"].eq("exact")).all():
        raise ValueError("Expected all 507 non-AHAS rows to be exact '=' measurements")

    # Verify zero overlap with AHAS val/test and independent35
    ahas_eval_seqs, ahas_eval_smiles, ahas_eval_ik14 = set(), set(), set()
    for p in [ASSETS / "independent35" / "independent35_geometry.csv"] + [
        ASSETS / "splits_cleaned" / f"seed_{s}" / f"{sp}_geometry.csv"
        for s in SEEDS
        for sp in ("val", "test")
    ]:
        edf = pd.read_csv(p, dtype=str, keep_default_na=False)
        ahas_eval_seqs.update(edf["protein_sequence"])
        for sm in edf["canonical_smiles"]:
            ahas_eval_smiles.add(sm)
            m = Chem.MolFromSmiles(sm)
            if m:
                ahas_eval_ik14.add(Chem.MolToInchiKey(m)[:14])
    if set(nonahas["protein_sequence"]) & ahas_eval_seqs:
        raise ValueError("Non-AHAS protein sequence overlaps AHAS val/test/ind35!")
    if set(nonahas["canonical_smiles"]) & ahas_eval_smiles:
        raise ValueError("Non-AHAS SMILES overlaps AHAS val/test/ind35!")
    nonahas_ik14 = {
        Chem.MolToInchiKey(Chem.MolFromSmiles(sm))[:14]
        for sm in nonahas["canonical_smiles"].unique()
    }
    if nonahas_ik14 & ahas_eval_ik14:
        raise ValueError("Non-AHAS InChIKey-14 overlaps AHAS val/test/ind35!")

    # Load and augment mol_dict (desalt ONLY multi-fragment non-AHAS salts so pose heavy atoms match)
    with (ASSETS / "herb_assets" / "herbicide_mol_dict.pkl").open("rb") as f:
        mol_dict = dict(pickle.load(f))

    desalted_ligands = []
    for lid in sorted(nonahas["Ligand"].unique()):
        m = mol_dict[lid]
        parent = _desalt_largest_fragment(m)
        if parent.GetNumHeavyAtoms() != m.GetNumHeavyAtoms():
            mol_dict[lid] = parent
            desalted_ligands.append(lid)
    out_mol_pkl = ASSETS / "herb_assets" / "herbicide_mol_dict_with_nonahas.pkl"
    with out_mol_pkl.open("wb") as f:
        pickle.dump(mol_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[mol_dict] Saved {out_mol_pkl} (desalted {len(desalted_ligands)} multi-fragment salts)")

    # Prepare 17 cleaned receptors & exact sequence alignments & boxes
    ref_df = pd.read_csv(REF_MANIFEST_CSV, dtype=str, keep_default_na=False)
    ref_by_prot = {r["Protein"]: r for _, r in ref_df.iterrows()}

    NONAHAS_REC_DIR.mkdir(parents=True, exist_ok=True)
    rec_info: dict[str, dict[str, Any]] = {}
    for prot, g in nonahas.groupby("Protein"):
        seq = str(g["protein_sequence"].iloc[0])
        policy = RECEPTOR_POLICY[prot]
        if prot == "HBPROT00042":
            src_rec = GECHIST_ROOT / "runs" / "herbicide_preparation" / "pdb" / "structures" / "1G6S.pdb"
            box_center = np.array([57.351, 9.836, 28.704], dtype=np.float64)
            ref_span = np.array([9.2, 7.5, 7.1], dtype=np.float64)
        else:
            rr = ref_by_prot[prot]
            src_rec = GECHIST_ROOT / (rr["actual_docking_receptor_path"] or rr["source_pdb"])
            pose_m = next(
                m for m in Chem.SDMolSupplier(str(GECHIST_ROOT / rr["reference_pose_sdf"]), removeHs=True, sanitize=True)
                if m is not None
            )
            pts = np.array(pose_m.GetConformer().GetPositions(), dtype=np.float64)
            box_center = pts.mean(axis=0)
            ref_span = pts.max(axis=0) - pts.min(axis=0)

        # Also measure max ligand diameter among this protein's query ligands
        max_lig_diam = 0.0
        for lid in g["Ligand"].unique():
            lm = next(m for m in Chem.SDMolSupplier(str(LIGAND_SDF_DIR / f"{lid}.sdf"), removeHs=True, sanitize=True) if m)
            lp = np.array(_desalt_largest_fragment(lm).GetConformer().GetPositions(), dtype=np.float64)
            diam = float(np.linalg.norm(lp.max(axis=0) - lp.min(axis=0)))
            max_lig_diam = max(max_lig_diam, diam)
        box_size = float(min(26.0, max(20.0, np.ceil(max(float(ref_span.max()), max_lig_diam) + 6.0))))

        clean_pdb = NONAHAS_REC_DIR / f"{prot}_clean.pdb"
        _clean_receptor_pdb(src_rec, clean_pdb, policy["keep_chains"], policy["keep_hets"])
        pos_map = _chain_pos_maps(clean_pdb, seq, prot)
        rec_info[prot] = {
            "seq": seq,
            "clean_pdb": clean_pdb,
            "pos_map": pos_map,
            "box_center": [float(x) for x in box_center],
            "box_size": box_size,
            "UniProt": str(g["UniProt"].iloc[0]),
        }
        print(
            f"[rec] {prot} ({rec_info[prot]['UniProt']} len={len(seq)}): "
            f"CA_mapped={len(pos_map)}, ctr={[round(x,2) for x in box_center]}, box={box_size}"
        )

    pairs_df = nonahas[["Protein", "Ligand"]].drop_duplicates().reset_index(drop=True)
    print(f"[plan] Ready {len(pairs_df)} unique (Protein, Ligand) tasks for {len(nonahas)} rows.")

    if args.prepare_only:
        print("[prepare_only] Receptor cleaning and alignment checks passed.")
        return

    # Build docking tasks
    tasks = []
    for _, pr in pairs_df.iterrows():
        prot = str(pr["Protein"])
        lig = str(pr["Ligand"])
        ri = rec_info[prot]
        tasks.append({
            "Protein": prot,
            "Ligand": lig,
            "receptor_pdb": str(ri["clean_pdb"]),
            "raw_ligand_sdf": str(LIGAND_SDF_DIR / f"{lig}.sdf"),
            "expected_mol": mol_dict[lig],
            "box_center": ri["box_center"],
            "box_size": ri["box_size"],
        })

    results: dict[tuple[str, str], dict[str, Any]] = {}
    t_dock = time.time()
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        fut_map = {ex.submit(_dock_one_pair, t, args.cpu_per_job, args.force_redock): t for t in tasks}
        done = 0
        for fut in as_completed(fut_map):
            res = fut.result()
            results[(res["Protein"], res["Ligand"])] = res
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(
                    f"[dock] {done}/{len(tasks)} completed ({time.time() - t_dock:.1f}s), "
                    f"last={res['Protein']}_{res['Ligand']} Vina={res['energy']:.2f} cached={res['cached']}"
                )

    # Build `.graph` and `protein_graph_node_meta` for all 331 pairs & collect union pocket positions per protein
    with (ASSETS / "pose_graph_dict_cleaned.pkl").open("rb") as f:
        gd_merged = dict(pickle.load(f))
    with (ASSETS / "protein_graph_node_meta_cleaned.pkl").open("rb") as f:
        nm_merged = dict(pickle.load(f))

    pocket_union_by_prot: dict[str, set[int]] = {prot: set() for prot in rec_info}
    for (prot, lig), res in sorted(results.items()):
        ri = rec_info[prot]
        gkey = f"{prot}_{lig}.graph"
        gtxt, meta_t, pk_pos = _build_pair_graph_and_meta(
            prot, ri["clean_pdb"], Path(res["best_pose"]), ri["seq"], ri["pos_map"]
        )
        gd_merged[gkey] = gtxt
        nm_merged[gkey] = meta_t
        pocket_union_by_prot[prot].update(pk_pos)

    out_gdict = ASSETS / "pose_graph_dict_with_nonahas.pkl"
    out_nmeta = ASSETS / "protein_graph_node_meta_with_nonahas.pkl"
    with out_gdict.open("wb") as f:
        pickle.dump(gd_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
    with out_nmeta.open("wb") as f:
        pickle.dump(nm_merged, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[graphs] Saved {len(gd_merged)} graphs ({out_gdict}) and {len(nm_merged)} node_meta ({out_nmeta})")

    # Build merged 2560d ESM-2 cache (existing 236 AHAS + 17 non-AHAS)
    orig_esm_dir = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"
    orig_emb_dict, orig_manifest = load_embedding_cache(str(orig_esm_dir), 2560, "protein")
    prot_map = load_protein_key_map(str(ASSETS / "herb_assets" / "protein_key_map.csv"))

    from transformers import AutoModel, AutoTokenizer
    esm_dir = ROOT / "esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(str(esm_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(esm_dir), local_files_only=True, dtype=torch.float16).cuda().eval()

    merged_vecs = {k: v.cpu().numpy() for k, v in orig_emb_dict.items()}
    new_keys = []
    for prot, ri in sorted(rec_info.items()):
        u = ri["UniProt"]
        k = prot_map[u]
        seq = ri["seq"]
        pk_idx = sorted(pocket_union_by_prot[prot])
        if not pk_idx:
            raise ValueError(f"Empty pocket union for ESM pooling: {prot}")
        per_res = _compute_esm_per_res(model, tok, seq)
        v_pk = per_res[pk_idx].mean(axis=0).astype(np.float32)
        v_2560 = np.concatenate([v_pk, np.zeros(1280, dtype=np.float32)], axis=0)
        merged_vecs[k] = v_2560
        new_keys.append(k)
        print(f"[esm] {prot} ({u}, key={k[:10]}..): seq_len={len(seq)}, union_pocket_res={len(pk_idx)}")

    del model
    torch.cuda.empty_cache()

    all_keys = sorted(merged_vecs.keys())
    all_tensor = torch.from_numpy(np.stack([merged_vecs[k] for k in all_keys], axis=0))
    out_esm_dir = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560_with_nonahas"
    meta_out = dict(orig_manifest)
    meta_out.pop("manifest_sha256", None)
    meta_out.update({
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "long_input_strategy": "full_sequence_if_le_1022_else_overlap_window_avg(W=1000,OV=100)",
        "script_version": "p2c_nonahas_esm_cache_v1",
        "n_items": len(all_keys),
        "n_ahas": len(orig_emb_dict),
        "n_nonahas_added": len(new_keys),
    })
    _write_compatible_cache(out_esm_dir, all_keys, all_tensor, meta_out)
    chk_emb, _ = load_embedding_cache(str(out_esm_dir), 2560, "protein")
    print(f"[esm] Verified merged 2560d cache: {len(chk_emb)} keys -> {out_esm_dir}")

    # Align non-AHAS dataframe columns for merged splits & save across all 5 seeds
    ref_train_cols = list(
        pd.read_csv(ASSETS / "splits_cleaned" / "seed_20261112" / "train_geometry.csv", nrows=1).columns
    )
    extra_cols = [c for c in ["ligand_pose_sdf", "pKi_relation", "pKi_value_or_bound", "target_family"] if c not in ref_train_cols]
    out_cols = ref_train_cols + extra_cols

    nonahas_ready = nonahas.copy()
    nonahas_ready["pKi_relation"] = "="
    nonahas_ready["pKi_value_or_bound"] = nonahas_ready["Affinity"].astype(str)
    nonahas_ready["ligand_pose_sdf"] = [
        results[(str(r["Protein"]), str(r["Ligand"]))]["best_pose"]
        for _, r in nonahas_ready.iterrows()
    ]
    nonahas_ready["split"] = "train"
    # Backfill missing columns cleanly with ""
    for col in out_cols:
        if col not in nonahas_ready.columns:
            nonahas_ready[col] = ""
    nonahas_ready = nonahas_ready[out_cols]

    for seed in SEEDS:
        sdir = OUT_SPLITS_DIR / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        for src_root, out_name in [
            (ASSETS / "splits", "train_orig_plus_nonahas.csv"),
            (ASSETS / "splits_cleaned", "train_cleaned_plus_nonahas.csv"),
        ]:
            tr_df = pd.read_csv(src_root / f"seed_{seed}" / "train_geometry.csv", dtype=str, keep_default_na=False)
            for col in out_cols:
                if col not in tr_df.columns:
                    tr_df[col] = ""
            merged_tr = pd.concat([tr_df[out_cols], nonahas_ready], ignore_index=True)
            merged_tr.to_csv(sdir / out_name, index=False)

    audit_summary = {
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "nonahas_rows_added": int(len(nonahas_ready)),
        "nonahas_unique_pairs": int(len(pairs_df)),
        "nonahas_proteins": int(len(rec_info)),
        "desalted_ligands": desalted_ligands,
        "affinity_mean": float(nonahas_ready["Affinity"].astype(float).mean()),
        "affinity_min": float(nonahas_ready["Affinity"].astype(float).min()),
        "affinity_max": float(nonahas_ready["Affinity"].astype(float).max()),
        "target_family_counts": nonahas["target_family"].value_counts().to_dict(),
        "total_graphs": int(len(gd_merged)),
        "total_esm_keys": int(len(chk_emb)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_SPLITS_DIR / "p2c_nonahas_summary.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] P2c non-AHAS preparation finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
