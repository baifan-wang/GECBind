#!/usr/bin/env python
"""Strict Zero-Leakage Cross-Species AHAS Blind Evaluation for Frozen GECBind Models.

Builds 3D pocket graphs, 70D node metadata, ESM-2 (1280D/2560D) and ChemBERTa-2 (768D)
caches for the cross-kingdom AHAS targetome validation panel (Level-1 enzymatic n=122
and Level-2 in vivo n=56), then runs frozen 5-seed inference without any fine-tuning
or hyperparameter selection.

All primary metrics strictly exclude the 6 species/accessions present in the internal
AHAS 2,402 training pool (P0DP90/P00892_5WJ1, P17597, P00893, P08142, P36620, P37251).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata, spearmanr, ttest_rel
from transformers import AutoModel, AutoTokenizer, RobertaModel


def roc_auc_score(y_true, y_score) -> float:
    """Exact tie-aware Mann-Whitney AUROC without sklearn dependency."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    u = float(ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0)
    return u / float(n_pos * n_neg)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "assets" / "targetome_65x27" / "source_data"
ASSETS_AHAS = ROOT / "assets" / "ahas_2448"
OUT_ASSETS = ROOT / "assets" / "cross_species_blind"
OUT_RUNS = ROOT / "runs" / "cross_species_blind"
PYTHON = Path(sys.executable)
TRAIN_PY = ROOT / "train.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_dataset import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EMBEDDING_INDEX_SCHEMA_VERSION,
    EMBEDDING_SHARD_SCHEMA_VERSION,
    load_embedding_cache,
)
from scripts.probe_esm_representations import collect_family_pocket_positions

SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

# Species/accessions present in internal AHAS 2,402 training set (must be excluded for blind metrics)
TRAIN_AHAS_ACCS = {"P0DP90", "P00892_5WJ1", "P17597", "P00893", "P08142", "P36620", "P37251"}
# Species/accessions present in IC50 10,328 AHAS subset
TRAIN_IC50_ACCS = {"P17597", "J7HAW4", "P09114", "C0L093", "Q8S3J0", "Q41769", "Q41768", "P07342", "A7XBP7"}

AMINO_ACIDS = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL",
]
AA_INDEX = {name: i + 1 for i, name in enumerate(AMINO_ACIDS)}
RES3_MAP = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "CYX": "CYS", "ASH": "ASP", "GLH": "GLU"}
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
FLOAT_RE = re.compile(r"-?\d+\.\d+")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def parse_pqr_atoms(pqr_path: Path):
    """Parse heavy protein atoms from PQR (handles touching negative coords & merged chain+resseq)."""
    residues = defaultdict(lambda: {"resname": None, "chain": None, "resseq": None, "coords": [], "ca": None})
    order = []
    for ln in pqr_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
            continue
        parts = ln.split()
        if len(parts) < 8:
            continue
        atom_name = parts[2]
        if atom_name.startswith("H") or (len(atom_name) > 1 and atom_name[0].isdigit() and atom_name[1] == "H"):
            continue
        raw_res = parts[3].upper()
        resname = RES3_MAP.get(raw_res, raw_res)
        if resname not in AA_INDEX:
            continue  # exclude cofactors FAD, TP9, MG, HOH
        tok4 = parts[4]
        if len(tok4) == 1 and tok4.isalpha():
            ch, rnum = tok4, int(parts[5])
        elif tok4[0].isalpha() and tok4[1:].isdigit():
            ch, rnum = tok4[0], int(tok4[1:])
        else:
            ch, rnum = "A", int(tok4)
        floats = FLOAT_RE.findall(ln[26:])
        if len(floats) < 5:
            floats = FLOAT_RE.findall(ln)
        x, y, z = float(floats[-5]), float(floats[-4]), float(floats[-3])
        rkey = (ch, rnum)
        if rkey not in residues:
            order.append(rkey)
            residues[rkey]["resname"] = resname
            residues[rkey]["chain"] = ch
            residues[rkey]["resseq"] = rnum
        coord = np.array([x, y, z], dtype=np.float64)
        residues[rkey]["coords"].append(coord)
        if atom_name == "CA":
            residues[rkey]["ca"] = coord
    out = []
    for rk in order:
        item = residues[rk]
        if item["ca"] is not None:
            item["coords"] = np.asarray(item["coords"], dtype=np.float64)
            out.append(item)
    return out


def _mol2_atom_to_element(atom_name: str, sybyl_or_gaff: str) -> str:
    """Resolve chemical element from Tripos/GAFF2 atom name and atom type."""
    gt = sybyl_or_gaff.lower().split(".")[0]
    if gt in ("cl",):
        return "Cl"
    if gt in ("br",):
        return "Br"
    if gt in ("si",):
        return "Si"
    an = re.sub(r"[^A-Za-z]", "", atom_name)
    an_l = an.lower()
    for two in ("cl", "br", "si"):
        if an_l.startswith(two):
            return two.capitalize()
    if an:
        return an[0].upper()
    return gt[0].upper()


def parse_mol2_heavy(mol2_path: Path):
    """Read heavy atom (element, xyz) and bonds from Tripos/GAFF2 MOL2."""
    atoms = []
    bonds = []
    sec = None
    for line in mol2_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("@<TRIPOS>"):
            sec = s
            continue
        if not s:
            continue
        if sec == "@<TRIPOS>ATOM":
            p = s.split()
            aid = int(p[0])
            x, y, z = float(p[2]), float(p[3]), float(p[4])
            elem = _mol2_atom_to_element(p[1], p[5])
            atoms.append((aid, elem, np.array([x, y, z], dtype=np.float64)))
        elif sec == "@<TRIPOS>BOND":
            p = s.split()
            bonds.append((int(p[1]), int(p[2]), p[3]))
    return atoms, bonds


def build_canonical_sdf_from_mol2(mol2_path: Path, canonical_smiles: str, out_sdf: Path):
    """Transfer 3D heavy-atom coordinates from AM1-BCC MOL2 onto canonical neutral RDKit topology."""
    canon_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    assert canon_mol is not None, f"Invalid SMILES: {canonical_smiles}"

    # Build pure heavy-atom connectivity graph from mol2 text (immune to GAFF2 types & formal charges)
    atoms, bonds = parse_mol2_heavy(mol2_path)
    rw = Chem.RWMol()
    aid_to_idx = {}
    coords = []
    for aid, elem, xyz in atoms:
        if elem.upper() == "H":
            continue
        e_clean = elem[0].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
        idx = rw.AddAtom(Chem.Atom(e_clean))
        aid_to_idx[aid] = idx
        coords.append(xyz)
    for a1, a2, _ in bonds:
        if a1 in aid_to_idx and a2 in aid_to_idx:
            rw.AddBond(aid_to_idx[a1], aid_to_idx[a2], Chem.BondType.SINGLE)
    m2_skel = rw.GetMol()

    # Build matching single-bond skeleton of canonical neutral mol
    rw_c = Chem.RWMol()
    for atom in canon_mol.GetAtoms():
        rw_c.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in canon_mol.GetBonds():
        rw_c.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    c_skel = rw_c.GetMol()

    assert m2_skel.GetNumAtoms() == c_skel.GetNumAtoms(), (
        f"Heavy atom count mismatch for {mol2_path.name}: mol2={m2_skel.GetNumAtoms()} vs smi={c_skel.GetNumAtoms()}"
    )
    match = m2_skel.GetSubstructMatch(c_skel)
    assert len(match) == c_skel.GetNumAtoms(), f"Skeleton match failed for {mol2_path}"

    conf = Chem.Conformer(canon_mol.GetNumAtoms())
    for c_idx, m2_idx in enumerate(match):
        x, y, z = coords[m2_idx]
        conf.SetAtomPosition(c_idx, (float(x), float(y), float(z)))
    canon_mol.RemoveAllConformers()
    canon_mol.AddConformer(conf, assignId=True)

    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(out_sdf))
    w.write(canon_mol)
    w.close()

    # Strictly verify with the exact parser used by ComplexTensorConverter
    recs = list(Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=True, strictParsing=True))
    assert len(recs) == 1 and recs[0] is not None
    pose_heavy = Chem.RemoveAllHs(Chem.Mol(recs[0]))
    exp_heavy = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    stereo = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in exp_heavy.GetAtoms()) or any(
        b.GetStereo() != Chem.BondStereo.STEREONONE for b in exp_heavy.GetBonds()
    )
    am = pose_heavy.GetSubstructMatch(exp_heavy, useChirality=stereo)
    assert len(am) == exp_heavy.GetNumAtoms(), f"Verification failed on {out_sdf}"
    return out_sdf


def verify_or_rewrite_sdf(src_sdf: Path, canonical_smiles: str, out_sdf: Path) -> Path:
    """Copy or normalize SDF so it passes strict RDKit topology/chirality match against canonical_smiles."""
    exp_heavy = Chem.RemoveAllHs(Chem.MolFromSmiles(canonical_smiles))
    stereo = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in exp_heavy.GetAtoms()) or any(
        b.GetStereo() != Chem.BondStereo.STEREONONE for b in exp_heavy.GetBonds()
    )
    recs = list(Chem.SDMolSupplier(str(src_sdf), removeHs=False, sanitize=True, strictParsing=True))
    if len(recs) == 1 and recs[0] is not None:
        ph = Chem.RemoveAllHs(Chem.Mol(recs[0]))
        if ph.GetNumAtoms() == exp_heavy.GetNumAtoms() and ph.GetNumBonds() == exp_heavy.GetNumBonds():
            am = ph.GetSubstructMatch(exp_heavy, useChirality=stereo)
            if len(am) == exp_heavy.GetNumAtoms():
                out_sdf.parent.mkdir(parents=True, exist_ok=True)
                w = Chem.SDWriter(str(out_sdf))
                w.write(recs[0])
                w.close()
                return out_sdf
    # Fallback: transfer coordinates by skeleton match
    pose = Chem.RemoveAllHs(recs[0])
    rw_p = Chem.RWMol()
    for a in pose.GetAtoms():
        rw_p.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in pose.GetBonds():
        rw_p.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    rw_c = Chem.RWMol()
    for a in exp_heavy.GetAtoms():
        rw_c.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in exp_heavy.GetBonds():
        rw_c.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    match = rw_p.GetMol().GetSubstructMatch(rw_c.GetMol())
    assert len(match) == exp_heavy.GetNumAtoms(), f"Fallback SDF match failed for {src_sdf}"
    pos = pose.GetConformer().GetPositions()
    conf = Chem.Conformer(exp_heavy.GetNumAtoms())
    for ci, pi in enumerate(match):
        conf.SetAtomPosition(ci, (float(pos[pi][0]), float(pos[pi][1]), float(pos[pi][2])))
    exp_heavy.RemoveAllConformers()
    exp_heavy.AddConformer(conf, assignId=True)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(out_sdf))
    w.write(exp_heavy)
    w.close()
    return out_sdf


def batch_align_at_to_seqs(at_seq: str, seq_dict: dict[str, str]) -> dict[str, dict[int, int]]:
    """Use Bio.Align (BLOSUM62 global) via system Python if Bio is absent in pytorch290."""
    try:
        from Bio import Align
        al = Align.PairwiseAligner()
        al.mode = "global"
        al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
        al.open_gap_score = -10.0
        al.extend_gap_score = -0.5
        out = {}
        for k, tgt_seq in seq_dict.items():
            aln = al.align(at_seq, tgt_seq)[0]
            mp = {}
            for (a0, a1), (t0, t1) in zip(*aln.aligned):
                for d in range(a1 - a0):
                    mp[a0 + d + 1] = t0 + d + 1
            out[k] = mp
        return out
    except ImportError:
        payload = json.dumps({"at_seq": at_seq, "seqs": seq_dict})
        helper = (
            "import sys, json; from Bio import Align\n"
            "d = json.loads(sys.stdin.read())\n"
            "al = Align.PairwiseAligner(); al.mode = 'global'\n"
            "al.substitution_matrix = Align.substitution_matrices.load('BLOSUM62')\n"
            "al.open_gap_score = -10.0; al.extend_gap_score = -0.5\n"
            "res = {}\n"
            "for k, s in d['seqs'].items():\n"
            "    aln = al.align(d['at_seq'], s)[0]\n"
            "    mp = {}\n"
            "    for (a0, a1), (t0, t1) in zip(*aln.aligned):\n"
            "        for x in range(int(a1 - a0)): mp[int(a0) + x + 1] = int(t0) + x + 1\n"
            "    res[k] = mp\n"
            "sys.stdout.write(json.dumps(res))\n"
        )
        raw = subprocess.check_output([r"D:\anaconda3\python.exe", "-c", helper], input=payload, text=True)
        parsed = json.loads(raw)
        return {k: {int(a): int(b) for a, b in mp.items()} for k, mp in parsed.items()}


def write_compatible_cache(out_dir: Path, keys: list[str], tensor: torch.Tensor, meta: dict):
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
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def build_all_blind_assets():
    print("[Step 1] Building cross-species blind assets...", flush=True)
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(DATA_ROOT / "manifests" / "targetome_panel_65.csv")
    # Consistent with stage8 curation: fix partial 5'-CDS E. heterophylla S653N receptor mapping
    panel.loc[panel["target_id"] == "TGT_WR8", "pocket_receptor_id"] = "PKT_15_M572V_S653N"
    panel.loc[panel["target_id"] == "TGT_WR8", "pocket_6A_muts_vs_At"] = "M572V;S653N"

    seqs_df = pd.read_csv(DATA_ROOT / "manifests" / "targetome_uniprot_sequences.csv")
    herbs_df = pd.read_csv(DATA_ROOT / "manifests" / "herbicide_catalog_27.csv")
    v1 = pd.read_csv(DATA_ROOT / "validation" / "validation_level1_enzymatic.csv")
    v2 = pd.read_csv(DATA_ROOT / "validation" / "validation_level2_invivo.csv")

    seq_map = dict(zip(seqs_df["accession"], seqs_df["sequence"]))
    at_seq = seq_map["P17597"]

    # 1. Resolve all 27 herbicide 3D poses into clean single-record SDFs
    ahas_pm = pd.read_csv(ASSETS_AHAS / "pose_manifest_2448_final.csv")
    ahas_smi_map = ahas_pm.drop_duplicates("Ligand").set_index("Ligand")["canonical_smiles"].to_dict()
    at_wt_sdf = ahas_pm[ahas_pm["Protein"].str.contains("at.*WT|atAHAS_WT", case=False, na=False)].drop_duplicates("Ligand").set_index("Ligand")["ligand_pose_sdf"].to_dict()
    ec_wt_sdf = ahas_pm[ahas_pm["Protein"].str.contains("ec.*WT|ecAHASII_WT", case=False, na=False)].drop_duplicates("Ligand").set_index("Ligand")["ligand_pose_sdf"].to_dict()
    am1_root = DATA_ROOT / "structures" / "ligands_am1bcc"
    am1_map = {p.name.lower().replace("-", "").replace("_", ""): p / "ligand_am1bcc.mol2" for p in am1_root.iterdir() if p.is_dir()}

    sdf_dir = OUT_ASSETS / "ligand_sdfs"
    lig_sdf_map = {}
    lig_smiles_map = {}
    mol_dict = {}
    for _, row in herbs_df.iterrows():
        hid = str(row["herbicide_id"]).strip()
        name = str(row["name_en"]).strip()
        # Prefer verified training-set canonical SMILES when present (fixes pyrimidine ring in Bensulfuron-methyl)
        smi = str(ahas_smi_map.get(hid, row["canonical_smiles"])).strip()
        canon_mol = Chem.MolFromSmiles(smi)
        assert canon_mol is not None, f"Invalid SMILES for {hid}"
        smi_rdkit = Chem.MolToSmiles(canon_mol, canonical=True, isomericSmiles=True)
        lig_smiles_map[hid] = smi_rdkit
        mol_dict[hid] = canon_mol
        mol_dict[smi_rdkit] = canon_mol

        out_sdf = sdf_dir / f"{hid}.sdf"
        k = name.lower().replace("-", "").replace("_", "")
        p_m2 = am1_map.get(k)
        if p_m2 is None:
            for mk, mv in am1_map.items():
                if mk.startswith(k[:8]) or k.startswith(mk[:8]):
                    p_m2 = mv
                    break

        if hid in at_wt_sdf and Path(at_wt_sdf[hid]).is_file():
            verify_or_rewrite_sdf(Path(at_wt_sdf[hid]), smi_rdkit, out_sdf)
        elif hid in ec_wt_sdf and Path(ec_wt_sdf[hid]).is_file():
            verify_or_rewrite_sdf(Path(ec_wt_sdf[hid]), smi_rdkit, out_sdf)
        elif p_m2 is not None and p_m2.is_file():
            build_canonical_sdf_from_mol2(p_m2, smi_rdkit, out_sdf)
        else:
            raise FileNotFoundError(f"No 3D pose found for herbicide {hid} ({name})")
        lig_sdf_map[hid] = str(out_sdf)
    print(f"  Verified 27/27 herbicide 3D SDFs in {sdf_dir}", flush=True)

    # 2. Construct target sequences (WT + mutated) and exact At-aligned residue mappings
    used_tids = sorted(set(v1["target_id"]) | set(v2["target_id"]))
    sub_panel = panel[panel["target_id"].isin(used_tids)].copy().reset_index(drop=True)

    # Recover exact P17597 8A family pocket positions from training pipeline (all 2448 proteins)
    dfs_all = [
        pd.read_csv(ASSETS_AHAS / "splits" / "seed_20261112" / f"{s}_geometry.csv")
        for s in ("train", "val", "test")
    ] + [pd.read_csv(ASSETS_AHAS / "independent35" / "independent35_geometry.csv")]
    extra106_csv = ASSETS_AHAS / "independent_extra106" / "independent_extra106_geometry.csv"
    if extra106_csv.is_file():
        dfs_all.append(pd.read_csv(extra106_csv))
    p_df = pd.concat(dfs_all, ignore_index=True)[["Protein", "target_uniprot", "protein_sequence"]].drop_duplicates("Protein")
    # Also ensure any remaining protein in pose_manifest_2448_final is covered
    pm_extra = ahas_pm[["Protein", "target_accession", "protein_sequence"]].drop_duplicates("Protein").rename(
        columns={"target_accession": "target_uniprot"}
    )
    p_df = pd.concat([p_df, pm_extra], ignore_index=True).drop_duplicates("Protein", keep="first")
    fam_pocket, _ = collect_family_pocket_positions(
        str(ASSETS_AHAS),
        dict(zip(p_df["Protein"], p_df["protein_sequence"])),
        dict(zip(p_df["Protein"], p_df["target_uniprot"])),
    )
    at_pocket_0b = fam_pocket["P17597"]
    print(f"  At P17597 training 8A family pocket positions: {len(at_pocket_0b)} residues", flush=True)

    wt_seq_by_tid = {}
    partial_by_tid = {}
    for _, r in sub_panel.iterrows():
        tid = str(r["target_id"])
        acc = str(r["accession"])
        wt_seq_raw = str(seq_map[acc]).strip()
        if tid == "TGT_WR8" and len(wt_seq_raw) == 479:
            wt_seq_by_tid[tid] = wt_seq_raw + at_seq[607:]
            partial_by_tid[tid] = True
        else:
            wt_seq_by_tid[tid] = wt_seq_raw
            partial_by_tid[tid] = False
    at2t_all = batch_align_at_to_seqs(at_seq, wt_seq_by_tid)

    target_info = {}
    for _, r in sub_panel.iterrows():
        tid = str(r["target_id"])
        acc = str(r["accession"])
        wt_seq = wt_seq_by_tid[tid]
        is_partial = partial_by_tid[tid]
        at2t = at2t_all[tid]
        extra = "" if pd.isna(r["extra_mutations"]) else str(r["extra_mutations"]).strip()
        mut_seq_list = list(wt_seq)
        mut_pos_0b = []
        mut_at_pos_1b = set()
        if extra:
            for tok in re.split(r"[;+,\s]+", extra):
                tok = tok.strip()
                if not tok:
                    continue
                m = re.match(r"^([A-Z])(\d+)([A-Z])$", tok)
                assert m is not None, f"Bad mutation token {tok} for {tid}"
                wt_aa, pos_at, mut_aa = m.group(1), int(m.group(2)), m.group(3)
                pos_t = at2t.get(pos_at)
                assert pos_t is not None, f"Unmapped mutation {tok} for {tid}"
                assert wt_seq[pos_t - 1] == wt_aa, (
                    f"WT residue mismatch for {tid} {tok}: expected {wt_aa}, got {wt_seq[pos_t - 1]} at {pos_t}"
                )
                mut_seq_list[pos_t - 1] = mut_aa
                mut_pos_0b.append(pos_t - 1)
                mut_at_pos_1b.add(pos_at)

        mut_seq = "".join(mut_seq_list)
        # Map At 8A family pocket positions -> target 0-based indices
        tgt_pocket_0b = sorted({at2t[p0 + 1] - 1 for p0 in at_pocket_0b if (p0 + 1) in at2t} | set(mut_pos_0b))
        target_info[tid] = {
            "target_id": tid,
            "accession": acc,
            "organism": str(r["organism"]),
            "tier": str(r["tier"]),
            "pocket_receptor_id": str(r["pocket_receptor_id"]),
            "wt_seq": wt_seq,
            "seq": mut_seq,
            "seq_sha": sha256_str(mut_seq),
            "at2t": at2t,
            "mut_pos_0b": sorted(mut_pos_0b),
            "mut_at_pos_1b": mut_at_pos_1b,
            "pocket_0b": tgt_pocket_0b,
            "is_partial_cds": is_partial,
        }
    print(f"  Validated sequences & mutation alignments for {len(target_info)} targets.", flush=True)

    # 3. Build unified pair table for Level-1 (122) + Level-2 (56)
    v1_pairs = v1[["target_id", "herbicide_id", "pActivity_exp", "is_censored"]].copy()
    v1_pairs["source_level"] = "level1"
    v2_pairs = v2[["target_id", "herbicide_id"]].copy()
    v2_pairs["pActivity_exp"] = 6.0  # dummy placeholder for predict-only Level-2 rows
    v2_pairs["is_censored"] = 0
    v2_pairs["source_level"] = "level2"

    all_pairs = pd.concat([v1_pairs, v2_pairs], ignore_index=True).drop_duplicates(
        subset=["target_id", "herbicide_id"], keep="first"
    ).reset_index(drop=True)

    # 4. Build 3D pose_graph_dict + 70D protein_node_meta for every unique (target_id, herbicide_id)
    rec_dir = DATA_ROOT / "structures" / "receptors_holo_mg"
    rec_cache = {}
    graph_dict = {}
    node_meta_dict = {}
    rows_for_csv = []

    for _, row in all_pairs.iterrows():
        tid = str(row["target_id"])
        hid = str(row["herbicide_id"])
        tinfo = target_info[tid]
        rid = tinfo["pocket_receptor_id"]
        if rid not in rec_cache:
            pqr_path = rec_dir / rid / "receptor_with_cofactors_mg.pqr"
            assert pqr_path.is_file(), f"Missing PQR: {pqr_path}"
            rec_cache[rid] = parse_pqr_atoms(pqr_path)
        residues = rec_cache[rid]

        sdf_path = Path(lig_sdf_map[hid])
        pose = Chem.RemoveAllHs(list(Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True, strictParsing=True))[0])
        pose_coords = np.asarray(pose.GetConformer().GetPositions(), dtype=np.float64)

        nodes = []
        meta_rows = []
        seq_len = len(tinfo["seq"])
        denom = float(max(seq_len - 1, 1))
        for res in residues:
            dmin = float(cdist(res["coords"], pose_coords).min())
            if dmin <= 8.0:
                in_p = int(dmin <= 5.0)
                rnum = res["resseq"]
                # PKT_* dimeric numbering: chain A 1..581, chain B 582..1162 -> At 1-based = (1..581) + 86
                at_pos_1b = (rnum if rnum <= 581 else rnum - 581) + 86
                t_pos_1b = tinfo["at2t"].get(at_pos_1b)
                if t_pos_1b is not None:
                    norm_pos = float(t_pos_1b - 1) / denom
                else:
                    norm_pos = float(at_pos_1b - 1) / float(len(at_seq) - 1)
                is_mut = 1.0 if at_pos_1b in tinfo["mut_at_pos_1b"] else 0.0
                nodes.append({
                    "id": len(nodes),
                    "type": AA_INDEX[res["resname"]],
                    "in_pocket": in_p,
                    "chain": res["chain"],
                    "resseq": rnum,
                    "coord": res["ca"],
                })
                meta_rows.append([norm_pos, is_mut])

        assert len(nodes) > 0, f"Empty 8A pocket for {tid} + {hid}"
        coords = np.asarray([n["coord"] for n in nodes], dtype=np.float64)
        ca_dist = cdist(coords, coords)
        edges = []
        bonded = set()
        for i in range(len(nodes) - 1):
            l_n, r_n = nodes[i], nodes[i + 1]
            if l_n["chain"] == r_n["chain"] and r_n["resseq"] == l_n["resseq"] + 1 and ca_dist[i, i + 1] < 4.5:
                edges.append((i, i + 1, 1, float(ca_dist[i, i + 1])))
                bonded.add((i, i + 1))
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if ca_dist[i, j] < 10.0 and (i, j) not in bonded:
                    edges.append((i, j, 0, float(ca_dist[i, j])))

        lines = ["NODES"] + [
            f"{n['id']} {n['type']} {n['in_pocket']} {n['coord'][0]:.6f} {n['coord'][1]:.6f} {n['coord'][2]:.6f}"
            for n in nodes
        ] + ["EDGES"] + [f"{i} {j} {b} {d:.6f}" for i, j, b, d in edges]

        gkey = f"{tid}_{hid}.graph"
        graph_dict[gkey] = "\n".join(lines) + "\n"
        node_meta_dict[gkey] = torch.tensor(meta_rows, dtype=torch.float32)

        rows_for_csv.append({
            "Protein": tid,
            "UniProt": tid,
            "Ligand": hid,
            "canonical_smiles": lig_smiles_map[hid],
            "smiles": lig_smiles_map[hid],
            "Affinity": float(row["pActivity_exp"]),
            "ligand_pose_sdf": lig_sdf_map[hid],
            "is_censored": int(row["is_censored"]),
            "target_id": tid,
            "herbicide_id": hid,
        })

    # Save graph dict, node meta, mol dict, key maps, and dataset CSV
    with (OUT_ASSETS / "pose_graph_dict.pkl").open("wb") as f:
        pickle.dump(graph_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUT_ASSETS / "protein_graph_node_meta.pkl").open("wb") as f:
        pickle.dump(node_meta_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUT_ASSETS / "mol_dict.pkl").open("wb") as f:
        pickle.dump(mol_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    pkm_rows = [
        {"Protein": tid, "UniProt": tid, "target_uniprot": t["accession"], "full_sequence_sha256": t["seq_sha"]}
        for tid, t in target_info.items()
    ]
    pd.DataFrame(pkm_rows).to_csv(OUT_ASSETS / "protein_key_map.csv", index=False)

    lkm_rows = [
        {"Ligand": hid, "cache_key": sha256_str(smi), "canonical_smiles": smi}
        for hid, smi in lig_smiles_map.items()
    ]
    pd.DataFrame(lkm_rows).to_csv(OUT_ASSETS / "ligand_key_map.csv", index=False)

    eval_csv = OUT_ASSETS / "blind_all_pairs.csv"
    pd.DataFrame(rows_for_csv).to_csv(eval_csv, index=False)
    print(f"  Built {len(graph_dict)} 3D pocket graphs & node meta -> {eval_csv}", flush=True)

    # 5. Compute ESM-2 (1280D pocket + 2560D pocket+delta) and ChemBERTa-2 (768D) embeddings on GPU
    t0 = time.time()
    esm_dir = str(ROOT / "esm2_t33_650M_UR50D")
    tok_e = AutoTokenizer.from_pretrained(esm_dir, local_files_only=True)
    mod_e = AutoModel.from_pretrained(esm_dir, local_files_only=True, dtype=torch.float16).cuda().eval()

    unique_seq_items = []
    seen_sha = set()
    for tid, t in target_info.items():
        if t["seq_sha"] not in seen_sha:
            seen_sha.add(t["seq_sha"])
            unique_seq_items.append((t["seq_sha"], tid, t))

    per_res = {}
    with torch.no_grad():
        for i in range(0, len(unique_seq_items), 8):
            chunk = unique_seq_items[i : i + 8]
            enc = tok_e([x[2]["seq"] for x in chunk], return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.cuda() for k, v in enc.items()}
            out = mod_e(**enc).last_hidden_state.float().cpu().numpy()
            for j, (sha, _, t) in enumerate(chunk):
                L = len(t["seq"])
                per_res[sha] = out[j, 1 : L + 1]

        # Clustered additive +-20aa WT delta (exact match to build_ahas_esm_caches.py)
        delta_map = {}
        for sha, _, t in unique_seq_items:
            pos_list = t["mut_pos_0b"]
            if not pos_list:
                delta_map[sha] = np.zeros(1280, dtype=np.float32)
                continue
            seq = t["seq"]
            wt = t["wt_seq"]
            clusters = []
            for p in pos_list:
                if not clusters or p - clusters[-1][1] > 25:
                    clusters.append([p, p])
                else:
                    clusters[-1][1] = p
            acc = np.zeros(1280, dtype=np.float32)
            for c_lo, c_hi in clusters:
                lo, hi = max(0, c_lo - 20), min(len(seq), c_hi + 21)
                sub_s = [seq[lo:hi], wt[lo:hi]]
                enc = tok_e(sub_s, return_tensors="pt", padding=True)
                enc = {k: v.cuda() for k, v in enc.items()}
                out = mod_e(**enc).last_hidden_state.float()
                vm = out[0, 1 : 1 + len(sub_s[0])].mean(dim=0).cpu().numpy()
                vw = out[1, 1 : 1 + len(sub_s[1])].mean(dim=0).cpu().numpy()
                acc = acc + (vm - vw)
            delta_map[sha] = acc
    del mod_e
    torch.cuda.empty_cache()

    p_keys, p_1280, p_2560 = [], [], []
    for sha, _, t in unique_seq_items:
        v_pk = per_res[sha][t["pocket_0b"]].mean(axis=0).astype(np.float32)
        v_dl = delta_map[sha].astype(np.float32)
        p_keys.append(sha)
        p_1280.append(v_pk)
        p_2560.append(np.concatenate([v_pk, v_dl], axis=0))

    with (ASSETS_AHAS / "embedding_cache" / "proteins_pocket_delta20_2560" / "manifest.json").open("r", encoding="utf-8") as f:
        ref_esm_manifest = json.load(f)
    with (ASSETS_AHAS / "embedding_cache" / "ligands" / "manifest.json").open("r", encoding="utf-8") as f:
        ref_cb_manifest = json.load(f)

    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    esm_meta = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "exclude_bos_eos": True,
        "generated_at": now,
        "lm": "esm",
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": ref_esm_manifest.get("model_revision"),
        "model_config_sha256": ref_esm_manifest.get("model_config_sha256"),
        "tokenizer_revision": ref_esm_manifest.get("tokenizer_revision"),
        "n_items": len(p_keys),
    }
    write_compatible_cache(
        OUT_ASSETS / "embedding_cache" / "proteins_pocket_pool_1280",
        p_keys, torch.from_numpy(np.stack(p_1280)), {**esm_meta, "embedding_dim": 1280},
    )
    write_compatible_cache(
        OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560",
        p_keys, torch.from_numpy(np.stack(p_2560)), {**esm_meta, "embedding_dim": 2560},
    )

    # ChemBERTa-2 embeddings
    cb_dir = str(ROOT / "ChemBERTa-100M-MLM")
    tok_c = AutoTokenizer.from_pretrained(cb_dir, local_files_only=True)
    mod_c = RobertaModel.from_pretrained(cb_dir, local_files_only=True).cuda().eval()
    l_keys, l_vecs = [], []
    unique_smis = sorted(set(lig_smiles_map.values()))
    with torch.no_grad():
        enc = tok_c(unique_smis, return_tensors="pt", padding=True, truncation=True, max_length=512)
        enc = {k: v.cuda() for k, v in enc.items()}
        out = mod_c(**enc).last_hidden_state.float()  # (B, T, 768)
        mask = enc["attention_mask"].float()
        # Exclude BOS (pos 0) and EOS (last non-pad token) matching precompute_lm_embeddings.py
        for idx, smi in enumerate(unique_smis):
            length = int(mask[idx].sum().item())
            if length > 2:
                vec = out[idx, 1 : length - 1].mean(dim=0).cpu().numpy()
            else:
                vec = out[idx, :length].mean(dim=0).cpu().numpy()
            l_keys.append(sha256_str(smi))
            l_vecs.append(vec.astype(np.float32))
    del mod_c
    torch.cuda.empty_cache()

    cb_meta = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "exclude_bos_eos": True,
        "generated_at": now,
        "lm": "chemberta",
        "model_name": "ChemBERTa-100M-MLM",
        "model_revision": ref_cb_manifest.get("model_revision"),
        "model_config_sha256": ref_cb_manifest.get("model_config_sha256"),
        "tokenizer_revision": ref_cb_manifest.get("tokenizer_revision"),
        "embedding_dim": 768,
        "n_items": len(l_keys),
    }
    write_compatible_cache(
        OUT_ASSETS / "embedding_cache" / "ligands",
        l_keys, torch.from_numpy(np.stack(l_vecs)), cb_meta,
    )
    load_embedding_cache(str(OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"), 2560, "protein")
    load_embedding_cache(str(OUT_ASSETS / "embedding_cache" / "ligands"), 768, "ligand")
    print(f"  Built & verified ESM-2 + ChemBERTa-2 caches in {time.time() - t0:.1f}s.", flush=True)
    return eval_csv


def run_frozen_predictions(eval_csv: Path):
    print("\n[Step 2] Running frozen 5-seed predictions (no fine-tuning)...", flush=True)
    OUT_RUNS.mkdir(parents=True, exist_ok=True)

    base_3d = [
        "--mol_dict", str(OUT_ASSETS / "mol_dict.pkl"),
        "--graph_dict", str(OUT_ASSETS / "pose_graph_dict.pkl"),
        "--protein_embedding_cache", str(OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"),
        "--protein_embedding_dim", "2560",
        "--ligand_embedding_cache", str(OUT_ASSETS / "embedding_cache" / "ligands"),
        "--protein_key_map_csv", str(OUT_ASSETS / "protein_key_map.csv"),
        "--ligand_key_map_csv", str(OUT_ASSETS / "ligand_key_map.csv"),
        "--ligand_pose_column", "ligand_pose_sdf",
        "--pocket_only", "0",
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
        "--batch_size", "64",
    ]
    base_nonpose = [
        "--mol_dict", str(OUT_ASSETS / "mol_dict.pkl"),
        "--graph_dict", str(OUT_ASSETS / "pose_graph_dict.pkl"),
        "--protein_embedding_cache", str(OUT_ASSETS / "embedding_cache" / "proteins_pocket_pool_1280"),
        "--protein_embedding_dim", "1280",
        "--ligand_embedding_cache", str(OUT_ASSETS / "embedding_cache" / "ligands"),
        "--protein_key_map_csv", str(OUT_ASSETS / "protein_key_map.csv"),
        "--ligand_key_map_csv", str(OUT_ASSETS / "ligand_key_map.csv"),
        "--pocket_only", "0",
        "--protein_extra_node_feats", "0",
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
        "--batch_size", "64",
    ]

    models = {
        "GECBind_70D_Docking": (
            ROOT / "runs" / "p2f_docking_p1b_feat4_m0_exp2_85",
            OUT_ASSETS / "graph_cache_70d",
            base_3d + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
        "GECBind_66D_Docking_m05": (
            ROOT / "runs" / "p2f_docking_p1a_m05_exp2_85",
            OUT_ASSETS / "graph_cache_66d_pose",
            base_3d + ["--protein_extra_node_feats", "0"],
        ),
        "GECBind_70D_BindingNet": (
            ROOT / "runs" / "p2e_p1b_feat4_m0_exp2_85",
            OUT_ASSETS / "graph_cache_70d",
            base_3d + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
        "GECBind_70D_FromScratch": (
            ROOT / "runs" / "p2s_scratch_p1b_feat4_m0_exp2_85",
            OUT_ASSETS / "graph_cache_70d",
            base_3d + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
        "GECBind_IC50_1280D_Docking": (
            ROOT / "runs" / "ic50_track_b_docking" / "B1_pocket1280_censor_m0",
            OUT_ASSETS / "graph_cache_66d_nonpose",
            base_nonpose,
        ),
        "GECBind_IC50_1280D_BN": (
            ROOT / "runs" / "ic50_track_b" / "B1_pocket1280_censor_m0",
            OUT_ASSETS / "graph_cache_66d_nonpose",
            base_nonpose,
        ),
    }

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    pred_tables = {}
    for mname, (ckpt_root, cache_dir, margs) in models.items():
        seed_dfs = []
        for seed in SEEDS:
            ckpt_dir = ckpt_root / f"seed_{seed}" / "checkpoints"
            assert (ckpt_dir / "best_val.pth").is_file(), f"Missing ckpt: {ckpt_dir}"
            out_csv = OUT_RUNS / mname / f"seed_{seed}_preds.csv"
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            log_path = OUT_RUNS / mname / f"seed_{seed}.log"
            cmd = [
                str(PYTHON), "-u", str(TRAIN_PY), "predict",
                "--data", str(eval_csv),
                *margs,
                "--checkpoint_dir", str(ckpt_dir),
                "--ckpt_name", "best_val.pth",
                "--out", str(out_csv),
            ]
            with log_path.open("w", encoding="utf-8") as fh:
                rc = subprocess.Popen(
                    cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).wait()
            if rc != 0:
                raise RuntimeError(f"Predict failed ({rc}) for {mname} seed {seed}: {log_path}")
            df_s = pd.read_csv(out_csv)
            pred_col = [c for c in ("predicted_affinity", "y_pred", "pred", "Prediction") if c in df_s.columns][0]
            seed_dfs.append(df_s[["Protein", "Ligand", pred_col]].rename(columns={pred_col: f"pred_{seed}"}))
        merged = seed_dfs[0]
        for sdf in seed_dfs[1:]:
            merged = merged.merge(sdf, on=["Protein", "Ligand"], how="inner")
        pcols = [f"pred_{s}" for s in SEEDS]
        merged["pred_ens"] = merged[pcols].mean(axis=1)
        merged["pred_sd"] = merged[pcols].std(axis=1, ddof=0)
        merged.to_csv(OUT_RUNS / mname / "predictions_5seed.csv", index=False)
        pred_tables[mname] = merged
        print(f"  Completed 5-seed frozen inference: {mname} ({len(merged)} pairs)", flush=True)
    return pred_tables


def calc_reg_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    w1 = float(np.mean(np.abs(err) <= 1.0))
    r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12 else float("nan")
    rho = float(spearmanr(y_true, y_pred)[0]) if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12 else float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return {"n": int(len(y_true)), "rmse": rmse, "mae": mae, "bias": bias, "r": r, "rho": rho, "r2": r2, "within1": w1}


def evaluate_all(pred_tables: dict[str, pd.DataFrame]):
    print("\n[Step 3] Evaluating strict zero-leakage cross-species blind metrics...", flush=True)
    panel = pd.read_csv(DATA_ROOT / "manifests" / "targetome_panel_65.csv")
    v1 = pd.read_csv(DATA_ROOT / "validation" / "validation_level1_enzymatic.csv").merge(
        panel[["target_id", "accession", "extra_mutations"]], on="target_id", how="left"
    )
    v2 = pd.read_csv(DATA_ROOT / "validation" / "validation_level2_invivo.csv").merge(
        panel[["target_id", "accession", "extra_mutations"]], on="target_id", how="left"
    )

    # Identify strictly unseen targets (not in AHAS 2,402 training species)
    v1_unseen = v1[~v1["accession"].isin(TRAIN_AHAS_ACCS)].copy()
    # Matched mutant-WT shifts within same species/literature (require exact WT baseline)
    wt_lookup = {}
    for _, r in v1_unseen[(v1_unseen["extra_mutations"].isna()) & (v1_unseen["is_censored"] == 0)].iterrows():
        org_base = str(r["organism"]).replace(" (WT)", "").strip()
        wt_lookup[(org_base, r["herbicide_id"])] = r
    matched_rows = []
    for _, r in v1_unseen[v1_unseen["extra_mutations"].notna()].iterrows():
        org_base = re.sub(r"\s*\([^)]*\)\s*$", "", str(r["organism"])).strip()
        key = (org_base, r["herbicide_id"])
        if key in wt_lookup:
            w = wt_lookup[key]
            matched_rows.append({
                "mut_tid": r["target_id"],
                "wt_tid": w["target_id"],
                "tier": r["tier"],
                "organism": r["organism"],
                "species": org_base,
                "mutation": r["extra_mutations"],
                "herbicide_id": r["herbicide_id"],
                "herbicide_en": r["herbicide_en"],
                "chem_family": r["chem_family"],
                "is_censored_mut": int(r["is_censored"]),
                "pAct_wt": float(w["pActivity_exp"]),
                "pAct_mut": float(r["pActivity_exp"]),
                "delta_exp": float(r["pActivity_exp"]) - float(w["pActivity_exp"]),
                "is_resistant_10x": int((float(r["pActivity_exp"]) - float(w["pActivity_exp"])) <= -1.0 or int(r["is_censored"]) == 1),
            })
    matched_df = pd.DataFrame(matched_rows)
    print(f"  Strict unseen Level-1 rows: {len(v1_unseen)} | Matched Mut-WT shift pairs: {len(matched_df)} (exact={(matched_df['is_censored_mut']==0).sum()}, censored={(matched_df['is_censored_mut']==1).sum()})")

    summary = {}
    per_seed_records = []

    for mname, ptab in pred_tables.items():
        pmap_ens = {(r["Protein"], r["Ligand"]): r["pred_ens"] for _, r in ptab.iterrows()}
        pmap_seeds = {s: {(r["Protein"], r["Ligand"]): r[f"pred_{s}"] for _, r in ptab.iterrows()} for s in SEEDS}

        m_res = {}

        # (A) Cross-kingdom purified enzyme Ki blind test (n=26 exact: C. albicans 17, S. cerevisiae 8, M. tuberculosis 1)
        ki_df = v1_unseen[(v1_unseen["assay_metrics"] == "Ki") & (v1_unseen["is_censored"] == 0)].copy()
        ki_df["pred_ens"] = [pmap_ens[(t, h)] for t, h in zip(ki_df["target_id"], ki_df["herbicide_id"])]
        m_res["purified_Ki_26_ens"] = calc_reg_metrics(ki_df["pActivity_exp"], ki_df["pred_ens"])
        m_res["purified_Ki_26_ens"]["auroc_pKi6"] = float(roc_auc_score((ki_df["pActivity_exp"] >= 6.0).astype(int), ki_df["pred_ens"]))

        # Per-seed mean +/- SD on purified Ki 26
        seed_ki = []
        for s in SEEDS:
            yp = [pmap_seeds[s][(t, h)] for t, h in zip(ki_df["target_id"], ki_df["herbicide_id"])]
            sm = calc_reg_metrics(ki_df["pActivity_exp"], yp)
            sm["auroc_pKi6"] = float(roc_auc_score((ki_df["pActivity_exp"] >= 6.0).astype(int), yp))
            seed_ki.append(sm)
            per_seed_records.append({"model": mname, "seed": s, "subset": "purified_Ki_26", **sm})
        m_res["purified_Ki_26_5seed"] = {
            k: {"mean": float(np.mean([x[k] for x in seed_ki])), "sd": float(np.std([x[k] for x in seed_ki], ddof=1))}
            for k in ("rmse", "mae", "bias", "r", "rho", "within1", "auroc_pKi6")
        }

        # Breakdown by species within purified Ki: Candida albicans (17) and S. cerevisiae (8)
        for org_label, org_name in [("Candida_albicans_17", "Candida albicans"), ("S_cerevisiae_8", "Saccharomyces cerevisiae")]:
            sub_o = ki_df[ki_df["organism"] == org_name]
            m_res[f"{org_label}_ens"] = calc_reg_metrics(sub_o["pActivity_exp"], sub_o["pred_ens"])
            s_vals = [calc_reg_metrics(sub_o["pActivity_exp"], [pmap_seeds[s][(t, h)] for t, h in zip(sub_o["target_id"], sub_o["herbicide_id"])]) for s in SEEDS]
            m_res[f"{org_label}_5seed"] = {
                k: {"mean": float(np.mean([x[k] for x in s_vals])), "sd": float(np.std([x[k] for x in s_vals], ddof=1))}
                for k in ("rmse", "r", "rho", "within1")
            }

        # (B) Matched weed + crop resistance shifts (21 pairs: 15 exact + 6 censored)
        md = matched_df.copy()
        md["delta_pred_ens"] = [pmap_ens[(m, h)] - pmap_ens[(w, h)] for m, w, h in zip(md["mut_tid"], md["wt_tid"], md["herbicide_id"])]
        md_ex = md[md["is_censored_mut"] == 0]
        m_res["matched_shifts_15ex_ens"] = calc_reg_metrics(md_ex["delta_exp"], md_ex["delta_pred_ens"])
        # Direction agreement on |delta_exp| >= 0.5
        sig_ex = md_ex[md_ex["delta_exp"].abs() >= 0.5]
        m_res["matched_shifts_15ex_ens"]["dir_acc_05"] = float(np.mean(np.sign(sig_ex["delta_exp"]) == np.sign(sig_ex["delta_pred_ens"])))
        m_res["matched_shifts_21_ens_auroc_RF10"] = float(roc_auc_score(md["is_resistant_10x"], -md["delta_pred_ens"]))
        # Censored 6 pairs mean predicted shift (should be strongly negative!)
        md_c = md[md["is_censored_mut"] == 1]
        m_res["matched_shifts_6cens_mean_delta_pred"] = float(md_c["delta_pred_ens"].mean())

        seed_sh = []
        for s in SEEDS:
            dp_all = np.array([pmap_seeds[s][(m, h)] - pmap_seeds[s][(w, h)] for m, w, h in zip(md["mut_tid"], md["wt_tid"], md["herbicide_id"])])
            dp_ex = dp_all[md["is_censored_mut"].values == 0]
            sm = calc_reg_metrics(md_ex["delta_exp"], dp_ex)
            sm["auroc_RF10"] = float(roc_auc_score(md["is_resistant_10x"], -dp_all))
            seed_sh.append(sm)
            per_seed_records.append({"model": mname, "seed": s, "subset": "matched_shifts", **sm})
        m_res["matched_shifts_5seed"] = {
            k: {"mean": float(np.mean([x[k] for x in seed_sh])), "sd": float(np.std([x[k] for x in seed_sh], ddof=1))}
            for k in ("rmse", "mae", "r", "rho", "auroc_RF10")
        }

        # Within-species multi-herbicide ranking on Wheat S653N (7), Wheat WT (7), Wild Radish WT (6)
        for sp_key, org_str in [("Wheat_S653N_7", "Triticum aestivum (S653N)"), ("Wheat_WT_7", "Triticum aestivum (WT)"), ("Radish_WT_6", "Raphanus raphanistrum (WT)")]:
            sub_sp = v1_unseen[(v1_unseen["organism"] == org_str) & (v1_unseen["is_censored"] == 0)].copy()
            yp = [pmap_ens[(t, h)] for t, h in zip(sub_sp["target_id"], sub_sp["herbicide_id"])]
            m_res[f"{sp_key}_ens"] = calc_reg_metrics(sub_sp["pActivity_exp"], yp)

        # (C) All unseen weed + crop exact I50/IC50 (n=46; and strictly excluding Zea mays Q41768 -> n=44)
        wc_ex = v1_unseen[(v1_unseen["tier"].isin(["Weed_WT", "Weed_Res", "Crop_WT", "Crop_Res"])) & (v1_unseen["is_censored"] == 0)].copy()
        wc_ex["pred_ens"] = [pmap_ens[(t, h)] for t, h in zip(wc_ex["target_id"], wc_ex["herbicide_id"])]
        m_res["weed_crop_raw_pI50_46_ens"] = calc_reg_metrics(wc_ex["pActivity_exp"], wc_ex["pred_ens"])
        wc_strict = wc_ex[~wc_ex["accession"].isin(TRAIN_IC50_ACCS)]
        m_res["weed_crop_strict_pI50_44_ens"] = calc_reg_metrics(wc_strict["pActivity_exp"], wc_strict["pred_ens"])

        # (D) Level-2 In Vivo validation (n=56)
        v2_eval = v2.copy()
        v2_eval["pred_ens"] = [pmap_ens[(t, h)] for t, h in zip(v2_eval["target_id"], v2_eval["herbicide_id"])]
        # Microbial whole-cell MIC (n=23; exclude training-species E. coli/S. pombe/B. subtilis for strict unseen subset too)
        mic = v2_eval[v2_eval["bioassay_level"] == "Microbial_WholeCell"]
        y_mic = (mic["invivo_outcome"] == "Active").astype(int)
        m_res["level2_microbial_all23_auroc"] = float(roc_auc_score(y_mic, mic["pred_ens"])) if y_mic.nunique() == 2 else float("nan")
        mic_u = mic[~mic["accession"].isin(TRAIN_AHAS_ACCS)]
        if len(mic_u) > 0 and (mic_u["invivo_outcome"] == "Active").nunique() == 2:
            m_res["level2_microbial_unseen_n"] = int(len(mic_u))
            m_res["level2_microbial_unseen_auroc"] = float(roc_auc_score((mic_u["invivo_outcome"] == "Active").astype(int), mic_u["pred_ens"]))

        # Plant target-driven susceptible vs resistant (non-metabolic)
        pl_nonmet = v2_eval[(v2_eval["bioassay_level"] != "Microbial_WholeCell") & (~v2_eval["biological_mechanism"].str.contains("Metabolic", case=False, na=False))]
        y_pl = (pl_nonmet["invivo_outcome"].str.contains("Suscept|Sensitive|Lethal|Active", case=False, na=False)).astype(int)
        if y_pl.nunique() == 2:
            m_res["level2_plant_target_auroc"] = float(roc_auc_score(y_pl, pl_nonmet["pred_ens"]))
            m_res["level2_plant_target_n"] = int(len(pl_nonmet))
        pl_nonmet_u = pl_nonmet[~pl_nonmet["accession"].isin(TRAIN_AHAS_ACCS)]
        y_plu = (pl_nonmet_u["invivo_outcome"].str.contains("Suscept|Sensitive|Lethal|Active", case=False, na=False)).astype(int)
        if y_plu.nunique() == 2:
            m_res["level2_plant_target_unseen_auroc"] = float(roc_auc_score(y_plu, pl_nonmet_u["pred_ens"]))
            m_res["level2_plant_target_unseen_n"] = int(len(pl_nonmet_u))
            # Also compute 5-seed mean +/- SD for Level-2 unseen plant target & microbial whole-cell
            s_plu = [float(roc_auc_score(y_plu, [pmap_seeds[s][(t, h)] for t, h in zip(pl_nonmet_u["target_id"], pl_nonmet_u["herbicide_id"])])) for s in SEEDS]
            m_res["level2_plant_target_unseen_5seed"] = {"mean": float(np.mean(s_plu)), "sd": float(np.std(s_plu, ddof=1))}
        if len(mic_u) > 0 and (mic_u["invivo_outcome"] == "Active").nunique() == 2:
            s_mic = [float(roc_auc_score((mic_u["invivo_outcome"] == "Active").astype(int), [pmap_seeds[s][(t, h)] for t, h in zip(mic_u["target_id"], mic_u["herbicide_id"])])) for s in SEEDS]
            m_res["level2_microbial_unseen_5seed"] = {"mean": float(np.mean(s_mic)), "sd": float(np.std(s_mic, ddof=1))}

        # Metabolic-safe WT crops (n=10)
        pl_met = v2_eval[v2_eval["biological_mechanism"].str.contains("Metabolic", case=False, na=False)]
        if len(pl_met) > 0:
            m_res["level2_metabolic_crops_n"] = int(len(pl_met))
            m_res["level2_metabolic_crops_mean_pred"] = float(pl_met["pred_ens"].mean())
            m_res["level2_metabolic_crops_gt55_frac"] = float((pl_met["pred_ens"] >= 5.5).mean())

        summary[mname] = m_res

        # Save detailed matched shifts table for primary model
        if mname == "GECBind_70D_Docking":
            md["pred_wt_ens"] = [pmap_ens[(w, h)] for w, h in zip(md["wt_tid"], md["herbicide_id"])]
            md["pred_mut_ens"] = [pmap_ens[(m, h)] for m, h in zip(md["mut_tid"], md["herbicide_id"])]
            md.to_csv(OUT_RUNS / "primary_matched_shifts_21.csv", index=False, encoding="utf-8-sig")
            ki_df.to_csv(OUT_RUNS / "primary_purified_Ki_26.csv", index=False, encoding="utf-8-sig")
            v2_eval.to_csv(OUT_RUNS / "primary_level2_invivo_56.csv", index=False, encoding="utf-8-sig")

    # Paired t-tests (5 seeds): GECBind_70D_Docking vs BindingNet & FromScratch
    ps_df = pd.DataFrame(per_seed_records)
    ps_df.to_csv(OUT_RUNS / "per_seed_blind_metrics.csv", index=False)
    paired_tests = {}
    for subset, metrics in [("purified_Ki_26", ["rmse", "r", "rho", "auroc_pKi6"]), ("matched_shifts", ["rmse", "r", "rho", "auroc_RF10"])]:
        for cmp_m in ("GECBind_70D_BindingNet", "GECBind_70D_FromScratch"):
            a = ps_df[(ps_df["model"] == "GECBind_70D_Docking") & (ps_df["subset"] == subset)].sort_values("seed")
            b = ps_df[(ps_df["model"] == cmp_m) & (ps_df["subset"] == subset)].sort_values("seed")
            paired_tests[f"{subset}__Docking_vs_{cmp_m}"] = {
                met: {
                    "mean_diff": float(np.mean(a[met].values - b[met].values)),
                    "p_value": float(ttest_rel(a[met].values, b[met].values).pvalue),
                }
                for met in metrics
            }
    summary["paired_tests_5seed"] = paired_tests
    (OUT_RUNS / "blind_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pretty console report
    print("\n================ CROSS-SPECIES BLIND EVALUATION SUMMARY ================")
    for mname in pred_tables:
        s = summary[mname]
        k5 = s["purified_Ki_26_5seed"]
        ke = s["purified_Ki_26_ens"]
        sh5 = s["matched_shifts_5seed"]
        she = s["matched_shifts_15ex_ens"]
        ca = s["Candida_albicans_17_ens"]
        sc = s["S_cerevisiae_8_ens"]
        print(f"\n--- {mname} ---")
        print(f"  Purified Ki (n=26) 5-seed : RMSE={k5['rmse']['mean']:.3f}±{k5['rmse']['sd']:.3f} | r={k5['r']['mean']:.3f}±{k5['r']['sd']:.3f} | rho={k5['rho']['mean']:.3f} | AUROC(>=6)={k5['auroc_pKi6']['mean']:.3f} | W1={k5['within1']['mean']*100:.1f}%")
        print(f"  Purified Ki (n=26) Ens    : RMSE={ke['rmse']:.3f} | r={ke['r']:.3f} | rho={ke['rho']:.3f} | AUROC(>=6)={ke['auroc_pKi6']:.3f} | C.alb(17) RMSE={ca['rmse']:.3f} r={ca['r']:.3f} | S.cer(8) RMSE={sc['rmse']:.3f} r={sc['r']:.3f}")
        print(f"  Weed+Crop ΔpI50 5-seed    : ex15 RMSE={sh5['rmse']['mean']:.3f}±{sh5['rmse']['sd']:.3f} | r={sh5['r']['mean']:.3f}±{sh5['r']['sd']:.3f} | rho={sh5['rho']['mean']:.3f}±{sh5['rho']['sd']:.3f} | all21 AUROC(RF>=10)={sh5['auroc_RF10']['mean']:.3f}±{sh5['auroc_RF10']['sd']:.3f}")
        print(f"  Weed+Crop ΔpI50 Ens       : ex15 RMSE={she['rmse']:.3f} | r={she['r']:.3f} | rho={she['rho']:.3f} | dirAcc(|Δ|>=0.5)={she['dir_acc_05']*100:.1f}% | all21 AUROC={s['matched_shifts_21_ens_auroc_RF10']:.3f} | 6-cens mean Δpred={s['matched_shifts_6cens_mean_delta_pred']:.2f}")
        print(f"  Within-Species Ens        : Wheat_S653N(7) r={s['Wheat_S653N_7_ens']['r']:.3f} rho={s['Wheat_S653N_7_ens']['rho']:.3f} | Radish_WT(6) r={s['Radish_WT_6_ens']['r']:.3f} rho={s['Radish_WT_6_ens']['rho']:.3f}")
        print(f"  Level-2 In Vivo Ens       : Mic23 AUROC={s['level2_microbial_all23_auroc']:.3f} (unseen {s.get('level2_microbial_unseen_n',0)} AUROC={s.get('level2_microbial_unseen_auroc', float('nan')):.3f}) | PlantTarget AUROC={s.get('level2_plant_target_auroc', float('nan')):.3f} (unseen {s.get('level2_plant_target_unseen_n',0)} AUROC={s.get('level2_plant_target_unseen_auroc', float('nan')):.3f}) | MetCrop(10) mean={s.get('level2_metabolic_crops_mean_pred', float('nan')):.2f} (>=5.5: {s.get('level2_metabolic_crops_gt55_frac',0)*100:.0f}%)")
    print("\n--- Paired t-tests (5 seeds) ---")
    print(json.dumps(paired_tests, indent=2))


def main():
    eval_csv = OUT_ASSETS / "blind_all_pairs.csv"
    if not (eval_csv.is_file() and (OUT_ASSETS / "embedding_cache" / "ligands" / "manifest.json").is_file()):
        eval_csv = build_all_blind_assets()
    else:
        print(f"[Step 1] Reusing verified blind assets at {OUT_ASSETS}", flush=True)
    # Reuse cached predictions if all 6 model files already exist unless --force
    model_names = [
        "GECBind_70D_Docking", "GECBind_66D_Docking_m05",
        "GECBind_70D_BindingNet", "GECBind_70D_FromScratch",
        "GECBind_IC50_1280D_Docking", "GECBind_IC50_1280D_BN",
    ]
    if all((OUT_RUNS / m / "predictions_5seed.csv").is_file() for m in model_names) and "--force" not in sys.argv:
        print(f"[Step 2] Reusing cached 5-seed predictions in {OUT_RUNS}", flush=True)
        pred_tables = {m: pd.read_csv(OUT_RUNS / m / "predictions_5seed.csv") for m in model_names}
    else:
        pred_tables = run_frozen_predictions(eval_csv)
    evaluate_all(pred_tables)


if __name__ == "__main__":
    main()
