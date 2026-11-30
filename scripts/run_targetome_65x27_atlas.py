#!/usr/bin/env python
"""Run Frozen 5-Seed GECBind across the Full 65 x 27 Cross-Kingdom AHAS Targetome (1,755 complexes)

Outputs (all isolated under D:\\ml\\gecbind_v2\\runs\\targetome_65x27_atlas):
  - gecbind_targetome_65x27_pKi.csv            (65 targets x 27 herbicides ensemble pKi, 70D Docking)
  - gecbind_targetome_65x27_delta_vs_AtWT.csv  (65 x 27 selectivity shift vs At WT TGT_W01)
  - gecbind_targetome_65x27_sd.csv             (65 x 27 5-seed prediction SD)
  - gecbind_targetome_65x27_pKi_scratch.csv    (65 x 27 70D From-Scratch sensitivity matrix)
  - targetome_65x27_summary.json               (tier stats, selectivity switches)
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
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoTokenizer, RobertaModel

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "assets" / "targetome_65x27" / "source_data"
ASSETS_AHAS = ROOT / "assets" / "ahas_2448"
BLIND_ASSETS = ROOT / "assets" / "cross_species_blind"
OUT_ASSETS = ROOT / "assets" / "targetome_65x27"
OUT_DIR = ROOT / "runs" / "targetome_65x27_atlas"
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
TRAIN_AHAS_ACCS = {"P0DP90", "P00892_5WJ1", "P17597", "P00893", "P08142", "P36620", "P37251"}
AMINO_ACIDS = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL",
]
AA_INDEX = {name: i + 1 for i, name in enumerate(AMINO_ACIDS)}
RES3_MAP = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "CYX": "CYS", "ASH": "ASP", "GLH": "GLU"}
FLOAT_RE = re.compile(r"-?\d+\.\d+")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def parse_pqr_atoms(pqr_path: Path):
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
            continue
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


def batch_align_at_to_seqs(at_seq: str, seq_dict: dict[str, str]) -> dict[str, dict[int, int]]:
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


def build_65x27_assets():
    print("[Step 1] Building 65 x 27 = 1,755 targetome assets...", flush=True)
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(DATA_ROOT / "manifests" / "targetome_panel_65.csv")
    panel.loc[panel["target_id"] == "TGT_WR8", "pocket_receptor_id"] = "PKT_15_M572V_S653N"
    panel.loc[panel["target_id"] == "TGT_WR8", "pocket_6A_muts_vs_At"] = "M572V;S653N"

    seqs_df = pd.read_csv(DATA_ROOT / "manifests" / "targetome_uniprot_sequences.csv")
    herbs_df = pd.read_csv(DATA_ROOT / "manifests" / "herbicide_catalog_27.csv")
    seq_map = dict(zip(seqs_df["accession"], seqs_df["sequence"]))
    at_seq = seq_map["P17597"]

    # Reuse the 27 strictly verified single-record 3D SDFs and canonical SMILES from cross_species_blind
    lkm_src = pd.read_csv(BLIND_ASSETS / "ligand_key_map.csv")
    lig_smiles_map = dict(zip(lkm_src["Ligand"], lkm_src["canonical_smiles"]))
    lig_sdf_map = {hid: str(BLIND_ASSETS / "ligand_sdfs" / f"{hid}.sdf") for hid in herbs_df["herbicide_id"]}
    for hid, sp in lig_sdf_map.items():
        assert Path(sp).is_file(), f"Missing verified SDF: {sp}"

    # Recover exact P17597 112-residue 8A family pocket positions
    ahas_pm = pd.read_csv(ASSETS_AHAS / "pose_manifest_2448_final.csv")
    dfs_all = [
        pd.read_csv(ASSETS_AHAS / "splits" / "seed_20261112" / f"{s}_geometry.csv")
        for s in ("train", "val", "test")
    ] + [pd.read_csv(ASSETS_AHAS / "independent35" / "independent35_geometry.csv")]
    extra106_csv = ASSETS_AHAS / "independent_extra106" / "independent_extra106_geometry.csv"
    if extra106_csv.is_file():
        dfs_all.append(pd.read_csv(extra106_csv))
    p_df = pd.concat(dfs_all, ignore_index=True)[["Protein", "target_uniprot", "protein_sequence"]].drop_duplicates("Protein")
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

    # Prepare raw sequence per target for BLOSUM62 alignment
    raw_seq_by_tid = {}
    for _, r in panel.iterrows():
        tid = str(r["target_id"])
        s = str(seq_map[str(r["accession"])]).strip()
        if tid == "TGT_WR8" and len(s) == 479:
            s = s + at_seq[607:]
        raw_seq_by_tid[tid] = s
    at2t_all = batch_align_at_to_seqs(at_seq, raw_seq_by_tid)

    # Handle ALL 13 resistant weed/crop entries properly, including pre-mutated UniProt entries:
    # - TGT_WR4 (Helianthus annuus Q5VB47): carries P197L in UniProt; revert At197 L->P for species WT baseline
    # - TGT_WR7 (Amaranthus tuberculatus A0A7D5JSN5): carries W574L in UniProt; revert At574 L->W for species WT baseline
    pre_mutated_specs = {
        "TGT_WR4": [("P", 197, "L")],
        "TGT_WR7": [("W", 574, "L")],
    }

    target_info = {}
    for _, r in panel.iterrows():
        tid = str(r["target_id"])
        acc = str(r["accession"])
        base_seq = raw_seq_by_tid[tid]
        at2t = at2t_all[tid]
        extra = "" if pd.isna(r["extra_mutations"]) else str(r["extra_mutations"]).strip()

        mut_pos_0b = []
        mut_at_pos_1b = set()
        if tid in pre_mutated_specs:
            # base_seq is already mutant; construct reverted species-WT sequence
            wt_list = list(base_seq)
            for wt_aa, pos_at, mut_aa in pre_mutated_specs[tid]:
                pos_t = at2t[pos_at]
                assert base_seq[pos_t - 1] == mut_aa, f"Expected {mut_aa} at {tid} pos {pos_t}, got {base_seq[pos_t - 1]}"
                wt_list[pos_t - 1] = wt_aa
                mut_pos_0b.append(pos_t - 1)
                mut_at_pos_1b.add(pos_at)
            wt_seq = "".join(wt_list)
            mut_seq = base_seq
        elif extra:
            wt_seq = base_seq
            mut_list = list(wt_seq)
            for tok in re.split(r"[;+,\s]+", extra):
                if not tok:
                    continue
                m = re.match(r"^([A-Z])(\d+)([A-Z])$", tok)
                wt_aa, pos_at, mut_aa = m.group(1), int(m.group(2)), m.group(3)
                pos_t = at2t[pos_at]
                assert wt_seq[pos_t - 1] == wt_aa, f"WT mismatch {tid} {tok}: got {wt_seq[pos_t - 1]}"
                mut_list[pos_t - 1] = mut_aa
                mut_pos_0b.append(pos_t - 1)
                mut_at_pos_1b.add(pos_at)
            mut_seq = "".join(mut_list)
        else:
            wt_seq = base_seq
            mut_seq = base_seq

        tgt_pocket_0b = sorted({at2t[p0 + 1] - 1 for p0 in at_pocket_0b if (p0 + 1) in at2t} | set(mut_pos_0b))
        # Unique cache key per target_id (avoid sha collision if two targets share sequence but differ in receptor)
        seq_key = sha256_str(f"{tid}::{mut_seq}")
        target_info[tid] = {
            "target_id": tid,
            "accession": acc,
            "organism": str(r["organism"]),
            "label_zh": str(r["label_zh"]),
            "tier": str(r["tier"]),
            "pocket_receptor_id": str(r["pocket_receptor_id"]),
            "wt_seq": wt_seq,
            "seq": mut_seq,
            "seq_key": seq_key,
            "at2t": at2t,
            "mut_pos_0b": sorted(mut_pos_0b),
            "mut_at_pos_1b": mut_at_pos_1b,
            "pocket_0b": tgt_pocket_0b,
        }
    print(f"  Validated all {len(target_info)} targets (including pre-mutated WR4 P197L & WR7 W574L).", flush=True)

    # Build 65 x 27 = 1,755 3D pocket graphs & node meta (fast: cache per unique pocket_receptor_id x herbicide_id!)
    rec_dir = DATA_ROOT / "structures" / "receptors_holo_mg"
    rec_cache = {}
    pose_coords_cache = {}
    for hid, sp in lig_sdf_map.items():
        pose = Chem.RemoveAllHs(list(Chem.SDMolSupplier(sp, removeHs=False, sanitize=True, strictParsing=True))[0])
        pose_coords_cache[hid] = np.asarray(pose.GetConformer().GetPositions(), dtype=np.float64)

    # Precompute base graph geometry per (pocket_receptor_id, herbicide_id) -> 42 x 27 = 1,134 unique geometries
    geom_cache = {}
    unique_rids = sorted(set(t["pocket_receptor_id"] for t in target_info.values()))
    t_g0 = time.time()
    for rid in unique_rids:
        pqr_path = rec_dir / rid / "receptor_with_cofactors_mg.pqr"
        residues = parse_pqr_atoms(pqr_path)
        for hid in herbs_df["herbicide_id"]:
            pose_coords = pose_coords_cache[hid]
            nodes = []
            at_pos_list = []
            for res in residues:
                dmin = float(cdist(res["coords"], pose_coords).min())
                if dmin <= 8.0:
                    in_p = int(dmin <= 5.0)
                    rnum = res["resseq"]
                    at_pos_1b = (rnum if rnum <= 581 else rnum - 581) + 86
                    nodes.append({
                        "id": len(nodes),
                        "type": AA_INDEX[res["resname"]],
                        "in_pocket": in_p,
                        "chain": res["chain"],
                        "resseq": rnum,
                        "coord": res["ca"],
                    })
                    at_pos_list.append(at_pos_1b)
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
            gtext = (
                "NODES\n"
                + "\n".join(f"{n['id']} {n['type']} {n['in_pocket']} {n['coord'][0]:.6f} {n['coord'][1]:.6f} {n['coord'][2]:.6f}" for n in nodes)
                + "\nEDGES\n"
                + "\n".join(f"{i} {j} {b} {d:.6f}" for i, j, b, d in edges)
                + "\n"
            )
            geom_cache[(rid, hid)] = (gtext, at_pos_list)

    graph_dict = {}
    node_meta_dict = {}
    rows = []
    for _, r in panel.iterrows():
        tid = str(r["target_id"])
        tinfo = target_info[tid]
        rid = tinfo["pocket_receptor_id"]
        denom = float(max(len(tinfo["seq"]) - 1, 1))
        for hid in herbs_df["herbicide_id"]:
            gtext, at_pos_list = geom_cache[(rid, hid)]
            meta_rows = []
            for at_pos_1b in at_pos_list:
                t_pos_1b = tinfo["at2t"].get(at_pos_1b)
                norm_pos = float(t_pos_1b - 1) / denom if t_pos_1b is not None else float(at_pos_1b - 1) / float(len(at_seq) - 1)
                is_mut = 1.0 if at_pos_1b in tinfo["mut_at_pos_1b"] else 0.0
                meta_rows.append([norm_pos, is_mut])
            gkey = f"{tid}_{hid}.graph"
            graph_dict[gkey] = gtext
            node_meta_dict[gkey] = torch.tensor(meta_rows, dtype=torch.float32)
            rows.append({
                "Protein": tid,
                "UniProt": tid,
                "Ligand": hid,
                "canonical_smiles": lig_smiles_map[hid],
                "smiles": lig_smiles_map[hid],
                "Affinity": 6.0,
                "ligand_pose_sdf": lig_sdf_map[hid],
                "is_censored": 0,
            })

    with (OUT_ASSETS / "pose_graph_dict.pkl").open("wb") as f:
        pickle.dump(graph_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUT_ASSETS / "protein_graph_node_meta.pkl").open("wb") as f:
        pickle.dump(node_meta_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    pd.DataFrame([
        {"Protein": tid, "UniProt": tid, "target_uniprot": t["accession"], "full_sequence_sha256": t["seq_key"]}
        for tid, t in target_info.items()
    ]).to_csv(OUT_ASSETS / "protein_key_map.csv", index=False)

    eval_csv = OUT_ASSETS / "targetome_65x27_pairs.csv"
    pd.DataFrame(rows).to_csv(eval_csv, index=False)
    print(f"  Built {len(graph_dict)} 3D graphs & node meta in {time.time() - t_g0:.1f}s -> {eval_csv}", flush=True)

    # Compute ESM-2 (2560D) for all 65 targets on GPU
    t_e0 = time.time()
    esm_dir = str(ROOT / "esm2_t33_650M_UR50D")
    tok_e = AutoTokenizer.from_pretrained(esm_dir, local_files_only=True)
    mod_e = AutoModel.from_pretrained(esm_dir, local_files_only=True, dtype=torch.float16).cuda().eval()

    items = list(target_info.values())
    per_res = {}
    with torch.no_grad():
        for i in range(0, len(items), 8):
            chunk = items[i : i + 8]
            enc = tok_e([x["seq"] for x in chunk], return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.cuda() for k, v in enc.items()}
            out = mod_e(**enc).last_hidden_state.float().cpu().numpy()
            for j, t in enumerate(chunk):
                L = len(t["seq"])
                per_res[t["target_id"]] = out[j, 1 : L + 1]

        delta_map = {}
        for t in items:
            tid = t["target_id"]
            pos_list = t["mut_pos_0b"]
            if not pos_list:
                delta_map[tid] = np.zeros(1280, dtype=np.float32)
                continue
            seq, wt = t["seq"], t["wt_seq"]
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
            delta_map[tid] = acc
    del mod_e
    torch.cuda.empty_cache()

    p_keys, p_2560 = [], []
    for t in items:
        tid = t["target_id"]
        v_pk = per_res[tid][t["pocket_0b"]].mean(axis=0).astype(np.float32)
        v_dl = delta_map[tid].astype(np.float32)
        p_keys.append(t["seq_key"])
        p_2560.append(np.concatenate([v_pk, v_dl], axis=0))

    ref_esm = json.loads((ASSETS_AHAS / "embedding_cache" / "proteins_pocket_delta20_2560" / "manifest.json").read_text(encoding="utf-8"))
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    esm_meta = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "cache_dtype": "float32",
        "exclude_bos_eos": True,
        "generated_at": now,
        "lm": "esm",
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": ref_esm.get("model_revision"),
        "model_config_sha256": ref_esm.get("model_config_sha256"),
        "tokenizer_revision": ref_esm.get("tokenizer_revision"),
        "embedding_dim": 2560,
        "n_items": len(p_keys),
    }
    write_compatible_cache(OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560", p_keys, torch.from_numpy(np.stack(p_2560)), esm_meta)
    load_embedding_cache(str(OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"), 2560, "protein")
    print(f"  Built & verified 65-target ESM-2 2560D cache in {time.time() - t_e0:.1f}s.", flush=True)
    return eval_csv


def run_65x27_inference(eval_csv: Path):
    print("\n[Step 2] Running frozen 5-seed inference on 65 x 27 = 1,755 pairs...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_args = [
        "--mol_dict", str(BLIND_ASSETS / "mol_dict.pkl"),
        "--graph_dict", str(OUT_ASSETS / "pose_graph_dict.pkl"),
        "--protein_embedding_cache", str(OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"),
        "--protein_embedding_dim", "2560",
        "--ligand_embedding_cache", str(BLIND_ASSETS / "embedding_cache" / "ligands"),
        "--protein_key_map_csv", str(OUT_ASSETS / "protein_key_map.csv"),
        "--ligand_key_map_csv", str(BLIND_ASSETS / "ligand_key_map.csv"),
        "--ligand_pose_column", "ligand_pose_sdf",
        "--pocket_only", "0",
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
        "--batch_size", "64",
    ]
    models = {
        "GECBind_70D_Docking": (
            ROOT / "runs" / "p2f_docking_p1b_feat4_m0_exp2_85",
            base_args + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
        "GECBind_66D_Docking_m05": (
            ROOT / "runs" / "p2f_docking_p1a_m05_exp2_85",
            base_args + ["--protein_extra_node_feats", "0"],
        ),
        "GECBind_70D_BindingNet": (
            ROOT / "runs" / "p2e_p1b_feat4_m0_exp2_85",
            base_args + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
        "GECBind_70D_FromScratch": (
            ROOT / "runs" / "p2s_scratch_p1b_feat4_m0_exp2_85",
            base_args + ["--protein_extra_node_feats", "4", "--protein_node_meta_pkl", str(OUT_ASSETS / "protein_graph_node_meta.pkl")],
        ),
    }

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    pred_tables = {}
    for mname, (ckpt_root, margs) in models.items():
        merged_csv = OUT_DIR / mname / "predictions_65x27_5seed.csv"
        if merged_csv.is_file() and "--force" not in sys.argv:
            pred_tables[mname] = pd.read_csv(merged_csv)
            print(f"  Reused cached 65x27 predictions: {mname}", flush=True)
            continue
        t0 = time.time()
        seed_dfs = []
        for seed in SEEDS:
            ckpt_dir = ckpt_root / f"seed_{seed}" / "checkpoints"
            out_csv = OUT_DIR / mname / f"seed_{seed}_preds.csv"
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            log_path = OUT_DIR / mname / f"seed_{seed}.log"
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
            pcol = [c for c in ("predicted_affinity", "y_pred", "pred", "Prediction") if c in df_s.columns][0]
            seed_dfs.append(df_s[["Protein", "Ligand", pcol]].rename(columns={pcol: f"pred_{seed}"}))
        merged = seed_dfs[0]
        for sdf in seed_dfs[1:]:
            merged = merged.merge(sdf, on=["Protein", "Ligand"], how="inner")
        pcols = [f"pred_{s}" for s in SEEDS]
        merged["pred_ens"] = merged[pcols].mean(axis=1)
        merged["pred_sd"] = merged[pcols].std(axis=1, ddof=0)
        merged.to_csv(merged_csv, index=False)
        pred_tables[mname] = merged
        print(f"  Finished {mname} (1,755 pairs x 5 seeds) in {time.time() - t0:.1f}s", flush=True)
    return pred_tables


def export_selectivity_matrices(pred_tables: dict[str, pd.DataFrame]):
    print("\n[Step 3] Exporting 65 x 27 selectivity matrices & summary...", flush=True)
    manifest_dir = DATA_ROOT / "manifests" if (DATA_ROOT / "manifests").exists() else ROOT / "data" / "targetome_65x27" / "manifests"
    panel = pd.read_csv(manifest_dir / "targetome_panel_65.csv")
    herbs = pd.read_csv(manifest_dir / "herbicide_catalog_27.csv")
    herb_order = herbs["herbicide_id"].tolist()
    herb_name_map = dict(zip(herbs["herbicide_id"], herbs["name_en"]))
    herb_fam_map = dict(zip(herbs["herbicide_id"], herbs["chem_family"]))

    def build_matrix(df_pred: pd.DataFrame, col: str):
        piv = df_pred.pivot(index="Protein", columns="Ligand", values=col)
        piv = piv.reindex(index=panel["target_id"].tolist(), columns=herb_order)
        piv.columns = [herb_name_map[h] for h in piv.columns]
        meta = panel[["target_id", "tier", "label_zh", "organism", "accession", "pocket_6A_muts_vs_At"]].set_index("target_id")
        return pd.concat([meta, piv], axis=1)

    mat_pKi = build_matrix(pred_tables["GECBind_70D_Docking"], "pred_ens")
    mat_sd = build_matrix(pred_tables["GECBind_70D_Docking"], "pred_sd")
    mat_scr = build_matrix(pred_tables["GECBind_70D_FromScratch"], "pred_ens")

    herb_cols = [herb_name_map[h] for h in herb_order]
    mat_delta = mat_pKi.copy()
    at_wt_vals = mat_pKi.loc["TGT_W01", herb_cols].astype(float)
    mat_delta[herb_cols] = mat_pKi[herb_cols].astype(float).sub(at_wt_vals, axis=1)

    mat_pKi.to_csv(OUT_DIR / "gecbind_targetome_65x27_pKi.csv", encoding="utf-8-sig")
    mat_delta.to_csv(OUT_DIR / "gecbind_targetome_65x27_delta_vs_AtWT.csv", encoding="utf-8-sig")
    mat_sd.to_csv(OUT_DIR / "gecbind_targetome_65x27_sd.csv", encoding="utf-8-sig")
    mat_scr.to_csv(OUT_DIR / "gecbind_targetome_65x27_pKi_scratch.csv", encoding="utf-8-sig")

    tier_summary = {}
    for tier, grp in mat_pKi.groupby("tier", sort=False):
        vals = grp[herb_cols].values.astype(float)
        dvals = mat_delta.loc[grp.index, herb_cols].values.astype(float)
        tier_summary[tier] = {
            "n_targets": int(len(grp)),
            "mean_pKi": float(vals.mean()),
            "sd_pKi": float(vals.std()),
            "median_pKi": float(np.median(vals)),
            "mean_delta_vs_AtWT": float(dvals.mean()),
            "frac_gt_6": float((vals >= 6.0).mean()),
            "frac_lt_45": float((vals < 4.5).mean()),
        }

    fam_by_tier = {}
    for tier, grp in mat_pKi.groupby("tier", sort=False):
        fam_by_tier[tier] = {}
        for fam in ["SU", "TP", "PTB", "SCT", "IMI"]:
            fcols = [herb_name_map[h] for h in herb_order if herb_fam_map[h] == fam]
            fam_by_tier[tier][fam] = round(float(grp[fcols].values.astype(float).mean()), 3)

    highlight_targets = [
        "TGT_W01", "TGT_W09", "TGT_WR1", "TGT_WR2", "TGT_WR3", "TGT_WR4", "TGT_WR6", "TGT_WR7",
        "TGT_C01", "TGT_C02", "TGT_CR1", "TGT_CR3", "TGT_CR5",
        "TGT_F01", "TGT_F02", "TGT_B01", "TGT_B02", "TGT_B03", "TGT_B12", "TGT_B15", "TGT_B16",
    ]
    highlights = {}
    for tid in highlight_targets:
        if tid in mat_pKi.index:
            r = mat_pKi.loc[tid]
            rd = mat_delta.loc[tid]
            highlights[tid] = {
                "label_zh": r["label_zh"],
                "tier": r["tier"],
                "mean_27": round(float(r[herb_cols].astype(float).mean()), 3),
                "mean_delta_27": round(float(rd[herb_cols].astype(float).mean()), 3),
                "Chlorsulfuron": round(float(r["Chlorsulfuron"]), 3),
                "Chlorimuron-ethyl": round(float(r["Chlorimuron-ethyl"]), 3),
                "Bispyribac-sodium": round(float(r["Bispyribac-sodium"]), 3),
                "Imazapyr": round(float(r["Imazapyr"]), 3),
            }

    summary = {
        "matrix_shape": [65, 27],
        "tier_summary_70D_Docking": tier_summary,
        "family_by_tier_70D_Docking": fam_by_tier,
        "highlights": highlights,
    }
    (OUT_DIR / "targetome_65x27_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n================ 65 x 27 TARGETOME SUMMARY (GECBind 70D Docking) ================")
    for tier, st in tier_summary.items():
        print(f"  {tier:10s} (n={st['n_targets']:2d}): mean pKi={st['mean_pKi']:.2f}±{st['sd_pKi']:.2f} | ΔvsAtWT={st['mean_delta_vs_AtWT']:+.2f} | >=6: {st['frac_gt_6']*100:4.1f}% | <4.5: {st['frac_lt_45']*100:4.1f}%")


def main():
    eval_csv = OUT_ASSETS / "targetome_65x27_pairs.csv"
    if not (eval_csv.is_file() and (OUT_ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560" / "manifest.json").is_file()):
        eval_csv = build_65x27_assets()
    else:
        print(f"[Step 1] Reusing verified 65x27 assets at {OUT_ASSETS}", flush=True)
    pred_tables = run_65x27_inference(eval_csv)
    export_selectivity_matrices(pred_tables)


if __name__ == "__main__":
    main()
