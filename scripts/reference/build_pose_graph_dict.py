from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import NeighborSearch, PDBIO, PDBParser, Select
from rdkit import Chem

ROOT = Path(r"D:\ml\gecbind")
RUN = ROOT / "runs" / "herbicide_kdki_ahas_full_geometry_20261113"
MANIFEST = RUN / "pose_manifest_2448_final.csv"
ASSET_ROOT = RUN / "assets" / "pose_graphs"
GRAPH_DICT_PATH = RUN / "assets" / "pose_graph_dict.pkl"
AUDIT_PATH = RUN / "assets" / "pose_graph_summary.csv"
AMINO_ACIDS = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL"]
AA_INDEX = {name: i + 1 for i, name in enumerate(AMINO_ACIDS)}


def normalize_protein(value: str) -> str:
    protein = str(value)
    if protein.startswith("at_"):
        protein = "atAHAS_" + protein[3:]
    elif protein.startswith("ecII_"):
        protein = "ecAHASII_" + protein[5:]
    protein = protein.replace("-", "_")
    if protein.endswith("_wt") or protein.endswith("_WT"):
        protein = protein[:-3] + "_WT"
    return protein


class ResidueFilter(Select):
    def __init__(self, keep: set[int]):
        self.keep = keep

    def accept_residue(self, residue):
        return int(id(residue) in self.keep)


def read_receptor(path: Path) -> dict:
    structure = PDBParser(QUIET=True).get_structure("target", str(path))
    model = structure[0]
    residues = [residue for chain in model for residue in chain]
    atoms = [atom for residue in residues for atom in residue.get_atoms() if atom.element.upper() not in {"H", "D"}]
    return {"structure": structure, "model": model, "residues": residues,
            "neighbor_search": NeighborSearch(atoms), "atoms": atoms}


def pose_ligand(path: Path) -> tuple[Chem.Mol, np.ndarray]:
    records = list(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True, strictParsing=True))
    if len(records) != 1 or records[0] is None or records[0].GetNumConformers() != 1:
        raise ValueError(f"expected one valid pose conformer: {path}")
    pose = records[0]
    heavy = Chem.RemoveHs(Chem.Mol(pose))
    if heavy.GetNumAtoms() == 0:
        raise ValueError(f"pose has no heavy atoms: {path}")
    coords = np.asarray(heavy.GetConformer().GetPositions(), dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError(f"non-finite pose coordinates: {path}")
    return heavy, coords


def graph_for_pair(receptor_data: dict, pose_coords: np.ndarray, crop_path: Path) -> tuple[str, dict]:
    search = receptor_data["neighbor_search"]
    near8: set[int] = set()
    near5: set[int] = set()
    for point in pose_coords:
        near8.update(id(residue) for residue in search.search(point, 8.0, level="R"))
        near5.update(id(residue) for residue in search.search(point, 5.0, level="R"))

    io = PDBIO()
    io.set_structure(receptor_data["structure"])
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(crop_path), ResidueFilter(near8))

    nodes = []
    for chain in receptor_data["model"]:
        for residue in chain:
            if residue.id[0] != " " or id(residue) not in near8 or "CA" not in residue:
                continue
            ca = residue["CA"].coord.astype(np.float64)
            nodes.append({
                "id": len(nodes), "type": AA_INDEX.get(residue.resname.upper(), 0),
                "in_pocket": int(id(residue) in near5), "chain": chain.id,
                "resseq": int(residue.id[1]), "coord": ca,
            })
    if not nodes:
        raise ValueError("8A crop contains no CA protein residues")

    coords = np.asarray([node["coord"] for node in nodes], dtype=np.float64)
    ca_dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    edges: list[tuple[int, int, int, float]] = []
    bonded: set[tuple[int, int]] = set()
    for i in range(len(nodes) - 1):
        left, right = nodes[i], nodes[i + 1]
        if left["chain"] == right["chain"] and right["resseq"] == left["resseq"] + 1 and ca_dist[i, i + 1] < 4.5:
            edges.append((i, i + 1, 1, float(ca_dist[i, i + 1])))
            bonded.add((i, i + 1))
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            distance = float(ca_dist[i, j])
            if distance < 10.0 and (i, j) not in bonded:
                edges.append((i, j, 0, distance))

    text = ["NODES"]
    for node in nodes:
        x, y, z = node["coord"]
        text.append(f"{node['id']} {node['type']} {node['in_pocket']} {x:.6f} {y:.6f} {z:.6f}")
    text.append("EDGES")
    text.extend(f"{i} {j} {bond} {distance:.6f}" for i, j, bond, distance in edges)

    inter_dist = np.linalg.norm(coords[:, None, :] - pose_coords[None, :, :], axis=2)
    interaction_edges = int(((inter_dist > 0) & (inter_dist < 20.0)).sum())
    if interaction_edges == 0:
        raise ValueError("pose and receptor graph have no CA/heavy-atom contacts below 20A")
    return "\n".join(text) + "\n", {
        "protein_node_count_8A": len(nodes),
        "in_pocket_node_count_5A": sum(node["in_pocket"] for node in nodes),
        "protein_edge_count_10A": len(edges),
        "pose_interaction_edge_count_20A": interaction_edges,
        "minimum_CA_pose_distance_A": float(inter_dist.min()),
        "pocket_receptor_pdb": str(crop_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--asset_root", type=Path, default=ASSET_ROOT)
    parser.add_argument("--graph_dict", type=Path, default=GRAPH_DICT_PATH)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    parser.add_argument("--expected_rows", type=int, default=2448)
    args = parser.parse_args()
    rows = pd.read_csv(args.manifest).fillna("")
    if len(rows) != args.expected_rows or rows["ml_sample_id"].astype(str).duplicated().any():
        raise ValueError(f"expected {args.expected_rows} unique pose pairs, found {len(rows)}")
    receptor_cache: dict[str, dict] = {}
    graph_dict: dict[str, str] = {}
    audit = []
    for idx, row in enumerate(rows.to_dict("records"), start=1):
        receptor_path = Path(str(row["receptor_path"]))
        pose_path = Path(str(row["ligand_pose_sdf"]))
        if not receptor_path.is_file() or not pose_path.is_file():
            raise FileNotFoundError(f"missing receptor or pose for {row['ml_sample_id']}")
        receptor_data = receptor_cache.setdefault(str(receptor_path), None)
        if receptor_data is None:
            receptor_data = read_receptor(receptor_path)
            receptor_cache[str(receptor_path)] = receptor_data
        pose, pose_coords = pose_ligand(pose_path)
        expected = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if expected is None:
            raise ValueError(f"invalid canonical SMILES for {row['ml_sample_id']}")
        expected = Chem.RemoveHs(expected)
        stereo_specified = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in expected.GetAtoms()) or any(
            bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in expected.GetBonds()
        )
        if expected.GetNumAtoms() != pose.GetNumAtoms() or len(
            pose.GetSubstructMatch(expected, useChirality=stereo_specified)
        ) != expected.GetNumAtoms():
            raise ValueError(f"pose connectivity differs from canonical label for {row['ml_sample_id']}")
        key = f"{normalize_protein(str(row['Protein']))}_{row['Ligand']}.graph"
        if key in graph_dict:
            raise ValueError(f"duplicate graph key {key}")
        crop_path = args.asset_root / "pockets" / str(row["Protein"]) / f"{row['Ligand']}.pdb"
        graph_text, stats = graph_for_pair(receptor_data, pose_coords, crop_path)
        graph_path = args.asset_root / "text" / str(row["Protein"]) / f"{row['Ligand']}.graph"
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        graph_path.write_text(graph_text, encoding="ascii")
        graph_dict[key] = graph_text
        audit.append({
            "ml_sample_id": row["ml_sample_id"], "Protein": row["Protein"], "Ligand": row["Ligand"],
            "target_accession": row["target_accession"], "variant_as_source": row["variant_as_source"],
            "protein_sequence_length": len(str(row["protein_sequence"])), "canonical_smiles": row["canonical_smiles"],
            "ligand_pose_sdf": str(pose_path), "receptor_path": str(receptor_path),
            "graph_key": key, "graph_text_path": str(graph_path), **stats,
        })
        if idx % 100 == 0 or idx == len(rows):
            print(f"GRAPH {idx}/{len(rows)}", flush=True)

    args.graph_dict.parent.mkdir(parents=True, exist_ok=True)
    with args.graph_dict.open("wb") as handle:
        pickle.dump(graph_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(args.audit, index=False, encoding="utf-8-sig")
    print(f"Built {len(graph_dict)} pose-specific receptor graphs: {args.graph_dict}", flush=True)


if __name__ == "__main__":
    main()
