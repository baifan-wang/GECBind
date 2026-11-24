import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import glob
import hashlib
import json
import os
import pickle
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from atom_features import (
    ATOM_FEATURE_DIM,
    ATOM_FEATURE_SCHEMA_VERSION,
    atom_feature_schema_hash,
    atom_features,
    validate_atom_features,
)
from utils import BondTypeIndexer, ProteinGraph, parse_protein_graph
from rdkit import Chem

# 正式 Dataset / 图缓存版本（P03 冻结；与 atomfeat 绑定）
DATASET_VERSION = "dataset_atomfeat"
GRAPH_CACHE_SCHEMA_VERSION = "graph_cache_atomfeat"
GRAPH_CACHE_MANIFEST_NAME = "graph_cache_manifest.json"
POSE_DISTANCE_GEOMETRY_SCHEMA = "protein_ligand_pose_distance_bins_v1"
POSE_SELECTION_POLICY = "single_record_sdf"
N_NODE_FEATS = 2 + ProteinGraph.naa + ATOM_FEATURE_DIM  # 2 + 23 + 41 = 66

# D02: 语言模型嵌入缓存（L01/L02 产物）schema
EMBEDDING_CACHE_SCHEMA_VERSION = "lm_cache_manifest"
EMBEDDING_INDEX_SCHEMA_VERSION = "index"
EMBEDDING_SHARD_SCHEMA_VERSION = "shard"
PROTEIN_EMBEDDING_DIM = 1280
LIGAND_EMBEDDING_DIM = 768


def resolve_ligand_pose_sdf_path(value, csv_file: str) -> str:
    """把CSV中的单pose SDF路径解析为绝对路径；相对路径以CSV目录为基准。"""
    if pd.isna(value) or not str(value).strip():
        raise ValueError("ligand pose SDF path is missing")
    path = os.path.expanduser(str(value).strip())
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(csv_file)), path)
    return os.path.abspath(path)


def split_name_from_csv(csv_file: str) -> Optional[str]:
    """从 pocket CSV 文件名推断划分名（train/val/test）。"""
    base = os.path.basename(csv_file)
    lowered = base.lower()
    for s in ("train", "val", "test"):
        if (
            base.startswith(s)
            or lowered.startswith(s)
            or f"_{s}_" in lowered
            or f"_{s}" in lowered
        ):
            return s
    return None


def load_embedding_cache_index(cache_dir: str) -> Tuple[dict, dict]:
    """读取嵌入缓存 manifest + index 并校验 schema。"""
    manifest_path = os.path.join(cache_dir, "manifest.json")
    index_path = os.path.join(cache_dir, "index.json")
    for path in (manifest_path, index_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"embedding cache missing {path} ({cache_dir})")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    if manifest.get("schema_version") != EMBEDDING_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"embedding cache schema mismatch: manifest schema_version "
            f"{manifest.get('schema_version')!r} != {EMBEDDING_CACHE_SCHEMA_VERSION!r} "
            f"({cache_dir})"
        )
    if index.get("schema_version") != EMBEDDING_INDEX_SCHEMA_VERSION:
        raise ValueError(
            f"embedding index schema mismatch: {index.get('schema_version')!r} "
            f"!= {EMBEDDING_INDEX_SCHEMA_VERSION!r} ({cache_dir})"
        )
    return manifest, index


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_embedding_cache(
    cache_dir: str, expected_dim: int, label: str
) -> Tuple[dict, dict]:
    """把嵌入缓存全部加载为 {key: float16 tensor}；严格校验形状/dtype/有限性/键唯一。"""
    manifest, index = load_embedding_cache_index(cache_dir)
    cache_dtype = manifest.get("cache_dtype")
    if cache_dtype not in ("float16", "float32"):
        raise ValueError(
            f"{label} embedding cache dtype {cache_dtype!r} not supported ({cache_dir})"
        )
    embeddings = {}
    declared_dtype = torch.float16 if cache_dtype == "float16" else torch.float32
    indexed_files = [sh["file"] for sh in index.get("shards", [])]
    actual_files = [os.path.basename(p) for p in sorted(
        glob.glob(os.path.join(cache_dir, "shard_*.pt"))
    )]
    if indexed_files != actual_files:
        raise ValueError(
            f"{label} embedding shard list mismatch: "
            f"index={indexed_files!r} actual={actual_files!r}"
        )
    for sh in index["shards"]:
        shard_path = os.path.join(cache_dir, sh["file"])
        data = torch.load(shard_path, map_location="cpu", weights_only=False)
        if data.get("schema_version") != EMBEDDING_SHARD_SCHEMA_VERSION:
            raise ValueError(
                f"{label} shard schema mismatch: {data.get('schema_version')!r} "
                f"({sh['file']})"
            )
        keys = data["keys"]
        arr = data["embeddings"]
        if arr.dim() != 2 or arr.shape[1] != expected_dim:
            raise ValueError(
                f"{label} shard {sh['file']} shape {tuple(arr.shape)} != (N, {expected_dim})"
            )
        if arr.dtype != declared_dtype:
            raise ValueError(
                f"{label} shard {sh['file']} dtype {arr.dtype} != "
                f"manifest {declared_dtype}"
            )
        if not torch.isfinite(arr).all():
            raise ValueError(f"{label} shard {sh['file']} contains non-finite values")
        if len(keys) != arr.shape[0]:
            raise ValueError(
                f"{label} shard {sh['file']} keys {len(keys)} != rows {arr.shape[0]}"
            )
        if sh.get("n") != len(keys) or sh.get("keys") != keys:
            raise ValueError(f"{label} shard {sh['file']} does not match index metadata")
        recorded_sha = sh.get("sha256")
        if isinstance(recorded_sha, str) and len(recorded_sha) == 64:
            h = hashlib.sha256()
            h.update(json.dumps(keys, sort_keys=True).encode("utf-8"))
            h.update(arr.numpy().tobytes())
            if h.hexdigest() != recorded_sha:
                raise ValueError(f"{label} shard {sh['file']} SHA-256 mismatch")
        for k, vec in zip(keys, arr):
            if k in embeddings:
                raise ValueError(f"{label} embedding cache has duplicate key {k!r}")
            embeddings[k] = vec
    return embeddings, manifest


def load_protein_key_map(csv_path: Optional[str] = None, split: Optional[str] = None) -> dict:
    """UniProt → full_sequence_sha256（D01 实体映射）。"""
    if csv_path is None:
        if split is None:
            raise ValueError("protein_key_map_csv or split required")
        csv_path = os.path.join("artifacts", "manifests", f"d01_mapping_{split}.csv")
    df = pd.read_csv(csv_path)
    normalized = df.assign(
        UniProt=df["UniProt"].astype(str).str.strip(),
        full_sequence_sha256=df["full_sequence_sha256"].astype(str).str.strip(),
    )
    conflicts = normalized.groupby("UniProt")["full_sequence_sha256"].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        raise ValueError(f"protein key map has conflicting UniProt rows: {list(conflicts.index[:5])}")
    return (
        normalized.drop_duplicates("UniProt")
        .set_index("UniProt")["full_sequence_sha256"]
        .to_dict()
    )


def load_ligand_key_map(csv_path: Optional[str] = None) -> dict:
    """Ligand(CHEMBL id) → 缓存键（D02 派生表，键规则与 L02 一致）。"""
    if csv_path is None:
        csv_path = os.path.join("artifacts", "manifests", "d02_ligand_cache_keys.csv")
    df = pd.read_csv(csv_path)
    normalized = df.assign(
        Ligand=df["Ligand"].astype(str).str.strip(),
        cache_key=df["cache_key"].astype(str).str.strip(),
    )
    conflicts = normalized.groupby("Ligand")["cache_key"].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        raise ValueError(f"ligand key map has conflicting Ligand rows: {list(conflicts.index[:5])}")
    return (
        normalized.drop_duplicates("Ligand")
        .set_index("Ligand")["cache_key"]
        .to_dict()
    )


def current_graph_cache_expected(conv) -> dict:
    """当前运行时代码期望的缓存身份（用于加载时严格校验）。"""
    expected = {
        "schema_version": GRAPH_CACHE_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "atom_feature_schema_version": ATOM_FEATURE_SCHEMA_VERSION,
        "atom_feature_schema_hash": atom_feature_schema_hash(),
        "n_node_feats": conv.n_node_feats,
        "n_edge_feats": conv.n_edge_feats,
        "n_edge_feats_prot": conv.n_edge_feats_prot,
        "n_edge_feats_comp": conv.n_edge_feats_comp,
        "max_distance": conv.max_distance,
        "n_distance_bins": conv.n_distance_bins,
        "pocket_only": conv.pocket_only,
    }
    if conv.ligand_pose_column:
        expected.update({
            "geometry_schema": POSE_DISTANCE_GEOMETRY_SCHEMA,
            "ligand_pose_column": conv.ligand_pose_column,
            "pose_selection_policy": POSE_SELECTION_POLICY,
        })
    return expected


def graph_cache_manifest_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, GRAPH_CACHE_MANIFEST_NAME)


def read_graph_cache_manifest(cache_dir: str) -> dict:
    """读取缓存 manifest；缺失视为旧缓存并明确拒绝。"""
    path = graph_cache_manifest_path(cache_dir)
    if not os.path.exists(path):
        raise ValueError(
            f"Graph cache {cache_dir!r} has no {GRAPH_CACHE_MANIFEST_NAME}. "
            "Old 24-dim caches are incompatible with atomfeat; "
            "rebuild with precompute_graphs.py."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_graph_cache_manifest(manifest: dict, expected: dict):
    """manifest 与当前 schema 不一致时明确失败，绝不静默兼容。"""
    keys = [
        "schema_version",
        "dataset_version",
        "atom_feature_schema_version",
        "atom_feature_schema_hash",
        "n_node_feats",
        "n_edge_feats",
        "n_edge_feats_prot",
        "n_edge_feats_comp",
        "max_distance",
        "n_distance_bins",
        "pocket_only",
    ]
    keys.extend(key for key in (
        "geometry_schema", "ligand_pose_column", "pose_selection_policy"
    ) if key in expected)
    errors = []
    for key in keys:
        if manifest.get(key) != expected.get(key):
            errors.append(
                f"{key}: manifest={manifest.get(key)!r} expected={expected.get(key)!r}"
            )
    if errors:
        raise ValueError(
            "Graph cache manifest mismatch (rebuild cache for atomfeat): "
            + "; ".join(errors)
        )


N_PROTEIN_EXTRA_NODE_FEATS = 4


def load_protein_node_meta(path: Optional[str]) -> Optional[dict]:
    """加载蛋白节点级附加特征缓存 Dict[graph_key, Tensor[n_raw_nodes, 2]]。"""
    if not path:
        return None
    with open(path, "rb") as f:
        meta = pickle.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"protein_node_meta_pkl must contain a dict: {path}")
    return meta


class ComplexTensorConverter:
    def __init__(self, mol_dict: dict, max_distance: float = 10, n_distance_bins: int = 10,
                 pocket_only: bool = True, ligand_pose_column: Optional[str] = None,
                 protein_extra_node_feats: int = 0, protein_node_meta: Optional[dict] = None):
        if protein_extra_node_feats not in (0, N_PROTEIN_EXTRA_NODE_FEATS):
            raise ValueError(
                f"protein_extra_node_feats must be 0 or {N_PROTEIN_EXTRA_NODE_FEATS}, "
                f"got {protein_extra_node_feats}"
            )
        self.mol_dict = mol_dict
        self.max_distance = max_distance
        self.n_distance_bins = n_distance_bins
        self.pocket_only = pocket_only
        self.ligand_pose_column = ligand_pose_column
        self.protein_extra_node_feats = int(protein_extra_node_feats)
        self.protein_node_meta = protein_node_meta or {}
        self.bondIndexer = BondTypeIndexer()
        self.base_node_feats = 2 + ProteinGraph.naa + ATOM_FEATURE_DIM
        self.n_node_feats = self.base_node_feats + self.protein_extra_node_feats
        self.n_edge_feats_prot = 1 + self.n_distance_bins
        self.n_edge_feats_comp = self.bondIndexer.nbonds
        self.n_edge_feats = self.n_edge_feats_prot + self.n_edge_feats_comp + 1
        self.atom_feature_schema_version = ATOM_FEATURE_SCHEMA_VERSION
        self.atom_feature_schema_hash = atom_feature_schema_hash()
        self.cache = {}  # 添加缓存字典
        self._precompute_bin_edges()  # 预计算距离分箱边界

    def _precompute_bin_edges(self):
        """预计算距离分箱边界以提高效率"""
        self.bin_width = self.max_distance / self.n_distance_bins
        self.bin_edges = torch.linspace(0, self.max_distance, self.n_distance_bins + 1)

    @staticmethod
    def _pose_coords_for_mol(pose_sdf_path: str, mol) -> torch.Tensor:
        """读一个单记录 docking SDF，并按输入拓扑的原子顺序返回重原子坐标。"""
        pose_sdf_path = os.path.abspath(os.fspath(pose_sdf_path))
        if not os.path.isfile(pose_sdf_path):
            raise FileNotFoundError(f"ligand pose SDF does not exist: {pose_sdf_path}")
        records = list(Chem.SDMolSupplier(
            pose_sdf_path, removeHs=False, sanitize=True, strictParsing=True
        ))
        if len(records) != 1 or records[0] is None:
            raise ValueError(
                f"expected exactly one valid pose record in {pose_sdf_path}; "
                f"found {len(records)} record(s). Select one pose into a single-record SDF."
            )
        pose = records[0]
        if pose.GetNumConformers() != 1:
            raise ValueError(
                f"expected exactly one conformer in {pose_sdf_path}; "
                f"found {pose.GetNumConformers()}"
            )

        expected_heavy = Chem.RemoveAllHs(Chem.Mol(mol))
        pose_heavy = Chem.RemoveAllHs(Chem.Mol(pose))
        if expected_heavy.GetNumAtoms() != pose_heavy.GetNumAtoms():
            raise ValueError(
                f"pose heavy-atom count {pose_heavy.GetNumAtoms()} != "
                f"ligand topology count {expected_heavy.GetNumAtoms()} "
                f"({pose_sdf_path})"
            )
        if expected_heavy.GetNumBonds() != pose_heavy.GetNumBonds():
            raise ValueError(f"pose connectivity does not match ligand topology: {pose_sdf_path}")

        stereo_specified = any(
            atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            for atom in expected_heavy.GetAtoms()
        ) or any(
            bond.GetStereo() != Chem.BondStereo.STEREONONE
            for bond in expected_heavy.GetBonds()
        )
        atom_match = pose_heavy.GetSubstructMatch(
            expected_heavy, useChirality=stereo_specified
        )
        if len(atom_match) != expected_heavy.GetNumAtoms():
            stereo_note = " including specified stereochemistry" if stereo_specified else ""
            raise ValueError(
                f"pose molecular graph{stereo_note} does not match ligand topology: "
                f"{pose_sdf_path}"
            )

        pose_coords = torch.tensor(
            pose_heavy.GetConformer().GetPositions(), dtype=torch.float32
        )
        if not torch.isfinite(pose_coords).all():
            raise ValueError(f"pose contains non-finite coordinates: {pose_sdf_path}")
        return pose_coords[torch.tensor(atom_match, dtype=torch.long)]

    def __call__(self, receptor_file_content: str, smiles: str,
                 ligand_pose_sdf: Optional[str] = None,
                 graph_key: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """将受体-配体复合物转换为张量表示"""
        if self.ligand_pose_column and not ligand_pose_sdf:
            raise ValueError(
                f"geometry mode requires a per-row pose path in "
                f"{self.ligand_pose_column!r}"
            )
        if not self.ligand_pose_column and ligand_pose_sdf:
            raise ValueError(
                "ligand_pose_sdf was provided but geometry mode is disabled; "
                "configure ligand_pose_column explicitly"
            )
        pose_path = os.path.abspath(os.fspath(ligand_pose_sdf)) if ligand_pose_sdf else None
        if pose_path and not os.path.isfile(pose_path):
            raise FileNotFoundError(f"ligand pose SDF does not exist: {pose_path}")
        cache_key = (
            id(receptor_file_content),
            smiles,
            pose_path,
            graph_key if self.protein_node_meta else None,
        )
        if cache_key in self.cache:
            return self.cache[cache_key]

        graph = parse_protein_graph(receptor_file_content)
        filtered_pairs = [
            (idx, node) for idx, node in enumerate(graph.nodes)
            if not self.pocket_only or node['in_pocket'] == 1
        ]
        filtered_indices = [idx for idx, _ in filtered_pairs]
        filtered_nodes = [node for _, node in filtered_pairs]
        node_mapping = {node['id']: idx for idx, node in enumerate(filtered_nodes)}
        
        mol = self.mol_dict.get(smiles) or Chem.MolFromSmiles(smiles)
        if mol is None:
            raise RuntimeError(f"Cannot parse SMILES: {smiles}")
        ligand_heavy_atom_indices = torch.tensor(
            [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1],
            dtype=torch.long,
        )
        ligand_coords = (
            self._pose_coords_for_mol(pose_path, mol) if pose_path is not None else None
        )
        n_prot = len(filtered_nodes)
        n_comp = mol.GetNumAtoms()
        n_total = n_prot + n_comp

        # 节点特征矩阵
        h = torch.zeros((n_total, self.n_node_feats), dtype=torch.float32)
        
        # 蛋白质节点特征
        prot_indices = torch.arange(n_prot)
        h[prot_indices, 0] = 1.0  # 节点类型 [1, 0]
        prot_types = torch.tensor(
            [node['type'] for node in filtered_nodes], dtype=torch.long
        )
        h[prot_indices, 2 + prot_types] = 1.0  # 蛋白残基 one-hot 块（23 维）
        if self.protein_extra_node_feats > 0 and n_prot > 0:
            extra_start = self.base_node_feats
            h[prot_indices, extra_start + 0] = torch.tensor(
                [float(node['in_pocket']) for node in filtered_nodes],
                dtype=torch.float32,
            )
            if ligand_coords is not None and len(ligand_coords) > 0:
                prot_xyz = torch.tensor(
                    [[node['x'], node['y'], node['z']] for node in filtered_nodes],
                    dtype=torch.float32,
                )
                min_lig_dist = torch.cdist(prot_xyz, ligand_coords).min(dim=1).values
                h[prot_indices, extra_start + 1] = torch.exp(-min_lig_dist / 4.0)
            if self.protein_node_meta:
                if not graph_key or graph_key not in self.protein_node_meta:
                    raise KeyError(f"missing protein_node_meta for graph_key={graph_key!r}")
                raw_meta = self.protein_node_meta[graph_key]
                if len(raw_meta) != len(graph.nodes):
                    raise ValueError(
                        f"protein_node_meta length mismatch for {graph_key!r}: "
                        f"{len(raw_meta)} != {len(graph.nodes)}"
                    )
                idx_t = torch.tensor(filtered_indices, dtype=torch.long)
                h[prot_indices, extra_start + 2:extra_start + 4] = raw_meta[idx_t].float()
        
        # 配体原子特征
        comp_indices = torch.arange(n_prot, n_total)
        h[comp_indices, 1] = 1.0  # 节点类型 [0, 1]
        ligand_feats = torch.tensor(
            [atom_features(atom) for atom in mol.GetAtoms()],
            dtype=torch.float32,
        )
        if ligand_feats.shape[1] != ATOM_FEATURE_DIM:
            raise ValueError(
                f"atomfeat dimension mismatch: got {ligand_feats.shape[1]}, "
                f"expected {ATOM_FEATURE_DIM} (smiles={smiles})"
            )
        h[comp_indices, 2 + ProteinGraph.naa:self.base_node_feats] = ligand_feats

        # 处理蛋白质边缘
        filtered_edges = [
            {'node1_id': node_mapping[edge['node1_id']], 
             'node2_id': node_mapping[edge['node2_id']], 
             'is_bond': edge['is_bond'], 
             'distance': edge['distance']} 
            for edge in graph.edges 
            if edge['node1_id'] in node_mapping and edge['node2_id'] in node_mapping
        ]
        
        # 添加缺失的距离边缘
        existing_pairs = {(d['node1_id'], d['node2_id']) for d in filtered_edges}
        n = len(filtered_nodes)
        
        # 使用向量化计算距离
        coords = torch.tensor([[node['x'], node['y'], node['z']] for node in filtered_nodes], dtype=torch.float32)
        dist_matrix = torch.cdist(coords, coords, p=2)
        
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) not in existing_pairs and (j, i) not in existing_pairs:
                    d = dist_matrix[i, j].item()
                    if 0 < d < self.max_distance:
                        filtered_edges.append({
                            'node1_id': i,
                            'node2_id': j,
                            'is_bond': 0,
                            'distance': float(d),
                        })

        # 构建边缘索引
        edge_index_prot = torch.tensor(
            [[edge['node1_id'], edge['node2_id']] for edge in filtered_edges], 
            dtype=torch.long
        ).reshape(-1, 2)
        
        # 配体边缘
        edge_index_comp = torch.tensor(
            [[bond.GetBeginAtom().GetIdx() + n_prot, bond.GetEndAtom().GetIdx() + n_prot] 
             for bond in mol.GetBonds()], 
            dtype=torch.long
        ).reshape(-1, 2)
        
        # 蛋白质-配体相互作用边缘。几何模式只保留max_distance内的pose接触。
        inter_distances = None
        if ligand_coords is None:
            edge_index_int = torch.tensor(
                [[i, j + n_prot] for i in range(n_prot) for j in range(n_comp)],
                dtype=torch.long
            ).reshape(-1, 2)
        else:
            inter_distance_matrix = torch.cdist(coords, ligand_coords, p=2)
            inter_pairs = torch.nonzero(
                (inter_distance_matrix > 0)
                & (inter_distance_matrix < self.max_distance),
                as_tuple=False,
            )
            if inter_pairs.numel() == 0:
                raise ValueError(
                    f"no protein-ligand pose contacts within max_distance="
                    f"{self.max_distance}; check that pose and receptor graph share "
                    f"the same coordinate frame ({pose_path})"
                )
            inter_distances = inter_distance_matrix[inter_pairs[:, 0], inter_pairs[:, 1]]
            edge_index_int = torch.stack(
                [inter_pairs[:, 0], ligand_heavy_atom_indices[inter_pairs[:, 1]] + n_prot],
                dim=1,
            ).to(torch.long)
        
        edge_index = torch.cat([edge_index_prot, edge_index_comp, edge_index_int], dim=0)

        # 边缘属性
        n_edges_prot = len(filtered_edges)
        n_edges_comp = mol.GetNumBonds()
        n_edges_int = len(edge_index_int)
        n_edges = n_edges_prot + n_edges_comp + n_edges_int
        
        edge_attr = torch.zeros((n_edges, self.n_edge_feats), dtype=torch.float32)

        # 蛋白质边缘属性
        prot_edge_attrs = torch.zeros((n_edges_prot, self.n_edge_feats_prot), dtype=torch.float32)
        prot_edge_attrs[:, 0] = torch.tensor([edge['is_bond'] for edge in filtered_edges], dtype=torch.float32)
        
        # 使用预计算的bin_edges进行距离分箱
        distances = torch.tensor([edge['distance'] for edge in filtered_edges], dtype=torch.float32)
        bin_indices = torch.bucketize(distances, self.bin_edges) - 1
        bin_indices = torch.clamp(bin_indices, 0, self.n_distance_bins - 1)
        prot_edge_attrs[torch.arange(n_edges_prot), bin_indices + 1] = 1.0
        
        edge_attr[:n_edges_prot, :self.n_edge_feats_prot] = prot_edge_attrs

        # 配体边缘属性
        for i, bond in enumerate(mol.GetBonds()):
            bond_type = bond.GetBondType()
            ibond = self.bondIndexer.get(bond_type)
            edge_attr[n_edges_prot + i, self.n_edge_feats_prot + ibond] = 1.0

        # 蛋白质-配体相互作用属性；真实pose距离复用蛋白距离bins，末尾flag保留。
        inter_rows = torch.arange(n_edges_int) + n_edges_prot + n_edges_comp
        if inter_distances is not None:
            inter_bin_indices = torch.bucketize(inter_distances, self.bin_edges) - 1
            inter_bin_indices = torch.clamp(inter_bin_indices, 0, self.n_distance_bins - 1)
            edge_attr[inter_rows, inter_bin_indices + 1] = 1.0
        edge_attr[inter_rows, -1] = 1

        result = (h, edge_index, edge_attr, torch.tensor([len(h), len(edge_attr)], dtype=torch.int32))
        self.cache[cache_key] = result  # 缓存结果
        return result


def expand_compact(item, n_prot_feats, n_edge_feats, geometry_schema=None):
    """把紧凑缓存格式展开为完整张量 (h, edge_index, edge_attr, mask)。"""
    h = item['h']
    edge_index = item['ei'].to(torch.int64)
    n_edges = len(edge_index)
    edge_attr = torch.zeros((n_edges, n_edge_feats), dtype=torch.float32)
    n_prot_edges = item['n1']
    n_comp_edges = item['n2']
    n_inter_edges = item.get('n3', n_edges - n_prot_edges - n_comp_edges)

    if n_prot_edges > 0:
        edge_attr[:n_prot_edges, 0] = item['prot_bond'].float()
        rows = torch.arange(n_prot_edges)
        edge_attr[rows, 1 + item['prot_bin'].long()] = 1.0
    if n_comp_edges > 0:
        rows = torch.arange(n_comp_edges) + n_prot_edges
        columns = n_prot_feats + item['comp_type'].long()
        edge_attr[rows, columns] = 1.0
    if n_inter_edges > 0:
        rows = torch.arange(n_inter_edges) + n_prot_edges + n_comp_edges
        if 'inter_bin' in item:
            edge_attr[rows, 1 + item['inter_bin'].long()] = 1.0
        elif geometry_schema == POSE_DISTANCE_GEOMETRY_SCHEMA:
            raise ValueError("geometric graph cache item is missing inter_bin; rebuild cache")
        edge_attr[rows, -1] = 1.0

    mask = torch.tensor([len(h), len(edge_index)], dtype=torch.int32)
    return h, edge_index, edge_attr, mask


def extract_censored_targets(df: pd.DataFrame) -> torch.Tensor:
    """从 pKi_relation / pKi_value_or_bound 提取 (target_or_bound, is_left_censored)。"""
    required = ("pKi_relation", "pKi_value_or_bound")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"censored_loss requires CSV columns {missing}")
    rel = df["pKi_relation"].astype(str).str.strip()
    bad_rel = sorted(set(rel) - {"=", "<"})
    if bad_rel:
        raise ValueError(f"unsupported pKi_relation values for censored_loss: {bad_rel[:5]}")
    bounds = pd.to_numeric(df["pKi_value_or_bound"], errors="coerce")
    if bounds.isna().any():
        bad_rows = df.index[bounds.isna()].tolist()[:5]
        raise ValueError(f"non-finite pKi_value_or_bound at rows {bad_rows}")
    out = torch.empty((len(df), 2), dtype=torch.float32)
    out[:, 0] = torch.tensor(bounds.to_numpy(), dtype=torch.float32)
    out[:, 1] = torch.tensor(rel.eq("<").to_numpy(), dtype=torch.float32)
    return out


WT_VARIANT_LABELS = {"wildtype", "wild-type", "wild type", "wt", "wahas"}


def compute_wt_delta_targets(df: pd.DataFrame, affinity_column: str):
    """Δ = Affinity − 同配体同物种野生型均值；返回 (delta, mask) 两个 float32 数组。

    只有能在同一 (Ligand, species) 内找到野生型锚点的突变体行才有 Δ；
    野生型行本身与无法配对的行 mask=0，不参与辅助损失。
    """
    delta = np.zeros(len(df), dtype=np.float32)
    mask = np.zeros(len(df), dtype=np.float32)
    if "variant_as_source" not in df.columns or "species_as_source" not in df.columns:
        return delta, mask
    variant = df["variant_as_source"].astype(str).str.strip().str.lower()
    is_wt = variant.isin(WT_VARIANT_LABELS).to_numpy()
    keys = pd.DataFrame({
        "ligand": df["Ligand"].astype(str).to_numpy(),
        "species": df["species_as_source"].astype(str).to_numpy(),
        "value": pd.to_numeric(df[affinity_column], errors="coerce").to_numpy(),
    })
    anchor = keys[is_wt].groupby(["ligand", "species"])["value"].mean()
    if anchor.empty:
        return delta, mask
    ref = anchor.reindex(pd.MultiIndex.from_frame(keys[["ligand", "species"]])).to_numpy()
    y = keys["value"].to_numpy()
    ok = (~is_wt) & np.isfinite(ref) & np.isfinite(y)
    delta[ok] = (y[ok] - ref[ok]).astype(np.float32)
    mask[ok] = 1.0
    return delta, mask


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_file,
        tar_file,
        config,
        mol_dict=None,
        graph_dict=None,
        comparative=False,
        cache_graphs=True,
        training=True,
        cache_dir=None,
        protein_embedding_cache=None,
        ligand_embedding_cache=None,
        protein_key_map_csv=None,
        ligand_key_map_csv=None,
    ):
        self.tar_file_path = tar_file
        self.csv_file_path = csv_file
        self.data = pd.read_csv(csv_file)
        self.comparative = comparative
        self.pocket_only = config.pocket_only
        self.cache_graphs = cache_graphs
        self.training = training
        affinity_columns = getattr(config, 'affinity_column', None)
        if isinstance(affinity_columns, str):
            affinity_columns = [affinity_columns]
        self.aff_cols = list(affinity_columns or [])
        self.protein_col = config.protein_column
        self.compound_col = config.compound_column
        self.ligand_groups = self._ligand_group_ids()
        self.uni_prot_col = getattr(config, "uni_prot_column", "UniProt")
        self.ligand_pose_column = getattr(config, "ligand_pose_column", None)
        if self.ligand_pose_column:
            if self.ligand_pose_column not in self.data.columns:
                raise ValueError(
                    f"geometry mode requires CSV column {self.ligand_pose_column!r}"
                )
            pose_values = self.data[self.ligand_pose_column]
            missing_pose = pose_values.isna() | pose_values.astype(str).str.strip().eq("")
            if missing_pose.any():
                rows = self.data.index[missing_pose].tolist()[:5]
                raise ValueError(
                    f"geometry mode requires a pose SDF for every row; missing rows "
                    f"{rows} in {self.ligand_pose_column!r}"
                )
        self.graph_dict = graph_dict
        protein_extra_node_feats = int(getattr(config, "protein_extra_node_feats", 0))
        protein_node_meta_pkl = getattr(config, "protein_node_meta_pkl", None)
        protein_node_meta = (
            load_protein_node_meta(protein_node_meta_pkl)
            if protein_node_meta_pkl else None
        )
        self.complex_to_tensors = ComplexTensorConverter(
            mol_dict, config.max_distance,
            config.n_distance_bins,
            pocket_only=config.pocket_only,
            ligand_pose_column=self.ligand_pose_column,
            protein_extra_node_feats=protein_extra_node_feats,
            protein_node_meta=protein_node_meta,
        )
        self.n_prot_feats = self.complex_to_tensors.n_edge_feats_prot
        self.n_edge_feats = self.complex_to_tensors.n_edge_feats
        self._cache = self._load_cache(cache_dir) if cache_dir else None

        # D02: 语言模型嵌入缓存（可选；配置后每条样本返回 4 元组）
        self.protein_embedding_cache = (
            protein_embedding_cache
            if protein_embedding_cache is not None
            else getattr(config, "protein_embedding_cache", None)
        )
        self.ligand_embedding_cache = (
            ligand_embedding_cache
            if ligand_embedding_cache is not None
            else getattr(config, "ligand_embedding_cache", None)
        )
        self.protein_key_map_csv = (
            protein_key_map_csv
            if protein_key_map_csv is not None
            else getattr(config, "protein_key_map_csv", None)
        )
        self.ligand_key_map_csv = (
            ligand_key_map_csv
            if ligand_key_map_csv is not None
            else getattr(config, "ligand_key_map_csv", None)
        )
        protein_dim = getattr(config, "protein_embedding_dim", PROTEIN_EMBEDDING_DIM)
        ligand_dim = getattr(config, "ligand_embedding_dim", LIGAND_EMBEDDING_DIM)

        self.protein_embeddings = None
        self.protein_key_map = None
        self.protein_emb_manifest = None
        if self.protein_embedding_cache is not None:
            split = split_name_from_csv(csv_file)
            self.protein_embeddings, self.protein_emb_manifest = load_embedding_cache(
                self.protein_embedding_cache, protein_dim, "protein"
            )
            self.protein_key_map = load_protein_key_map(
                self.protein_key_map_csv, split
            )

        self.ligand_embeddings = None
        self.ligand_key_map = None
        self.ligand_emb_manifest = None
        if self.ligand_embedding_cache is not None:
            self.ligand_embeddings, self.ligand_emb_manifest = load_embedding_cache(
                self.ligand_embedding_cache, ligand_dim, "ligand"
            )
            self.ligand_key_map = load_ligand_key_map(self.ligand_key_map_csv)

        self.censored_loss = bool(getattr(config, "censored_loss", False))
        self._censor_targets = extract_censored_targets(self.data) if self.censored_loss else None
        if bool(getattr(config, "delta_aux", False)) and self.aff_cols:
            delta, mask = compute_wt_delta_targets(self.data, self.aff_cols[0])
            self._delta_targets = torch.as_tensor(delta)
            self._delta_mask = torch.as_tensor(mask)
        else:
            self._delta_targets = None
            self._delta_mask = None

        self.sample_weight_column = getattr(config, "sample_weight_column", None)
        if self.sample_weight_column:
            if self.sample_weight_column not in self.data.columns:
                raise ValueError(
                    f"sample_weight_column {self.sample_weight_column!r} not found in {csv_file}"
                )
            weights = pd.to_numeric(
                self.data[self.sample_weight_column], errors="raise"
            ).to_numpy(dtype=np.float32)
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError(
                    f"sample_weight_column {self.sample_weight_column!r} must be finite and >= 0"
                )
            self._sample_weights = torch.as_tensor(weights, dtype=torch.float32)
        else:
            self._sample_weights = None

        print('Size of the dataset:', len(self.data))

    def _load_cache(self, cache_dir):
        manifest = read_graph_cache_manifest(cache_dir)
        validate_graph_cache_manifest(manifest, current_graph_cache_expected(self.complex_to_tensors))
        if self.ligand_pose_column:
            expected_bindings = [
                [
                    str(row[self.protein_col]),
                    str(row[self.compound_col]),
                    resolve_ligand_pose_sdf_path(
                        row[self.ligand_pose_column], self.csv_file_path
                    ),
                ]
                for _, row in self.data.iterrows()
            ]
            recorded_bindings = (manifest.get("geometry") or {}).get("row_bindings")
            if recorded_bindings != expected_bindings:
                raise ValueError(
                    "Graph cache pose path/row bindings mismatch; rebuild the "
                    "geometry cache from this CSV"
                )
        if manifest.get("n_samples") is not None and manifest.get("n_samples") != len(self.data):
            raise ValueError(
                f"Graph cache manifest n_samples={manifest.get('n_samples')} != "
                f"CSV rows={len(self.data)}"
            )
        recorded_csv_sha = (manifest.get("inputs") or {}).get("csv_sha256")
        actual_csv_sha = sha256_file(self.csv_file_path)
        if recorded_csv_sha and recorded_csv_sha != actual_csv_sha:
            # 允许仅删除标签列的无标签预测 CSV 复用同顺序图缓存。
            cached_csv = (manifest.get("inputs") or {}).get("csv_file")
            same_graph_rows = False
            if cached_csv and os.path.exists(cached_csv):
                cached_df = pd.read_csv(cached_csv)
                graph_cols = [self.protein_col, self.compound_col]
                if self.ligand_pose_column:
                    graph_cols.append(self.ligand_pose_column)
                same_graph_rows = (
                    len(cached_df) == len(self.data)
                    and all(c in cached_df and c in self.data for c in graph_cols)
                    and all(cached_df[c].equals(self.data[c]) for c in graph_cols)
                )
            if same_graph_rows:
                recorded_csv_sha = actual_csv_sha
        if recorded_csv_sha and recorded_csv_sha != actual_csv_sha:
            raise ValueError(
                "Graph cache CSV hash mismatch; cache belongs to different "
                f"content or row order ({cache_dir})"
            )
        files = sorted(glob.glob(os.path.join(cache_dir, 'task_*.pt')))
        if not files:
            raise FileNotFoundError(f'No task_*.pt files found in graph cache: {cache_dir}')

        items = []
        for cache_file in files:
            items.extend(torch.load(cache_file, mmap=True, weights_only=False))

        if len(items) != len(self.data):
            raise ValueError(
                f'Graph cache size mismatch: cache has {len(items)} items, '
                f'CSV has {len(self.data)} rows ({cache_dir})'
            )
        for idx, item in enumerate(items):
            if item['h'].shape[1] != self.complex_to_tensors.n_node_feats:
                raise ValueError(
                    f'Graph cache item {idx} has node dim {item["h"].shape[1]}, '
                    f'expected {self.complex_to_tensors.n_node_feats} '
                    f'(atomfeat). Rebuild cache in a new directory.'
                )
        print(f'Loaded {len(items)} graphs from {len(files)} cache files')
        return items

    def __len__(self):
        return len(self.data)

    _PROTEIN_NAME_MAP = {'at_': 'atAHAS_', 'ecII_': 'ecAHASII_'}

    @staticmethod
    def _normalize_protein(protein: str) -> str:
        """Normalize protein name to match graph_dict key format."""
        for k, v in Dataset._PROTEIN_NAME_MAP.items():
            if protein.startswith(k):
                protein = v + protein[len(k):]
                break
        protein = protein.replace('-', '_')
        if protein.endswith('_wt') or protein.endswith('_WT'):
            protein = protein[:-3] + '_WT'
        return protein

    def row2tensors(self, row, *aff_cols):
        protein = self._normalize_protein(row[self.protein_col])
        smiles = row[self.compound_col]
        ens = self._labels_from_row(row, aff_cols)
        graph_file = protein + '_' + smiles + '.graph'
        if self.cache_graphs and self.graph_dict is not None:
            if graph_file in self.graph_dict:
                graph_key_used = graph_file
                graph_file_content = self.graph_dict[graph_file]
            elif protein + '.graph' in self.graph_dict:
                # Fallback: try {protein}.graph (docking data format)
                graph_key_used = protein + '.graph'
                graph_file_content = self.graph_dict[protein + '.graph']
            else:
                raise KeyError(f'No graph found for protein={protein!r}, ligand={smiles!r}')
        else:
            raise RuntimeError('Online graph construction requires graph_dict')
        pose_path = None
        if self.ligand_pose_column:
            pose_path = resolve_ligand_pose_sdf_path(
                row[self.ligand_pose_column], self.csv_file_path
            )
        complex_tensors = self.complex_to_tensors(
            graph_file_content, smiles, pose_path, graph_key=graph_key_used
        )
        return complex_tensors, torch.tensor(ens, dtype=torch.float32)

    def _protein_embedding(self, row, index):
        up = str(row[self.uni_prot_col]).strip()
        key = self.protein_key_map.get(up)
        if key is None:
            raise ValueError(
                f"No protein cache key for CSV row {index}: "
                f"Protein={row[self.protein_col]!r} UniProt={up!r} "
                f"(protein_key_map={self.protein_key_map_csv!r})"
            )
        emb = self.protein_embeddings.get(key)
        if emb is None:
            raise ValueError(
                f"Missing protein embedding for CSV row {index}: "
                f"Protein={row[self.protein_col]!r} UniProt={up!r} "
                f"key={key!r} (cache={self.protein_embedding_cache!r})"
            )
        return emb

    def _ligand_embedding(self, row, index):
        lig = str(row[self.compound_col]).strip()
        key = self.ligand_key_map.get(lig)
        if key is None:
            raise ValueError(
                f"No ligand cache key for CSV row {index}: "
                f"Ligand={row[self.compound_col]!r} "
                f"(ligand_key_map={self.ligand_key_map_csv!r})"
            )
        emb = self.ligand_embeddings.get(key)
        if emb is None:
            raise ValueError(
                f"Missing ligand embedding for CSV row {index}: "
                f"Ligand={row[self.compound_col]!r} key={key!r} "
                f"(cache={self.ligand_embedding_cache!r})"
            )
        return emb

    @staticmethod
    def _labels_from_row(row, affinity_columns):
        return [0.0 if pd.isna(row[column]) else float(row[column]) for column in affinity_columns]

    def _ligand_group_ids(self):
        """逐行配体组 id（同配体同 id），供同配体排序损失使用。"""
        column = getattr(self, "compound_col", None)
        if not column or column not in self.data.columns:
            return torch.zeros(len(self.data), dtype=torch.long)
        codes, _ = pd.factorize(self.data[column].astype(str))
        return torch.as_tensor(codes, dtype=torch.long)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        ens = self._labels_from_row(row, self.aff_cols)
        ens_tensor = torch.tensor(ens, dtype=torch.float32)
        protein_emb = None
        ligand_emb = None
        if self.protein_embeddings is not None:
            protein_emb = self._protein_embedding(row, index)
        if self.ligand_embeddings is not None:
            ligand_emb = self._ligand_embedding(row, index)
        if self._cache is not None:
            item = self._cache[index]
            complex_tensors = expand_compact(
                item, self.n_prot_feats, self.n_edge_feats,
                geometry_schema=(POSE_DISTANCE_GEOMETRY_SCHEMA
                                 if self.ligand_pose_column else None),
            )
        else:
            complex_tensors, _ = self.row2tensors(row)
        if self._sample_weights is not None:
            censor_item = self._censor_targets[index] if self._censor_targets is not None else None
            group_item = self.ligand_groups[index] if self._censor_targets is not None else None
            delta_item = (
                torch.stack((self._delta_targets[index], self._delta_mask[index]))
                if (self._censor_targets is not None and self._delta_targets is not None)
                else None
            )
            return (
                complex_tensors, protein_emb, ligand_emb, ens_tensor,
                censor_item, group_item, delta_item,
                self._sample_weights[index].unsqueeze(0),
            )
        if self._censor_targets is not None:
            item = (complex_tensors, protein_emb, ligand_emb, ens_tensor,
                    self._censor_targets[index], self.ligand_groups[index])
            if self._delta_targets is not None:
                item = item + (torch.stack(
                    (self._delta_targets[index], self._delta_mask[index])),)
            return item
        return complex_tensors, protein_emb, ligand_emb, ens_tensor

def parse_mask(h, edge_index, mask):
    b, n, _ = h.shape
    node_mask = torch.arange(n).unsqueeze(0).expand(b, n) < mask[:, 0].unsqueeze(1)
    node_mask = node_mask.float().unsqueeze(2)

    b, n, _ = edge_index.shape
    edge_mask = torch.arange(n).unsqueeze(0).expand(b, n) < mask[:, 1].unsqueeze(1)
    edge_mask = edge_mask.float().unsqueeze(2)

    return node_mask, edge_mask

def collate_helper(protein_tensors, ens):
    h_prot = torch.nn.utils.rnn.pad_sequence([p[0] for p in protein_tensors], batch_first=True)
    edge_index_prot = torch.nn.utils.rnn.pad_sequence([p[1] for p in protein_tensors], batch_first=True)
    edge_attr_prot = torch.nn.utils.rnn.pad_sequence([p[2] for p in protein_tensors], batch_first=True)
    mask_prot = torch.stack([p[3] for p in protein_tensors])
    node_mask_prot, edge_mask_prot = parse_mask(h_prot, edge_index_prot, mask_prot)

    return (h_prot, edge_index_prot, edge_attr_prot, node_mask_prot, edge_mask_prot), torch.stack(ens)

# Custom collate function
def custom_collate(batch):
    batch = list(zip(*batch))
    complex_tensors, protein_emb, ligand_emb, ens = batch[:4]
    graphs, ens_stack = collate_helper(complex_tensors, ens)
    if not (all(p is None for p in protein_emb) or all(p is not None for p in protein_emb)):
        raise ValueError("batch contains mixed missing/present protein embeddings")
    if not (all(l is None for l in ligand_emb) or all(l is not None for l in ligand_emb)):
        raise ValueError("batch contains mixed missing/present ligand embeddings")
    prot = None if all(p is None for p in protein_emb) else torch.stack(protein_emb)
    lig = None if all(l is None for l in ligand_emb) else torch.stack(ligand_emb)
    if len(batch) <= 4:
        return graphs, prot, lig, ens_stack
    extras = []
    for col in batch[4:]:
        if all(item is None for item in col):
            extras.append(None)
        elif any(item is None for item in col):
            raise ValueError("batch contains mixed missing/present optional fields")
        else:
            extras.append(torch.stack(col))
    return (graphs, prot, lig, ens_stack, *extras)

def data_loader(*args, **kwargs):
    kwargs['collate_fn'] = custom_collate
    return DataLoader(*args, **kwargs)

_CACHE_UNSET = object()


def create_dataset(
    csv_file,
    tar_file,
    config,
    shuffle=False,
    cache_dir=_CACHE_UNSET,
    drop_last: Optional[bool] = None,
    protein_embedding_cache=None,
    ligand_embedding_cache=None,
    protein_key_map_csv=None,
    ligand_key_map_csv=None,
):
    with open(config.mol_dict, 'rb') as handle:
        mol_dict = pickle.load(handle)
    with open(config.graph_dict, 'rb') as handle:
        graph_dict = pickle.load(handle)

    if cache_dir is _CACHE_UNSET:
        cache_dir = getattr(config, 'cache_dir', None)
    if drop_last is None:
        drop_last = bool(shuffle)

    dataset = Dataset(
        csv_file,
        tar_file,
        config,
        mol_dict=mol_dict,
        graph_dict=graph_dict,
        cache_dir=cache_dir,
        protein_embedding_cache=protein_embedding_cache,
        ligand_embedding_cache=ligand_embedding_cache,
        protein_key_map_csv=protein_key_map_csv,
        ligand_key_map_csv=ligand_key_map_csv,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        collate_fn=custom_collate,
        pin_memory=True,
        prefetch_factor=None,
        persistent_workers=False,
        drop_last=drop_last,
    )
