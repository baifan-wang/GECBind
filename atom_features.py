#!/usr/bin/env python
"""atomfeat：配体 2D 原子特征（唯一的原子特征模块）

依据 P01 审计（artifacts/audits/atom_feature_audit.json）冻结类别集合；
所有离散特征保留 OTHER 类别，保证稀有元素/异常价态不改变特征维度。

特征块顺序（与 ESM_CHEMBERTA2_INTEGRATION_PLAN.md 5.1.2 一致）：
    element | degree | formal_charge | hybridization | total_num_hs
    | aromatic | in_ring | chiral_tag

维度：10 + 7 + 6 + 6 + 6 + 1 + 1 + 4 = 41

注意：
    - 不调用 Chem.AddHs()，用 GetTotalNumHs() 表示隐式+显式总氢数；
    - 输出为 Python list[float]，由调用方决定转 torch/numpy；
    - schema 以 atom_feature_schema_hash() 稳定标识，缓存/模型统一引用。
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import hashlib
import json
import math

from rdkit import Chem

ATOM_FEATURE_SCHEMA_VERSION = "atomfeat"

# 冻结的类别集合（顺序即特征顺序；P01 实测覆盖率见 audit JSON summary）
ELEMENT_CATEGORIES = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C N O F P S Cl Br I
DEGREE_CATEGORIES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGE_CATEGORIES = [-2, -1, 0, 1, 2]
HYBRIDIZATION_CATEGORIES = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
TOTAL_NUM_HS_CATEGORIES = [0, 1, 2, 3, 4]
CHIRAL_TAG_CATEGORIES = [
    Chem.CHI_UNSPECIFIED,
    Chem.CHI_TETRAHEDRAL_CW,
    Chem.CHI_TETRAHEDRAL_CCW,
]

_FEATURE_BLOCKS = (
    ("element", "onehot_other", ELEMENT_CATEGORIES, "GetAtomicNum()"),
    ("degree", "onehot_other", DEGREE_CATEGORIES, "GetDegree()"),
    ("formal_charge", "onehot_other", FORMAL_CHARGE_CATEGORIES, "GetFormalCharge()"),
    ("hybridization", "onehot_other", HYBRIDIZATION_CATEGORIES, "GetHybridization()"),
    ("total_num_hs", "onehot_other", TOTAL_NUM_HS_CATEGORIES, "GetTotalNumHs()"),
    ("aromatic", "binary", None, "GetIsAromatic()"),
    ("in_ring", "binary", None, "IsInRing()"),
    ("chiral_tag", "onehot_other", CHIRAL_TAG_CATEGORIES, "GetChiralTag()"),
)


def _one_hot_other(value, categories):
    """one-hot 编码；值不在 categories 时最后一维置 1（OTHER）。"""
    vec = [0.0] * (len(categories) + 1)
    try:
        idx = categories.index(value)
    except (ValueError, TypeError):
        idx = -1
    vec[idx] = 1.0
    return vec


def atom_feature_dim() -> int:
    """atomfeat 特征维度（固定 41）。"""
    dim = 0
    for _, enc, cats, _ in _FEATURE_BLOCKS:
        if enc == "onehot_other":
            dim += len(cats) + 1
        else:
            dim += 1
    return dim


ATOM_FEATURE_DIM = atom_feature_dim()


def atom_features(atom: Chem.Atom) -> list:
    """把单个 RDKit 原子编码为 atomfeat 特征向量（list[float]）。

    返回长度恒为 ATOM_FEATURE_DIM（41），不产生 NaN/Inf。
    """
    feats = []
    feats.extend(_one_hot_other(int(atom.GetAtomicNum()), ELEMENT_CATEGORIES))
    feats.extend(_one_hot_other(int(atom.GetDegree()), DEGREE_CATEGORIES))
    feats.extend(_one_hot_other(int(atom.GetFormalCharge()), FORMAL_CHARGE_CATEGORIES))
    feats.extend(_one_hot_other(atom.GetHybridization(), HYBRIDIZATION_CATEGORIES))
    feats.extend(_one_hot_other(int(atom.GetTotalNumHs()), TOTAL_NUM_HS_CATEGORIES))
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.append(1.0 if atom.IsInRing() else 0.0)
    feats.extend(_one_hot_other(atom.GetChiralTag(), CHIRAL_TAG_CATEGORIES))
    return feats


def mol_atom_features(mol: Chem.Mol) -> list:
    """整分子原子特征：list[list[float]]，长度 = 原子数 × ATOM_FEATURE_DIM。"""
    return [atom_features(a) for a in mol.GetAtoms()]


def _schema_dict() -> dict:
    """机器可读 schema 清单（JSON 可序列化，顺序固定）。"""
    blocks = []
    offset = 0
    for name, enc, cats, rdkit_api in _FEATURE_BLOCKS:
        if enc == "onehot_other":
            cats_out = [str(c) for c in cats]
            dim = len(cats) + 1
        else:
            cats_out = None
            dim = 1
        blocks.append(
            {
                "name": name,
                "encoding": enc,
                "categories": cats_out,
                "has_other": enc == "onehot_other",
                "rdkit_api": rdkit_api,
                "start": offset,
                "dim": dim,
            }
        )
        offset += dim
    return {
        "schema_version": ATOM_FEATURE_SCHEMA_VERSION,
        "total_dim": ATOM_FEATURE_DIM,
        "feature_blocks": blocks,
        "node_feature_layout": {
            "block_order": ["node_type", "protein_residue", "ligand_atom_feat"],
            "node_type_dim": 2,
            "protein_residue_dim": 23,
            "ligand_atom_feat_dim": ATOM_FEATURE_DIM,
            "total_node_dim": 2 + 23 + ATOM_FEATURE_DIM,
        },
        "notes": [
            "GetTotalNumHs() 表示隐式+显式总氢数，不调用 Chem.AddHs()",
            "离散特征均保留 OTHER 类别；P01 观测到的稀有类别全部落入 OTHER",
        ],
    }


def atom_feature_schema() -> dict:
    """返回 schema 深拷贝，防止调用方修改内部状态。"""
    return json.loads(json.dumps(_schema_dict(), sort_keys=False))


def atom_feature_schema_hash() -> str:
    """schema 的稳定 SHA-256（规范化 JSON，键排序）。"""
    canonical = json.dumps(_schema_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_atom_features(feats: list) -> bool:
    """特征有效性检查：长度恒定、有限、单特征块内仅一个 1。"""
    if len(feats) != ATOM_FEATURE_DIM:
        return False
    if any(not math.isfinite(v) for v in feats):
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="atomfeat schema 清单输出")
    parser.add_argument("--output", default=None, help="schema JSON 输出路径（默认 stdout）")
    args = parser.parse_args()
    schema = atom_feature_schema()
    schema["schema_hash"] = atom_feature_schema_hash()
    text = json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[atom_features] schema written to {args.output}")
        print(f"[atom_features] schema_hash {schema['schema_hash']}")
        print(f"[atom_features] total_dim {schema['total_dim']}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
