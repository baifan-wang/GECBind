"""P02: atomfeat 单元测试。

覆盖：特征维度恒定、无 NaN/Inf、正常类别编码、OTHER 类别（稀有元素/越界值）、
schema 顺序与哈希稳定。
"""
import math

import pytest
from rdkit import Chem

import atom_features as af

# 特征块起始索引（与 schema 顺序绑定，若 schema 变更此处必须同步更新）
ELEMENT_START = 0
DEGREE_START = 10
CHARGE_START = 17
HYBRIDIZATION_START = 23
TOTAL_H_START = 29
AROMATIC_IDX = 35
IN_RING_IDX = 36
CHIRAL_START = 37


def test_dimension_fixed():
    assert af.ATOM_FEATURE_DIM == 41
    assert af.atom_feature_dim() == 41
    schema = af.atom_feature_schema()
    assert [b["dim"] for b in schema["feature_blocks"]] == [10, 7, 6, 6, 6, 1, 1, 4]
    assert schema["total_dim"] == 41


@pytest.mark.parametrize(
    "smiles",
    [
        "c1ccccc1",
        "[NH4+]",
        "Clc1ccccc1Br",
        "C[C@H](F)Cl",
        "[Co](N#N)(N#N)(N#N)(N#N)(N#N)N#N",
        "[H]",
        "[C-]#[O+]",
        "C[P+](C)(C)C",
    ],
)
def test_all_valid_atoms_constant_length_finite(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"test molecule failed to parse: {smiles}"
    feats = af.mol_atom_features(mol)
    assert len(feats) == mol.GetNumAtoms()
    for f in feats:
        assert len(f) == af.ATOM_FEATURE_DIM
        assert all(math.isfinite(v) for v in f)
        assert af.validate_atom_features(f)


def test_benzene_aromatic_and_ring():
    mol = Chem.MolFromSmiles("c1ccccc1")
    feats = af.mol_atom_features(mol)
    assert len(feats) == 6
    for f in feats:
        assert f[AROMATIC_IDX] == 1.0
        assert f[IN_RING_IDX] == 1.0
        assert f[ELEMENT_START + 0] == 1.0  # C


def test_charged_molecule():
    mol = Chem.MolFromSmiles("[NH4+]")
    f = af.atom_features(mol.GetAtomWithIdx(0))
    # formal charge +1 -> categories [-2,-1,0,1,2] index 3
    assert f[CHARGE_START + 3] == 1.0
    assert f[CHARGE_START + 2] == 0.0  # charge 0
    # total H = 4 -> categories [0..4] index 4
    assert f[TOTAL_H_START + 4] == 1.0


def test_zwitterion_charges():
    mol = Chem.MolFromSmiles("[C-]#[O+]")
    atoms = list(mol.GetAtoms())
    f_c = af.atom_features(atoms[0])
    f_o = af.atom_features(atoms[1])
    assert f_c[CHARGE_START + 1] == 1.0  # -1 (categories [-2,-1,0,1,2])
    assert f_o[CHARGE_START + 3] == 1.0  # +1


def test_halogen_molecule():
    mol = Chem.MolFromSmiles("Clc1ccccc1Br")
    by_num = {}
    for atom in mol.GetAtoms():
        by_num.setdefault(atom.GetAtomicNum(), atom)
    f_cl = af.atom_features(by_num[17])
    f_br = af.atom_features(by_num[35])
    # element categories [6,7,8,9,15,16,17,35,53]: Cl index 6, Br index 7
    assert f_cl[ELEMENT_START + 6] == 1.0
    assert f_br[ELEMENT_START + 7] == 1.0
    assert f_cl[ELEMENT_START + 9] == 0.0  # not OTHER


def test_chiral_molecule():
    mol = Chem.MolFromSmiles("C[C@H](F)Cl")
    chiral = [a for a in mol.GetAtoms() if a.GetChiralTag() != Chem.CHI_UNSPECIFIED]
    assert len(chiral) == 1
    f = af.atom_features(chiral[0])
    # chiral block: UNSPECIFIED=0, CW=1, CCW=2, OTHER=3
    assert f[CHIRAL_START + 1] == 1.0 or f[CHIRAL_START + 2] == 1.0
    assert f[CHIRAL_START + 3] == 0.0


def test_rare_element_and_degree_other():
    mol = Chem.MolFromSmiles("[Co](N#N)(N#N)(N#N)(N#N)(N#N)N#N")
    co = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 27]
    assert len(co) == 1
    f = af.atom_features(co[0])
    # Co(27) not in element categories -> OTHER index 9
    assert f[ELEMENT_START + 9] == 1.0
    # degree 6 -> degree categories [0..5] OTHER index 6
    assert f[DEGREE_START + 6] == 1.0


def test_explicit_hydrogen_hybridization_other():
    mol = Chem.MolFromSmiles("[H]")
    f = af.atom_features(mol.GetAtomWithIdx(0))
    assert f[ELEMENT_START + 9] == 1.0  # H -> element OTHER
    # S hybridization -> hybridization OTHER index 5
    assert f[HYBRIDIZATION_START + 5] == 1.0


def test_one_hot_other_helper_out_of_range():
    assert af._one_hot_other(99, af.ELEMENT_CATEGORIES)[-1] == 1.0
    assert af._one_hot_other(3, af.FORMAL_CHARGE_CATEGORIES)[-1] == 1.0
    assert af._one_hot_other(7, af.DEGREE_CATEGORIES)[-1] == 1.0
    assert af._one_hot_other(5, af.TOTAL_NUM_HS_CATEGORIES)[-1] == 1.0
    assert af._one_hot_other(6, af.ELEMENT_CATEGORIES)[-1] == 0.0


def test_validate_features_rejects_bad_length_and_nan():
    assert not af.validate_atom_features([0.0] * 40)
    bad = [0.0] * af.ATOM_FEATURE_DIM
    bad[0] = float("nan")
    assert not af.validate_atom_features(bad)
    bad[0] = float("inf")
    assert not af.validate_atom_features(bad)


def test_schema_stable_and_hash_frozen():
    assert af.atom_feature_schema() == af.atom_feature_schema()
    h1 = af.atom_feature_schema_hash()
    h2 = af.atom_feature_schema_hash()
    assert h1 == h2
    assert h1 == "a76a8e768d702c437c223a5366fb1f1542ceed5638837289e845b6f03071d9d7"
    schema = af.atom_feature_schema()
    assert schema["schema_version"] == "atomfeat"
    assert schema["node_feature_layout"]["total_node_dim"] == 66


def test_mol_has_no_other_for_common_organic():
    mol = Chem.MolFromSmiles("CC(=O)O")  # acetic acid
    feats = af.mol_atom_features(mol)
    for f in feats:
        assert f[ELEMENT_START + 9] == 0.0
