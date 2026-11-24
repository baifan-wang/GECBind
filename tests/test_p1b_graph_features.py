"""P1b: 蛋白额外节点特征（in_pocket/配体邻近/序列位置/突变位点）、pocket_attn 池化与部分权重迁移测试。"""
import csv
import math
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

import my_dataset
import my_model
import precompute_graphs


GRAPH_TEXT = """NODES
0 0 1 0.0 0.0 0.0
1 1 0 5.0 0.0 0.0
2 2 1 2.0 0.0 0.0
EDGES
0 1 1 5.0
1 2 1 3.6
"""


def _write_single_atom_sdf(path: Path, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    conf = mol.GetConformer()
    # Translate atom 0 (carbon) to (x, y, z)
    p0 = conf.GetAtomPosition(0)
    dx, dy, dz = x - p0.x, y - p0.y, z - p0.z
    for idx in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (p.x + dx, p.y + dy, p.z + dz))
    w = Chem.SDWriter(str(path))
    w.write(mol)
    w.close()


class P1bGraphFeatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.mol_dict_path = self.root / "mol_dict.pkl"
        self.graph_dict_path = self.root / "graph_dict.pkl"
        self.meta_path = self.root / "node_meta.pkl"
        self.sdf_path = self.root / "pose.sdf"
        self.csv_path = self.root / "samples.csv"

        mol = Chem.MolFromSmiles("C")
        _write_single_atom_sdf(self.sdf_path, 0.0, 0.0, 0.0)
        with self.mol_dict_path.open("wb") as f:
            pickle.dump({"C": mol}, f)
        with self.graph_dict_path.open("wb") as f:
            pickle.dump({"P1_C.graph": GRAPH_TEXT}, f)
        self.meta = {
            "P1_C.graph": torch.tensor([[0.10, 0.0], [0.50, 1.0], [0.90, 1.0]], dtype=torch.float32)
        }
        with self.meta_path.open("wb") as f:
            pickle.dump(self.meta, f)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["Protein", "Ligand", "Affinity", "pose"])
            w.writeheader()
            w.writerow({"Protein": "P1", "Ligand": "C", "Affinity": "5.0", "pose": str(self.sdf_path)})

    def tearDown(self):
        self.tmp.cleanup()

    def test_extra_node_feats_online_and_cached_and_pocket_only(self):
        mol_dict = pickle.loads(self.mol_dict_path.read_bytes())
        graph_dict = pickle.loads(self.graph_dict_path.read_bytes())

        conv_all = my_dataset.ComplexTensorConverter(
            mol_dict, max_distance=20, n_distance_bins=4, pocket_only=False,
            ligand_pose_column="pose", protein_extra_node_feats=4,
            protein_node_meta=self.meta,
        )
        self.assertEqual(conv_all.n_node_feats, 70)
        h_all, _, _, _ = conv_all(graph_dict["P1_C.graph"], "C", str(self.sdf_path), graph_key="P1_C.graph")
        self.assertEqual(tuple(h_all.shape), (4, 70))
        # Extra features on 3 protein nodes: [in_pocket, exp(-d/4), norm_seq_pos, is_mutated]
        self.assertAlmostEqual(float(h_all[0, 66]), 1.0, places=5)
        self.assertAlmostEqual(float(h_all[1, 66]), 0.0, places=5)
        self.assertAlmostEqual(float(h_all[0, 67]), 1.0, places=4)  # d=0
        self.assertAlmostEqual(float(h_all[1, 67]), math.exp(-5.0 / 4.0), places=4)
        self.assertAlmostEqual(float(h_all[2, 67]), math.exp(-2.0 / 4.0), places=4)
        self.assertAlmostEqual(float(h_all[1, 68]), 0.50, places=5)
        self.assertAlmostEqual(float(h_all[2, 69]), 1.0, places=5)
        # Ligand node extra feats stay zero
        self.assertTrue(torch.all(h_all[3, 66:] == 0.0))

        # pocket_only=True should filter node 1 out and slice node_meta indices [0, 2]
        cache_dir = self.root / "cache_70_pocket"
        old_argv = sys.argv
        sys.argv = [
            "precompute_graphs.py",
            "--csv_file", str(self.csv_path),
            "--mol_dict", str(self.mol_dict_path),
            "--graph_dict", str(self.graph_dict_path),
            "--out_dir", str(cache_dir),
            "--pocket_only", "1",
            "--max_distance", "20",
            "--n_distance_bins", "4",
            "--ligand_pose_column", "pose",
            "--protein_extra_node_feats", "4",
            "--protein_node_meta_pkl", str(self.meta_path),
            "--num_workers", "1",
        ]
        try:
            precompute_graphs.main()
        finally:
            sys.argv = old_argv

        items = torch.load(cache_dir / "task_00000.pt", weights_only=False)
        conv_pock = my_dataset.ComplexTensorConverter(
            mol_dict, max_distance=20, n_distance_bins=4, pocket_only=True,
            ligand_pose_column="pose", protein_extra_node_feats=4,
            protein_node_meta=self.meta,
        )
        h_on, ei_on, ea_on, _ = conv_pock(
            graph_dict["P1_C.graph"], "C", str(self.sdf_path), graph_key="P1_C.graph"
        )
        h_ca, ei_ca, ea_ca, _ = my_dataset.expand_compact(
            items[0], conv_pock.n_edge_feats_prot, conv_pock.n_edge_feats,
            geometry_schema=my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA,
        )
        self.assertEqual(tuple(h_on.shape), (3, 70))  # 2 pocket protein + 1 ligand
        self.assertAlmostEqual(float(h_on[1, 68]), 0.90, places=5)
        self.assertTrue(torch.equal(h_on, h_ca))
        self.assertTrue(torch.equal(ei_on, ei_ca))
        self.assertTrue(torch.equal(ea_on, ea_ca))

        # Mixing 70-d cache with 66-d config must fail strictly
        bad_cfg = SimpleNamespace(
            mol_dict=str(self.mol_dict_path), graph_dict=str(self.graph_dict_path),
            cache_dir=None, batch_size=1, num_workers=0, max_distance=20,
            n_distance_bins=4, pocket_only=1, affinity_column=["Affinity"],
            protein_column="Protein", compound_column="Ligand",
            ligand_pose_column="pose", protein_extra_node_feats=0,
        )
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            my_dataset.create_dataset(self.csv_path, None, bad_cfg, cache_dir=str(cache_dir))

    def test_pocket_attn_forward_backward_and_partial_ckpt_load(self):
        base_cfg = SimpleNamespace(
            n_node_feats=66, n_edge_feats=27, n_graph_layers=2, n_hidden_feats=16,
            n_latent_feats=32, n_residual_blocks=2, protein_embedding_dim=1280,
            ligand_embedding_dim=768, fusion_dim=32, head_hidden=16, dropout=0.1,
            fusion_mode="legacy", graph_pool_mode="mean", modalities="full",
            graph_only=False, seed=0, protein_column="Protein", compound_column="Ligand",
            uni_prot_column="UniProt", affinity_column=["Affinity"],
        )
        base_model = my_model.MultimodalAffinityModel(base_cfg)
        ckpt_path = self.root / "base.pth"
        my_model.save_multimodal_checkpoint(str(ckpt_path), base_model, epoch=5)

        p1b_cfg = SimpleNamespace(**vars(base_cfg))
        p1b_cfg.n_node_feats = 70
        p1b_cfg.graph_pool_mode = "pocket_attn"
        p1b_cfg.fusion_mode = "balanced_residual"
        p1b_cfg.protein_embedding_dim = 2560
        p1b_model = my_model.MultimodalAffinityModel(p1b_cfg)

        my_model.load_multimodal_checkpoint(
            str(ckpt_path),
            p1b_model,
            allow_embedding_cache_mismatch=True,
            allow_projection_dim_mismatch=True,
            allow_fusion_arch_mismatch=True,
            allow_graph_arch_mismatch=True,
        )

        src_w = base_model.graph_encoder.gnn.embedding_node.weight.detach()
        dst_w = p1b_model.graph_encoder.gnn.embedding_node.weight.detach()
        self.assertTrue(torch.allclose(dst_w[:, :66], src_w))
        self.assertTrue(torch.allclose(dst_w[:, 66:], torch.zeros_like(dst_w[:, 66:])))

        # Batch size 1 and 4 forward/backward check with active extra channels
        for bs in (1, 4):
            h = torch.zeros(bs, 6, 70)
            h[:, :3, 0] = 1.0
            h[:, :2, 66] = 1.0  # first 2 protein nodes are in_pocket
            h[:, 3:, 1] = 1.0
            ei = torch.randint(0, 6, (bs, 10, 2))
            ea = torch.randn(bs, 10, 27)
            nm = torch.ones(bs, 6, 1)
            em = torch.ones(bs, 10, 1)
            pred = p1b_model((h, ei, ea, nm, em), torch.randn(bs, 2560), torch.randn(bs, 768))
            self.assertEqual(tuple(pred.shape), (bs, 1))
            pred.pow(2).mean().backward()

        dead = {
            "graph_encoder.gnn.embedding_out_edge.weight",
            "graph_encoder.gnn.embedding_out_edge.bias",
        }
        no_grad = {n for n, p in p1b_model.named_parameters() if p.grad is None}
        self.assertEqual(no_grad, dead)


if __name__ == "__main__":
    unittest.main()
