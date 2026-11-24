import csv
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from rdkit import Chem

import my_dataset
import my_model
import precompute_graphs


GRAPH_TEXT = """NODES
0 0 1 0.0 0.0 0.0
1 1 1 15.0 0.0 0.0
EDGES
"""

LIGAND_COORDS = [(1.0, 0.0, 0.0), (2.0, 1.0, 0.0), (3.0, 0.0, 0.0)]


def write_pose(path, coords, atom_order=None):
    mol = Chem.MolFromSmiles("CCO")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom_idx, xyz in enumerate(coords):
        conf.SetAtomPosition(atom_idx, xyz)
    mol.AddConformer(conf)
    if atom_order is not None:
        mol = Chem.RenumberAtoms(mol, atom_order)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def shifted_graph(dx, dy, dz):
    return f"""NODES
0 0 1 {dx} {dy} {dz}
1 1 1 {15.0 + dx} {dy} {dz}
EDGES
"""


def make_model_config(geometry=None):
    return SimpleNamespace(
        n_node_feats=66,
        n_edge_feats=1 + 4 + my_dataset.BondTypeIndexer().nbonds + 1,
        n_graph_layers=2,
        n_hidden_feats=8,
        n_latent_feats=16,
        n_residual_blocks=1,
        protein_embedding_dim=1280,
        ligand_embedding_dim=768,
        fusion_dim=16,
        head_hidden=8,
        dropout=0.0,
        modalities="graph",
        graph_only=True,
        seed=0,
        protein_column="Protein",
        compound_column="Ligand",
        uni_prot_column="UniProt",
        affinity_column=["Affinity"],
        interaction_geometry_schema=geometry,
    )


class PoseGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.pose_path = self.root / "pose.sdf"
        self.moved_pose_path = self.root / "moved_pose.sdf"
        write_pose(self.pose_path, LIGAND_COORDS, atom_order=[2, 1, 0])
        moved = [(x + 4.0, y, z) for x, y, z in LIGAND_COORDS]
        write_pose(self.moved_pose_path, moved, atom_order=[2, 1, 0])
        self.converter = my_dataset.ComplexTensorConverter(
            {"LIG": Chem.MolFromSmiles("CCO")},
            max_distance=10,
            n_distance_bins=4,
            pocket_only=False,
            ligand_pose_column="ligand_pose_sdf",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pose_topology_reorders_atoms_and_uses_source_stereo_policy(self):
        coords = self.converter._pose_coords_for_mol(
            str(self.pose_path), Chem.MolFromSmiles("CCO")
        )
        self.assertTrue(torch.allclose(coords, torch.tensor(LIGAND_COORDS)))

        multi_pose = self.root / "multi_pose.sdf"
        writer = Chem.SDWriter(str(multi_pose))
        for offset in (0.0, 1.0):
            mol = Chem.MolFromSmiles("CCO")
            conf = Chem.Conformer(mol.GetNumAtoms())
            for atom_idx, (x, y, z) in enumerate(LIGAND_COORDS):
                conf.SetAtomPosition(atom_idx, (x + offset, y, z))
            mol.AddConformer(conf)
            writer.write(mol)
        writer.close()
        with self.assertRaisesRegex(ValueError, "exactly one valid pose record"):
            self.converter._pose_coords_for_mol(str(multi_pose), Chem.MolFromSmiles("CCO"))

        wrong_topology = self.root / "wrong_topology.sdf"
        write_pose(wrong_topology, LIGAND_COORDS)
        with self.assertRaisesRegex(ValueError, "does not match ligand topology"):
            self.converter._pose_coords_for_mol(
                str(wrong_topology), Chem.MolFromSmiles("CCN")
            )

    def test_cutoff_bins_translation_and_ligand_pose_changes(self):
        graph = self.converter(GRAPH_TEXT, "LIG", str(self.pose_path))
        h, edge_index, edge_attr, _ = graph
        # Two ligand bonds and three pose contacts; distant protein node is outside cutoff.
        self.assertEqual(len(edge_index), 5)
        self.assertTrue(torch.equal(edge_index[-3:, 0], torch.zeros(3, dtype=torch.long)))
        self.assertTrue(torch.equal(edge_index[-3:, 1], torch.tensor([2, 3, 4])))
        self.assertTrue(torch.equal(edge_attr[-3:, -1], torch.ones(3)))
        self.assertTrue(torch.equal(edge_attr[-3:, 1:5].sum(1), torch.ones(3)))

        explicit_h = my_dataset.ComplexTensorConverter(
            {"LIG": Chem.AddHs(Chem.MolFromSmiles("CCO"))},
            max_distance=10, n_distance_bins=4, pocket_only=False,
            ligand_pose_column="ligand_pose_sdf",
        )(GRAPH_TEXT, "LIG", str(self.pose_path))
        explicit_h_inter = explicit_h[1][explicit_h[2][:, -1] > 0, 1]
        self.assertTrue(torch.all(explicit_h_inter < 2 + 3))

        shifted_pose = self.root / "shifted_pose.sdf"
        shifted_coords = [(x + 100.0, y - 25.0, z + 3.0) for x, y, z in LIGAND_COORDS]
        write_pose(shifted_pose, shifted_coords, atom_order=[2, 1, 0])
        translated = self.converter(
            shifted_graph(100.0, -25.0, 3.0), "LIG", str(shifted_pose)
        )
        self.assertTrue(torch.equal(edge_index, translated[1]))
        self.assertTrue(torch.equal(edge_attr, translated[2]))

        moved = self.converter(GRAPH_TEXT, "LIG", str(self.moved_pose_path))
        self.assertNotEqual(len(moved[1]), len(edge_index))
        self.assertNotEqual(moved[2][-1, 1:5].argmax().item(),
                            edge_attr[-1, 1:5].argmax().item())

        batch, _ = my_dataset.collate_helper([graph], [torch.tensor([1.0])])
        model = my_model.MultimodalAffinityModel(
            make_model_config(my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA)
        ).eval()
        prediction = model(batch)
        self.assertTrue(torch.isfinite(prediction).all())

    def test_geometry_requires_pose_and_legacy_mode_is_unchanged(self):
        with self.assertRaisesRegex(ValueError, "requires a per-row pose"):
            self.converter(GRAPH_TEXT, "LIG")

        legacy = my_dataset.ComplexTensorConverter(
            {"LIG": Chem.MolFromSmiles("CCO")},
            max_distance=10, n_distance_bins=4, pocket_only=False,
        )(GRAPH_TEXT, "LIG")
        self.assertEqual(len(legacy[1]), 2 + 2 * 3)
        self.assertTrue(torch.equal(legacy[2][-6:, -1], torch.ones(6)))
        self.assertTrue(torch.equal(legacy[2][-6:, 1:5], torch.zeros(6, 4)))

    def test_precompute_online_and_compact_geometry_match(self):
        csv_path = self.root / "samples.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["Protein", "Ligand", "Affinity", "ligand_pose_sdf"]
            )
            writer.writeheader()
            writer.writerow({
                "Protein": "P1", "Ligand": "LIG", "Affinity": "1.0",
                "ligand_pose_sdf": str(self.pose_path),
            })
        mol_dict_path = self.root / "mol_dict.pkl"
        graph_dict_path = self.root / "graph_dict.pkl"
        with mol_dict_path.open("wb") as handle:
            pickle.dump({"LIG": Chem.MolFromSmiles("CCO")}, handle)
        with graph_dict_path.open("wb") as handle:
            pickle.dump({"P1_LIG.graph": GRAPH_TEXT}, handle)
        cache_dir = self.root / "cache"
        old_argv = sys.argv
        sys.argv = [
            "precompute_graphs.py", "--csv_file", str(csv_path),
            "--mol_dict", str(mol_dict_path), "--graph_dict", str(graph_dict_path),
            "--out_dir", str(cache_dir), "--pocket_only", "0",
            "--max_distance", "10", "--n_distance_bins", "4",
            "--num_workers", "1", "--ligand_pose_column", "ligand_pose_sdf",
        ]
        try:
            precompute_graphs.main()
        finally:
            sys.argv = old_argv

        manifest = json.loads(
            (cache_dir / "graph_cache_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["geometry_schema"], my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA)
        self.assertEqual(manifest["ligand_pose_column"], "ligand_pose_sdf")
        self.assertEqual(manifest["pose_selection_policy"], my_dataset.POSE_SELECTION_POLICY)
        self.assertEqual(manifest["geometry"]["row_bindings"][0][1], "LIG")

        item = torch.load(cache_dir / "task_00000.pt", weights_only=False)[0]
        cached = my_dataset.expand_compact(
            item, self.converter.n_edge_feats_prot, self.converter.n_edge_feats,
            geometry_schema=my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA,
        )
        online = self.converter(GRAPH_TEXT, "LIG", str(self.pose_path))
        for actual, expected in zip(cached, online):
            self.assertTrue(torch.equal(actual, expected))

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["Protein", "Ligand", "Affinity", "ligand_pose_sdf"]
            )
            writer.writeheader()
            writer.writerow({
                "Protein": "P1", "Ligand": "LIG", "Affinity": "1.0",
                "ligand_pose_sdf": str(self.moved_pose_path),
            })
        old_argv = sys.argv
        sys.argv = [
            "precompute_graphs.py", "--csv_file", str(csv_path),
            "--mol_dict", str(mol_dict_path), "--graph_dict", str(graph_dict_path),
            "--out_dir", str(cache_dir), "--max_distance", "10",
            "--n_distance_bins", "4", "--pocket_only", "0", "--num_workers", "1",
            "--ligand_pose_column", "ligand_pose_sdf",
        ]
        try:
            with self.assertRaisesRegex(ValueError, "pose paths or Protein/Ligand row bindings changed"):
                precompute_graphs.main()
        finally:
            sys.argv = old_argv

    def test_geometry_checkpoint_can_initialize_but_not_masquerade(self):
        old_model = my_model.MultimodalAffinityModel(make_model_config()).eval()
        geometry_model = my_model.MultimodalAffinityModel(
            make_model_config(my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA)
        ).eval()
        self.assertEqual(
            old_model.graph_encoder.gnn.embedding_edge.weight.shape,
            geometry_model.graph_encoder.gnn.embedding_edge.weight.shape,
        )
        checkpoint = {
            "model_arch": old_model.config_meta["model_arch"],
            "model_config": old_model.config_meta,
            "model_state_dict": old_model.state_dict(),
            "epoch": 0,
        }
        checkpoint_path = self.root / "old_checkpoint.pth"
        torch.save(checkpoint, checkpoint_path)
        with self.assertRaisesRegex(ValueError, "interaction_geometry_schema"):
            my_model.load_multimodal_checkpoint(str(checkpoint_path), geometry_model)
        my_model.load_multimodal_checkpoint(
            str(checkpoint_path), geometry_model,
            allow_geometry_semantic_mismatch=True,
        )

    def test_dataset_contract_rejects_missing_pose_column(self):
        csv_path = self.root / "missing_pose_column.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Protein", "Ligand", "Affinity"])
            writer.writeheader()
            writer.writerow({"Protein": "P1", "Ligand": "LIG", "Affinity": "1"})
        config = SimpleNamespace(
            pocket_only=False, max_distance=10, n_distance_bins=4,
            affinity_column=["Affinity"], protein_column="Protein",
            compound_column="Ligand", ligand_pose_column="ligand_pose_sdf",
        )
        with self.assertRaisesRegex(ValueError, "requires CSV column"):
            my_dataset.Dataset(
                str(csv_path), None, config,
                mol_dict={}, graph_dict={}
            )

        blank_path_csv = self.root / "blank_pose_path.csv"
        with blank_path_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["Protein", "Ligand", "Affinity", "ligand_pose_sdf"],
            )
            writer.writeheader()
            writer.writerow({
                "Protein": "P1", "Ligand": "LIG", "Affinity": "1",
                "ligand_pose_sdf": "",
            })
        with self.assertRaisesRegex(ValueError, "requires a pose SDF for every row"):
            my_dataset.Dataset(
                str(blank_path_csv), None, config,
                mol_dict={}, graph_dict={}
            )

    def test_pose_removes_explicit_h_on_nontetrahedral_phosphorus(self):
        mol_with_explicit_h = Chem.AddHs(Chem.MolFromSmiles("C[P@TB1](O)(O)(C)([H])"))
        heavy_mol = Chem.RemoveAllHs(Chem.MolFromSmiles("C[P@TB1](O)(O)(C)([H])"))
        conf = Chem.Conformer(mol_with_explicit_h.GetNumAtoms())
        for idx in range(mol_with_explicit_h.GetNumAtoms()):
            conf.SetAtomPosition(idx, (float(idx) + 1.0, 0.5, -0.5))
        mol_with_explicit_h.AddConformer(conf)

        pose_path = self.root / "phosphinic_pose.sdf"
        writer = Chem.SDWriter(str(pose_path))
        writer.write(mol_with_explicit_h)
        writer.close()

        extracted = self.converter._pose_coords_for_mol(str(pose_path), heavy_mol)
        self.assertEqual(tuple(extracted.shape), (heavy_mol.GetNumAtoms(), 3))
        converter = my_dataset.ComplexTensorConverter(
            {"PH_LIG": heavy_mol},
            max_distance=10,
            n_distance_bins=4,
            pocket_only=False,
            ligand_pose_column="ligand_pose_sdf",
        )
        h, _, _, _ = converter(GRAPH_TEXT, "PH_LIG", str(pose_path))
        self.assertEqual(h.shape[0], 2 + heavy_mol.GetNumAtoms())


if __name__ == "__main__":
    unittest.main()
