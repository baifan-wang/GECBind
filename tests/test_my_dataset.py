import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import my_dataset
import my_model


def make_compact_item(node_value=0.0, n_node_feats=66):
    return {
        'h': torch.full((3, n_node_feats), node_value, dtype=torch.float32),
        'ei': torch.tensor([[0, 1], [1, 2], [0, 2], [2, 0]], dtype=torch.int32),
        'prot_bond': torch.tensor([True]),
        'prot_bin': torch.tensor([1], dtype=torch.uint8),
        'comp_type': torch.tensor([2], dtype=torch.uint8),
        'n1': 1,
        'n2': 1,
    }


class CompactGraphTests(unittest.TestCase):
    def test_expand_compact_reconstructs_edge_features(self):
        h, edge_index, edge_attr, mask = my_dataset.expand_compact(
            make_compact_item(),
            n_prot_feats=3,
            n_edge_feats=7,
        )

        self.assertEqual(tuple(h.shape), (3, 66))
        self.assertEqual(edge_index.dtype, torch.int64)
        self.assertEqual(tuple(edge_attr.shape), (4, 7))
        self.assertEqual(edge_attr[0, 0].item(), 1.0)
        self.assertEqual(edge_attr[0, 2].item(), 1.0)
        self.assertEqual(edge_attr[1, 5].item(), 1.0)
        self.assertTrue(torch.equal(edge_attr[2:, -1], torch.ones(2)))
        self.assertTrue(torch.equal(mask, torch.tensor([3, 4], dtype=torch.int32)))

    def test_compact_batch_matches_model_feature_dimensions(self):
        config = SimpleNamespace(
            max_distance=20,
            n_distance_bins=3,
            n_graph_layers=2,
            n_hidden_feats=8,
            n_latent_feats=16,
            n_residual_blocks=1,
        )
        converter = my_dataset.ComplexTensorConverter(
            {},
            max_distance=config.max_distance,
            n_distance_bins=config.n_distance_bins,
        )
        graph = my_dataset.expand_compact(
            make_compact_item(),
            converter.n_edge_feats_prot,
            converter.n_edge_feats,
        )
        batch, _ = my_dataset.collate_helper(
            [graph, graph],
            [torch.tensor([1.0]), torch.tensor([2.0])],
        )

        model = my_model.create_model(config).eval()
        output = model(*batch)
        self.assertEqual(tuple(output.shape), (2, 16))


class CachedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv_path = self.root / 'samples.csv'
        self.mol_dict_path = self.root / 'mol_dict.pkl'
        self.graph_dict_path = self.root / 'graph_dict.pkl'
        self.cache_dir = self.root / 'cache'
        self.cache_dir.mkdir()

        with self.csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['Protein', 'Ligand', 'Affinity'])
            writer.writeheader()
            writer.writerows([
                {'Protein': 'P1', 'Ligand': 'C', 'Affinity': '1.0'},
                {'Protein': 'P2', 'Ligand': 'CC', 'Affinity': ''},
                {'Protein': 'P3', 'Ligand': 'CCC', 'Affinity': '3.0'},
            ])

        with self.mol_dict_path.open('wb') as handle:
            pickle.dump({}, handle)
        with self.graph_dict_path.open('wb') as handle:
            pickle.dump({}, handle)

        torch.save(
            [make_compact_item(float(index)) for index in range(3)],
            self.cache_dir / 'task_00000.pt',
        )

        self.config = SimpleNamespace(
            mol_dict=str(self.mol_dict_path),
            graph_dict=str(self.graph_dict_path),
            cache_dir=None,
            batch_size=2,
            num_workers=0,
            max_distance=20,
            n_distance_bins=2,
            pocket_only=False,
            affinity_column=['Affinity'],
            protein_column='Protein',
            compound_column='Ligand',
        )
        # P03: 缓存必须携带与 atomfeat 一致的 manifest
        conv = my_dataset.ComplexTensorConverter(
            {},
            max_distance=self.config.max_distance,
            n_distance_bins=self.config.n_distance_bins,
            pocket_only=self.config.pocket_only,
        )
        manifest = my_dataset.current_graph_cache_expected(conv)
        manifest['n_samples'] = 3
        with (self.cache_dir / 'graph_cache_manifest.json').open('w', encoding='utf-8') as handle:
            json.dump(manifest, handle)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validation_loader_keeps_last_batch(self):
        loader = my_dataset.create_dataset(
            self.csv_path,
            None,
            self.config,
            shuffle=False,
            cache_dir=self.cache_dir,
            drop_last=False,
        )
        batches = list(loader)

        self.assertEqual(len(batches), 2)
        # D02: 批次为 (graph_tensors, protein_emb, ligand_emb, labels)
        self.assertIsNone(batches[0][1])  # 未配置嵌入缓存 → None
        self.assertIsNone(batches[0][2])
        self.assertEqual(tuple(batches[0][3].shape), (2, 1))
        self.assertEqual(tuple(batches[1][3].shape), (1, 1))
        self.assertEqual(batches[0][3][1, 0].item(), 0.0)

    def test_prediction_dataset_supports_no_affinity_columns(self):
        self.config.affinity_column = None
        loader = my_dataset.create_dataset(
            self.csv_path,
            None,
            self.config,
            cache_dir=self.cache_dir,
            drop_last=False,
        )
        *_, labels = next(iter(loader))
        self.assertEqual(tuple(labels.shape), (2, 0))

    def test_cache_size_mismatch_is_rejected(self):
        torch.save([make_compact_item()], self.cache_dir / 'task_00000.pt')
        with self.assertRaisesRegex(ValueError, 'Graph cache size mismatch'):
            my_dataset.create_dataset(
                self.csv_path,
                None,
                self.config,
                cache_dir=self.cache_dir,
                drop_last=False,
            )


if __name__ == '__main__':
    unittest.main()
