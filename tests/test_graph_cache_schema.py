"""P03: 图缓存 schema 版本校验与在线/缓存一致性测试。"""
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

import atom_features as af
import my_dataset
import precompute_graphs

GRAPH_TEXT = """NODES
0 0 1 0.0 0.0 0.0
1 1 1 1.0 0.0 0.0
2 2 0 2.0 0.0 0.0
EDGES
0 1 1 1.0
1 2 1 2.0
"""


class GraphCacheSchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv_path = self.root / 'samples.csv'
        self.mol_dict_path = self.root / 'mol_dict.pkl'
        self.graph_dict_path = self.root / 'graph_dict.pkl'
        self.cache_dir = self.root / 'cache'

        with self.csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['Protein', 'Ligand', 'Affinity'])
            writer.writeheader()
            writer.writerows([
                {'Protein': 'P1', 'Ligand': 'C', 'Affinity': '1.0'},
                {'Protein': 'P2', 'Ligand': 'CC', 'Affinity': '2.0'},
                {'Protein': 'P3', 'Ligand': 'CCO', 'Affinity': '3.0'},
            ])

        mol_dict = {
            'C': Chem.MolFromSmiles('C'),
            'CC': Chem.MolFromSmiles('CC'),
            'CCO': Chem.MolFromSmiles('CCO'),
        }
        with self.mol_dict_path.open('wb') as handle:
            pickle.dump(mol_dict, handle)
        graph_dict = {f'P{i}_{smiles}.graph': GRAPH_TEXT for i, smiles in
                      zip([1, 2, 3], ['C', 'CC', 'CCO'])}
        with self.graph_dict_path.open('wb') as handle:
            pickle.dump(graph_dict, handle)

        self.config = SimpleNamespace(
            mol_dict=str(self.mol_dict_path),
            graph_dict=str(self.graph_dict_path),
            cache_dir=None,
            batch_size=2,
            num_workers=0,
            max_distance=20,
            n_distance_bins=3,
            pocket_only=False,
            affinity_column=['Affinity'],
            protein_column='Protein',
            compound_column='Ligand',
        )
        self.conv = my_dataset.ComplexTensorConverter(
            {},
            max_distance=20,
            n_distance_bins=3,
            pocket_only=False,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _run_precompute(self):
        old_argv = sys.argv
        sys.argv = [
            'precompute_graphs.py',
            '--csv_file', str(self.csv_path),
            '--mol_dict', str(self.mol_dict_path),
            '--graph_dict', str(self.graph_dict_path),
            '--out_dir', str(self.cache_dir),
            '--pocket_only', '0',
            '--max_distance', '20',
            '--n_distance_bins', '3',
            '--num_workers', '1',
        ]
        try:
            precompute_graphs.main()
        finally:
            sys.argv = old_argv

    def test_online_and_cached_graphs_elementwise_equal(self):
        self._run_precompute()
        manifest_path = self.cache_dir / 'graph_cache_manifest.json'
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['schema_version'], my_dataset.GRAPH_CACHE_SCHEMA_VERSION)
        self.assertEqual(manifest['atom_feature_schema_hash'], af.atom_feature_schema_hash())
        self.assertEqual(manifest['n_node_feats'], 66)
        self.assertEqual(manifest['n_samples'], 3)

        items = torch.load(self.cache_dir / 'task_00000.pt', weights_only=False)
        self.assertEqual(len(items), 3)

        mol_dict = pickle.loads(self.mol_dict_path.read_bytes())
        graph_dict = pickle.loads(self.graph_dict_path.read_bytes())
        conv = my_dataset.ComplexTensorConverter(
            mol_dict, max_distance=20, n_distance_bins=3, pocket_only=False
        )
        import pandas as pd
        df = pd.read_csv(self.csv_path)
        for idx, row in df.iterrows():
            key = f"{row['Protein']}_{row['Ligand']}.graph"
            online = conv(graph_dict[key], row['Ligand'])
            cached = my_dataset.expand_compact(
                items[idx], conv.n_edge_feats_prot, conv.n_edge_feats
            )
            h_on, ei_on, ea_on, _ = online
            h_ca, ei_ca, ea_ca, _ = cached
            self.assertTrue(torch.equal(h_on, h_ca), f'row {idx} h mismatch')
            self.assertTrue(torch.equal(ei_on, ei_ca), f'row {idx} ei mismatch')
            self.assertTrue(torch.equal(ea_on, ea_ca), f'row {idx} ea mismatch')

    def test_node_feature_blocks_are_mutually_exclusive(self):
        mol_dict = pickle.loads(self.mol_dict_path.read_bytes())
        graph_dict = pickle.loads(self.graph_dict_path.read_bytes())
        conv = my_dataset.ComplexTensorConverter(
            mol_dict, max_distance=20, n_distance_bins=3, pocket_only=False
        )
        h, _, _, _ = conv(graph_dict['P1_C.graph'], 'C')
        prot_mask = h[:, 0] == 1.0
        lig_mask = h[:, 1] == 1.0
        self.assertTrue(prot_mask.any() and lig_mask.any())
        self.assertFalse((prot_mask & lig_mask).any())
        self.assertTrue(torch.all(h[:, 0] + h[:, 1] == 1.0))

        # 蛋白块: 2..25；配体块: 25..66
        prot_block = h[prot_mask, 2:2 + 23]
        lig_block = h[prot_mask, 2 + 23:]
        self.assertTrue(torch.all(prot_block.sum(dim=1) == 1.0))
        self.assertTrue(torch.all(lig_block == 0.0))

        prot_block_lig = h[lig_mask, 2:2 + 23]
        lig_block_lig = h[lig_mask, 2 + 23:]
        self.assertTrue(torch.all(prot_block_lig == 0.0))
        self.assertTrue(torch.all(lig_block_lig.sum(dim=1) >= 5.0))
        self.assertTrue(torch.all(lig_block_lig.sum(dim=1) <= 7.0))
        for row in lig_block_lig:
            self.assertTrue(af.validate_atom_features(row.tolist()))
        self.assertTrue(torch.all(torch.isfinite(h)))

    def test_old_cache_without_manifest_is_rejected(self):
        self.cache_dir.mkdir()
        torch.save(
            [
                {'h': torch.zeros(3, 24), 'ei': torch.zeros(0, 2, dtype=torch.int32),
                 'prot_bond': torch.zeros(0, dtype=torch.bool),
                 'prot_bin': torch.zeros(0, dtype=torch.uint8),
                 'comp_type': torch.zeros(0, dtype=torch.uint8),
                 'n1': 0, 'n2': 0}
                for _ in range(3)
            ],
            self.cache_dir / 'task_00000.pt',
        )
        with self.assertRaisesRegex(ValueError, 'no graph_cache_manifest'):
            my_dataset.create_dataset(
                self.csv_path, None, self.config,
                cache_dir=self.cache_dir, drop_last=False,
            )

    def test_manifest_schema_hash_mismatch_is_rejected(self):
        self.cache_dir.mkdir()
        torch.save([], self.cache_dir / 'task_00000.pt')
        manifest = my_dataset.current_graph_cache_expected(self.conv)
        manifest['atom_feature_schema_hash'] = 'deadbeef'
        (self.cache_dir / 'graph_cache_manifest.json').write_text(
            json.dumps(manifest), encoding='utf-8'
        )
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            my_dataset.create_dataset(
                self.csv_path, None, self.config,
                cache_dir=self.cache_dir, drop_last=False,
            )

    def test_old_24dim_items_with_valid_manifest_are_rejected(self):
        self.cache_dir.mkdir()
        torch.save(
            [
                {'h': torch.zeros(3, 24), 'ei': torch.zeros(0, 2, dtype=torch.int32),
                 'prot_bond': torch.zeros(0, dtype=torch.bool),
                 'prot_bin': torch.zeros(0, dtype=torch.uint8),
                 'comp_type': torch.zeros(0, dtype=torch.uint8),
                 'n1': 0, 'n2': 0}
                for _ in range(3)
            ],
            self.cache_dir / 'task_00000.pt',
        )
        manifest = my_dataset.current_graph_cache_expected(self.conv)
        (self.cache_dir / 'graph_cache_manifest.json').write_text(
            json.dumps(manifest), encoding='utf-8'
        )
        with self.assertRaisesRegex(ValueError, 'node dim 24'):
            my_dataset.create_dataset(
                self.csv_path, None, self.config,
                cache_dir=self.cache_dir, drop_last=False,
            )


if __name__ == '__main__':
    unittest.main()
