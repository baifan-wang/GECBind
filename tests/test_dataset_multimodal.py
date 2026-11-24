"""D02: Dataset/collate 接入语言嵌入的测试（计划 8.2 场景）。"""
import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

import my_dataset

GRAPH_TEXT = """NODES
0 0 1 0.0 0.0 0.0
1 1 1 1.0 0.0 0.0
2 2 0 2.0 0.0 0.0
EDGES
0 1 1 1.0
1 2 1 2.0
"""

ROWS = [
    ("P1", "UP1", "C", "1.0"),
    ("P1", "UP1", "CC", "2.0"),
    ("P2", "UP2", "C", "3.0"),
    ("P2", "UP2", "CC", "4.0"),
    ("P3", "UP3", "CCC", "5.0"),
    ("P1", "UP1", "C", "1.0"),  # 重复行
]

PROT_EMBS = {"H1": [1, 2, 3, 4], "H2": [5, 6, 7, 8], "H3": [9, 10, 11, 12]}
LIG_EMBS = {"L1": [10, 20, 30], "L2": [40, 50, 60], "L3": [70, 80, 90]}


def write_embedding_cache(root: Path, keys, vectors, dim, label="protein"):
    """按 L01/L02 真实 schema 写入迷你嵌入缓存。"""
    cache_dir = root / f"{label}_cache"
    cache_dir.mkdir()
    arr = torch.tensor(vectors, dtype=torch.float16).reshape(len(keys), dim)
    torch.save(
        {
            "schema_version": "shard",
            "keys": list(keys),
            "embeddings": arr,
            "dtype": "float16",
        },
        cache_dir / "shard_00000.pt",
    )
    (cache_dir / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "index",
                "shards": [
                    {
                        "file": "shard_00000.pt",
                        "keys": list(keys),
                        "n": len(keys),
                        "sha256": "dummy",
                    }
                ],
                "total_keys": len(keys),
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "lm_cache_manifest",
                "cache_dtype": "float16",
                "model_name": "test",
                "model_revision": "test",
                "tokenizer_revision": "test",
                "pooling": "mean_pool_no_specials",
                "exclude_bos_eos": True,
                "max_length": 512,
                "long_input_strategy": "none",
                "sequence_normalization": "identity",
                "smiles_normalization": "identity",
                "input_content_hash": "dummy",
                "script_version": "test",
                "generated_at": "2026-08-10T00:00:00+08:00",
            }
        ),
        encoding="utf-8",
    )
    return cache_dir


class MultimodalDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv_path = self.root / "samples.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["Protein", "UniProt", "Ligand", "Affinity"]
            )
            writer.writeheader()
            for p, u, l, a in ROWS:
                writer.writerow(
                    {"Protein": p, "UniProt": u, "Ligand": l, "Affinity": a}
                )

        mol_dict = {
            "C": __import__("rdkit").Chem.MolFromSmiles("C"),
            "CC": __import__("rdkit").Chem.MolFromSmiles("CC"),
            "CCC": __import__("rdkit").Chem.MolFromSmiles("CCC"),
        }
        (self.root / "mol_dict.pkl").write_bytes(pickle.dumps(mol_dict))
        graph_dict = {f"{p}_{l}.graph": GRAPH_TEXT for p, _, l, _ in ROWS}
        (self.root / "graph_dict.pkl").write_bytes(pickle.dumps(graph_dict))

        # D01 风格蛋白键映射（列名与真实文件一致）
        (self.root / "protein_map.csv").write_text(
            "UniProt,Protein,full_sequence,full_sequence_sha256,n_pocket_rows,n_full_rows\n"
            "UP1,P1,AAAA,H1,3,3\n"
            "UP2,P2,CCCC,H2,2,2\n"
            "UP3,P3,GGGG,H3,1,1\n",
            encoding="utf-8",
        )
        # D02 风格配体键映射
        (self.root / "ligand_map.csv").write_text(
            "Ligand,canonical_smiles,cache_key\n"
            "C,C,L1\n"
            "CC,CC,L2\n"
            "CCC,CCC,L3\n",
            encoding="utf-8",
        )
        self.prot_cache = write_embedding_cache(
            self.root,
            list(PROT_EMBS),
            [PROT_EMBS[k] for k in PROT_EMBS],
            dim=4,
            label="protein",
        )
        self.lig_cache = write_embedding_cache(
            self.root,
            list(LIG_EMBS),
            [LIG_EMBS[k] for k in LIG_EMBS],
            dim=3,
            label="ligand",
        )
        self.config = SimpleNamespace(
            mol_dict=str(self.root / "mol_dict.pkl"),
            graph_dict=str(self.root / "graph_dict.pkl"),
            cache_dir=None,
            batch_size=4,
            num_workers=0,
            max_distance=20,
            n_distance_bins=3,
            pocket_only=False,
            affinity_column=["Affinity"],
            protein_column="Protein",
            compound_column="Ligand",
            protein_embedding_dim=4,
            ligand_embedding_dim=3,
            protein_embedding_cache=str(self.prot_cache),
            ligand_embedding_cache=str(self.lig_cache),
            protein_key_map_csv=str(self.root / "protein_map.csv"),
            ligand_key_map_csv=str(self.root / "ligand_map.csv"),
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _loader(self, **kwargs):
        cfg = SimpleNamespace(**{**vars(self.config), **kwargs})
        return my_dataset.create_dataset(
            self.csv_path, None, cfg, shuffle=False, drop_last=False
        )

    def test_normal_cache_hit_and_stack(self):
        loader = self._loader()
        batch, pe, le, ens = next(iter(loader))
        self.assertEqual(tuple(batch[0].shape[:2]), (4, 5))  # 3 蛋白节点 + 最多 2 配体原子
        self.assertEqual(tuple(pe.shape), (4, 4))
        self.assertEqual(tuple(le.shape), (4, 3))
        self.assertEqual(pe.dtype, torch.float16)
        # 前 4 行的蛋白键：h1, h1, h2, h2
        torch.testing.assert_close(
            pe,
            torch.tensor(
                [[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7, 8]],
                dtype=torch.float16,
            ),
        )
        torch.testing.assert_close(
            le,
            torch.tensor(
                [[10, 20, 30], [40, 50, 60], [10, 20, 30], [40, 50, 60]],
                dtype=torch.float16,
            ),
        )
        torch.testing.assert_close(ens, torch.tensor([[1.0], [2.0], [3.0], [4.0]]))

    def test_tail_batch_and_row_order(self):
        loader = self._loader()
        batches = list(loader)
        self.assertEqual(len(batches), 2)  # 6 行 → 4 + 2
        self.assertEqual(tuple(batches[1][1].shape), (2, 4))
        self.assertEqual(tuple(batches[1][2].shape), (2, 3))
        self.assertEqual(tuple(batches[1][3].shape), (2, 1))
        # 预测顺序：shuffle=False 下逐行顺序与 CSV 一致
        all_prot = torch.cat([b[1] for b in batches])
        all_lig = torch.cat([b[2] for b in batches])
        torch.testing.assert_close(
            all_prot,
            torch.tensor(
                [PROT_EMBS["H1"], PROT_EMBS["H1"], PROT_EMBS["H2"],
                 PROT_EMBS["H2"], PROT_EMBS["H3"], PROT_EMBS["H1"]],
                dtype=torch.float16,
            ),
        )
        torch.testing.assert_close(
            all_lig,
            torch.tensor(
                [LIG_EMBS["L1"], LIG_EMBS["L2"], LIG_EMBS["L1"],
                 LIG_EMBS["L2"], LIG_EMBS["L3"], LIG_EMBS["L1"]],
                dtype=torch.float16,
            ),
        )

    def test_batch_size_one(self):
        loader = self._loader(batch_size=1)
        batch, pe, le, ens = next(iter(loader))
        self.assertEqual(tuple(pe.shape), (1, 4))
        self.assertEqual(tuple(le.shape), (1, 3))
        self.assertEqual(tuple(ens.shape), (1, 1))

    def test_missing_ligand_key_reports_row_details(self):
        # 追加一行（蛋白键存在，Ligand 不在键映射中）
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            handle.write("P1,UP1,MISSING,9.0\n")
        loader = self._loader()
        with self.assertRaisesRegex(ValueError, "No ligand cache key.*row 6"):
            list(loader)

    def test_missing_embedding_in_cache_reports_key(self):
        # 键在映射中存在但缓存里没有：从缓存 index 移除 l3
        cache = self.lig_cache
        shard = torch.load(cache / "shard_00000.pt", weights_only=False)
        keep = [k for k in shard["keys"] if k != "L3"]
        shard["keys"] = keep
        shard["embeddings"] = shard["embeddings"][: len(keep)]
        torch.save(shard, cache / "shard_00000.pt")
        index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
        index["shards"][0]["keys"] = keep
        index["shards"][0]["n"] = len(keep)
        index["total_keys"] = len(keep)
        (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
        loader = self._loader()
        with self.assertRaisesRegex(ValueError, "Missing ligand embedding.*key='L3'"):
            list(loader)

    def test_manifest_mismatch_rejected(self):
        man = json.loads(
            (self.prot_cache / "manifest.json").read_text(encoding="utf-8")
        )
        man["schema_version"] = "lm_cache_manifest_v999"
        (self.prot_cache / "manifest.json").write_text(
            json.dumps(man), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "embedding cache schema mismatch"):
            self._loader()

    def test_no_affinity_columns(self):
        loader = self._loader(affinity_column=None)
        batch, pe, le, ens = next(iter(loader))
        self.assertEqual(tuple(ens.shape), (4, 0))
        self.assertEqual(tuple(pe.shape), (4, 4))

    def test_multiple_workers(self):
        loader = self._loader(num_workers=2)
        batches = list(loader)
        rows = sum(b[3].shape[0] for b in batches)
        self.assertEqual(rows, 6)

    def test_graph_cache_and_online_match(self):
        # 在线构图（默认）
        on_loader = self._loader()
        on_batch, on_pe, on_le, on_ens = next(iter(on_loader))
        # 用 precompute 生成图缓存
        import precompute_graphs
        import sys
        old = sys.argv
        cache_dir = self.root / "graph_cache"
        sys.argv = [
            "precompute_graphs.py",
            "--csv_file", str(self.csv_path),
            "--mol_dict", str(self.root / "mol_dict.pkl"),
            "--graph_dict", str(self.root / "graph_dict.pkl"),
            "--out_dir", str(cache_dir),
            "--pocket_only", "0",
            "--max_distance", "20",
            "--n_distance_bins", "3",
            "--num_workers", "1",
        ]
        try:
            precompute_graphs.main()
        finally:
            sys.argv = old
        cfg = SimpleNamespace(**vars(self.config))
        cfg.cache_dir = str(cache_dir)
        cache_loader = my_dataset.create_dataset(
            self.csv_path, None, cfg, shuffle=False, drop_last=False
        )
        ca_batch, ca_pe, ca_le, ca_ens = next(iter(cache_loader))
        for a, b in zip(on_batch, ca_batch):
            self.assertTrue(torch.equal(a, b), "graph tensors mismatch")
        torch.testing.assert_close(on_pe, ca_pe)
        torch.testing.assert_close(on_le, ca_le)
        torch.testing.assert_close(on_ens, ca_ens)


if __name__ == "__main__":
    unittest.main()
