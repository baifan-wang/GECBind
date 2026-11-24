"""T01: 训练/预测流程集成测试（计划 10/14.2 的最小版本）。"""
import csv
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

import my_model
import train
import fine_tune
import train_common as tc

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
    ("P3", "UP3", "CC", "6.0"),
    ("P4", "UP4", "C", "7.0"),
    ("P4", "UP4", "CCC", "8.0"),
    ("P1", "UP1", "CCC", "2.5"),
    ("P2", "UP2", "CCC", "3.5"),
    ("P3", "UP3", "C", "5.5"),
    ("P4", "UP4", "CC", "7.5"),
]


def build_env(root: Path):
    csv_path = root / "samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["Protein", "UniProt", "Ligand", "Affinity"]
        )
        writer.writeheader()
        for p, u, l, a in ROWS:
            writer.writerow(
                {"Protein": p, "UniProt": u, "Ligand": l, "Affinity": a}
            )
    from rdkit import Chem
    mol_dict = {
        "C": Chem.MolFromSmiles("C"),
        "CC": Chem.MolFromSmiles("CC"),
        "CCC": Chem.MolFromSmiles("CCC"),
    }
    (root / "mol_dict.pkl").write_bytes(pickle.dumps(mol_dict))
    graph_dict = {f"{p}_{l}.graph": GRAPH_TEXT for p, _, l, _ in ROWS}
    (root / "graph_dict.pkl").write_bytes(pickle.dumps(graph_dict))
    (root / "protein_map.csv").write_text(
        "UniProt,Protein,full_sequence,full_sequence_sha256,n_pocket_rows,n_full_rows\n"
        "UP1,P1,AAAA,H1,3,3\n"
        "UP2,P2,CCCC,H2,3,3\n"
        "UP3,P3,GGGG,H3,3,3\n"
        "UP4,P4,TTTT,H4,3,3\n",
        encoding="utf-8",
    )
    (root / "ligand_map.csv").write_text(
        "Ligand,canonical_smiles,cache_key\n"
        "C,C,L1\nCC,CC,L2\nCCC,CCC,L3\n",
        encoding="utf-8",
    )
    prot_vecs = {"H1": [[1, 2, 3, 4, 5, 6, 7, 8]],
                 "H2": [[9] * 8], "H3": [[10] * 8], "H4": [[11] * 8]}
    lig_vecs = {"L1": [[1, 2, 3, 4, 5, 6]],
                "L2": [[7] * 6], "L3": [[8] * 6]}
    for label, keys, vecs, dim in (
        ("protein", list(prot_vecs), [prot_vecs[k][0] for k in prot_vecs], 8),
        ("ligand", list(lig_vecs), [lig_vecs[k][0] for k in lig_vecs], 6),
    ):
        d = root / f"{label}_cache"
        d.mkdir()
        torch.save(
            {"schema_version": "shard", "keys": keys,
             "embeddings": torch.tensor(vecs, dtype=torch.float16),
             "dtype": "float16"},
            d / "shard_00000.pt",
        )
        (d / "index.json").write_text(
            json.dumps(
                {"schema_version": "index",
                 "shards": [{"file": "shard_00000.pt", "keys": keys,
                             "n": len(keys), "sha256": "x"}],
                 "total_keys": len(keys)}
            ),
            encoding="utf-8",
        )
        (d / "manifest.json").write_text(
            json.dumps(
                {"schema_version": "lm_cache_manifest", "cache_dtype": "float16",
                 "model_name": f"test-{label}", "model_revision": "rev",
                 "tokenizer_revision": "tok", "pooling": "mean_pool_no_specials",
                 "exclude_bos_eos": True, "max_length": 512,
                 "long_input_strategy": "none", "sequence_normalization": "identity",
                 "smiles_normalization": "identity", "input_content_hash": "dummy",
                 "script_version": "test", "generated_at": "2026-08-10T00:00:00+08:00"}
            ),
            encoding="utf-8",
        )
    # 图缓存
    import precompute_graphs
    cache_dir = root / "graph_cache"
    old = sys.argv
    sys.argv = [
        "precompute_graphs.py",
        "--csv_file", str(csv_path),
        "--mol_dict", str(root / "mol_dict.pkl"),
        "--graph_dict", str(root / "graph_dict.pkl"),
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
    return csv_path, cache_dir


class TrainFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv, self.graph_cache = build_env(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _base_args(self, modalities="full"):
        argv = [
            "train",
            "--train_csv_file", str(self.csv),
            "--validation_csv_file", str(self.csv),
            "--data", str(self.csv),
            "--train_cache", str(self.graph_cache),
            "--val_cache", str(self.graph_cache),
            "--test_cache", str(self.graph_cache),
            "--mol_dict", str(self.root / "mol_dict.pkl"),
            "--graph_dict", str(self.root / "graph_dict.pkl"),
        ]
        if modalities in ("graph_esm", "full"):
            argv += [
                "--protein_embedding_cache", str(self.root / "protein_cache"),
                "--protein_key_map_csv", str(self.root / "protein_map.csv"),
            ]
        if modalities in ("graph_chemberta", "full"):
            argv += [
                "--ligand_embedding_cache", str(self.root / "ligand_cache"),
                "--ligand_key_map_csv", str(self.root / "ligand_map.csv"),
            ]
        argv += [
            "--modalities", modalities,
            "--n_distance_bins", "3",
            "--max_distance", "20",
            "--pocket_only", "0",
            "--n_graph_layers", "1",
            "--n_hidden_feats", "8",
            "--n_latent_feats", "16",
            "--fusion_dim", "16",
            "--head_hidden", "8",
            "--dropout", "0.0",
            "--protein_embedding_dim", "8",
            "--ligand_embedding_dim", "6",
            "--bn_calibration_samples", "0",
            "--early_stop_patience", "10",
            "--save_interval", "1",
            "--epochs", "1",
            "--batch_size", "4",
            "--no-amp",
            "--seed", "0",
        ]
        return argv

    def test_single_epoch_multimodal_train(self):
        ckpt = self.root / "ckpt"
        out = self.root / "pred.csv"
        metrics = self.root / "metrics.json"
        args = train.get_parser().parse_args(
            self._base_args()
            + ["--checkpoint_dir", str(ckpt), "--out", str(out),
               "--metrics_out", str(metrics)]
        )
        train.train(args)
        self.assertTrue((ckpt / "best_val.pth").exists())
        self.assertTrue((ckpt / "final.pth").exists())
        pred = pd.read_csv(out)
        self.assertEqual(len(pred), 12)
        m = json.loads(metrics.read_text(encoding="utf-8"))
        self.assertIn("test_metrics", m)
        self.assertIn("history", m)

    def test_gradient_accumulation_flush(self):
        # 12 行 / bs=4 → 3 batches；grad_accum=2 → 每 epoch 余 1 批走 flush
        ckpt = self.root / "ckpt_accum"
        out = self.root / "pred_accum.csv"
        args = train.get_parser().parse_args(
            self._base_args()
            + ["--checkpoint_dir", str(ckpt), "--out", str(out),
               "--grad_accum", "2", "--epochs", "2"]
        )
        train.train(args)
        self.assertTrue((ckpt / "final.pth").exists())
        self.assertEqual(len(pd.read_csv(out)), 12)

    def test_four_modalities_single_epoch(self):
        for modalities in ("graph", "graph_esm", "graph_chemberta", "full"):
            ckpt = self.root / f"ckpt_{modalities}"
            out = self.root / f"pred_{modalities}.csv"
            metrics = self.root / f"metrics_{modalities}.json"
            argv = self._base_args(modalities) + [
                "--modalities", modalities,
                "--checkpoint_dir", str(ckpt),
                "--out", str(out),
                "--metrics_out", str(metrics),
                "--epochs", "1",
            ]
            args = train.get_parser().parse_args(argv)
            train.train(args)
            self.assertTrue((ckpt / "best_val.pth").exists(), modalities)
            self.assertEqual(len(pd.read_csv(out)), 12, modalities)
            m = json.loads(metrics.read_text(encoding="utf-8"))
            expected_arch = (
                "multimodal_affinity_graph_only"
                if modalities == "graph"
                else "multimodal_affinity"
            )
            self.assertEqual(m["model_arch"], expected_arch, modalities)
            self.assertEqual(m["args"]["modalities"], modalities, modalities)
            self.assertIsNotNone(m["test_metrics"], modalities)

    def test_fine_tune_freeze_and_unfreeze_flow(self):
        # 先训练一个小 checkpoint
        ckpt = self.root / "ckpt_ft_base"
        args = train.get_parser().parse_args(
            self._base_args()
            + ["--checkpoint_dir", str(ckpt), "--out", str(self.root / "p0.csv")]
        )
        train.train(args)
        ft_ckpt = self.root / "ckpt_ft"
        ft_out = self.root / "p_ft.csv"
        ft_argv = [
            "--encoder_checkpoint", str(ckpt / "best_val.pth"),
            "--train_csv_file", str(self.csv),
            "--validation_csv_file", str(self.csv),
            "--data", str(self.csv),
            "--train_cache", str(self.graph_cache),
            "--val_cache", str(self.graph_cache),
            "--test_cache", str(self.graph_cache),
            "--mol_dict", str(self.root / "mol_dict.pkl"),
            "--graph_dict", str(self.root / "graph_dict.pkl"),
            "--protein_embedding_cache", str(self.root / "protein_cache"),
            "--ligand_embedding_cache", str(self.root / "ligand_cache"),
            "--protein_key_map_csv", str(self.root / "protein_map.csv"),
            "--ligand_key_map_csv", str(self.root / "ligand_map.csv"),
            "--n_distance_bins", "3",
            "--max_distance", "20",
            "--pocket_only", "0",
            "--n_graph_layers", "1",
            "--n_hidden_feats", "8",
            "--n_latent_feats", "16",
            "--fusion_dim", "16",
            "--head_hidden", "8",
            "--dropout", "0.0",
            "--protein_embedding_dim", "8",
            "--ligand_embedding_dim", "6",
            "--bn_calibration_samples", "0",
            "--epochs", "1",
            "--batch_size", "4",
            "--no-amp",
            "--seed", "0",
            "--unfreeze_epoch", "-1",
            "--checkpoint_dir", str(ft_ckpt),
            "--out", str(ft_out),
        ]
        fine_tune.main(ft_argv)
        ft_args = fine_tune.get_parser().parse_args(ft_argv)
        # 冻结语义：微调后图编码器权重与预训练完全一致（无梯度更新）
        base_model = tc.build_model(ft_args)
        my_model.load_multimodal_checkpoint(str(ckpt / "best_val.pth"), base_model)
        ft_model = tc.build_model(ft_args)
        my_model.load_multimodal_checkpoint(
            str(ft_ckpt / "best_val.pth"), ft_model,
            expected_extra_meta={"graph_only": False},
        )
        for (n1, p1), (n2, p2) in zip(
            base_model.graph_encoder.named_parameters(),
            ft_model.graph_encoder.named_parameters(),
        ):
            self.assertTrue(
                torch.equal(p1.detach(), p2.detach()),
                f"graph_encoder param {n1} changed during frozen fine-tune",
            )
        head_changed = any(
            not torch.equal(p1.detach(), p2.detach())
            for (n1, p1), (n2, p2) in zip(
                base_model.head.named_parameters(),
                ft_model.head.named_parameters(),
            )
        )
        self.assertTrue(head_changed, "head should have been trained")
        self.assertEqual(len(pd.read_csv(ft_out)), 12)

    def test_predict_no_label_and_order(self):
        ckpt = self.root / "ckpt_pred"
        args = train.get_parser().parse_args(
            self._base_args()
            + ["--checkpoint_dir", str(ckpt), "--out", str(self.root / "p0.csv")]
        )
        train.train(args)
        # 无标签预测：构造无 Affinity 列的 CSV
        df = pd.read_csv(self.csv)
        no_label = self.root / "no_label.csv"
        df.drop(columns=["Affinity"]).to_csv(no_label, index=False)
        p_args = train.get_parser().parse_args([
            "predict",
            "--data", str(no_label),
            "--cache_dir", str(self.graph_cache),
            "--mol_dict", str(self.root / "mol_dict.pkl"),
            "--graph_dict", str(self.root / "graph_dict.pkl"),
            "--protein_embedding_cache", str(self.root / "protein_cache"),
            "--ligand_embedding_cache", str(self.root / "ligand_cache"),
            "--protein_key_map_csv", str(self.root / "protein_map.csv"),
            "--ligand_key_map_csv", str(self.root / "ligand_map.csv"),
            "--n_distance_bins", "3",
            "--max_distance", "20",
            "--pocket_only", "0",
            "--n_graph_layers", "1",
            "--n_hidden_feats", "8",
            "--n_latent_feats", "16",
            "--fusion_dim", "16",
            "--head_hidden", "8",
            "--dropout", "0.0",
            "--protein_embedding_dim", "8",
            "--ligand_embedding_dim", "6",
            "--checkpoint_dir", str(ckpt),
            "--out", str(self.root / "p_nolabel.csv"),
            "--no-amp",
        ])
        p_args.affinity_column = None
        train.predict(p_args)
        out = pd.read_csv(self.root / "p_nolabel.csv")
        self.assertEqual(len(out), 12)
        self.assertTrue(
            (out["Protein"].values == df["Protein"].values).all()
            and (out["Ligand"].values == df["Ligand"].values).all()
        )
        self.assertNotIn("Affinity", out.columns)
        self.assertIn("Prediction", out.columns)


if __name__ == "__main__":
    unittest.main()
