"""M01: 统一多模态模型测试（计划 9 与 14.1）。"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import my_model


def make_config(**kwargs):
    base = dict(
        n_node_feats=66,
        n_edge_feats=27,
        n_graph_layers=2,
        n_hidden_feats=16,
        n_latent_feats=32,
        n_residual_blocks=2,
        protein_embedding_dim=1280,
        ligand_embedding_dim=768,
        fusion_dim=32,
        head_hidden=16,
        dropout=0.1,
        seed=0,
        protein_column="Protein",
        compound_column="Ligand",
        uni_prot_column="UniProt",
        affinity_column=["Affinity"],
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def write_fake_manifest(path: Path, model_name="test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "lm_cache_manifest",
        "cache_dtype": "float16",
        "model_name": model_name,
        "model_revision": "rev123",
        "tokenizer_revision": "tok456",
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
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def graph_batch(batch_size=4, max_nodes=10):
    h = torch.randn(batch_size, max_nodes, 66)
    ei = torch.randint(0, max_nodes, (batch_size, 20, 2))
    ea = torch.randn(batch_size, 20, 27)
    nm = (torch.arange(max_nodes).unsqueeze(0) < 7).repeat(batch_size, 1).unsqueeze(2).float()
    em = torch.ones(batch_size, 20, 1)
    return (h, ei, ea, nm, em)


class MultimodalModelTests(unittest.TestCase):
    def test_full_forward_backward_and_shape(self):
        model = my_model.MultimodalAffinityModel(make_config())
        graph = graph_batch(4)
        pe = torch.randn(4, 1280)
        le = torch.randn(4, 768)
        pred = model(graph, pe, le)
        self.assertEqual(tuple(pred.shape), (4, 1))
        loss = pred.pow(2).mean()
        loss.backward()
        # 注：gnn.embedding_out_edge.* 是 GNN 末尾计算的边输出，本架构未接入
        # 损失路径（既有行为，非 M01 引入），因此允许其无梯度。
        dead = {"graph_encoder.gnn.embedding_out_edge.weight",
                "graph_encoder.gnn.embedding_out_edge.bias"}
        no_grad = [
            name for name, p in model.named_parameters() if p.grad is None
        ]
        self.assertEqual(set(no_grad), dead, f"unexpected missing grads: {no_grad}")

    def test_batch_size_one(self):
        model = my_model.MultimodalAffinityModel(make_config())
        graph = graph_batch(1)
        pred = model(graph, torch.randn(1, 1280), torch.randn(1, 768))
        self.assertEqual(tuple(pred.shape), (1, 1))
        pred.pow(2).mean().backward()

    def test_graph_only_forward_backward(self):
        model = my_model.MultimodalAffinityModel(make_config(graph_only=True))
        pred = model(graph_batch(4))
        self.assertEqual(tuple(pred.shape), (4, 1))
        pred.pow(2).mean().backward()
        self.assertEqual(
            model.config_meta["model_arch"], my_model.GRAPH_ONLY_MODEL_ARCH
        )

    def test_graph_esm_forward_backward(self):
        model = my_model.MultimodalAffinityModel(make_config(modalities="graph_esm"))
        pred = model(graph_batch(3), protein_embedding=torch.randn(3, 1280))
        self.assertEqual(tuple(pred.shape), (3, 1))
        pred.pow(2).mean().backward()
        self.assertFalse(hasattr(model, "ligand_projection"))

    def test_graph_chemberta_forward_backward(self):
        model = my_model.MultimodalAffinityModel(
            make_config(modalities="graph_chemberta")
        )
        pred = model(graph_batch(3), ligand_embedding=torch.randn(3, 768))
        self.assertEqual(tuple(pred.shape), (3, 1))
        pred.pow(2).mean().backward()
        self.assertFalse(hasattr(model, "protein_projection"))

    def test_modality_wrong_embedding_raises(self):
        model = my_model.MultimodalAffinityModel(make_config(modalities="graph_esm"))
        with self.assertRaisesRegex(ValueError, "does not use ligand_embedding"):
            model(graph_batch(2), torch.randn(2, 1280), torch.randn(2, 768))
        model2 = my_model.MultimodalAffinityModel(
            make_config(modalities="graph_chemberta")
        )
        with self.assertRaisesRegex(ValueError, "does not use protein_embedding"):
            model2(graph_batch(2), torch.randn(2, 1280), torch.randn(2, 768))
        with self.assertRaisesRegex(ValueError, "requires protein_embedding"):
            model(graph_batch(2), None, None)

    def test_missing_embedding_in_full_mode_raises(self):
        model = my_model.MultimodalAffinityModel(make_config())
        with self.assertRaisesRegex(ValueError, "requires (protein|ligand)_embedding"):
            model(graph_batch(2), torch.randn(2, 1280), None)

    def test_modalities_checkpoint_roundtrip(self):
        config = make_config(modalities="graph_esm")
        model = my_model.MultimodalAffinityModel(config)
        graph = graph_batch(2)
        pe = torch.randn(2, 1280)
        model.eval()
        with torch.no_grad():
            expected = model(graph, protein_embedding=pe)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "m.pth"
            my_model.save_multimodal_checkpoint(str(ckpt), model)
            loaded = my_model.MultimodalAffinityModel(make_config(modalities="graph_esm"))
            loaded.eval()
            my_model.load_multimodal_checkpoint(str(ckpt), loaded)
            with torch.no_grad():
                actual = loaded(graph, protein_embedding=pe)
            self.assertTrue(torch.equal(expected, actual))

    def test_wrong_embedding_dim_raises(self):
        model = my_model.MultimodalAffinityModel(make_config())
        with self.assertRaisesRegex(ValueError, "protein_embedding dim"):
            model(graph_batch(2), torch.randn(2, 64), torch.randn(2, 768))

    def test_create_multimodal_model_records_manifest_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prot_dir = root / "proteins"
            lig_dir = root / "ligands"
            write_fake_manifest(prot_dir / "manifest.json", "esm-test")
            write_fake_manifest(lig_dir / "manifest.json", "cb-test")
            model = my_model.create_multimodal_model(
                make_config(), str(prot_dir), str(lig_dir)
            )
            pe = model.config_meta["protein_embedding"]
            le = model.config_meta["ligand_embedding"]
            self.assertEqual(pe["model_name"], "esm-test")
            self.assertEqual(le["model_name"], "cb-test")
            self.assertEqual(
                pe["manifest_sha256"],
                hashlib.sha256(
                    (prot_dir / "manifest.json").read_bytes()
                ).hexdigest(),
            )

    def test_checkpoint_roundtrip_strict(self):
        config = make_config()
        model = my_model.MultimodalAffinityModel(config)
        graph = graph_batch(3)
        pe = torch.randn(3, 1280)
        le = torch.randn(3, 768)
        model.eval()
        with torch.no_grad():
            expected = model(graph, pe, le)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.pth"
            my_model.save_multimodal_checkpoint(str(ckpt), model, optimizer=None, epoch=5)
            loaded = my_model.MultimodalAffinityModel(make_config())
            loaded.eval()
            my_model.load_multimodal_checkpoint(str(ckpt), loaded)
            with torch.no_grad():
                actual = loaded(graph, pe, le)
            self.assertTrue(torch.equal(expected, actual))

    def test_checkpoint_metadata_mismatch_rejected(self):
        config = make_config()
        model = my_model.MultimodalAffinityModel(config)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.pth"
            my_model.save_multimodal_checkpoint(str(ckpt), model)
            # 图节点维度不一致
            bad1 = my_model.MultimodalAffinityModel(make_config(n_node_feats=66))
            bad1.n_node_feats = 99
            bad1.config_meta["n_node_feats"] = 99
            with self.assertRaisesRegex(ValueError, "model_config mismatch"):
                my_model.load_multimodal_checkpoint(str(ckpt), bad1)
            # 图分支模式不一致
            bad2 = my_model.MultimodalAffinityModel(make_config(graph_only=True))
            with self.assertRaisesRegex(ValueError, "model_arch"):
                my_model.load_multimodal_checkpoint(str(ckpt), bad2)
            # extra_meta 不一致
            with self.assertRaisesRegex(ValueError, "extra_meta mismatch"):
                my_model.load_multimodal_checkpoint(
                    str(ckpt), my_model.MultimodalAffinityModel(config),
                    expected_extra_meta={"seed": 123},
                )

    def test_checkpoint_extra_meta_match(self):
        config = make_config()
        model = my_model.MultimodalAffinityModel(config)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.pth"
            my_model.save_multimodal_checkpoint(
                str(ckpt), model, extra_meta={"seed": 0, "run": "smoke"}
            )
            loaded = my_model.MultimodalAffinityModel(make_config())
            cp = my_model.load_multimodal_checkpoint(
                str(ckpt), loaded, expected_extra_meta={"seed": 0}
            )
            self.assertEqual(cp["extra_meta"]["run"], "smoke")


if __name__ == "__main__":
    unittest.main()
