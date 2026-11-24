"""P0-B regression tests: balanced_residual fusion/head & compatible init checkpoint loading."""
import tempfile
import unittest
from pathlib import Path

import torch

import my_model
import train_common as tc


class P0BFusionTests(unittest.TestCase):
    def _cfg(self, fusion_mode="legacy", protein_dim=8):
        return type("Cfg", (), {
            "n_node_feats": 66, "n_edge_feats": 25, "n_graph_layers": 1,
            "n_hidden_feats": 8, "n_latent_feats": 16, "n_residual_blocks": 1,
            "protein_embedding_dim": protein_dim, "ligand_embedding_dim": 6,
            "fusion_dim": 16, "head_hidden": 8, "dropout": 0.0,
            "fusion_mode": fusion_mode, "modalities": "full", "graph_only": False,
        })()

    def test_balanced_residual_forward_backward_and_roundtrip(self):
        model = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=16))
        self.assertEqual(model.config_meta["fusion_mode"], "balanced_residual")
        h = torch.randn(3, 4, 66)
        ei = torch.tensor([[0, 1], [1, 2]]).unsqueeze(0).expand(3, 2, 2).clone()
        ea = torch.randn(3, 2, 25)
        nm = torch.ones(3, 4, 1)
        em = torch.ones(3, 2, 1)
        out = model((h, ei, ea, nm, em), torch.randn(3, 16), torch.randn(3, 6))
        self.assertEqual(tuple(out.shape), (3, 1))
        out.sum().backward()

        # Bias calibration updates linear_skip.bias cleanly
        loader = [((h, ei, ea, nm, em), torch.randn(3, 16), torch.randn(3, 6), torch.full((3, 1), 4.2))]
        _, after = tc.calibrate_head_bias(model, loader, torch.device("cpu"), 4.2)
        self.assertAlmostEqual(after, 4.2, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "ckpt.pth")
            my_model.save_multimodal_checkpoint(p, model, epoch=1)
            reloaded = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=16))
            my_model.load_multimodal_checkpoint(p, reloaded)
            # Legacy model must reject balanced_residual checkpoint strictly
            legacy = my_model.create_multimodal_model(self._cfg("legacy", protein_dim=16))
            with self.assertRaises(ValueError):
                my_model.load_multimodal_checkpoint(p, legacy)

    def test_legacy_init_checkpoint_can_warmstart_balanced_residual(self):
        legacy = my_model.create_multimodal_model(self._cfg("legacy", protein_dim=8))
        bal_same = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=8))
        bal_2560 = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=16))
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "legacy.pth")
            my_model.save_multimodal_checkpoint(p, legacy, epoch=5)
            # Strict load fails unless allow_fusion_arch_mismatch=True
            with self.assertRaises(ValueError):
                my_model.load_multimodal_checkpoint(p, bal_same)
            my_model.load_multimodal_checkpoint(
                p, bal_same, allow_fusion_arch_mismatch=True,
            )
            for (k1, v1), (k2, v2) in zip(
                legacy.ligand_projection.state_dict().items(),
                bal_same.ligand_projection.state_dict().items(),
            ):
                self.assertTrue(torch.equal(v1, v2), f"ligand_projection {k1} should load")
            # Projection dim + fusion arch mismatch together
            my_model.load_multimodal_checkpoint(
                p, bal_2560, allow_projection_dim_mismatch=True,
                allow_fusion_arch_mismatch=True,
            )

    def test_balanced_residual_preserves_fusion_head_unless_reinit_requested(self):
        bal_1280 = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=8))
        bal_keep = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=16))
        bal_reinit = my_model.create_multimodal_model(self._cfg("balanced_residual", protein_dim=16))
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "bal_1280.pth")
            my_model.save_multimodal_checkpoint(p, bal_1280, epoch=7)

            # Same fusion_mode: keep fusion & head even when allow_fusion_arch_mismatch=True
            my_model.load_multimodal_checkpoint(
                p, bal_keep,
                allow_projection_dim_mismatch=True,
                allow_fusion_arch_mismatch=True,
                reinit_fusion_head=False,
            )
            for mod_name in ("fusion", "head", "ligand_projection"):
                for (k1, v1), (k2, v2) in zip(
                    getattr(bal_1280, mod_name).state_dict().items(),
                    getattr(bal_keep, mod_name).state_dict().items(),
                ):
                    self.assertTrue(torch.equal(v1, v2), f"{mod_name}.{k1} should be preserved")

            # Explicit reinit_fusion_head=True: reinitialize fusion & head, keep ligand_projection
            before_fusion = {k: v.clone() for k, v in bal_reinit.fusion.state_dict().items()}
            before_head = {k: v.clone() for k, v in bal_reinit.head.state_dict().items()}
            my_model.load_multimodal_checkpoint(
                p, bal_reinit,
                allow_projection_dim_mismatch=True,
                allow_fusion_arch_mismatch=True,
                reinit_fusion_head=True,
            )
            for (k1, v1), (k2, v2) in zip(
                bal_1280.ligand_projection.state_dict().items(),
                bal_reinit.ligand_projection.state_dict().items(),
            ):
                self.assertTrue(torch.equal(v1, v2), f"ligand_projection.{k1} should be preserved")
            self.assertTrue(
                all(torch.equal(before_fusion[k], v) for k, v in bal_reinit.fusion.state_dict().items())
            )
            self.assertTrue(
                all(torch.equal(before_head[k], v) for k, v in bal_reinit.head.state_dict().items())
            )


if __name__ == "__main__":
    unittest.main()
