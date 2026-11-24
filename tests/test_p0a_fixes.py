"""P0-A regression tests: early stopping, unfreeze momentum preservation, LR schedule, head bias calibration."""
import unittest

import torch
import torch.optim as optim

import my_model
import train
import train_common as tc


class P0AFixTests(unittest.TestCase):
    def test_early_stopping_ignores_train_mse_in_val_mode(self):
        best_tmse, best_rmse, best_pr, patience = float("inf"), float("inf"), -float("inf"), 0
        best_tmse, best_rmse, best_pr, patience, imp = train._update_early_stopping(
            2.0, 1.0, 0.5, best_tmse, best_rmse, best_pr, patience, monitor="val"
        )
        self.assertEqual(patience, 0)
        self.assertEqual(set(imp), {"val_rmse", "val_pearson"})

        # Only train_mse improves -> patience must increment in val mode
        best_tmse, best_rmse, best_pr, patience, imp = train._update_early_stopping(
            1.5, 1.1, 0.45, best_tmse, best_rmse, best_pr, patience, monitor="val"
        )
        self.assertEqual(best_tmse, 1.5)
        self.assertEqual(patience, 1)
        self.assertEqual(imp, ())

        # Legacy mode still resets patience when train_mse improves
        _, _, _, leg_patience, leg_imp = train._update_early_stopping(
            1.2, 1.1, 0.45, 1.5, 1.0, 0.5, 0, monitor="all"
        )
        self.assertEqual(leg_patience, 0)
        self.assertEqual(leg_imp, ("train_mse",))

    def test_unfreeze_preserves_existing_adamw_momentum(self):
        cfg = type("Cfg", (), {
            "n_node_feats": 66, "n_edge_feats": 25, "n_graph_layers": 1,
            "n_hidden_feats": 8, "n_latent_feats": 16, "n_residual_blocks": 1,
            "protein_embedding_dim": 8, "ligand_embedding_dim": 6,
            "fusion_dim": 16, "head_hidden": 8, "dropout": 0.0,
            "modalities": "full", "graph_only": False,
        })()
        model = my_model.create_multimodal_model(cfg)
        tc.freeze_parameters(model, "graph_encoder")
        groups = tc.optimizer_param_groups(model, 1e-4, 5e-4, 5e-4, 1e-5)
        opt = optim.AdamW(groups)

        # Fake one step so head parameters accumulate AdamW momentum state
        h = torch.randn(2, 3, 66)
        ei = torch.tensor([[0, 1], [1, 2]], dtype=torch.long).unsqueeze(0).expand(2, 2, 2).clone()
        ea = torch.randn(2, 2, 25)
        nm = torch.ones(2, 3, 1)
        em = torch.ones(2, 2, 1)
        out = model((h, ei, ea, nm, em), torch.randn(2, 8), torch.randn(2, 6))
        out.sum().backward()
        opt.step()
        opt.zero_grad()

        head_param = next(model.head.parameters())
        self.assertIn(head_param, opt.state)
        saved_exp_avg = opt.state[head_param]["exp_avg"].clone()

        for p in model.graph_encoder.parameters():
            p.requires_grad_(True)
        n_added = tc.add_unfrozen_graph_param_group(opt, model, 1e-4, 1e-5)
        self.assertGreater(n_added, 0)
        self.assertIn(head_param, opt.state)
        self.assertTrue(torch.equal(opt.state[head_param]["exp_avg"], saved_exp_avg))

    def test_lr_schedule_warmup_and_cosine(self):
        p = torch.nn.Parameter(torch.zeros(2))
        opt = optim.AdamW([{"params": [p], "lr": 1e-3, "base_lr": 1e-3}])
        s0 = tc.apply_lr_schedule(opt, epoch=0, epochs=10, scheduler="cosine", warmup_epochs=4, min_lr_ratio=0.1)
        self.assertAlmostEqual(s0, 0.25)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 2.5e-4)
        s3 = tc.apply_lr_schedule(opt, epoch=3, epochs=10, scheduler="cosine", warmup_epochs=4, min_lr_ratio=0.1)
        self.assertAlmostEqual(s3, 1.0)
        s_end = tc.apply_lr_schedule(opt, epoch=9, epochs=10, scheduler="cosine", warmup_epochs=4, min_lr_ratio=0.1)
        self.assertAlmostEqual(s_end, 0.1)

    def test_calibrate_head_bias_and_grad_stats(self):
        cfg = type("Cfg", (), {
            "n_node_feats": 66, "n_edge_feats": 25, "n_graph_layers": 1,
            "n_hidden_feats": 8, "n_latent_feats": 16, "n_residual_blocks": 1,
            "protein_embedding_dim": 8, "ligand_embedding_dim": 6,
            "fusion_dim": 16, "head_hidden": 8, "dropout": 0.0,
            "modalities": "full", "graph_only": False,
        })()
        torch.manual_seed(0)
        model = my_model.create_multimodal_model(cfg)
        batch = (
            torch.randn(4, 3, 66),
            torch.tensor([[0, 1], [1, 2]]).unsqueeze(0).expand(4, 2, 2).clone(),
            torch.randn(4, 2, 25),
            torch.ones(4, 3, 1),
            torch.ones(4, 2, 1),
        )
        loader = [(batch, torch.randn(4, 8), torch.randn(4, 6), torch.full((4, 1), 3.7))]
        before, after = tc.calibrate_head_bias(model, loader, torch.device("cpu"), 3.7)
        self.assertNotAlmostEqual(before, 3.7, places=2)
        self.assertAlmostEqual(after, 3.7, places=4)
        preds, _, _ = tc.evaluate(model, loader, torch.device("cpu"))
        self.assertAlmostEqual(float(preds.mean()), 3.7, places=4)

        opt = optim.AdamW(tc.optimizer_param_groups(model, 1e-4, 1e-4, 1e-4, 0.0))
        stats = {}
        mse, n = tc.train_one_epoch(model, loader, opt, torch.device("cpu"), amp=False, grad_clip=0.1, grad_stats=stats)
        self.assertEqual(n, 4)
        self.assertGreaterEqual(mse, 0.0)
        self.assertEqual(stats["n_opt_steps"], 1)
        self.assertIn("grad_norm_median", stats)


if __name__ == "__main__":
    unittest.main()
