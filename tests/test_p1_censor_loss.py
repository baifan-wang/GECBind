import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

import my_dataset
import train
import train_common as tc


class P1CensoredLossTests(unittest.TestCase):
    def test_extract_censored_targets_parses_and_validates(self):
        df = pd.DataFrame(
            {
                "Affinity": [5.2, 1.8, 2.0],
                "pKi_relation": ["=", "<", "<"],
                "pKi_value_or_bound": [5.2, 2.7, 3.0],
            }
        )
        out = my_dataset.extract_censored_targets(df)
        self.assertEqual(out.shape, (3, 2))
        np.testing.assert_allclose(out[:, 0], [5.2, 2.7, 3.0], rtol=1e-6)
        np.testing.assert_allclose(out[:, 1], [0.0, 1.0, 1.0], rtol=1e-6)

        bad_rel = df.copy()
        bad_rel.loc[1, "pKi_relation"] = ">"
        with self.assertRaises(ValueError):
            my_dataset.extract_censored_targets(bad_rel)

        missing_col = df.drop(columns=["pKi_value_or_bound"])
        with self.assertRaises(ValueError):
            my_dataset.extract_censored_targets(missing_col)

    def test_censored_mse_loss_and_gradients(self):
        # 样本0: 精确=5.0 预测=4.0 -> loss=(4-5)^2=1.0
        # 样本1: 删失<3.0 预测=2.2 (满足上界) -> loss=0, grad=0
        # 样本2: 删失<3.0 预测=4.5 (违约+1.5) -> loss=0.5*(1.5)^2=1.125
        pred = torch.tensor([[4.0], [2.2], [4.5]], requires_grad=True)
        bound = torch.tensor([[5.0], [3.0], [3.0]])
        cens = torch.tensor([[0.0], [1.0], [1.0]])

        loss = tc.compute_censored_mse_loss(pred, bound, cens, censored_weight=0.5)
        expected = (1.0 + 0.0 + 0.5 * 2.25) / 3.0
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertAlmostEqual(pred.grad[0, 0].item(), -2.0 / 3.0, places=5)
        self.assertAlmostEqual(pred.grad[1, 0].item(), 0.0, places=6)
        self.assertAlmostEqual(pred.grad[2, 0].item(), 0.5 * 3.0 / 3.0, places=5)

        # margin=0.5 时 pred=2.7 <= bound=3.0 仍受严格惩罚，pred=2.2 <= 2.5 梯度为 0
        pred_m = torch.tensor([[2.2], [2.7]], requires_grad=True)
        loss_m = tc.compute_censored_mse_loss(
            pred_m, torch.tensor([[3.0], [3.0]]), torch.tensor([[1.0], [1.0]]),
            censored_weight=1.0, censored_margin=0.5,
        )
        self.assertAlmostEqual(loss_m.item(), 0.5 * (0.2 ** 2), places=5)
        loss_m.backward()
        self.assertAlmostEqual(pred_m.grad[0, 0].item(), 0.0, places=6)
        self.assertGreater(pred_m.grad[1, 0].item(), 0.0)

    def test_evaluate_censored_metrics_breakdown(self):
        preds = np.array([[5.0], [3.0], [2.5], [3.6]], dtype=np.float64)
        censor = np.array(
            [
                [5.0, 0.0],  # exact diff 0
                [4.0, 0.0],  # exact diff -1
                [2.8, 1.0],  # satisfied (2.5 <= 2.8)
                [3.1, 1.0],  # violated by 0.5
            ],
            dtype=np.float32,
        )
        m = tc.evaluate_censored_metrics(preds, censor, censored_weight=1.0)
        self.assertEqual(m["n_exact"], 2)
        self.assertEqual(m["n_censored"], 2)
        self.assertAlmostEqual(m["pseudo_bound_sat_frac"], 0.5, places=6)
        self.assertAlmostEqual(m["pseudo_mean_violation"], 0.25, places=6)
        self.assertAlmostEqual(m["censored_rmse"], np.sqrt((0.0 + 1.0 + 0.0 + 0.25) / 4.0), places=5)
        self.assertAlmostEqual(m["exact_rmse"], np.sqrt(0.5), places=5)

    def test_train_one_epoch_and_evaluate_with_censored_batch_tuple(self):
        torch.manual_seed(0)
        lin = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(lin.parameters(), lr=0.1)

        class DummyModel(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, graph, pe, le):
                return self.inner(graph[0])

        model = DummyModel(lin)
        x = torch.randn(6, 4)
        ens = torch.zeros(6, 1)  # 故意放 0 以验证使用的是第 5 个 censor 张量而非 ens
        censor = torch.tensor(
            [
                [5.0, 0.0],
                [4.0, 0.0],
                [6.0, 0.0],
                [2.0, 1.0],
                [2.5, 1.0],
                [3.0, 1.0],
            ],
            dtype=torch.float32,
        )
        loader = [([x], None, None, ens, censor)]
        avg_loss, n_samples = tc.train_one_epoch(
            model, loader, opt, torch.device("cpu"), amp=False, censored_weight=1.0
        )
        self.assertEqual(n_samples, 6)
        self.assertGreater(avg_loss, 0.0)
        preds, labels, n_rows = tc.evaluate(model, loader, torch.device("cpu"))
        self.assertEqual(n_rows, 6)
        self.assertEqual(preds.shape, (6, 1))
        self.assertEqual(labels.shape, (6, 1))

    def test_sample_weight_loss_dataset_collate_and_target_mean(self):
        # 1. compute_censored_mse_loss 与 train_one_epoch 逐样本加权梯度验证
        pred = torch.tensor([[3.0], [5.0]], requires_grad=True)
        bound = torch.tensor([[4.0], [4.0]])
        cens = torch.tensor([[0.0], [0.0]])
        sw = torch.tensor([[1.0], [0.25]])
        loss = tc.compute_censored_mse_loss(pred, bound, cens, sample_weight=sw)
        self.assertAlmostEqual(loss.item(), (1.0 * 1.0 + 0.25 * 1.0) / 2.0, places=6)
        loss.backward()
        self.assertAlmostEqual(pred.grad[0, 0].item(), -1.0, places=6)
        self.assertAlmostEqual(pred.grad[1, 0].item(), 0.25, places=6)

        # 2. Dataset + custom_collate + train_one_epoch (含 censored_loss 与无 censored_loss)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "train.csv"
            df = pd.DataFrame({
                "Protein": ["P1", "P1", "P1"],
                "Ligand": ["C", "C", "C"],
                "UniProt": ["U1", "U1", "U1"],
                "Affinity": [4.0, 2.0, 8.0],
                "pKi_relation": ["=", "<", "="],
                "pKi_value_or_bound": [4.0, 3.0, 8.0],
                "w": [1.0, 1.0, 0.25],
            })
            df.to_csv(csv_path, index=False)

            w_mean = train._compute_train_target_mean(
                str(csv_path), ["Affinity"], "exact_mean", sample_weight_column="w"
            )
            self.assertAlmostEqual(w_mean, (4.0 * 1.0 + 8.0 * 0.25) / 1.25, places=6)

            mol_dict = {"C": Chem.MolFromSmiles("C")}
            graph_dict = {"P1.graph": "NODES\n0 0 1 0.0 0.0 0.0\nEDGES\n"}
            for cens_flag in (True, False):
                cfg = SimpleNamespace(
                    pocket_only=0, max_distance=20, n_distance_bins=20,
                    affinity_column=["Affinity"], protein_column="Protein",
                    compound_column="Ligand", uni_prot_column="UniProt",
                    censored_loss=cens_flag, sample_weight_column="w",
                )
                ds = my_dataset.Dataset(
                    str(csv_path), None, cfg, mol_dict=mol_dict, graph_dict=graph_dict
                )
                batch = my_dataset.custom_collate([ds[0], ds[1], ds[2]])
                self.assertEqual(len(batch), 8)
                self.assertEqual(tuple(batch[7].shape), (3, 1))
                np.testing.assert_allclose(batch[7].squeeze(1).numpy(), [1.0, 1.0, 0.25], rtol=1e-6)
                if not cens_flag:
                    self.assertIsNone(batch[4])
                else:
                    self.assertIsNotNone(batch[4])

                lin = torch.nn.Linear(66, 1)
                opt = torch.optim.SGD(lin.parameters(), lr=0.01)

                class DummyGraphModel(torch.nn.Module):
                    def __init__(self, inner):
                        super().__init__()
                        self.inner = inner

                    def forward(self, graph, pe, le):
                        return self.inner(graph[0].mean(dim=1))

                avg_loss, n_samples = tc.train_one_epoch(
                    DummyGraphModel(lin), [batch], opt, torch.device("cpu"), amp=False
                )
                self.assertEqual(n_samples, 3)
                self.assertGreater(avg_loss, 0.0)

            bad_df = df.copy()
            bad_df.loc[0, "w"] = -0.1
            bad_csv = Path(tmp) / "bad.csv"
            bad_df.to_csv(bad_csv, index=False)
            bad_cfg = SimpleNamespace(
                pocket_only=0, max_distance=20, n_distance_bins=20,
                affinity_column=["Affinity"], protein_column="Protein",
                compound_column="Ligand", uni_prot_column="UniProt",
                censored_loss=False, sample_weight_column="w",
            )
            with self.assertRaises(ValueError):
                my_dataset.Dataset(
                    str(bad_csv), None, bad_cfg, mol_dict=mol_dict, graph_dict=graph_dict
                )


if __name__ == "__main__":
    unittest.main()
