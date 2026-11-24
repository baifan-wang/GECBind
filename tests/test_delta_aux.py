"""相对野生型 Δ 辅助头的目标构造与掩码测试。"""
import unittest

import pandas as pd
import torch

import my_dataset as md


def frame(rows):
    return pd.DataFrame(rows, columns=["Ligand", "species_as_source", "variant_as_source", "Affinity"])


class WtDeltaTargetsTest(unittest.TestCase):
    def test_mutant_gets_offset_from_its_wt_anchor(self):
        df = frame([
            ["L1", "ecoli", "wAHAS", 6.0],
            ["L1", "ecoli", "A26G", 4.5],
            ["L1", "ecoli", "V99M", 5.5],
        ])
        delta, mask = md.compute_wt_delta_targets(df, "Affinity")
        self.assertEqual(mask.tolist(), [0.0, 1.0, 1.0])
        self.assertAlmostEqual(float(delta[1]), -1.5, places=5)
        self.assertAlmostEqual(float(delta[2]), -0.5, places=5)

    def test_anchor_is_per_ligand_and_species(self):
        df = frame([
            ["L1", "ecoli", "wAHAS", 6.0],
            ["L1", "arabidopsis", "Wildtype", 4.0],
            ["L1", "ecoli", "A26G", 5.0],
            ["L1", "arabidopsis", "A26G", 3.0],
            ["L2", "ecoli", "A26G", 5.0],  # L2 没有锚点
        ])
        delta, mask = md.compute_wt_delta_targets(df, "Affinity")
        self.assertEqual(mask.tolist(), [0.0, 0.0, 1.0, 1.0, 0.0])
        self.assertAlmostEqual(float(delta[2]), -1.0, places=5)
        self.assertAlmostEqual(float(delta[3]), -1.0, places=5)

    def test_missing_columns_yield_empty_mask(self):
        df = pd.DataFrame({"Ligand": ["L1"], "Affinity": [5.0]})
        delta, mask = md.compute_wt_delta_targets(df, "Affinity")
        self.assertEqual(mask.tolist(), [0.0])
        self.assertEqual(delta.tolist(), [0.0])

    def test_non_finite_affinity_is_masked(self):
        df = frame([
            ["L1", "ecoli", "wAHAS", 6.0],
            ["L1", "ecoli", "A26G", float("nan")],
        ])
        _, mask = md.compute_wt_delta_targets(df, "Affinity")
        self.assertEqual(mask.tolist(), [0.0, 0.0])

    def test_delta_tensor_shape_for_batching(self):
        df = frame([
            ["L1", "ecoli", "wAHAS", 6.0],
            ["L1", "ecoli", "A26G", 4.5],
        ])
        delta, mask = md.compute_wt_delta_targets(df, "Affinity")
        stacked = torch.stack((torch.as_tensor(delta), torch.as_tensor(mask)))
        self.assertEqual(tuple(stacked.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
