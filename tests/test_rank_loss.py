"""同配体成对排序损失的最小单元测试。"""
import unittest

import torch

import train_common as tc


class PairwiseRankLossTest(unittest.TestCase):
    def test_perfect_order_has_no_penalty(self):
        y = torch.tensor([[1.0], [2.0], [3.0]])
        p = torch.tensor([[1.0], [2.0], [3.0]])
        g = torch.tensor([0, 0, 0])
        loss, n = tc.compute_pairwise_rank_loss(p, y, g, rank_margin=0.1)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_ties_and_close_pairs_are_skipped(self):
        y = torch.tensor([[1.0], [1.05], [3.0]])
        p = torch.tensor([[0.0], [0.0], [0.0]])
        g = torch.tensor([0, 0, 0])
        _, n = tc.compute_pairwise_rank_loss(p, y, g, rank_margin=0.1)
        # 只有 (1.05,3.0) 与 (1.0,3.0) 两对满足 >= 0.1
        self.assertEqual(n, 2)

    def test_inverted_order_penalty_equals_gap(self):
        y = torch.tensor([[1.0], [3.0]])
        p = torch.tensor([[3.0], [1.0]])
        g = torch.tensor([0, 0])
        loss, n = tc.compute_pairwise_rank_loss(p, y, g, rank_margin=0.1)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(float(loss), 4.0, places=5)

    def test_different_groups_are_not_paired(self):
        y = torch.tensor([[1.0], [3.0]])
        p = torch.tensor([[3.0], [1.0]])
        g = torch.tensor([0, 1])
        loss, n = tc.compute_pairwise_rank_loss(p, y, g, rank_margin=0.1)
        self.assertEqual(n, 0)
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_censored_rows_are_excluded(self):
        y = torch.tensor([[1.0], [3.0], [0.5]])
        p = torch.tensor([[3.0], [1.0], [0.0]])
        g = torch.tensor([0, 0, 0])
        censored = torch.tensor([[0.0], [0.0], [1.0]])
        loss, n = tc.compute_pairwise_rank_loss(
            p, y, g, is_censored=censored, rank_margin=0.1
        )
        self.assertEqual(n, 1)
        self.assertAlmostEqual(float(loss), 4.0, places=5)


if __name__ == "__main__":
    unittest.main()
