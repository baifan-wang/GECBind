import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import copy

import numpy as np
import pytest
import torch

import my_dataset
import train_common


def test_concordance_prediction_ties_are_order_independent():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.zeros(3)
    assert train_common.concordance_index(y, pred) == pytest.approx(0.5)
    assert train_common.concordance_index(y[::-1], pred) == pytest.approx(0.5)


def test_gradient_accumulation_tail_matches_single_full_batch():
    torch.manual_seed(7)
    base = torch.nn.Linear(1, 1, bias=False)
    accumulated = copy.deepcopy(base)
    full_batch = copy.deepcopy(base)
    samples = []
    for x, y in ((1.0, 2.0), (2.0, 4.0), (3.0, 6.0)):
        graph = (torch.tensor([[x]]),)
        samples.append((graph, None, None, torch.tensor([[y]])))

    class Wrapper(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, graph, _pe, _le):
            return self.layer(graph[0])

    model_acc = Wrapper(accumulated)
    opt_acc = torch.optim.SGD(model_acc.parameters(), lr=0.1)
    train_common.train_one_epoch(
        model_acc, samples, opt_acc, torch.device("cpu"), grad_accum=3, amp=False
    )

    model_full = Wrapper(full_batch)
    opt_full = torch.optim.SGD(model_full.parameters(), lr=0.1)
    opt_full.zero_grad()
    x = torch.tensor([[1.0], [2.0], [3.0]])
    y = torch.tensor([[2.0], [4.0], [6.0]])
    torch.nn.functional.mse_loss(model_full((x,), None, None), y).backward()
    opt_full.step()
    assert torch.allclose(accumulated.weight, full_batch.weight)


def test_gradient_accumulation_weights_unequal_batches_by_sample_count():
    torch.manual_seed(11)
    base = torch.nn.Linear(1, 1, bias=False)
    accumulated = copy.deepcopy(base)
    full_batch = copy.deepcopy(base)

    batches = [
        ((torch.tensor([[1.0], [2.0]]),), None, None, torch.tensor([[2.0], [4.0]])),
        ((torch.tensor([[3.0]]),), None, None, torch.tensor([[6.0]])),
    ]

    class Wrapper(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, graph, _pe, _le):
            return self.layer(graph[0])

    model_acc = Wrapper(accumulated)
    opt_acc = torch.optim.SGD(model_acc.parameters(), lr=0.1)
    train_common.train_one_epoch(
        model_acc, batches, opt_acc, torch.device("cpu"), grad_accum=2, amp=False
    )

    model_full = Wrapper(full_batch)
    opt_full = torch.optim.SGD(model_full.parameters(), lr=0.1)
    opt_full.zero_grad()
    x = torch.tensor([[1.0], [2.0], [3.0]])
    y = torch.tensor([[2.0], [4.0], [6.0]])
    torch.nn.functional.mse_loss(model_full((x,), None, None), y).backward()
    opt_full.step()
    assert torch.allclose(accumulated.weight, full_batch.weight)


def test_collate_rejects_partially_missing_embeddings():
    graph = (
        torch.zeros(1, 66), torch.zeros(0, 2, dtype=torch.long),
        torch.zeros(0, 27), torch.tensor([1, 0], dtype=torch.int32),
    )
    batch = [
        (graph, torch.zeros(4), None, torch.zeros(1)),
        (graph, None, None, torch.zeros(1)),
    ]
    with pytest.raises(ValueError, match="mixed missing/present protein"):
        my_dataset.custom_collate(batch)


def test_train_keeps_frozen_batchnorm_statistics_unchanged():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Sequential(
                torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2)
            )
            self.head = torch.nn.Linear(2, 1)

        def forward(self, graph, _pe, _le):
            return self.head(self.frozen(graph[0]))

    model = Model()
    for p in model.frozen.parameters():
        p.requires_grad_(False)
    bn = model.frozen[1]
    before_mean = bn.running_mean.clone()
    before_var = bn.running_var.clone()
    loader = [
        ((torch.tensor([[1.0, 2.0], [3.0, 5.0]]),), None, None,
         torch.tensor([[1.0], [2.0]]))
    ]
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    train_common.train_one_epoch(
        model, loader, optimizer, torch.device("cpu"), amp=False
    )
    assert torch.equal(bn.running_mean, before_mean)
    assert torch.equal(bn.running_var, before_var)
