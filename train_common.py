#!/usr/bin/env python
"""T01: 统一多模态训练/验证/预测共享工具。

供 train.py 与 fine_tune.py 共用（计划 10/13.1）：
    - 数据集/模型/优化器构建（参数组学习率、冻结过滤）
    - 单 epoch 训练（梯度累积 + epoch 尾 flush、BF16 autocast、梯度裁剪）
    - 验证/预测（顺序保持、无标签支持、BN running stats 重校准）
    - 指标（RMSE/MAE/Pearson/Spearman/R2/CI，CI 为 O(n log n)）
    - 预训练图编码器权重迁移
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import glob
import hashlib
import math
import os
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import my_dataset
import my_model
from utils import BondTypeIndexer, calculate_statistics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def concordance_index(y_true, y_pred):
    """O(n log n) Harrell C-index；预测并列按 0.5 个一致对计数。"""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = len(y_true)
    if n < 2:
        return np.nan
    order = np.argsort(y_pred, kind="mergesort")
    yp = y_pred[order]
    yt = y_true[order]
    uniq = np.unique(y_true)
    rank = np.searchsorted(uniq, yt)
    # Fenwick 树：统计每个 i 之前 yt 小于 yt[i] 的个数（permissible 对）
    bit = np.zeros(n + 1, dtype=np.int64)

    def update(i, delta):
        i += 1
        while i <= n:
            bit[i] += delta
            i += i & (-i)

    def query(i):
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & (-i)
        return s

    concordant = 0.0
    total = 0
    # 相同预测值必须成组查询后再写入 Fenwick 树，否则结果会依赖输入顺序。
    start = 0
    seen = 0
    while start < n:
        end = start + 1
        while end < n and yp[end] == yp[start]:
            end += 1
        for i in range(start, end):
            less = query(rank[i])
            equal = query(rank[i] + 1) - less
            permissible = seen - equal
            # 预测按升序处理：此前真实值更小才是一致对。
            concordant += less
            total += permissible
        # 组内 y_true 不等的配对也是 permissible，预测并列贡献 0.5。
        group_ranks = rank[start:end]
        group_size = end - start
        _, counts = np.unique(group_ranks, return_counts=True)
        within = group_size * (group_size - 1) // 2
        within -= int(np.sum(counts * (counts - 1) // 2))
        concordant += 0.5 * within
        total += within
        for i in range(start, end):
            update(rank[i], 1)
        seen += group_size
        start = end
    if total == 0:
        return np.nan
    return concordant / total


def run_metrics(y_true, y_pred):
    stats = calculate_statistics(y_true, y_pred)
    stats["ci"] = concordance_index(y_true, y_pred)
    return stats


def make_data_config(args, split):
    """构造 my_dataset 所需配置（graph_only 时不加载嵌入缓存）。"""
    modalities = getattr(args, "modalities", "full")
    if getattr(args, "graph_only", False):
        modalities = "graph"
    use_protein = modalities in ("graph_esm", "full")
    use_ligand = modalities in ("graph_chemberta", "full")
    return SimpleNamespace(
        mol_dict=args.mol_dict,
        graph_dict=args.graph_dict,
        cache_dir=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_distance=args.max_distance,
        n_distance_bins=args.n_distance_bins,
        pocket_only=args.pocket_only,
        protein_extra_node_feats=int(getattr(args, "protein_extra_node_feats", 0)),
        protein_node_meta_pkl=getattr(args, "protein_node_meta_pkl", None),
        affinity_column=(list(args.affinity_column) if args.affinity_column else None),
        protein_column=args.protein_column,
        compound_column=args.compound_column,
        uni_prot_column=getattr(args, "uni_prot_column", "UniProt"),
        ligand_pose_column=getattr(args, "ligand_pose_column", None),
        delta_aux=float(getattr(args, "delta_aux_weight", 0.0)) > 0,
        protein_embedding_dim=getattr(args, "protein_embedding_dim", 1280),
        ligand_embedding_dim=getattr(args, "ligand_embedding_dim", 768),
        protein_embedding_cache=(
            args.protein_embedding_cache if use_protein else None
        ),
        ligand_embedding_cache=(
            args.ligand_embedding_cache if use_ligand else None
        ),
        protein_key_map_csv=(args.protein_key_map_csv if use_protein else None),
        ligand_key_map_csv=(args.ligand_key_map_csv if use_ligand else None),
        censored_loss=bool(getattr(args, "censored_loss", False) and split in ("train", "val")),
        sample_weight_column=(getattr(args, "sample_weight_column", None) if split == "train" else None),
    )


def make_model_config(args):
    # n_edge_feats = 蛋白边(1 + bins) + 配体键(5) + 交互(1)，与 ComplexTensorConverter 一致
    n_edge_feats = 1 + args.n_distance_bins + BondTypeIndexer.nbonds + 1
    extra_feats = int(getattr(args, "protein_extra_node_feats", 0))
    n_node_feats = int(getattr(args, "n_node_feats", 66 + extra_feats))
    return SimpleNamespace(
        n_node_feats=n_node_feats,
        n_edge_feats=n_edge_feats,
        n_graph_layers=args.n_graph_layers,
        n_hidden_feats=args.n_hidden_feats,
        n_latent_feats=args.n_latent_feats,
        n_residual_blocks=args.n_residual_blocks,
        graph_pool_mode=getattr(args, "graph_pool_mode", "mean"),
        protein_embedding_dim=getattr(args, "protein_embedding_dim", 1280),
        ligand_embedding_dim=getattr(args, "ligand_embedding_dim", 768),
        fusion_dim=getattr(args, "fusion_dim", 512),
        head_hidden=getattr(args, "head_hidden", 128),
        dropout=getattr(args, "dropout", 0.1),
        fusion_mode=getattr(args, "fusion_mode", "legacy"),
        modalities=getattr(args, "modalities", "full"),
        graph_only=bool(getattr(args, "graph_only", False)),
        interaction_geometry_schema=(
            my_dataset.POSE_DISTANCE_GEOMETRY_SCHEMA
            if getattr(args, "ligand_pose_column", None) else None
        ),
        seed=getattr(args, "seed", 0),
        delta_aux=float(getattr(args, "delta_aux_weight", 0.0)) > 0,
        protein_column=args.protein_column,
        compound_column=args.compound_column,
        uni_prot_column=getattr(args, "uni_prot_column", "UniProt"),
        affinity_column=(list(args.affinity_column) if args.affinity_column else None),
        train_csv=getattr(args, "train_csv_file", None),
        val_csv=getattr(args, "validation_csv_file", None),
        test_csv=getattr(args, "data", None),
    )


def build_model(args):
    config = make_model_config(args)
    modalities = config.modalities
    use_protein = modalities in ("graph_esm", "full")
    use_ligand = modalities in ("graph_chemberta", "full")
    return my_model.create_multimodal_model(
        config,
        protein_cache_dir=args.protein_embedding_cache if use_protein else None,
        ligand_cache_dir=args.ligand_embedding_cache if use_ligand else None,
    )


def optimizer_param_groups(model, lr_graph, lr_proj, lr_head, weight_decay):
    """按参数组构建优化器参数；冻结参数（requires_grad=False）自动排除。"""
    groups = []
    if not model.graph_only:
        for name in ("protein_projection", "ligand_projection", "fusion"):
            if not hasattr(model, name):
                continue
            params = [
                p for p in getattr(model, name).parameters() if p.requires_grad
            ]
            if params:
                groups.append({
                    "params": params, "lr": lr_proj,
                    "base_lr": lr_proj, "weight_decay": weight_decay,
                })
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    if head_params:
        groups.append({
            "params": head_params, "lr": lr_head,
            "base_lr": lr_head, "weight_decay": weight_decay,
        })
    graph_params = [p for p in model.graph_encoder.parameters() if p.requires_grad]
    if graph_params:
        groups.append({
            "params": graph_params, "lr": lr_graph,
            "base_lr": lr_graph, "weight_decay": weight_decay,
        })
    return groups


def add_unfrozen_graph_param_group(optimizer, model, lr_graph, weight_decay):
    """把新解冻的 graph_encoder 参数追加到现有优化器，保留已有参数组的动量状态。"""
    existing = {
        id(p) for g in optimizer.param_groups for p in g["params"]
    }
    new_params = [
        p for p in model.graph_encoder.parameters()
        if p.requires_grad and id(p) not in existing
    ]
    if new_params:
        optimizer.add_param_group({
            "params": new_params, "lr": lr_graph,
            "base_lr": lr_graph, "weight_decay": weight_decay,
        })
    return len(new_params)


def compute_lr_scale(
    epoch: int,
    epochs: int,
    scheduler: str = "none",
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.05,
) -> float:
    """按 epoch 计算学习率缩放系数（支持线性 warmup + cosine 退火）。"""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return max(min_lr_ratio, float(epoch + 1) / float(warmup_epochs))
    if scheduler == "none":
        return 1.0
    if scheduler == "cosine":
        total = max(1, epochs - max(0, warmup_epochs))
        step = max(0, epoch - max(0, warmup_epochs))
        if total <= 1:
            return 1.0
        progress = min(1.0, float(step) / float(total - 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    raise ValueError(f"unsupported scheduler: {scheduler!r}")


def apply_lr_schedule(
    optimizer,
    epoch: int,
    epochs: int,
    scheduler: str = "none",
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.05,
) -> float:
    """按 base_lr 更新优化器各参数组学习率，返回本 epoch 缩放系数。"""
    scale = compute_lr_scale(
        epoch, epochs, scheduler=scheduler,
        warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio,
    )
    for g in optimizer.param_groups:
        base_lr = g.setdefault("base_lr", g["lr"])
        g["lr"] = base_lr * scale
    return scale


def calibrate_head_bias(model, loader, device, target_mean: float) -> tuple:
    """根据训练集初始平均预测把回归头末层 bias 对齐目标均值，消除起始全局偏移。"""
    preds, _, _ = evaluate(model, loader, device)
    pred_mean = float(np.mean(preds))
    delta = float(target_mean) - pred_mean
    last_linear = None
    for mod in model.head.modules():
        if isinstance(mod, torch.nn.Linear):
            last_linear = mod
    if last_linear is None or last_linear.bias is None:
        raise ValueError("model.head has no Linear layer with bias to calibrate")
    with torch.no_grad():
        last_linear.bias.add_(delta)
    return pred_mean, pred_mean + delta


def load_graph_encoder_from_checkpoint(checkpoint_path, model):
    """把预训练权重载入 graph_encoder（严格）。

    支持两种格式：
      - P05 基线（train_baseline.py）：checkpoint['encoder_state_dict']
      - 多模态 checkpoint（save_multimodal_checkpoint）：model_state_dict 中
        'graph_encoder.*' 前缀
    """
    cp = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in cp:
        src = {
            k[len("graph_encoder."):]: v
            for k, v in cp["model_state_dict"].items()
            if k.startswith("graph_encoder.")
        }
    elif "encoder_state_dict" in cp:
        src = cp["encoder_state_dict"]
    else:
        raise ValueError(
            f"unsupported pretrained checkpoint format: {checkpoint_path}"
        )
    missing, unexpected = model.graph_encoder.load_state_dict(src, strict=True)
    if missing or unexpected:
        raise ValueError(
            f"graph encoder load mismatch: missing={missing} unexpected={unexpected}"
        )
    return cp


def freeze_parameters(model, prefix: str):
    """把指定前缀的参数设为 requires_grad=False。"""
    n = 0
    for name, p in model.named_parameters():
        if name.startswith(prefix):
            p.requires_grad_(False)
            n += 1
    return n


def unfreeze_last_layers(module, n_layers: int) -> int:
    """解冻图编码器 GNN 最后 n_layers 个 gcl 层权重。"""
    gcl = [
        (name, m)
        for name, m in module.gnn.named_children()
        if name.startswith("gcl_")
    ]
    gcl.sort(key=lambda kv: int(kv[0].split("_")[1]))
    count = 0
    for _, m in gcl[max(0, len(gcl) - n_layers):]:
        for p in m.parameters():
            p.requires_grad_(True)
            count += 1
    return count


def compute_censored_mse_loss(
    pred: torch.Tensor,
    target_or_bound: torch.Tensor,
    is_censored: torch.Tensor,
    censored_weight: float = 1.0,
    censored_margin: float = 0.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """精确样本按 MSE、左删失 (<) 样本按带安全余量 (bound - margin) 的上界 hinge MSE 计算。"""
    exact_sq = (1.0 - is_censored) * (pred - target_or_bound).pow(2)
    eff_bound = target_or_bound - float(censored_margin)
    cens_sq = float(censored_weight) * is_censored * torch.relu(pred - eff_bound).pow(2)
    per_sample = exact_sq + cens_sq
    if sample_weight is not None:
        per_sample = per_sample * sample_weight
    return per_sample.mean()


def evaluate_censored_metrics(
    preds: np.ndarray,
    censor_targets: np.ndarray,
    censored_weight: float = 1.0,
    censored_margin: float = 0.0,
) -> dict:
    """在含左删失 (<) 样本的验证集上分别核算混合删失 RMSE 与精确子集指标。"""
    p = np.asarray(preds, dtype=np.float64).reshape(-1, 1)
    bounds = np.asarray(censor_targets[:, 0:1], dtype=np.float64)
    is_cens = np.asarray(censor_targets[:, 1:2] >= 0.5, dtype=bool)
    eff_bounds = bounds - float(censored_margin)
    sq = np.where(
        is_cens,
        float(censored_weight) * np.maximum(0.0, p - eff_bounds) ** 2,
        (p - bounds) ** 2,
    )
    out = {"censored_rmse": float(np.sqrt(np.mean(sq)))}
    exact_mask = ~is_cens[:, 0]
    out["n_exact"] = int(np.sum(exact_mask))
    if out["n_exact"] >= 2:
        em = run_metrics(bounds[exact_mask], p[exact_mask])
        out["exact_rmse"] = float(em["rmse"])
        out["exact_pearson_r"] = float(em["pearson_r"])
        out["exact_r2"] = float(em["r2"])
        out["exact_ci"] = float(em["ci"])
    cens_mask = is_cens[:, 0]
    out["n_censored"] = int(np.sum(cens_mask))
    if out["n_censored"] >= 1:
        viol = np.maximum(0.0, p[cens_mask] - bounds[cens_mask])
        out["pseudo_bound_sat_frac"] = float(np.mean(p[cens_mask] <= bounds[cens_mask]))
        out["pseudo_mean_violation"] = float(np.mean(viol))
    return out


def compute_pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    groups: torch.Tensor,
    is_censored: torch.Tensor | None = None,
    rank_margin: float = 0.1,
) -> tuple:
    """同配体内的成对排序 hinge：max(0, (y_i - y_j) - (p_i - p_j))。

    只对同一配体、标签差 ≥ rank_margin 的行对计罚；删失行的标签是伪值，不参与。
    返回 (loss, 有效对数)；无有效行对时 loss 为 0。
    """
    p = pred.reshape(-1)
    y = target.reshape(-1)
    g = groups.reshape(-1)
    valid = torch.ones_like(y, dtype=torch.bool)
    if is_censored is not None:
        valid = is_censored.reshape(-1) < 0.5
    d_true = y.unsqueeze(0) - y.unsqueeze(1)
    d_pred = p.unsqueeze(0) - p.unsqueeze(1)
    same_group = g.unsqueeze(0) == g.unsqueeze(1)
    pair_mask = (
        same_group
        & valid.unsqueeze(0)
        & valid.unsqueeze(1)
        & (d_true >= float(rank_margin))
    )
    n_pairs = int(pair_mask.sum().item())
    if n_pairs == 0:
        return pred.new_zeros(()), 0
    hinge = torch.relu(d_true[pair_mask] - d_pred[pair_mask])
    return hinge.mean(), n_pairs


def train_one_epoch(
    model, loader, optimizer, device, grad_accum=1,
    amp=True, grad_clip=None, grad_stats=None,
    censored_weight=1.0, censored_margin=0.0,
    rank_weight=0.0, rank_margin=0.1,
    delta_aux_weight=0.0,
):
    """单 epoch 训练；返回平均损失与样本数。梯度累积在 epoch 尾 flush。"""
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    model.train()
    # requires_grad=False 还不足以冻结 BatchNorm running stats；完全冻结的
    # 子模块必须保持 eval。部分解冻时，各自完全冻结的子块仍单独保持 eval。
    for module in model.modules():
        params = list(module.parameters(recurse=True))
        if params and not any(p.requires_grad for p in params):
            module.eval()
    total_loss = 0.0
    n_batches = 0
    n_samples = 0
    grad_norms = []
    clipped_steps = 0
    rank_loss_sum = 0.0
    rank_pairs_total = 0
    delta_loss_sum = 0.0
    delta_anchor_total = 0
    optimizer.zero_grad()
    accum = 0
    accum_samples = 0
    use_bf16 = amp and device.type == "cuda"
    for batch_items in loader:
        batch, pe, le, ens = batch_items[:4]
        censor = batch_items[4].to(device) if len(batch_items) > 4 and batch_items[4] is not None else None
        groups = batch_items[5].to(device) if len(batch_items) > 5 and batch_items[5] is not None else None
        delta_pair = batch_items[6].to(device) if len(batch_items) > 6 and batch_items[6] is not None else None
        sample_weight = batch_items[7].to(device) if len(batch_items) > 7 and batch_items[7] is not None else None
        graph = [t.to(device) for t in batch]
        ens = ens.to(device)
        pe = pe.to(device) if pe is not None else None
        le = le.to(device) if le is not None else None
        want_delta = delta_aux_weight > 0 and delta_pair is not None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if want_delta:
                pred, delta_pred = model(graph, pe, le, want_delta=True)
            else:
                pred = model(graph, pe, le)
            if censor is not None:
                loss = compute_censored_mse_loss(
                    pred, censor[:, :1], censor[:, 1:2],
                    censored_weight=censored_weight,
                    censored_margin=censored_margin,
                    sample_weight=sample_weight,
                )
            elif sample_weight is not None:
                loss = ((pred - ens).pow(2) * sample_weight).mean()
            else:
                loss = torch.nn.functional.mse_loss(pred, ens)
            if rank_weight > 0 and groups is not None:
                rank_loss, n_pairs = compute_pairwise_rank_loss(
                    pred, ens, groups,
                    is_censored=censor[:, 1:2] if censor is not None else None,
                    rank_margin=rank_margin,
                )
                if n_pairs:
                    loss = loss + float(rank_weight) * rank_loss
                    rank_loss_sum += float(rank_loss.detach()) * n_pairs
                    rank_pairs_total += n_pairs
            if want_delta:
                anchor_mask = delta_pair[:, 1] > 0.5
                n_anchor = int(anchor_mask.sum().item())
                if n_anchor:
                    aux = torch.nn.functional.mse_loss(
                        delta_pred[anchor_mask], delta_pair[anchor_mask, 0:1]
                    )
                    loss = loss + float(delta_aux_weight) * aux
                    delta_loss_sum += float(aux.detach()) * n_anchor
                    delta_anchor_total += n_anchor
        batch_samples = ens.shape[0]
        (loss * batch_samples).backward()
        accum += 1
        accum_samples += batch_samples
        if accum % grad_accum == 0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(accum_samples)
            if grad_clip is not None:
                gn = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                ))
                grad_norms.append(gn)
                if gn > grad_clip:
                    clipped_steps += 1
            optimizer.step()
            optimizer.zero_grad()
            accum = 0
            accum_samples = 0
        total_loss += loss.item() * batch_samples
        n_batches += 1
        n_samples += batch_samples
    if accum > 0:  # epoch 尾部 flush；按实际样本数归一化
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(accum_samples)
        if grad_clip is not None:
            gn = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip
            ))
            grad_norms.append(gn)
            if gn > grad_clip:
                clipped_steps += 1
        optimizer.step()
        optimizer.zero_grad()
    if n_batches == 0:
        raise ValueError("training loader is empty")
    if grad_stats is not None:
        grad_stats.clear()
        grad_stats["n_opt_steps"] = len(grad_norms)
        if rank_pairs_total:
            grad_stats["rank_loss_mean"] = float(rank_loss_sum / rank_pairs_total)
            grad_stats["rank_pairs_per_epoch"] = int(rank_pairs_total)
        if delta_anchor_total:
            grad_stats["delta_aux_loss_mean"] = float(delta_loss_sum / delta_anchor_total)
            grad_stats["delta_anchor_per_epoch"] = int(delta_anchor_total)
        if grad_norms:
            grad_stats["grad_norm_median"] = float(np.median(grad_norms))
            grad_stats["grad_norm_max"] = float(np.max(grad_norms))
            grad_stats["clip_fraction"] = float(clipped_steps / len(grad_norms))
    return total_loss / n_samples, n_samples


def evaluate(model, loader, device):
    """验证/预测：返回 (preds, labels, n_rows)，顺序与 loader 一致。"""
    model.eval()
    preds = []
    labels = []
    n_rows = 0
    with torch.no_grad():
        for batch_items in loader:
            batch, pe, le, ens = batch_items[:4]
            graph = [t.to(device) for t in batch]
            pe = pe.to(device) if pe is not None else None
            le = le.to(device) if le is not None else None
            pred = model(graph, pe, le)
            n_rows += ens.shape[0]
            preds.append(pred.cpu().numpy())
            labels.append(ens.cpu().numpy())
    return (
        np.concatenate(preds, axis=0),
        np.concatenate(labels, axis=0),
        n_rows,
    )


def recalibrate_bn_stats(model, loader, device, n_samples):
    """用训练集前 n_samples 行更新图编码器 BN running stats。"""
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters(recurse=False))
            if any(p.requires_grad for p in params):
                module.train()
    count = 0
    with torch.no_grad():
        for batch_items in loader:
            batch, pe, le, _ = batch_items[:4]
            graph = [t.to(device) for t in batch]
            pe = pe.to(device) if pe is not None else None
            le = le.to(device) if le is not None else None
            model(graph, pe, le)
            count += batch[0].shape[0]
            if count >= n_samples:
                break
    model.eval()


def write_predictions(csv_file, out_path, preds):
    """按输入 CSV 顺序写出预测（保持行数/顺序；无标签 CSV 也支持）。"""
    df = pd.read_csv(csv_file)
    if len(df) != len(preds):
        raise ValueError(f"prediction rows {len(preds)} != input rows {len(df)}")
    df = df.copy()
    df["Prediction"] = preds[:, 0]
    df.to_csv(out_path, index=False)
    return out_path


def source_code_sha256(root=None):
    """项目源码树哈希：固定 glob（py/sh/测试/审计脚本），按路径排序后聚合。

    用于把实验产物（metrics/checkpoint extra_meta）与代码版本绑定，避免
    新旧代码结果混淆。数据/缓存/权重目录不纳入（其哈希由 manifests 单独记录）。
    """
    root = root or os.path.dirname(os.path.abspath(__file__))
    patterns = ("*.py", "*.sh", "tests/*.py",
                "artifacts/audits/*.py", "artifacts/reports/*.py")
    files = set()
    for pat in patterns:
        files.update(glob.glob(os.path.join(root, pat)))
    files = sorted(f for f in files if "__pycache__" not in f)
    h = hashlib.sha256()
    for f in files:
        rel = os.path.relpath(f, root)
        with open(f, "rb") as fh:
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(fh.read())
            h.update(b"\x00")
    return h.hexdigest()


def code_version_info(root=None):
    """当前代码版本：git describe（tag/commit/dirty）+ 源码树哈希。"""
    root = root or os.path.dirname(os.path.abspath(__file__))
    info = {
        "code_version": None,
        "git_commit": None,
        "source_sha256": source_code_sha256(root),
    }
    try:
        out = subprocess.run(
            ["git", "-C", root, "describe", "--tags", "--always", "--dirty"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            info["code_version"] = out.stdout.strip()
        out = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            info["git_commit"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info
