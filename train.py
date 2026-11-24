#!/usr/bin/env python
"""T01: 统一多模态训练/预测入口（计划 10/13.1）。

用法（train）:
    python train.py train \
        --train_csv_file data/BindingNetv2-Kd-Ki_train_pocket_seq.csv \
        --validation_csv_file data/BindingNetv2-Kd-Ki_val_pocket_seq.csv \
        --data data/BindingNetv2-Kd-Ki_test_pocket_seq.csv \
        --train_cache /mnt/d/ml/gecbind/runs/graph_cache/atomfeat_train \
        --val_cache /mnt/d/ml/gecbind/runs/graph_cache/atomfeat_val \
        --test_cache /mnt/d/ml/gecbind/runs/graph_cache/atomfeat_test \
        --protein_embedding_cache /mnt/d/ml/gecbind/runs/embedding_cache/proteins \
        --ligand_embedding_cache /mnt/d/ml/gecbind/runs/embedding_cache/ligands \
        --checkpoint_dir /mnt/d/ml/gecbind/runs/checkpoints/multimodal \
        --epochs 30 --batch_size 64 --grad_accum 2 --seed 0

    # graph-only（E01 A 臂）
    ... --graph_only （无需 embedding 缓存）

用法（predict）:
    python train.py predict \
        --data <csv> --cache_dir <graph_cache> \
        [--protein_embedding_cache ... --ligand_embedding_cache ...] \
        --checkpoint_dir <dir> --out out.csv
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

import my_dataset
import my_model
import train_common as tc


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("type", choices=["train", "predict"])
    p.add_argument("--project", default="bindingnet_kd_ki")
    p.add_argument("--run_name", default="pretrain")

    # 数据（真实 Kd-Ki 文件，无陈旧 IC50 默认路径）
    p.add_argument("--train_csv_file",
                   default="data/BindingNetv2-Kd-Ki_train_pocket_seq.csv")
    p.add_argument("--validation_csv_file",
                   default="data/BindingNetv2-Kd-Ki_val_pocket_seq.csv")
    p.add_argument("--data", default="data/BindingNetv2-Kd-Ki_test_pocket_seq.csv")
    p.add_argument("--train_cache", default=None)
    p.add_argument("--val_cache", default=None)
    p.add_argument("--test_cache", default=None)
    p.add_argument("--cache_dir", default=None, help="predict 用图缓存")
    p.add_argument("--mol_dict", default="data/mol_dict")
    p.add_argument("--graph_dict", default="data/kd_ki_graph_dict")
    p.add_argument("--protein_embedding_cache", default=None)
    p.add_argument("--ligand_embedding_cache", default=None)
    p.add_argument("--protein_key_map_csv", default=None)
    p.add_argument("--ligand_key_map_csv", default=None)
    p.add_argument("--protein_column", default="Protein")
    p.add_argument("--compound_column", default="Ligand")
    p.add_argument(
        "--ligand_pose_column", default=None,
        help="显式启用dock pose距离边，并指定每行单记录SDF路径列",
    )
    p.add_argument("--uni_prot_column", default="UniProt")
    p.add_argument("--affinity_column", nargs="+", default=["Affinity"])
    p.add_argument("--modalities", choices=["graph", "graph_esm", "graph_chemberta", "full"],
                   default="full", help="E01 消融：graph / graph_esm / graph_chemberta / full")
    p.add_argument("--graph_only", action="store_true", help="E01 A 臂：仅图分支")

    # 训练
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--ckpt_name", default=None,
                   help="predict 时指定 checkpoint 文件名（默认 best_val.pth，缺失时退回 final.pth）")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--resume", action="store_true",
                   help="从 checkpoint_dir/final.pth 恢复训练（含优化器与历史指标）")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr_graph", type=float, default=1e-5)
    p.add_argument("--lr_proj", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad_clip", type=float, default=1.0,
                   help="梯度范数裁剪（默认 1.0；传极大值如 1e9 可近似禁用）")
    p.add_argument("--bn_calibration_samples", type=int, default=4096)
    p.add_argument("--early_stop_patience", type=int, default=5)
    p.add_argument(
        "--early_stop_monitor",
        choices=["val", "val_rmse", "val_pearson", "all"],
        default="val",
        help="早停与 patience 重置判据（默认 val：仅监测 val_rmse/val_pearson）",
    )
    p.add_argument(
        "--best_metric",
        choices=["val_pearson", "val_rmse", "val_exact_rmse"],
        default="val_pearson",
        help="保存 best_val.pth 的主选指标（val_rmse 在删失损失下指混合删失 RMSE）",
    )
    p.add_argument(
        "--alt_best_metric",
        choices=["none", "val_pearson", "val_rmse", "val_exact_rmse"],
        default="none",
        help="同一次训练轨迹上额外保存一个 best_<metric>.pth，用于选模指标的配对对照",
    )
    p.add_argument("--lr_scheduler", choices=["none", "cosine"], default="none")
    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument(
        "--init_head_bias",
        choices=["none", "train_mean", "exact_mean"],
        default="none",
        help="微调前按训练集目标均值校准输出层 bias 初始偏移",
    )
    p.add_argument("--save_interval", type=int, default=1)

    # 冻结/解冻（计划 10.2）
    p.add_argument("--pretrained_graph_checkpoint", default=None)
    p.add_argument("--init_checkpoint", default=None,
                   help="完整多模态预训练 checkpoint，加载模型权重后从零开始训练（微调）")
    p.add_argument("--freeze_graph_epochs", type=int, default=5)
    p.add_argument("--unfreeze_graph_layers", type=int, default=0,
                   help="解冻时仅解冻 GNN 最后 N 层（0=全部解冻）")

    # 模型
    p.add_argument("--n_graph_layers", type=int, default=8)
    p.add_argument("--n_hidden_feats", type=int, default=64)
    p.add_argument("--n_latent_feats", type=int, default=512)
    p.add_argument("--n_residual_blocks", type=int, default=5)
    p.add_argument("--fusion_dim", type=int, default=512)
    p.add_argument("--head_hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--fusion_mode", choices=["legacy", "balanced_residual"],
        default="legacy", help="融合与回归头模式（balanced_residual 消除 LayerNorm 压幅瓶颈）",
    )
    p.add_argument(
        "--reinit_fusion_head", action="store_true",
        help="微调加载 --init_checkpoint 时即使 fusion_mode 一致也强制重初始化 fusion 和 head",
    )
    p.add_argument("--protein_embedding_dim", type=int, default=1280)
    p.add_argument("--ligand_embedding_dim", type=int, default=768)
    p.add_argument(
        "--censored_loss", action="store_true",
        help="对 pKi_relation == '<' 的左删失样本使用上界 hinge MSE（目标取 pKi_value_or_bound）",
    )
    p.add_argument(
        "--censored_weight", type=float, default=1.0,
        help="删失上界惩罚相对精确 MSE 的权重（默认 1.0）",
    )
    p.add_argument(
        "--censored_margin", type=float, default=0.5,
        help="删失上界 hinge 的安全余量 margin（默认 0.5，把预测推到严格小于上界）",
    )
    p.add_argument(
        "--rank_weight", type=float, default=0.0,
        help="同配体成对排序 hinge 的权重（0 关闭；与删失损失相加）",
    )
    p.add_argument(
        "--rank_margin", type=float, default=0.1,
        help="只对同配体内标签差 >= rank_margin 的行对计排序罚",
    )
    p.add_argument(
        "--delta_aux_weight", type=float, default=0.0,
        help="相对野生型 Δ 辅助头的损失权重（0 关闭；不改推理路径）",
    )
    p.add_argument(
        "--sample_weight_column", default=None,
        help="训练集逐样本损失权重列名（仅作用于 train；val/test 不加权）",
    )

    # 图参数
    p.add_argument("--pocket_only", type=int, default=0)
    p.add_argument("--max_distance", type=int, default=20)
    p.add_argument("--n_distance_bins", type=int, default=20)
    p.add_argument("--protein_extra_node_feats", type=int, default=0)
    p.add_argument("--protein_node_meta_pkl", default=None)
    p.add_argument("--graph_pool_mode", default="mean", choices=("mean", "pocket_attn"))

    p.add_argument("--out", "-o", default="out.csv")
    p.add_argument("--metrics_out", default=None)
    p.add_argument("--gpu", type=int, default=0)
    return p


def _loaders(args):
    if args.type == "train":
        caches = {
            "train": args.train_cache,
            "val": args.val_cache,
            "test": args.test_cache,
        }
        for split, cache in caches.items():
            if not cache:
                raise ValueError(
                    f"--{split}_cache is required for train (got None)"
                )
        train_loader = my_dataset.create_dataset(
            args.train_csv_file, None, tc.make_data_config(args, "train"),
            shuffle=True, cache_dir=args.train_cache, drop_last=False,
        )
        val_loader = my_dataset.create_dataset(
            args.validation_csv_file, None, tc.make_data_config(args, "val"),
            shuffle=False, cache_dir=args.val_cache, drop_last=False,
        )
        test_loader = my_dataset.create_dataset(
            args.data, None, tc.make_data_config(args, "test"),
            shuffle=False, cache_dir=args.test_cache, drop_last=False,
        )
        return train_loader, val_loader, test_loader
    loader = my_dataset.create_dataset(
        args.data, None, tc.make_data_config(args, "test"),
        shuffle=False, cache_dir=args.cache_dir, drop_last=False,
    )
    return loader


def _finite_metric(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _update_early_stopping(train_mse, val_rmse, val_pearson,
                           best_train_mse, best_val_rmse, best_pearson, patience,
                           monitor="val"):
    improved = []
    train_mse = _finite_metric(train_mse)
    val_rmse = _finite_metric(val_rmse)
    val_pearson = _finite_metric(val_pearson)
    train_improved = False
    val_rmse_improved = False
    val_pearson_improved = False
    if train_mse is not None and train_mse < best_train_mse:
        best_train_mse = train_mse
        train_improved = True
    if val_rmse is not None and val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        val_rmse_improved = True
    if val_pearson is not None and val_pearson > best_pearson:
        best_pearson = val_pearson
        val_pearson_improved = True

    if monitor == "all":
        if train_improved:
            improved.append("train_mse")
        if val_rmse_improved:
            improved.append("val_rmse")
        if val_pearson_improved:
            improved.append("val_pearson")
    elif monitor == "val":
        if val_rmse_improved:
            improved.append("val_rmse")
        if val_pearson_improved:
            improved.append("val_pearson")
    elif monitor == "val_rmse":
        if val_rmse_improved:
            improved.append("val_rmse")
    elif monitor == "val_pearson":
        if val_pearson_improved:
            improved.append("val_pearson")
    else:
        raise ValueError(f"unsupported early_stop_monitor: {monitor!r}")

    patience = 0 if improved else patience + 1
    return best_train_mse, best_val_rmse, best_pearson, patience, tuple(improved)


def _restore_early_stopping_state(extra_state, history, monitor="val"):
    # Older checkpoints lack the MSE/RMSE best fields and used Pearson-only patience.
    best_train_mse = float("inf")
    best_val_rmse = float("inf")
    best_pearson = -float("inf")
    patience = 0
    for item in history:
        m_rmse = item.get("censored_rmse") if "censored_rmse" in item else item.get("rmse")
        m_pearson = item.get("exact_pearson_r") if "exact_pearson_r" in item else item.get("pearson_r")
        (best_train_mse, best_val_rmse, best_pearson, patience,
         _) = _update_early_stopping(
            item.get("train_mse"), m_rmse, m_pearson,
            best_train_mse, best_val_rmse, best_pearson, patience,
            monitor=monitor,
        )

    has_new_state = "best_train_mse" in extra_state and "best_val_rmse" in extra_state
    if has_new_state:
        best_train_mse = float(extra_state["best_train_mse"])
        best_val_rmse = float(extra_state["best_val_rmse"])
        patience = int(extra_state.get("patience", patience))
    saved_pearson = _finite_metric(extra_state.get("best_pearson"))
    if saved_pearson is not None:
        best_pearson = saved_pearson
    return best_train_mse, best_val_rmse, best_pearson, patience


def _compute_train_target_mean(
    csv_file: str, affinity_cols, mode: str, sample_weight_column: str | None = None
) -> float:
    df = pd.read_csv(csv_file)
    col = affinity_cols[0]
    vals = pd.to_numeric(df[col], errors="coerce")
    mask = pd.Series(True, index=df.index)
    if mode == "exact_mean":
        if "pKi_relation" in df.columns:
            mask &= ~df["pKi_relation"].astype(str).str.strip().eq("<")
        if "is_pseudo_label" in df.columns:
            pseudo = df["is_pseudo_label"].astype(str).str.strip().str.lower().isin(
                {"true", "1", "1.0", "yes", "y"}
            )
            mask &= ~pseudo
        if not mask.any():
            mask = pd.Series(True, index=df.index)
    valid = mask & vals.notna()
    if sample_weight_column:
        if sample_weight_column not in df.columns:
            raise ValueError(
                f"sample_weight_column {sample_weight_column!r} not found in {csv_file}"
            )
        weights = pd.to_numeric(df[sample_weight_column], errors="raise")
        valid &= weights.notna() & np.isfinite(weights) & (weights >= 0.0)
        vals_v = vals[valid].to_numpy(dtype=np.float64)
        w_v = weights[valid].to_numpy(dtype=np.float64)
        if len(vals_v) == 0 or float(w_v.sum()) <= 0.0:
            raise ValueError(f"no valid positively weighted targets in {csv_file} ({col})")
        return float(np.average(vals_v, weights=w_v))
    vals = vals[valid]
    if len(vals) == 0:
        raise ValueError(f"no valid target values in {csv_file} ({col})")
    return float(vals.mean())


def train(args):
    tc.set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.graph_only:
        args.modalities = "graph"
    need_protein = args.modalities in ("graph_esm", "full")
    need_ligand = args.modalities in ("graph_chemberta", "full")
    missing = []
    if need_protein and not args.protein_embedding_cache:
        missing.append("--protein_embedding_cache")
    if need_ligand and not args.ligand_embedding_cache:
        missing.append("--ligand_embedding_cache")
    if missing:
        raise ValueError(
            f"modalities={args.modalities} requires " + " and ".join(missing)
        )
    train_loader, val_loader, test_loader = _loaders(args)
    model = tc.build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain] model={model.config_meta['model_arch']} params={n_params} "
          f"device={device} seed={args.seed}", flush=True)

    freeze_active = args.freeze_graph_epochs > 0
    if args.pretrained_graph_checkpoint:
        tc.load_graph_encoder_from_checkpoint(args.pretrained_graph_checkpoint, model)
        print(f"[pretrain] loaded pretrained graph encoder from "
              f"{args.pretrained_graph_checkpoint}", flush=True)
        if args.ligand_pose_column:
            print("[pretrain] pose-distance geometry is a new input semantic; "
                  "loaded graph weights are initialization only and require retraining",
                  flush=True)
    if args.init_checkpoint:
        dim_changed = (
            args.protein_embedding_dim != 1280
            or args.ligand_embedding_dim != 768
        )
        graph_arch_changed = (
            getattr(args, "graph_pool_mode", "mean") != "mean"
            or int(getattr(args, "protein_extra_node_feats", 0)) > 0
        )
        cp = my_model.load_multimodal_checkpoint(
            args.init_checkpoint, model, device=device,
            allow_embedding_cache_mismatch=True,
            allow_projection_dim_mismatch=dim_changed,
            allow_geometry_semantic_mismatch=bool(args.ligand_pose_column),
            allow_fusion_arch_mismatch=(args.fusion_mode != "legacy"),
            allow_graph_arch_mismatch=graph_arch_changed,
            allow_delta_aux_mismatch=(args.delta_aux_weight > 0),
            reinit_fusion_head=bool(args.reinit_fusion_head),
        )
        print(f"[finetune] loaded full pretrained weights from "
              f"{args.init_checkpoint} (pretrain_epoch={cp['epoch']})",
              flush=True)
        if args.ligand_pose_column:
            print("[finetune] pose-distance geometry is a new input semantic; "
                  "loaded weights are initialization only and will be retrained",
                  flush=True)
    if not (args.pretrained_graph_checkpoint or args.init_checkpoint):
        freeze_active = False
    if freeze_active:
        tc.freeze_parameters(model, "graph_encoder")
        print(f"[pretrain] frozen graph_encoder for first "
              f"{args.freeze_graph_epochs} epochs", flush=True)

    def make_optimizer():
        groups = tc.optimizer_param_groups(
            model, args.lr_graph, args.lr_proj, args.lr_head, args.weight_decay
        )
        return optim.AdamW(groups)

    optimizer = make_optimizer()
    ckpt_dir = args.checkpoint_dir
    best_path = os.path.join(ckpt_dir, "best_val.pth")
    final_path = os.path.join(ckpt_dir, "final.pth")
    if args.resume:
        if not os.path.exists(final_path):
            raise ValueError(f"--resume requested but {final_path} not found")
        cp = my_model.load_multimodal_checkpoint(final_path, model, device=device)
        if cp.get("optimizer_state_dict"):
            optimizer.load_state_dict(cp["optimizer_state_dict"])
        es = cp.get("extra_state") or {}
        history = list(es.get("history", []))
        best_train_mse, best_val_rmse, best_pearson, patience = \
            _restore_early_stopping_state(
                es, history, monitor=args.early_stop_monitor
            )
        best_epoch = int(es.get("best_epoch", -1))
        best_exact_rmse = float("inf")
        alt_best_epoch = -1
        for item in history:
            value = _finite_metric(item.get("exact_rmse"))
            if value is not None and value < best_exact_rmse:
                best_exact_rmse = value
                alt_best_epoch = int(item["epoch"])
        start_epoch = int(cp["epoch"]) + 1
        print(f"[pretrain] resumed from epoch {cp['epoch']} "
              f"(best_train_mse={best_train_mse:.4f}, best_val_rmse={best_val_rmse:.4f}, "
              f"best_pearson={best_pearson:.4f} epoch {best_epoch}, "
              f"patience={patience}/{args.early_stop_patience}, "
              f"history={len(history)} entries)", flush=True)
    else:
        if args.init_head_bias != "none" and args.affinity_column:
            if args.bn_calibration_samples > 0:
                tc.recalibrate_bn_stats(
                    model, train_loader, device, args.bn_calibration_samples
                )
            target_mean = _compute_train_target_mean(
                args.train_csv_file,
                args.affinity_column,
                args.init_head_bias,
                sample_weight_column=getattr(args, "sample_weight_column", None),
            )
            before_mean, after_mean = tc.calibrate_head_bias(
                model, train_loader, device, target_mean
            )
            print(f"[finetune] calibrated head bias ({args.init_head_bias}): "
                  f"pred_mean {before_mean:.4f} -> {after_mean:.4f} "
                  f"(target={target_mean:.4f})", flush=True)
        history = []
        best_train_mse = float("inf")
        best_val_rmse = float("inf")
        best_pearson = -float("inf")
        best_epoch = -1
        best_exact_rmse = float("inf")
        alt_best_epoch = -1
        patience = 0
        start_epoch = 0
    start_time = time.time()
    peak_mem = 0.0

    for epoch in range(start_epoch, args.epochs):
        # 解冻时机：freeze_graph_epochs 个 epoch 之后，追加新参数组保留动量
        if freeze_active and epoch == args.freeze_graph_epochs:
            if args.unfreeze_graph_layers > 0:
                n_unfrozen = tc.unfreeze_last_layers(
                    model.graph_encoder, args.unfreeze_graph_layers
                )
            else:
                n_unfrozen = 0
                for p in model.graph_encoder.parameters():
                    p.requires_grad_(True)
                    n_unfrozen += 1
            n_added = tc.add_unfrozen_graph_param_group(
                optimizer, model, args.lr_graph, args.weight_decay
            )
            print(f"[pretrain] unfroze {n_unfrozen} graph params ({n_added} added "
                  f"to optimizer, momentum preserved) at epoch {epoch}",
                  flush=True)

        lr_scale = tc.apply_lr_schedule(
            optimizer, epoch, args.epochs,
            scheduler=args.lr_scheduler,
            warmup_epochs=args.warmup_epochs,
            min_lr_ratio=args.min_lr_ratio,
        )
        t0 = time.time()
        grad_stats = {}
        avg_mse, n_train = tc.train_one_epoch(
            model, train_loader, optimizer, device,
            grad_accum=args.grad_accum, amp=args.amp,
            grad_clip=args.grad_clip, grad_stats=grad_stats,
            censored_weight=args.censored_weight,
            censored_margin=args.censored_margin,
            rank_weight=args.rank_weight,
            rank_margin=args.rank_margin,
            delta_aux_weight=args.delta_aux_weight,
        )
        if args.bn_calibration_samples > 0:
            tc.recalibrate_bn_stats(
                model, train_loader, device, args.bn_calibration_samples
            )
        val_preds, val_labels, n_val = tc.evaluate(model, val_loader, device)
        assert n_val == len(pd.read_csv(args.validation_csv_file)), "val dropped rows"
        v = tc.run_metrics(val_labels, val_preds)
        if args.censored_loss and getattr(val_loader.dataset, "_censor_targets", None) is not None:
            vc = tc.evaluate_censored_metrics(
                val_preds, val_loader.dataset._censor_targets,
                censored_weight=args.censored_weight,
                censored_margin=args.censored_margin,
            )
            v.update(vc)
        monitor_rmse = v["censored_rmse"] if (args.censored_loss and "censored_rmse" in v) else v["rmse"]
        monitor_pearson = v["exact_pearson_r"] if (args.censored_loss and "exact_pearson_r" in v) else v["pearson_r"]
        history.append(
            {"epoch": epoch, "train_mse": avg_mse, "n_train": n_train,
             "n_val": n_val, "lr_scale": float(lr_scale), **grad_stats,
             **{k: float(x) if x is not None else None for k, x in v.items()}}
        )
        elapsed = time.time() - start_time
        if torch.cuda.is_available():
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)
        gn_med = grad_stats.get("grad_norm_median", float("nan"))
        clip_fr = grad_stats.get("clip_fraction", 0.0)
        cens_msg = ""
        if args.censored_loss and "censored_rmse" in v:
            cens_msg = (
                f" cens_rmse={v['censored_rmse']:.4f}"
                f" exact_r={v.get('exact_pearson_r', float('nan')):.4f}"
                f" sat={v.get('pseudo_bound_sat_frac', float('nan')):.2f}"
            )
        print(f"[pretrain] epoch {epoch:03d} lr_x={lr_scale:.3f} "
              f"train_mse={avg_mse:.4f} val_rmse={v['rmse']:.4f} "
              f"val_r2={v['r2']:.4f} val_pearson={v['pearson_r']:.4f} "
              f"val_ci={v['ci']:.4f}{cens_msg} gnorm_med={gn_med:.2f} "
              f"clip={clip_fr:.0%} t={time.time()-t0:.1f}s elapsed={elapsed:.1f}s",
              flush=True)

        extra = {
            "seed": args.seed, "split": "train/val/test",
            "modalities": args.modalities,
            "graph_only": bool(args.graph_only),
            "censored_loss": bool(args.censored_loss),
            "censored_weight": float(args.censored_weight),
            "censored_margin": float(args.censored_margin),
            "rank_weight": float(args.rank_weight),
            "rank_margin": float(args.rank_margin),
            "delta_aux_weight": float(args.delta_aux_weight),
            "sample_weight_column": getattr(args, "sample_weight_column", None),
            "freeze_graph_epochs": args.freeze_graph_epochs,
            "unfreeze_graph_layers": args.unfreeze_graph_layers,
            "lr_graph": args.lr_graph, "lr_proj": args.lr_proj, "lr_head": args.lr_head,
            "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "affinity_column": list(args.affinity_column) if args.affinity_column else None,
            "train_csv": args.train_csv_file,
            "val_csv": args.validation_csv_file,
            "test_csv": args.data,
            "pretrained_graph_checkpoint": args.pretrained_graph_checkpoint,
        }
        (best_train_mse, best_val_rmse, best_pearson, patience,
         improved_metrics) = _update_early_stopping(
            avg_mse, monitor_rmse, monitor_pearson,
            best_train_mse, best_val_rmse, best_pearson, patience,
            monitor=args.early_stop_monitor,
        )
        exact_rmse = _finite_metric(v.get("exact_rmse"))
        exact_improved = exact_rmse is not None and exact_rmse < best_exact_rmse
        if exact_improved:
            best_exact_rmse = exact_rmse
            alt_best_epoch = epoch
        improved_metrics = tuple(improved_metrics) + (
            ("val_exact_rmse",) if exact_improved else ()
        )
        is_best = (args.best_metric in improved_metrics) or (best_epoch < 0)
        if is_best:
            best_epoch = epoch
        monitor_result = ",".join(improved_metrics) if improved_metrics else "no metric improved"
        print(f"[pretrain] early-stop({args.early_stop_monitor}) monitor={monitor_result} patience="
              f"{patience}/{args.early_stop_patience} "
              f"best_train_mse={best_train_mse:.4f} best_val_rmse={best_val_rmse:.4f} "
              f"best_val_pearson={best_pearson:.4f}", flush=True)
        state = {
            "history": history, "best_pearson": best_pearson,
            "best_epoch": best_epoch, "patience": patience,
            "best_train_mse": best_train_mse, "best_val_rmse": best_val_rmse,
            "best_exact_rmse": best_exact_rmse, "alt_best_epoch": alt_best_epoch,
        }
        if (epoch + 1) % max(args.save_interval, 1) == 0 or epoch == args.epochs - 1:
            my_model.save_multimodal_checkpoint(
                final_path, model, optimizer, epoch, extra_meta=extra,
                extra_state=state
            )
        if is_best:
            my_model.save_multimodal_checkpoint(
                best_path, model, optimizer, epoch, extra_meta=extra,
                extra_state=state
            )
            print(f"[pretrain] new best ({args.best_metric}) at epoch {epoch}: "
                  f"val_rmse={v['rmse']:.4f} val_pearson={v['pearson_r']:.4f}",
                  flush=True)
        if (args.alt_best_metric != "none"
                and args.alt_best_metric != args.best_metric
                and args.alt_best_metric in improved_metrics):
            alt_path = os.path.join(ckpt_dir, f"best_{args.alt_best_metric}.pth")
            my_model.save_multimodal_checkpoint(
                alt_path, model, optimizer, epoch, extra_meta=extra,
                extra_state=state
            )
            print(f"[pretrain] alt best ({args.alt_best_metric}) at epoch {epoch}: "
                  f"val_exact_rmse={best_exact_rmse:.4f}", flush=True)
        elif patience >= args.early_stop_patience:
            print(f"[pretrain] early stop at epoch {epoch}: "
                  f"{args.early_stop_monitor} had no improvement for "
                  f"{patience} consecutive epochs; "
                  f"best_train_mse={best_train_mse:.4f} best_val_rmse={best_val_rmse:.4f} "
                  f"best_val_pearson={best_pearson:.4f} (best checkpoint epoch {best_epoch})",
                  flush=True)
            break

    # 用 best checkpoint 在测试集上预测
    my_model.load_multimodal_checkpoint(
        best_path, model, device=device,
        expected_extra_meta={
            "seed": args.seed,
            "modalities": args.modalities,
        },
    )
    test_preds, test_labels, n_test = tc.evaluate(model, test_loader, device)
    assert n_test == len(pd.read_csv(args.data)), "test dropped rows"
    if test_labels.shape[1] > 0:
        test_metrics = tc.run_metrics(test_labels, test_preds)
    else:
        test_metrics = None
    report = {
        "task": "T01", "model_arch": model.config_meta["model_arch"],
        "best_epoch": best_epoch, "best_val_metrics": history[best_epoch] if best_epoch >= 0 else None,
        "alt_best_epoch": alt_best_epoch,
        "alt_best_val_metrics": history[alt_best_epoch] if alt_best_epoch >= 0 else None,
        "test_metrics": test_metrics, "history": history,
        "n_params": n_params, "peak_gpu_mem_gb": peak_mem,
        "elapsed_s": round(time.time() - start_time, 1),
        "args": vars(args),
        **tc.code_version_info(),
    }
    print(f"[pretrain] TEST metrics: {json.dumps(test_metrics, default=str)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tc.write_predictions(args.data, args.out, test_preds)
    print(f"[pretrain] predictions written: {args.out}", flush=True)
    if args.metrics_out:
        os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
        with open(args.metrics_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        print(f"[pretrain] metrics written: {args.metrics_out}", flush=True)


def predict(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.graph_only:
        args.modalities = "graph"
    loader = _loaders(args)
    model = tc.build_model(args).to(device)
    if args.ckpt_name:
        ckpt = os.path.join(args.checkpoint_dir, args.ckpt_name)
        if not os.path.exists(ckpt):
            raise ValueError(f"--ckpt_name {args.ckpt_name} not found in {args.checkpoint_dir}")
    else:
        ckpt = os.path.join(args.checkpoint_dir, "best_val.pth")
        if not os.path.exists(ckpt):
            ckpt = os.path.join(args.checkpoint_dir, "final.pth")
    cp = my_model.load_multimodal_checkpoint(
        ckpt, model, device=device, allow_embedding_cache_mismatch=True
    )
    print(f"[predict] loaded checkpoint epoch={cp['epoch']} arch={cp['model_arch']}",
          flush=True)
    preds, labels, n_rows = tc.evaluate(model, loader, device)
    assert n_rows == len(pd.read_csv(args.data)), "predict dropped rows"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tc.write_predictions(args.data, args.out, preds)
    print(f"[predict] predictions written: {args.out} ({n_rows} rows)", flush=True)
    if labels.shape[1] > 0:
        print(f"[predict] metrics: {json.dumps(tc.run_metrics(labels, preds), default=str)}",
              flush=True)


if __name__ == "__main__":
    args = get_parser().parse_args()
    if args.type == "train":
        train(args)
    else:
        predict(args)
