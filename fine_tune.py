#!/usr/bin/env python
"""T01: 统一多模态微调入口（计划 10.2/13.1）。

- 真正的冻结：图编码器 requires_grad_(False)，且不进入优化器（不是 eval() 敷衍）。
- 参数组学习率：投影/融合 lr_proj、回归头 lr_head、图编码器 lr_graph。
- 可选：--unfreeze_epoch 后解冻图编码器最后 N 层（--unfreeze_graph_layers）。
- 加载预训练 checkpoint 时严格校验 model_config 与 extra_meta。
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import os
import time

import pandas as pd
import torch
import torch.optim as optim

import my_dataset
import my_model
import train_common as tc


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", required=True, help="输出 checkpoint 目录")
    p.add_argument("--encoder_checkpoint", required=True,
                   help="预训练 checkpoint（多模态或 graph-only 基线）")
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
    p.add_argument("--uni_prot_column", default="UniProt")
    p.add_argument("--affinity_column", nargs="+", default=["Affinity"])
    p.add_argument("--modalities", choices=["graph", "graph_esm", "graph_chemberta", "full"],
                   default="full")
    p.add_argument("--graph_only", action="store_true")

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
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
    p.add_argument("--unfreeze_epoch", type=int, default=-1,
                   help="解冻图编码器的 epoch（-1=整个微调保持冻结）")
    p.add_argument("--unfreeze_graph_layers", type=int, default=0,
                   help="解冻时仅解冻 GNN 最后 N 层（0=全部解冻）")
    p.add_argument("--save_interval", type=int, default=1)

    p.add_argument("--n_graph_layers", type=int, default=8)
    p.add_argument("--n_hidden_feats", type=int, default=64)
    p.add_argument("--n_latent_feats", type=int, default=512)
    p.add_argument("--n_residual_blocks", type=int, default=5)
    p.add_argument("--fusion_dim", type=int, default=512)
    p.add_argument("--head_hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--protein_embedding_dim", type=int, default=1280)
    p.add_argument("--ligand_embedding_dim", type=int, default=768)

    p.add_argument("--pocket_only", type=int, default=0)
    p.add_argument("--max_distance", type=int, default=20)
    p.add_argument("--n_distance_bins", type=int, default=20)
    p.add_argument("--out", "-o", default="out.csv")
    p.add_argument("--gpu", type=int, default=0)
    return p


def main(argv=None):
    args = get_parser().parse_args(argv)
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
    for split, cache in (
        ("train", args.train_cache), ("val", args.val_cache), ("test", args.test_cache)
    ):
        if not cache:
            raise ValueError(f"--{split}_cache is required")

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

    model = tc.build_model(args).to(device)
    try:
        cp = my_model.load_multimodal_checkpoint(
            args.encoder_checkpoint, model, device=device,
            expected_extra_meta={"modalities": args.modalities},
        )
        print(f"[finetune] loaded multimodal checkpoint epoch={cp['epoch']}",
              flush=True)
    except ValueError as e:
        if "model_arch" in str(e) or "model_config mismatch" in str(e):
            # 允许 graph-only 基线（P05 格式）作为图编码器初始化
            tc.load_graph_encoder_from_checkpoint(args.encoder_checkpoint, model)
            print(f"[finetune] loaded pretrained graph encoder from "
                  f"{args.encoder_checkpoint} (baseline format)", flush=True)
        else:
            raise

    # 真正的冻结：requires_grad_(False)，且不进入优化器
    frozen = tc.freeze_parameters(model, "graph_encoder")
    print(f"[finetune] frozen {frozen} graph_encoder params", flush=True)

    def make_optimizer():
        groups = tc.optimizer_param_groups(
            model, args.lr_graph, args.lr_proj, args.lr_head, args.weight_decay
        )
        assert all(
            p.requires_grad for g in groups for p in g["params"]
        ), "optimizer must not contain frozen params"
        return optim.AdamW(groups)

    optimizer = make_optimizer()
    ckpt_dir = args.checkpoint_dir
    best_path = os.path.join(ckpt_dir, "best_val.pth")
    final_path = os.path.join(ckpt_dir, "final.pth")
    best_pearson = -float("inf")
    best_epoch = -1
    start_time = time.time()

    for epoch in range(args.epochs):
        if epoch == args.unfreeze_epoch:
            if args.unfreeze_graph_layers > 0:
                n_unfrozen = tc.unfreeze_last_layers(
                    model.graph_encoder, args.unfreeze_graph_layers
                )
            else:
                n_unfrozen = 0
                for p in model.graph_encoder.parameters():
                    p.requires_grad_(True)
                    n_unfrozen += 1
            optimizer = make_optimizer()
            print(f"[finetune] unfroze {n_unfrozen} graph params at epoch {epoch}",
                  flush=True)

        avg_mse, _ = tc.train_one_epoch(
            model, train_loader, optimizer, device,
            grad_accum=args.grad_accum, amp=args.amp, grad_clip=args.grad_clip,
        )
        if args.bn_calibration_samples > 0:
            tc.recalibrate_bn_stats(
                model, train_loader, device, args.bn_calibration_samples
            )
        val_preds, val_labels, n_val = tc.evaluate(model, val_loader, device)
        assert n_val == len(pd.read_csv(args.validation_csv_file))
        v = tc.run_metrics(val_labels, val_preds)
        print(f"[finetune] epoch {epoch:03d} train_mse={avg_mse:.4f} "
              f"val_rmse={v['rmse']:.4f} val_pearson={v['pearson_r']:.4f} "
              f"elapsed={time.time()-start_time:.1f}s", flush=True)
        extra = {
            "seed": args.seed, "graph_only": bool(args.graph_only),
            "modalities": args.modalities,
            "finetune_from": args.encoder_checkpoint,
            "unfreeze_epoch": args.unfreeze_epoch,
            "unfreeze_graph_layers": args.unfreeze_graph_layers,
            "lr_graph": args.lr_graph, "lr_proj": args.lr_proj, "lr_head": args.lr_head,
            "affinity_column": list(args.affinity_column) if args.affinity_column else None,
            "train_csv": args.train_csv_file,
            "val_csv": args.validation_csv_file,
            "test_csv": args.data,
        }
        if (epoch + 1) % max(args.save_interval, 1) == 0 or epoch == args.epochs - 1:
            my_model.save_multimodal_checkpoint(
                final_path, model, optimizer, epoch, extra_meta=extra
            )
        if v["pearson_r"] > best_pearson:
            best_pearson = v["pearson_r"]
            best_epoch = epoch
            my_model.save_multimodal_checkpoint(
                best_path, model, optimizer, epoch, extra_meta=extra
            )

    my_model.load_multimodal_checkpoint(
        best_path, model, device=device,
        expected_extra_meta={"seed": args.seed, "modalities": args.modalities},
    )
    preds, labels, n_rows = tc.evaluate(model, test_loader, device)
    assert n_rows == len(pd.read_csv(args.data))
    tc.write_predictions(args.data, args.out, preds)
    print(f"[finetune] test predictions written: {args.out} ({n_rows} rows)", flush=True)
    if labels.shape[1] > 0:
        print(f"[finetune] test metrics: {json.dumps(tc.run_metrics(labels, preds), default=str)}",
              flush=True)


if __name__ == "__main__":
    main()
