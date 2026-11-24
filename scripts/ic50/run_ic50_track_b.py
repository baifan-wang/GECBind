#!/usr/bin/env python
"""Track B: 5-seed stratified group-disjoint IC50 experiments (B0 legacy vs B1 pocket1280+censor vs B2 delta2560+censor)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = r"D:\anaconda3\envs\pytorch290\python.exe"
ASSETS = ROOT / "assets" / "ic50_10328"
AHAS_HERB = ROOT / "assets" / "ahas_2448" / "herb_assets"
SPLITS_ROOT = ASSETS / "splits_5seed"
CACHES_ROOT = ASSETS / "graph_cache_5seed"
MOL_DICT = AHAS_HERB / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "herbicide_graph_dict_reference_augmented.pkl"
PROT_MAP = AHAS_HERB / "protein_key_map.csv"
LIG_MAP = AHAS_HERB / "ligand_key_map.csv"
LIG_CACHE = ROOT / "assets" / "ahas_2448" / "embedding_cache" / "ligands"
INIT_CKPT = ROOT / "checkpoints" / "bindingnet_ic50_pretrain_full" / "best_val.pth"
RUNS_ROOT = ROOT / "runs" / "ic50_track_b"

SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def run_cmd(cmd: list[str], log_path: Path | None = None) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)} (log={log_path})")


def ensure_cache(csv_path: Path, cache_dir: Path) -> None:
    if (cache_dir / "graph_cache_manifest.json").is_file():
        return
    run_cmd([
        PY, str(ROOT / "precompute_graphs.py"),
        "--csv_file", str(csv_path),
        "--mol_dict", str(MOL_DICT),
        "--graph_dict", str(GRAPH_DICT),
        "--out_dir", str(cache_dir),
        "--pocket_only", "0",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--num_workers", "8",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        default="B1_pocket1280_censor_m0,B2_delta2560_censor_m0,B0_legacy_pseudo",
        help="Comma-separated config names to run",
    )
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--init_checkpoint", default=str(INIT_CKPT), help="Pretrained checkpoint for initialization")
    ap.add_argument("--runs_root", default=str(RUNS_ROOT), help="Root directory for run outputs")
    ap.add_argument("--project_prefix", default="ic50_track_b", help="Project name prefix passed to train.py")
    args = ap.parse_args()

    init_ckpt = Path(args.init_checkpoint)
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_ckpt}")
    runs_root = Path(args.runs_root)
    selected = [x.strip() for x in args.configs.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    all_configs = {
        "B0_legacy_pseudo": {
            "prot_cache": ROOT / "assets" / "ahas_2448" / "embedding_cache" / "proteins_fullseq_baseline",
            "prot_dim": 1280,
            "fusion_mode": "legacy",
            "train_file": "train.csv",
            "train_cache": "train",
            "val_file": "val_exact.csv",
            "val_cache": "val_exact",
            "censored": False,
            "epochs": "40",
            "batch_size": "16",
            "grad_accum": "4",
            "lr_graph": "1e-5",
            "lr_proj": "1e-4",
            "lr_head": "1e-4",
            "grad_clip": "0.5",
            "freeze_epochs": "3",
            "lr_scheduler": "none",
            "warmup_epochs": "0",
            "patience": "6",
            "early_stop_monitor": "all",
            "best_metric": "val_pearson",
            "init_head_bias": "none",
        },
        "B1_pocket1280_censor_m0": {
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_pool_1280",
            "prot_dim": 1280,
            "fusion_mode": "balanced_residual",
            "train_file": "train.csv",
            "train_cache": "train",
            "val_file": "val.csv",
            "val_cache": "val",
            "censored": True,
            "margin": "0.0",
            "epochs": "120",
            "batch_size": "64",
            "grad_accum": "1",
            "lr_graph": "1e-4",
            "lr_proj": "5e-4",
            "lr_head": "5e-4",
            "grad_clip": "5.0",
            "freeze_epochs": "0",
            "lr_scheduler": "cosine",
            "warmup_epochs": "5",
            "patience": "20",
            "early_stop_monitor": "val",
            "best_metric": "val_rmse",
            "init_head_bias": "exact_mean",
        },
        "B2_delta2560_censor_m0": {
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560",
            "prot_dim": 2560,
            "fusion_mode": "balanced_residual",
            "train_file": "train.csv",
            "train_cache": "train",
            "val_file": "val.csv",
            "val_cache": "val",
            "censored": True,
            "margin": "0.0",
            "epochs": "120",
            "batch_size": "64",
            "grad_accum": "1",
            "lr_graph": "1e-4",
            "lr_proj": "5e-4",
            "lr_head": "5e-4",
            "grad_clip": "5.0",
            "freeze_epochs": "0",
            "lr_scheduler": "cosine",
            "warmup_epochs": "5",
            "patience": "20",
            "early_stop_monitor": "val",
            "best_metric": "val_rmse",
            "init_head_bias": "exact_mean",
        },
        "B3_pocket1280_exact": {
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_pool_1280",
            "prot_dim": 1280,
            "fusion_mode": "balanced_residual",
            "train_file": "train_exact.csv",
            "train_cache": "train_exact",
            "val_file": "val_exact.csv",
            "val_cache": "val_exact",
            "censored": False,
            "epochs": "120",
            "batch_size": "64",
            "grad_accum": "1",
            "lr_graph": "1e-4",
            "lr_proj": "5e-4",
            "lr_head": "5e-4",
            "grad_clip": "5.0",
            "freeze_epochs": "0",
            "lr_scheduler": "cosine",
            "warmup_epochs": "5",
            "patience": "20",
            "early_stop_monitor": "val",
            "best_metric": "val_rmse",
            "init_head_bias": "exact_mean",
        },
    }

    t0 = time.time()
    # Ensure any needed caches exist
    for s in seeds:
        sdir = SPLITS_ROOT / f"seed_{s}"
        cdir = CACHES_ROOT / f"seed_{s}"
        ensure_cache(sdir / "train.csv", cdir / "train")
        ensure_cache(sdir / "val.csv", cdir / "val")
        ensure_cache(sdir / "test.csv", cdir / "test")
        if any(all_configs[c]["val_cache"] == "val_exact" for c in selected):
            ensure_cache(sdir / "val_exact.csv", cdir / "val_exact")
        if any(all_configs[c]["train_cache"] == "train_exact" for c in selected):
            ensure_cache(sdir / "train_exact.csv", cdir / "train_exact")

    for cname in selected:
        cfg = all_configs[cname]
        for s in seeds:
            sdir = SPLITS_ROOT / f"seed_{s}"
            cdir = CACHES_ROOT / f"seed_{s}"
            rdir = runs_root / cname / f"seed_{s}"
            bd_path = rdir / "reports" / "breakdown.json"
            if bd_path.is_file():
                print(f"[skip] {cname} seed_{s} already finished", flush=True)
                continue

            (rdir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (rdir / "reports").mkdir(parents=True, exist_ok=True)
            print(f"[run] Starting {cname} seed_{s} ...", flush=True)
            t_run = time.time()

            train_csv = sdir / cfg["train_file"]
            val_csv = sdir / cfg["val_file"]
            test_csv = sdir / "test.csv"
            train_cache = cdir / cfg["train_cache"]
            val_cache = cdir / cfg["val_cache"]
            test_cache = cdir / "test"

            train_cmd = [
                PY, "-u", str(ROOT / "train.py"), "train",
                "--project", f"{args.project_prefix}_{cname}",
                "--run_name", f"seed_{s}",
                "--train_csv_file", str(train_csv),
                "--validation_csv_file", str(val_csv),
                "--data", str(test_csv),
                "--train_cache", str(train_cache),
                "--val_cache", str(val_cache),
                "--test_cache", str(test_cache),
                "--mol_dict", str(MOL_DICT),
                "--graph_dict", str(GRAPH_DICT),
                "--protein_embedding_cache", str(cfg["prot_cache"]),
                "--protein_embedding_dim", str(cfg["prot_dim"]),
                "--ligand_embedding_cache", str(LIG_CACHE),
                "--protein_key_map_csv", str(PROT_MAP),
                "--ligand_key_map_csv", str(LIG_MAP),
                "--pocket_only", "0",
                "--graph_pool_mode", "mean",
                "--modalities", "full",
                "--fusion_mode", cfg["fusion_mode"],
                "--checkpoint_dir", str(rdir / "checkpoints"),
                "--init_checkpoint", str(init_ckpt),
                "--epochs", cfg["epochs"],
                "--batch_size", cfg["batch_size"],
                "--grad_accum", cfg["grad_accum"],
                "--lr_graph", cfg["lr_graph"],
                "--lr_proj", cfg["lr_proj"],
                "--lr_head", cfg["lr_head"],
                "--weight_decay", "1e-5",
                "--dropout", "0.1",
                "--grad_clip", cfg["grad_clip"],
                "--freeze_graph_epochs", cfg["freeze_epochs"],
                "--lr_scheduler", cfg["lr_scheduler"],
                "--warmup_epochs", cfg["warmup_epochs"],
                "--min_lr_ratio", "0.05",
                "--early_stop_patience", cfg["patience"],
                "--early_stop_monitor", cfg["early_stop_monitor"],
                "--best_metric", cfg["best_metric"],
                "--init_head_bias", cfg["init_head_bias"],
                "--seed", str(s),
                "--out", str(rdir / "reports" / "test_predictions.csv"),
                "--metrics_out", str(rdir / "reports" / "training_report.json"),
            ]
            if cfg["censored"]:
                train_cmd += [
                    "--censored_loss",
                    "--censored_weight", "1.0",
                    "--censored_margin", cfg["margin"],
                ]
            run_cmd(train_cmd, log_path=rdir / "train.log")

            for split_name, csv_p, c_p, out_p in [
                ("train", train_csv, train_cache, rdir / "reports" / "train_predictions.csv"),
                ("val", val_csv, val_cache, rdir / "reports" / "val_predictions.csv"),
            ]:
                run_cmd([
                    PY, "-u", str(ROOT / "train.py"), "predict",
                    "--data", str(csv_p),
                    "--cache_dir", str(c_p),
                    "--mol_dict", str(MOL_DICT),
                    "--graph_dict", str(GRAPH_DICT),
                    "--protein_embedding_cache", str(cfg["prot_cache"]),
                    "--protein_embedding_dim", str(cfg["prot_dim"]),
                    "--ligand_embedding_cache", str(LIG_CACHE),
                    "--protein_key_map_csv", str(PROT_MAP),
                    "--ligand_key_map_csv", str(LIG_MAP),
                    "--pocket_only", "0",
                    "--graph_pool_mode", "mean",
                    "--modalities", "full",
                    "--fusion_mode", cfg["fusion_mode"],
                    "--dropout", "0.1",
                    "--batch_size", "64",
                    "--checkpoint_dir", str(rdir / "checkpoints"),
                    "--out", str(out_p),
                ])

            run_cmd([
                PY, str(ROOT / "scripts" / "ic50" / "eval_ic50_breakdown.py"),
                "--files",
                f"train={rdir / 'reports' / 'train_predictions.csv'}",
                f"val={rdir / 'reports' / 'val_predictions.csv'}",
                f"test={rdir / 'reports' / 'test_predictions.csv'}",
                "--out_json", str(bd_path),
            ])
            bd = json.loads(bd_path.read_text(encoding="utf-8"))
            rep = json.loads((rdir / "reports" / "training_report.json").read_text(encoding="utf-8"))
            print(
                f"[done] {cname} seed_{s} in {time.time() - t_run:.1f}s | best_ep={rep['best_epoch']} | "
                f"test_exact={bd['test']['exact']} | test_censor={bd['test'].get('censored_check')}",
                flush=True,
            )

    print(f"=== Track B run complete in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
