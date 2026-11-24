#!/usr/bin/env python
"""Track A: Apples-to-apples IC50 ablation on the exact 20261107/20261109 split."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = r"D:\anaconda3\envs\pytorch290\python.exe"
ASSETS = ROOT / "assets" / "ic50_10328"
AHAS_HERB = ROOT / "assets" / "ahas_2448" / "herb_assets"
SPLITS = ASSETS / "splits_20261107"
MOL_DICT = AHAS_HERB / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "herbicide_graph_dict_reference_augmented.pkl"
PROT_MAP = AHAS_HERB / "protein_key_map.csv"
LIG_MAP = AHAS_HERB / "ligand_key_map.csv"
LIG_CACHE = ROOT / "assets" / "ahas_2448" / "embedding_cache" / "ligands"
INIT_CKPT = ROOT / "checkpoints" / "bindingnet_ic50_pretrain_full" / "best_val.pth"
RUNS_ROOT = ROOT / "runs" / "ic50_track_a"

SEED = 20261107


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


def ensure_graph_cache(csv_path: Path, cache_dir: Path) -> None:
    if (cache_dir / "graph_cache_manifest.json").is_file():
        print(f"[cache] exists: {cache_dir}", flush=True)
        return
    print(f"[cache] building: {cache_dir} from {csv_path.name}", flush=True)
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
    t0 = time.time()
    cache_root = ASSETS / "graph_cache_20261107"
    ensure_graph_cache(SPLITS / "train_exact.csv", cache_root / "train_exact")
    ensure_graph_cache(SPLITS / "train_plus_pseudo.csv", cache_root / "train_plus_pseudo")
    ensure_graph_cache(SPLITS / "val.csv", cache_root / "val")
    ensure_graph_cache(SPLITS / "test.csv", cache_root / "test")

    configs = [
        {
            "name": "A1_p0_fullseq1280",
            "train_csv": SPLITS / "train_exact.csv",
            "train_cache": cache_root / "train_exact",
            "prot_cache": ROOT / "assets" / "ahas_2448" / "embedding_cache" / "proteins_fullseq_baseline",
            "prot_dim": 1280,
            "censored": False,
            "margin": "0.0",
        },
        {
            "name": "A2_p0_pocket1280",
            "train_csv": SPLITS / "train_exact.csv",
            "train_cache": cache_root / "train_exact",
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_pool_1280",
            "prot_dim": 1280,
            "censored": False,
            "margin": "0.0",
        },
        {
            "name": "A3_p0_delta2560",
            "train_csv": SPLITS / "train_exact.csv",
            "train_cache": cache_root / "train_exact",
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560",
            "prot_dim": 2560,
            "censored": False,
            "margin": "0.0",
        },
        {
            "name": "A4_censor_m0_delta2560",
            "train_csv": SPLITS / "train_plus_pseudo.csv",
            "train_cache": cache_root / "train_plus_pseudo",
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560",
            "prot_dim": 2560,
            "censored": True,
            "margin": "0.0",
        },
        {
            "name": "A5_censor_m05_delta2560",
            "train_csv": SPLITS / "train_plus_pseudo.csv",
            "train_cache": cache_root / "train_plus_pseudo",
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560",
            "prot_dim": 2560,
            "censored": True,
            "margin": "0.5",
        },
        {
            "name": "A6_censor_m0_pocket1280",
            "train_csv": SPLITS / "train_plus_pseudo.csv",
            "train_cache": cache_root / "train_plus_pseudo",
            "prot_cache": ASSETS / "embedding_cache" / "proteins_pocket_pool_1280",
            "prot_dim": 1280,
            "censored": True,
            "margin": "0.0",
        },
    ]

    summary = {}
    for cfg in configs:
        name = cfg["name"]
        rdir = RUNS_ROOT / name
        bd_path = rdir / "reports" / "breakdown.json"
        if bd_path.is_file():
            print(f"[skip] {name} already done", flush=True)
            summary[name] = json.loads(bd_path.read_text(encoding="utf-8"))
            continue

        (rdir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (rdir / "reports").mkdir(parents=True, exist_ok=True)
        print(f"[run] Starting {name} ...", flush=True)
        t_run = time.time()

        train_cmd = [
            PY, "-u", str(ROOT / "train.py"), "train",
            "--project", "ic50_track_a",
            "--run_name", name,
            "--train_csv_file", str(cfg["train_csv"]),
            "--validation_csv_file", str(SPLITS / "val.csv"),
            "--data", str(SPLITS / "test.csv"),
            "--train_cache", str(cfg["train_cache"]),
            "--val_cache", str(cache_root / "val"),
            "--test_cache", str(cache_root / "test"),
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
            "--fusion_mode", "balanced_residual",
            "--checkpoint_dir", str(rdir / "checkpoints"),
            "--init_checkpoint", str(INIT_CKPT),
            "--epochs", "120",
            "--batch_size", "64",
            "--grad_accum", "1",
            "--lr_graph", "1e-4",
            "--lr_proj", "5e-4",
            "--lr_head", "5e-4",
            "--weight_decay", "1e-5",
            "--dropout", "0.1",
            "--grad_clip", "5.0",
            "--freeze_graph_epochs", "0",
            "--lr_scheduler", "cosine",
            "--warmup_epochs", "5",
            "--min_lr_ratio", "0.05",
            "--early_stop_patience", "20",
            "--early_stop_monitor", "val",
            "--best_metric", "val_rmse",
            "--init_head_bias", "exact_mean",
            "--seed", str(SEED),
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
            ("train", cfg["train_csv"], cfg["train_cache"], rdir / "reports" / "train_predictions.csv"),
            ("val", SPLITS / "val.csv", cache_root / "val", rdir / "reports" / "val_predictions.csv"),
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
                "--fusion_mode", "balanced_residual",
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
        summary[name] = bd
        tr_rep = json.loads((rdir / "reports" / "training_report.json").read_text(encoding="utf-8"))
        print(
            f"[done] {name} in {time.time() - t_run:.1f}s | best_ep={tr_rep['best_epoch']} | "
            f"test_exact={bd['test']['exact']} | test_plant_mut={bd['test'].get('exact_plant_and_mutants')}",
            flush=True,
        )

    (RUNS_ROOT / "track_a_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== Track A complete in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
