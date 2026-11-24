"""p3a：选模指标的配对对照（val_exact_rmse vs val_rmse），同划分 / 同 cache / 同超参。

一次训练轨迹上同时保存两个 best checkpoint：
  best_val.pth              --best_metric val_rmse        （对照臂：混合删失 RMSE）
  best_val_exact_rmse.pth   --alt_best_metric val_exact_rmse（实验臂：精确子集 RMSE）
早停与 patience 仍由 --early_stop_monitor val 驱动，两条臂跑的是完全相同的 epoch 序列，
差异只来自"保存哪一轮的权重"。

用法：
  python run_p3a_selection_metric.py --seeds 20261112
  python run_p3a_selection_metric.py            # 全部 5 个种子
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
ASSETS = ROOT / "assets" / "ahas_2448"
TAG = "p3a_docking_selection"
RUNROOT = ROOT / "runs" / TAG
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

PYTHON = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
TRAIN = ROOT / "train.py"
BREAKDOWN = ROOT / "scripts" / "eval_ahas_breakdown.py"

INIT_CKPT = Path(r"D:\ml\gecbind\runs\checkpoints\docking_pretrain_full\best_val.pth")
PROT_CACHE = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"
LIG_CACHE = ASSETS / "embedding_cache" / "ligands"
MOL_DICT = ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "pose_graph_dict.pkl"
PROT_MAP = ASSETS / "herb_assets" / "protein_key_map.csv"
LIG_MAP = ASSETS / "herb_assets" / "ligand_key_map.csv"

ARMS = {
    "val_rmse": "best_val.pth",
    "val_exact_rmse": "best_val_exact_rmse.pth",
}

# name -> (csv, cache_dir)
EVALSETS = {
    "val": ("splits/seed_{seed}/val_geometry.csv", "graph_cache_geometry/seed_{seed}/val"),
    "test": ("splits/seed_{seed}/test_geometry.csv", "graph_cache_geometry/seed_{seed}/test"),
    "ind35": ("independent35/independent35_geometry.csv", "graph_cache_geometry/independent35"),
    "exp2_85": (
        "independent_exp2_85/independent_exp2_85_geometry.csv",
        "graph_cache_geometry_exp2_85/independent_exp2_85",
    ),
    "exp2_68_no_imz": (
        "independent_exp2_85/independent_exp2_68_no_imazapyr_geometry.csv",
        "graph_cache_geometry_exp2_85/independent_exp2_68_no_imz",
    ),
}


def asset(rel: str) -> Path:
    return ASSETS / Path(rel)


def log(message: str) -> None:
    print(f"[p3a] {message}", flush=True)


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    log(f"START {log_path.name}")
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=str(ROOT), env=env,
            stdout=handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        code = process.wait()
    if code:
        raise RuntimeError(f"command failed ({code}); see {log_path}")


def model_args() -> list[str]:
    return [
        "--mol_dict", str(MOL_DICT),
        "--graph_dict", str(GRAPH_DICT),
        "--protein_embedding_cache", str(PROT_CACHE),
        "--protein_embedding_dim", "2560",
        "--ligand_embedding_cache", str(LIG_CACHE),
        "--protein_key_map_csv", str(PROT_MAP),
        "--ligand_key_map_csv", str(LIG_MAP),
        "--ligand_pose_column", "ligand_pose_sdf",
        "--pocket_only", "0",
        "--protein_extra_node_feats", "0",
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
    ]


def train_one(seed: int) -> Path:
    run_dir = RUNROOT / f"seed_{seed}"
    reports = run_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / "training_report.json"
    if report_path.is_file():
        log(f"skip training: {report_path} exists")
        return report_path
    split = asset(f"splits/seed_{seed}")
    run(
        [
            str(PYTHON), "-u", str(TRAIN), "train",
            "--project", TAG,
            "--run_name", f"seed_{seed}",
            "--train_csv_file", str(split / "train_geometry.csv"),
            "--validation_csv_file", str(split / "val_geometry.csv"),
            "--data", str(split / "test_geometry.csv"),
            "--train_cache", str(asset(f"graph_cache_geometry/seed_{seed}/train")),
            "--val_cache", str(asset(f"graph_cache_geometry/seed_{seed}/val")),
            "--test_cache", str(asset(f"graph_cache_geometry/seed_{seed}/test")),
            *model_args(),
            "--censored_loss",
            "--censored_weight", "1.0",
            "--censored_margin", "0.5",
            "--checkpoint_dir", str(run_dir / "checkpoints"),
            "--init_checkpoint", str(INIT_CKPT),
            "--epochs", "120",
            "--batch_size", "64",
            "--grad_accum", "1",
            "--lr_graph", "1e-4",
            "--lr_proj", "5e-4",
            "--lr_head", "5e-4",
            "--weight_decay", "1e-5",
            "--grad_clip", "5.0",
            "--freeze_graph_epochs", "0",
            "--lr_scheduler", "cosine",
            "--warmup_epochs", "5",
            "--min_lr_ratio", "0.05",
            "--early_stop_patience", "20",
            "--early_stop_monitor", "val",
            "--best_metric", "val_rmse",
            "--alt_best_metric", "val_exact_rmse",
            "--init_head_bias", "exact_mean",
            "--seed", str(seed),
            "--out", str(reports / "primary_arm_test_predictions.csv"),
            "--metrics_out", str(report_path),
        ],
        run_dir / "logs" / "train.log",
    )
    return report_path


def predict_one(seed: int, arm: str, ckpt_name: str, dataset: str) -> Path:
    rel_csv, rel_cache = EVALSETS[dataset]
    csv_path = asset(rel_csv.format(seed=seed))
    cache_path = asset(rel_cache.format(seed=seed))
    out_dir = RUNROOT / f"seed_{seed}" / "reports" / arm
    out_path = out_dir / f"{dataset}_predictions.csv"
    if out_path.is_file():
        return out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            str(PYTHON), "-u", str(TRAIN), "predict",
            "--data", str(csv_path),
            "--cache_dir", str(cache_path),
            *model_args(),
            "--batch_size", "64",
            "--checkpoint_dir", str(RUNROOT / f"seed_{seed}" / "checkpoints"),
            "--ckpt_name", ckpt_name,
            "--out", str(out_path),
        ],
        RUNROOT / f"seed_{seed}" / "logs" / f"predict_{arm}_{dataset}.log",
    )
    return out_path


def breakdown_one(seed: int, arm: str) -> dict:
    out_dir = RUNROOT / f"seed_{seed}" / "reports" / arm
    out_json = out_dir / "breakdown.json"
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    files = []
    for dataset in EVALSETS:
        files.append(f"{dataset}={out_dir / f'{dataset}_predictions.csv'}")
    run(
        [
            str(PYTHON), str(BREAKDOWN),
            "--train_csv", str(asset(f"splits/seed_{seed}/train_geometry.csv")),
            "--files", *files,
            "--out_json", str(out_json),
        ],
        RUNROOT / f"seed_{seed}" / "logs" / f"breakdown_{arm}.log",
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def pick(block: dict, *path, default=None):
    node = block
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def flatten(seed: int, arm: str, br: dict) -> dict:
    return {
        "seed": seed,
        "arm": arm,
        "test_overall_rmse": pick(br, "test", "overall", "rmse"),
        "test_overall_mae": pick(br, "test", "overall", "mae"),
        "test_overall_pearson": pick(br, "test", "overall", "pearson_r"),
        "test_overall_r2": pick(br, "test", "overall", "r2"),
        "test_exact_rmse": pick(br, "test", "exact", "rmse"),
        "test_exact_mae": pick(br, "test", "exact", "mae"),
        "test_exact_pearson": pick(br, "test", "exact", "pearson_r"),
        "test_exact_r2": pick(br, "test", "exact", "r2"),
        "test_bound_satisfied_frac": pick(br, "test", "pseudo_censor_check", "bound_satisfied_frac"),
        "test_mean_violation": pick(br, "test", "pseudo_censor_check", "mean_violation"),
        "test_wl_weighted_r": pick(br, "test", "within_ligand_mutant", "weighted_pearson_r"),
        "test_wl_median_r": pick(br, "test", "within_ligand_mutant", "median_pearson_r"),
        "ind35_rmse": pick(br, "ind35", "overall", "rmse"),
        "ind35_pearson": pick(br, "ind35", "overall", "pearson_r"),
        "ind35_wl_median_r": pick(br, "ind35", "within_ligand_mutant", "median_pearson_r"),
        "exp2_85_rmse": pick(br, "exp2_85", "overall", "rmse"),
        "exp2_85_mae": pick(br, "exp2_85", "overall", "mae"),
        "exp2_85_pearson": pick(br, "exp2_85", "overall", "pearson_r"),
        "exp2_85_exact_rmse": pick(br, "exp2_85", "exact", "rmse"),
        "exp2_85_wl_weighted_r": pick(br, "exp2_85", "within_ligand_mutant", "weighted_pearson_r"),
        "exp2_85_unseen_ligand_rmse": pick(br, "exp2_85", "unseen_ligands", "rmse"),
        "exp2_68_no_imz_rmse": pick(br, "exp2_68_no_imz", "overall", "rmse"),
        "exp2_68_no_imz_pearson": pick(br, "exp2_68_no_imz", "overall", "pearson_r"),
    }


def summarize(frame: pd.DataFrame) -> dict:
    metrics = [c for c in frame.columns if c not in ("seed", "arm")]
    out: dict = {"n_seeds": int(frame["seed"].nunique()), "arms": {}}
    for arm, group in frame.groupby("arm"):
        block = {}
        for m in metrics:
            values = pd.to_numeric(group[m], errors="coerce").dropna()
            if len(values) == 0:
                block[m] = None
                continue
            block[m] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "per_seed": [float(x) for x in values.tolist()],
            }
        out["arms"][arm] = block

    if set(ARMS).issubset(frame["arm"].unique()):
        wide = frame.pivot(index="seed", columns="arm", values=metrics)
        deltas = {}
        for m in metrics:
            if ("val_exact_rmse" not in wide[m]) or ("val_rmse" not in wide[m]):
                continue
            diff = (wide[m]["val_exact_rmse"] - wide[m]["val_rmse"]).dropna()
            if len(diff) == 0:
                continue
            deltas[m] = {
                "mean": float(diff.mean()),
                "std": float(diff.std(ddof=0)),
                "per_seed": [float(x) for x in diff.tolist()],
                "n_improved": int((diff < 0).sum()),
            }
        out["delta_exact_minus_rmse"] = deltas
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-predict", action="store_true")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if not INIT_CKPT.is_file():
        raise FileNotFoundError(f"missing docking checkpoint: {INIT_CKPT}")

    rows = []
    for seed in seeds:
        if not args.skip_train:
            train_one(seed)
        report = json.loads(
            (RUNROOT / f"seed_{seed}" / "reports" / "training_report.json").read_text(encoding="utf-8")
        )
        log(f"seed {seed}: best_epoch={report['best_epoch']} "
            f"alt_best_epoch={report.get('alt_best_epoch')}")
        for arm, ckpt_name in ARMS.items():
            ckpt = RUNROOT / f"seed_{seed}" / "checkpoints" / ckpt_name
            if not ckpt.is_file():
                raise FileNotFoundError(f"missing checkpoint for arm {arm}: {ckpt}")
            if not args.skip_predict:
                for dataset in EVALSETS:
                    predict_one(seed, arm, ckpt_name, dataset)
            rows.append(flatten(seed, arm, breakdown_one(seed, arm)))

    frame = pd.DataFrame(rows)
    RUNROOT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RUNROOT / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = summarize(frame)
    (RUNROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"wrote {RUNROOT / 'per_seed_metrics.csv'} and summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
