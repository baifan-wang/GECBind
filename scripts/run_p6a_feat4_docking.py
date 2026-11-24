"""p6a：docking 初始化 + 70 维 feat4 节点特征（其余完全照搬 p2b_p1b_feat4_m0_clean）。

对照意义：70 维 feat4 此前只在 ki_kd 初始化上测过（p2b_p1b），无法与主表
（docking + 66 维）比较。本脚本只把 --init_checkpoint 换成 docking 权重。

用法：
  python run_p6a_feat4_docking.py --seeds 20261112          # 单 seed 试跑
  python run_p6a_feat4_docking.py                           # 5 seeds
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
TAG = "p6a_feat4_docking"
RUNROOT = ROOT / "runs" / TAG
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

PYTHON = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
TRAIN = ROOT / "train.py"
BREAKDOWN = ROOT / "scripts" / "eval_ahas_breakdown.py"

INIT_CKPT = Path(r"D:\ml\gecbind\runs\checkpoints\docking_pretrain_full\best_val.pth")
PROT_CACHE = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"
LIG_CACHE = ASSETS / "embedding_cache" / "ligands"
MOL_DICT = ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "pose_graph_dict_cleaned.pkl"
PROT_MAP = ASSETS / "herb_assets" / "protein_key_map.csv"
LIG_MAP = ASSETS / "herb_assets" / "ligand_key_map.csv"
NODE_META = ASSETS / "protein_graph_node_meta_cleaned.pkl"

# 数据集 -> (csv, cache)
EVALSETS = {
    "val": ("splits_cleaned/seed_{seed}/val_geometry.csv", "graph_cache_feat4_8A/seed_{seed}/val"),
    "test": ("splits_cleaned/seed_{seed}/test_geometry.csv", "graph_cache_feat4_8A/seed_{seed}/test"),
    "ind35": (
        "independent35/independent35_geometry.csv",
        "graph_cache_feat4_8A/independent35",
    ),
    "exp2_85": (
        "independent_exp2_85/independent_exp2_85_geometry.csv",
        "graph_cache_feat4_8A_exp2_85/independent_exp2_85",
    ),
    "exp2_68_no_imz": (
        "independent_exp2_85/independent_exp2_68_no_imazapyr_geometry.csv",
        "graph_cache_feat4_8A_exp2_85/independent_exp2_68_no_imz",
    ),
}


def asset(rel: str) -> Path:
    return ASSETS / Path(rel)


def log(message: str) -> None:
    print(f"[p6a] {message}", flush=True)


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as handle:
        code = subprocess.Popen(
            command, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).wait()
    if code:
        raise RuntimeError(f"failed ({code}): {log_path}")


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
        "--protein_extra_node_feats", "4",
        "--protein_node_meta_pkl", str(NODE_META),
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
    split = asset(f"splits_cleaned/seed_{seed}")
    run(
        [
            str(PYTHON), "-u", str(TRAIN), "train",
            "--project", TAG,
            "--run_name", f"seed_{seed}",
            "--train_csv_file", str(split / "train_geometry.csv"),
            "--validation_csv_file", str(split / "val_geometry.csv"),
            "--data", str(split / "test_geometry.csv"),
            "--train_cache", str(asset(f"graph_cache_feat4_8A_cleaned/seed_{seed}/train")),
            "--val_cache", str(asset(f"graph_cache_feat4_8A/seed_{seed}/val")),
            "--test_cache", str(asset(f"graph_cache_feat4_8A/seed_{seed}/test")),
            *model_args(),
            "--censored_loss",
            "--censored_weight", "1.0",
            "--censored_margin", "0.0",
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
            "--init_head_bias", "exact_mean",
            "--seed", str(seed),
            "--out", str(reports / "test_predictions.csv"),
            "--metrics_out", str(report_path),
        ],
        run_dir / "logs" / "train.log",
    )
    return report_path


def predict_one(seed: int, dataset: str) -> Path:
    rel_csv, rel_cache = EVALSETS[dataset]
    run_dir = RUNROOT / f"seed_{seed}"
    out = run_dir / "reports" / f"{dataset}_predictions.csv"
    if out.is_file():
        return out
    run(
        [
            str(PYTHON), "-u", str(TRAIN), "predict",
            "--data", str(asset(rel_csv.format(seed=seed))),
            "--cache_dir", str(asset(rel_cache.format(seed=seed))),
            *model_args(),
            "--batch_size", "64",
            "--checkpoint_dir", str(run_dir / "checkpoints"),
            "--ckpt_name", "best_val.pth",
            "--out", str(out),
        ],
        run_dir / "logs" / f"predict_{dataset}.log",
    )
    return out


def breakdown_one(seed: int) -> dict:
    run_dir = RUNROOT / f"seed_{seed}"
    out_json = run_dir / "reports" / "breakdown.json"
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    files = [f"{d}={run_dir / 'reports' / f'{d}_predictions.csv'}" for d in EVALSETS]
    run(
        [
            str(PYTHON), str(BREAKDOWN),
            "--train_csv", str(asset(f"splits_cleaned/seed_{seed}/train_geometry.csv")),
            "--files", *files,
            "--out_json", str(out_json),
        ],
        run_dir / "logs" / "breakdown.log",
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def dig(block, *path, default=np.nan):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def unseen_stats(seed: int) -> dict:
    pred = pd.read_csv(RUNROOT / f"seed_{seed}" / "reports" / "exp2_85_predictions.csv")
    seen = set(pd.read_csv(asset(f"splits_cleaned/seed_{seed}/train_geometry.csv"))["Ligand"].astype(str))
    sub = pred[~pred["Ligand"].astype(str).isin(seen)]
    y = sub["Affinity"].to_numpy(float)
    p = sub["Prediction"].to_numpy(float)
    bias = float(np.mean(p - y))
    return {
        "unseen_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "unseen_pearson": float(np.corrcoef(y, p)[0, 1]),
        "unseen_bias": bias,
    }


def flatten(seed: int, br: dict) -> dict:
    row = {
        "seed": seed,
        "test_overall_rmse": dig(br, "test", "overall", "rmse"),
        "test_overall_pearson": dig(br, "test", "overall", "pearson_r"),
        "test_exact_rmse": dig(br, "test", "exact", "rmse"),
        "test_exact_pearson": dig(br, "test", "exact", "pearson_r"),
        "test_bound_satisfied": dig(br, "test", "pseudo_censor_check", "bound_satisfied_frac"),
        "test_wl_weighted": dig(br, "test", "within_ligand_mutant", "weighted_pearson_r"),
        "ind35_rmse": dig(br, "ind35", "overall", "rmse"),
        "ind35_pearson": dig(br, "ind35", "overall", "pearson_r"),
        "ind35_wl_median": dig(br, "ind35", "within_ligand_mutant", "median_pearson_r"),
        "exp2_68_rmse": dig(br, "exp2_68_no_imz", "overall", "rmse"),
        "exp2_68_pearson": dig(br, "exp2_68_no_imz", "overall", "pearson_r"),
        "exp2_68_wl_weighted": dig(br, "exp2_68_no_imz", "within_ligand_mutant", "weighted_pearson_r"),
        "exp2_85_rmse": dig(br, "exp2_85", "overall", "rmse"),
        "exp2_85_pearson": dig(br, "exp2_85", "overall", "pearson_r"),
    }
    row.update(unseen_stats(seed))
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if not INIT_CKPT.is_file():
        raise FileNotFoundError(f"missing docking checkpoint: {INIT_CKPT}")
    for path in (NODE_META, GRAPH_DICT):
        if not path.is_file():
            raise FileNotFoundError(f"missing asset: {path}")

    rows = []
    for seed in seeds:
        train_one(seed)
        report = json.loads((RUNROOT / f"seed_{seed}" / "reports" / "training_report.json")
                            .read_text(encoding="utf-8"))
        log(f"seed {seed}: best_epoch={report['best_epoch']} epochs={len(report['history'])}")
        for dataset in EVALSETS:
            predict_one(seed, dataset)
        rows.append(flatten(seed, breakdown_one(seed)))

    frame = pd.DataFrame(rows)
    RUNROOT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RUNROOT / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = {
        m: {"mean": float(pd.to_numeric(frame[m], errors="coerce").mean()),
            "std": float(pd.to_numeric(frame[m], errors="coerce").std(ddof=0)),
            "per_seed": [float(x) for x in pd.to_numeric(frame[m], errors="coerce").tolist()]}
        for m in frame.columns if m != "seed"
    }
    (RUNROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for m in ("test_overall_rmse", "test_exact_rmse", "ind35_rmse", "exp2_68_rmse",
              "exp2_68_pearson", "exp2_85_rmse", "unseen_rmse"):
        log(f"{m}: {summary[m]['mean']:.4f} ± {summary[m]['std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
