"""p4a：同配体成对排序损失（`--rank_weight`）对未见配体外推的影响。

对照组固定为 p3a 的 `val_rmse` 臂（docking 初始化、66 维、mean 池化、censored m=0.5），
本脚本只加 `--rank_weight`。用法：

  python run_p4a_rank.py --weights 0.1,0.5 --seeds 20261112     # 单 seed 扫权重
  python run_p4a_rank.py --weights 0.5                          # 5 seeds 全跑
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
    print(f"[p4a] {message}", flush=True)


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
        "--protein_extra_node_feats", "0",
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
    ]


def train_one(run_dir: Path, seed: int, weight: float, margin: float,
              delta_aux: float = 0.0) -> Path:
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
            "--project", run_dir.parent.name,
            "--run_name", run_dir.name,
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
            "--rank_weight", f"{weight:g}",
            "--rank_margin", f"{margin:g}",
            "--delta_aux_weight", f"{delta_aux:g}",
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


def predict_one(run_dir: Path, seed: int, dataset: str, delta_aux: float = 0.0) -> Path:
    rel_csv, rel_cache = EVALSETS[dataset]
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
            "--delta_aux_weight", f"{delta_aux:g}",
            "--checkpoint_dir", str(run_dir / "checkpoints"),
            "--ckpt_name", "best_val.pth",
            "--out", str(out),
        ],
        run_dir / "logs" / f"predict_{dataset}.log",
    )
    return out


def breakdown_one(run_dir: Path, seed: int) -> dict:
    out_json = run_dir / "reports" / "breakdown.json"
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    files = [f"{d}={run_dir / 'reports' / f'{d}_predictions.csv'}" for d in EVALSETS]
    run(
        [
            str(PYTHON), str(BREAKDOWN),
            "--train_csv", str(asset(f"splits/seed_{seed}/train_geometry.csv")),
            "--files", *files,
            "--out_json", str(out_json),
        ],
        run_dir / "logs" / "breakdown.log",
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def unseen_stats(run_dir: Path, seed: int) -> dict:
    """未见配体 17 行的偏差/排序分解（breakdown 只给整体块）。"""
    pred = pd.read_csv(run_dir / "reports" / "exp2_85_predictions.csv")
    seen = set(pd.read_csv(asset(f"splits/seed_{seed}/train_geometry.csv"))["Ligand"].astype(str))
    sub = pred[~pred["Ligand"].astype(str).isin(seen)]
    y = sub["Affinity"].to_numpy(float)
    p = sub["Prediction"].to_numpy(float)
    bias = float(np.mean(p - y))
    return {
        "unseen_of_ligand_unseen_rows": int(len(sub)),
        "unseen_bias": bias,
        "unseen_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "unseen_rmse_no_bias": float(np.sqrt(np.mean((p - bias - y) ** 2))),
        "unseen_pearson": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else None,
        "unseen_spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
    }


def dig(block, *path, default=None):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def flatten(seed: int, br: dict, extra: dict) -> dict:
    row = {
        "seed": seed,
        "test_overall_rmse": dig(br, "test", "overall", "rmse"),
        "test_overall_pearson": dig(br, "test", "overall", "pearson_r"),
        "test_exact_rmse": dig(br, "test", "exact", "rmse"),
        "test_exact_pearson": dig(br, "test", "exact", "pearson_r"),
        "test_bound_satisfied": dig(br, "test", "pseudo_censor_check", "bound_satisfied_frac"),
        "test_mean_violation": dig(br, "test", "pseudo_censor_check", "mean_violation"),
        "test_wl_weighted_r": dig(br, "test", "within_ligand_mutant", "weighted_pearson_r"),
        "ind35_rmse": dig(br, "ind35", "overall", "rmse"),
        "ind35_pearson": dig(br, "ind35", "overall", "pearson_r"),
        "exp2_85_rmse": dig(br, "exp2_85", "overall", "rmse"),
        "exp2_85_pearson": dig(br, "exp2_85", "overall", "pearson_r"),
        "exp2_85_wl_weighted_r": dig(br, "exp2_85", "within_ligand_mutant", "weighted_pearson_r"),
    }
    row.update(extra)
    return row


def summarize(frame: pd.DataFrame, out_dir: Path, label: str) -> dict:
    metrics = [c for c in frame.columns if c != "seed"]
    summary = {}
    for m in metrics:
        vals = pd.to_numeric(frame[m], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        summary[m] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "per_seed": [float(x) for x in vals.tolist()],
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{label}_per_seed.csv", index=False, encoding="utf-8-sig")
    (out_dir / f"{label}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="0.5")
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--delta-aux", type=float, default=0.0)
    parser.add_argument("--seeds", default="20261112,20261113,20261114,20261115,20261116")
    args = parser.parse_args()

    weights = [float(w) for w in args.weights.split(",") if w.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.delta_aux > 0:
        variants = [(f"p5a_delta_w{args.delta_aux:g}", 0.0, args.delta_aux)]
    else:
        variants = [(f"p4a_rank_w{w:g}", w, 0.0) for w in weights]
    for tag, weight, delta_aux in variants:
        root = ROOT / "runs" / tag
        rows = []
        for seed in seeds:
            run_dir = root / f"seed_{seed}"
            train_one(run_dir, seed, weight, args.margin, delta_aux)
            report = json.loads((run_dir / "reports" / "training_report.json").read_text(encoding="utf-8"))
            log(f"{tag} seed {seed}: best_epoch={report['best_epoch']} epochs={len(report['history'])}")
            for dataset in EVALSETS:
                predict_one(run_dir, seed, dataset, delta_aux)
            br = breakdown_one(run_dir, seed)
            rows.append(flatten(seed, br, unseen_stats(run_dir, seed)))
        frame = pd.DataFrame(rows)
        summary = summarize(frame, root, tag)
        log(f"{tag}: exp2_85 unseen pearson={summary['unseen_pearson']['mean']:.3f} "
            f"spearman={summary['unseen_spearman']['mean']:.3f} "
            f"rmse={summary['unseen_rmse']['mean']:.3f} | "
            f"test exact RMSE={summary['test_exact_rmse']['mean']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

