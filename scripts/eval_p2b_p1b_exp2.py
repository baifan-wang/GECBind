"""给 p2b_p1b_feat4_m0_clean（ki_kd 初始化 + 70 维 feat4）补 exp2_85 / exp2_68 外部评估。

只为与 p6a（docking 初始化 + 同一套 70 维 feat4）做同划分、同缓存的初始化对照；
不改原 run 的 checkpoints 与 reports。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
ASSETS = ROOT / "assets" / "ahas_2448"
PYTHON = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
TRAIN = ROOT / "train.py"
BREAKDOWN = ROOT / "scripts" / "eval_ahas_breakdown.py"
SOURCE_TAG = "p2b_p1b_feat4_m0_clean"
OUTROOT = ROOT / "runs" / f"{SOURCE_TAG}_exp2_eval"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

MODEL_ARGS = [
    "--mol_dict", str(ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"),
    "--graph_dict", str(ASSETS / "pose_graph_dict_cleaned.pkl"),
    "--protein_embedding_cache", str(ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"),
    "--protein_embedding_dim", "2560",
    "--ligand_embedding_cache", str(ASSETS / "embedding_cache" / "ligands"),
    "--protein_key_map_csv", str(ASSETS / "herb_assets" / "protein_key_map.csv"),
    "--ligand_key_map_csv", str(ASSETS / "herb_assets" / "ligand_key_map.csv"),
    "--ligand_pose_column", "ligand_pose_sdf",
    "--pocket_only", "0",
    "--protein_extra_node_feats", "4",
    "--protein_node_meta_pkl", str(ASSETS / "protein_graph_node_meta_cleaned.pkl"),
    "--graph_pool_mode", "mean",
    "--modalities", "full",
    "--fusion_mode", "balanced_residual",
    "--dropout", "0.1",
    "--batch_size", "64",
]

DATASETS = {
    "exp2_85": (
        ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv",
        ASSETS / "graph_cache_feat4_8A_exp2_85" / "independent_exp2_85",
    ),
    "exp2_68_no_imz": (
        ASSETS / "independent_exp2_85" / "independent_exp2_68_no_imazapyr_geometry.csv",
        ASSETS / "graph_cache_feat4_8A_exp2_85" / "independent_exp2_68_no_imz",
    ),
}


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


def main() -> int:
    rows = []
    for seed in SEEDS:
        run_dir = OUTROOT / f"seed_{seed}"
        reports = run_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        files = []
        for name, (csv_path, cache_path) in DATASETS.items():
            out = reports / f"{name}_predictions.csv"
            if not out.is_file():
                run(
                    [
                        str(PYTHON), "-u", str(TRAIN), "predict",
                        "--data", str(csv_path),
                        "--cache_dir", str(cache_path),
                        *MODEL_ARGS,
                        "--checkpoint_dir",
                        str(ROOT / "runs" / SOURCE_TAG / f"seed_{seed}" / "checkpoints"),
                        "--ckpt_name", "best_val.pth",
                        "--out", str(out),
                    ],
                    run_dir / "logs" / f"predict_{name}.log",
                )
            files.append(f"{name}={out}")
        br_path = reports / "breakdown_exp2.json"
        run(
            [
                str(PYTHON), str(BREAKDOWN),
                "--train_csv", str(ASSETS / "splits_cleaned" / f"seed_{seed}" / "train_geometry.csv"),
                "--files", *files,
                "--out_json", str(br_path),
            ],
            run_dir / "logs" / "breakdown.log",
        )
        br = json.loads(br_path.read_text(encoding="utf-8"))
        rows.append({
            "seed": seed,
            "exp2_85_rmse": br["exp2_85"]["overall"]["rmse"],
            "exp2_85_pearson": br["exp2_85"]["overall"]["pearson_r"],
            "exp2_68_rmse": br["exp2_68_no_imz"]["overall"]["rmse"],
            "exp2_68_pearson": br["exp2_68_no_imz"]["overall"]["pearson_r"],
            "exp2_68_wl_weighted": br["exp2_68_no_imz"].get("within_ligand_mutant", {}).get("weighted_pearson_r"),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTROOT / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = {m: {"mean": float(pd.to_numeric(frame[m]).mean()),
                   "std": float(pd.to_numeric(frame[m]).std(ddof=0)),
                   "per_seed": [float(x) for x in frame[m].tolist()]}
               for m in frame.columns if m != "seed"}
    (OUTROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
