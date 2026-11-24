"""给已有的 p2b_p1a_m05（ki_kd 初始化、val_rmse 选模）补 exp2_85 外部集预测与细分指标。

只做预测与评测，不动原 run 的 checkpoints 与 reports 目录。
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
OUTROOT = ROOT / "runs" / "p2b_p1a_m05_exp2_85_eval"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)

MODEL_ARGS = [
    "--mol_dict", str(ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"),
    "--graph_dict", str(ASSETS / "pose_graph_dict.pkl"),
    "--protein_embedding_cache", str(ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"),
    "--protein_embedding_dim", "2560",
    "--ligand_embedding_cache", str(ASSETS / "embedding_cache" / "ligands"),
    "--protein_key_map_csv", str(ASSETS / "herb_assets" / "protein_key_map.csv"),
    "--ligand_key_map_csv", str(ASSETS / "herb_assets" / "ligand_key_map.csv"),
    "--ligand_pose_column", "ligand_pose_sdf",
    "--pocket_only", "0",
    "--protein_extra_node_feats", "0",
    "--graph_pool_mode", "mean",
    "--modalities", "full",
    "--fusion_mode", "balanced_residual",
    "--dropout", "0.1",
    "--batch_size", "64",
]

DATASETS = {
    "exp2_85": (
        ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv",
        ASSETS / "graph_cache_geometry_exp2_85" / "independent_exp2_85",
    ),
    "exp2_68_no_imz": (
        ASSETS / "independent_exp2_85" / "independent_exp2_68_no_imazapyr_geometry.csv",
        ASSETS / "graph_cache_geometry_exp2_85" / "independent_exp2_68_no_imz",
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
                        str(ROOT / "runs" / "p2b_p1a_m05" / f"seed_{seed}" / "checkpoints"),
                        "--ckpt_name", "best_val.pth",
                        "--out", str(out),
                    ],
                    run_dir / "logs" / f"predict_{name}.log",
                )
            files.append(f"{name}={out}")
        br_path = reports / "breakdown_exp2_85.json"
        run(
            [
                str(PYTHON), str(BREAKDOWN),
                "--train_csv", str(ASSETS / "splits" / f"seed_{seed}" / "train_geometry.csv"),
                "--files", *files,
                "--out_json", str(br_path),
            ],
            run_dir / "logs" / "breakdown.log",
        )
        br = json.loads(br_path.read_text(encoding="utf-8"))
        rows.append({
            "seed": seed,
            "exp2_85_rmse": br["exp2_85"]["overall"]["rmse"],
            "exp2_85_mae": br["exp2_85"]["overall"]["mae"],
            "exp2_85_pearson": br["exp2_85"]["overall"]["pearson_r"],
            "exp2_85_exact_rmse": br["exp2_85"].get("exact", {}).get("rmse"),
            "exp2_85_wl_weighted_r": br["exp2_85"].get("within_ligand_mutant", {}).get("weighted_pearson_r"),
            "exp2_85_unseen_ligand_rmse": br["exp2_85"].get("unseen_ligands", {}).get("rmse"),
            "exp2_68_no_imz_rmse": br["exp2_68_no_imz"]["overall"]["rmse"],
            "exp2_68_no_imz_pearson": br["exp2_68_no_imz"]["overall"]["pearson_r"],
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTROOT / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = {
        m: {"mean": float(pd.to_numeric(frame[m]).mean()),
            "std": float(pd.to_numeric(frame[m]).std(ddof=0)),
            "per_seed": [float(x) for x in frame[m].tolist()]}
        for m in frame.columns if m != "seed"
    }
    (OUTROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
