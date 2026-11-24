"""Run 5-seed From-Scratch (Random Initialization, No Pretraining) GECBind v2 (70D, m=0.0) control on splits_exp2_85."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\ml\gecbind_v2")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manuscript.scripts.run_tabular_baselines_5seed import eval_on_exp2_85
from manuscript.scripts.recompute_review_metrics import exact_metrics, paired_t

ASSETS = ROOT / "assets" / "ahas_2448"
PYTHON = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
TRAIN = ROOT / "train.py"
BREAKDOWN = ROOT / "scripts" / "eval_ahas_breakdown.py"

PROT_CACHE = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"
LIG_CACHE = ASSETS / "embedding_cache" / "ligands"
MOL_DICT = ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "pose_graph_dict_extra106.pkl"
NODE_META = ASSETS / "protein_graph_node_meta_extra106.pkl"
PROT_MAP = ASSETS / "herb_assets" / "protein_key_map.csv"
LIG_MAP = ASSETS / "herb_assets" / "ligand_key_map.csv"
IND_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv"
IND_NOIMZ_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_68_no_imazapyr_geometry.csv"
CACHE_ROOT = ASSETS / "graph_cache_feat4_8A_exp2_85"

TAG = "p2s_scratch_p1b_feat4_m0_exp2_85"
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def shared_model_args() -> list[str]:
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


def run_cmd(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"command failed ({code}); see {log_path}")


def run_seed(seed: int) -> int:
    t0 = time.time()
    run_dir = ROOT / "runs" / TAG / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    rep_dir = run_dir / "reports"
    log_dir = run_dir / "logs"
    breakdown_path = rep_dir / "breakdown.json"
    if breakdown_path.is_file():
        print(f"[scratch] skip finished seed_{seed}", flush=True)
        return seed

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    sdir = ASSETS / "splits_exp2_85" / f"seed_{seed}"
    tcache = CACHE_ROOT / f"seed_{seed}" / "train"
    vcache = CACHE_ROOT / f"seed_{seed}" / "val"
    tecache = CACHE_ROOT / f"seed_{seed}" / "test"
    indcache = CACHE_ROOT / "independent_exp2_85"
    noimzcache = CACHE_ROOT / "independent_exp2_68_no_imz"

    report_path = rep_dir / "training_report.json"
    if not report_path.is_file():
        print(f"[scratch] START train seed_{seed}", flush=True)
        train_cmd = [
            str(PYTHON), "-u", str(TRAIN), "train",
            "--project", TAG,
            "--run_name", f"seed_{seed}",
            "--train_csv_file", str(sdir / "train_geometry.csv"),
            "--validation_csv_file", str(sdir / "val_geometry.csv"),
            "--data", str(sdir / "test_geometry.csv"),
            "--train_cache", str(tcache),
            "--val_cache", str(vcache),
            "--test_cache", str(tecache),
            *shared_model_args(),
            "--censored_loss",
            "--censored_weight", "1.0",
            "--censored_margin", "0.0",
            "--checkpoint_dir", str(ckpt_dir),
            # NO --init_checkpoint: random initialization from scratch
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
            "--out", str(rep_dir / "test_predictions.csv"),
            "--metrics_out", str(report_path),
        ]
        run_cmd(train_cmd, log_dir / "train.log")

    eval_items = [
        ("train", sdir / "train_geometry.csv", tcache, rep_dir / "train_predictions.csv"),
        ("val", sdir / "val_geometry.csv", vcache, rep_dir / "val_predictions.csv"),
        ("exp2_85", IND_CSV, indcache, rep_dir / "independent_exp2_85_predictions.csv"),
        ("exp2_68_no_imz", IND_NOIMZ_CSV, noimzcache, rep_dir / "independent_exp2_68_no_imz_predictions.csv"),
    ]
    for name, csv_path, cache_path, out_path in eval_items:
        if out_path.is_file():
            continue
        pred_cmd = [
            str(PYTHON), "-u", str(TRAIN), "predict",
            "--data", str(csv_path),
            "--cache_dir", str(cache_path),
            *shared_model_args(),
            "--batch_size", "64",
            "--checkpoint_dir", str(ckpt_dir),
            "--out", str(out_path),
        ]
        run_cmd(pred_cmd, log_dir / f"predict_{name}.log")

    files_arg = [
        f"train={rep_dir / 'train_predictions.csv'}",
        f"val={rep_dir / 'val_predictions.csv'}",
        f"test={rep_dir / 'test_predictions.csv'}",
        f"exp2_85={rep_dir / 'independent_exp2_85_predictions.csv'}",
        f"exp2_68_no_imz={rep_dir / 'independent_exp2_68_no_imz_predictions.csv'}",
    ]
    run_cmd(
        [
            str(PYTHON), str(BREAKDOWN),
            "--train_csv", str(sdir / "train_geometry.csv"),
            "--files", *files_arg,
            "--out_json", str(breakdown_path),
        ],
        log_dir / "breakdown.log",
    )
    print(f"[scratch] DONE seed_{seed} in {time.time() - t0:.1f}s", flush=True)
    return seed


def main():
    t0 = time.time()
    # Run 3 seeds in parallel on GPU
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_seed, s) for s in SEEDS]
        for f in as_completed(futs):
            f.result()

    # Evaluate all 5 seeds
    rows = []
    for s in SEEDS:
        rep_dir = ROOT / "runs" / TAG / f"seed_{s}" / "reports"
        tr_df = pd.read_csv(ASSETS / "splits_exp2_85" / f"seed_{s}" / "train_geometry.csv", low_memory=False)
        te_pred = pd.read_csv(rep_dir / "test_predictions.csv", low_memory=False)
        e2_pred = pd.read_csv(rep_dir / "independent_exp2_85_predictions.csv", low_memory=False)

        te_ex = te_pred[te_pred["pKi_relation"].astype(str).str.strip() == "="]
        m_te = exact_metrics(te_ex["pKi_value_or_bound"].values, te_ex["Prediction"].values)
        m_e2 = eval_on_exp2_85(e2_pred, e2_pred["Prediction"].to_numpy(dtype=float), tr_df)
        rows.append({
            "seed": s,
            "test_exact_rmse": m_te["rmse"],
            "test_exact_r": m_te["pearson_r"],
            "test_exact_r2": m_te["r2"],
            **m_e2,
        })

    df_s = pd.DataFrame(rows).sort_values("seed")
    out_summary = {
        col: {
            "mean": float(df_s[col].mean()),
            "std": float(df_s[col].std(ddof=1)),
            "per_seed": [float(v) for v in df_s[col].tolist()],
        }
        for col in df_s.columns if col != "seed"
    }
    out_path = ROOT / "manuscript" / "tables" / "scratch_70d_exp2_85.json"
    out_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Completed 5-Seed From-Scratch 70D in {time.time() - t0:.1f}s ===")
    print(
        f"  From-Scratch 70D m=0.0 | TestExact RMSE={df_s['test_exact_rmse'].mean():.4f}±{df_s['test_exact_rmse'].std(ddof=1):.4f} (R2={df_s['test_exact_r2'].mean():.4f}) | "
        f"exp2_85 Exact82 RMSE={df_s['exact82_rmse'].mean():.4f}±{df_s['exact82_rmse'].std(ddof=1):.4f} (r={df_s['exact82_r'].mean():.4f}) | "
        f"Hinge85={df_s['hinge85_rmse'].mean():.4f} | Seen68 RMSE={df_s['seen68_rmse'].mean():.4f} (wl-r={df_s['seen68_wl_r'].mean():.4f}) | "
        f"Imz14 RMSE={df_s['imz_exact14_rmse'].mean():.4f} (bias={df_s['imz_exact14_bias'].mean():+.4f}) | ΔpKi RMSE={df_s['dpki_predwt_rmse'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
