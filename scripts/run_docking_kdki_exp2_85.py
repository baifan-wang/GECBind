"""Evaluate 2-stage (docking -> BindingNetv2-Kd-Ki -> AHAS) transfer on splits_exp2_85.

Compares transfer modes (keep vs reinit balanced_residual fusion+head) across both
standard AHAS fine-tuning configurations (`p1a_m05` 66D+m0.5, `p1b_feat4_m0` 70D+m0.0),
matching the exact splits, caches, and hyperparameters of `run_docking_exp2_85.ps1`.
"""
from __future__ import annotations

import argparse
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

INIT_CKPT = ROOT / "runs" / "bindingnet_kdki_docking_v2" / "seed_0" / "checkpoints" / "best_val.pth"
PROT_CACHE = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560"
LIG_CACHE = ASSETS / "embedding_cache" / "ligands"
MOL_DICT = ASSETS / "herb_assets" / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "pose_graph_dict_extra106.pkl"
NODE_META = ASSETS / "protein_graph_node_meta_extra106.pkl"
PROT_MAP = ASSETS / "herb_assets" / "protein_key_map.csv"
LIG_MAP = ASSETS / "herb_assets" / "ligand_key_map.csv"
IND_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv"
IND_NOIMZ_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_68_no_imazapyr_geometry.csv"
P2F_SUMMARY = ROOT / "runs" / "p2f_docking_exp2_85_summary.json"

CONFIGS = {
    "p1a_m05": {
        "cache_root": ASSETS / "graph_cache_geometry_exp2_85",
        "extra_feats": 0,
        "margin": "0.5",
        "node_meta": None,
    },
    "p1b_feat4_m0": {
        "cache_root": ASSETS / "graph_cache_feat4_8A_exp2_85",
        "extra_feats": 4,
        "margin": "0.0",
        "node_meta": NODE_META,
    },
}

TRANSFER_MODES = {
    "keep": {"reinit_flag": False},
    "reinit": {"reinit_flag": True},
}

METRIC_PATHS = [
    ("val_overall_rmse", ("val", "overall", "rmse")),
    ("val_exact_rmse", ("val", "exact", "rmse")),
    ("test_overall_rmse", ("test", "overall", "rmse")),
    ("test_overall_pearson", ("test", "overall", "pearson_r")),
    ("test_exact_rmse", ("test", "exact", "rmse")),
    ("test_exact_pearson", ("test", "exact", "pearson_r")),
    ("test_wl_median_r", ("test", "within_ligand_mutant", "median_pearson_r")),
    ("test_bound_satisfied", ("test", "pseudo_censor_check", "bound_satisfied_frac")),
    ("exp2_85_rmse", ("exp2_85", "overall", "rmse")),
    ("exp2_85_mae", ("exp2_85", "overall", "mae")),
    ("exp2_85_pearson", ("exp2_85", "overall", "pearson_r")),
    ("exp2_85_r2", ("exp2_85", "overall", "r2")),
    ("exp2_85_ci", ("exp2_85", "overall", "ci")),
    ("exp2_85_exact_rmse", ("exp2_85", "exact", "rmse")),
    ("exp2_85_exact_pearson", ("exp2_85", "exact", "pearson_r")),
    ("exp2_85_wl_weighted_r", ("exp2_85", "within_ligand_mutant", "weighted_pearson_r")),
    ("exp2_85_wl_median_r", ("exp2_85", "within_ligand_mutant", "median_pearson_r")),
    ("exp2_85_unseen_rmse", ("exp2_85", "unseen_ligands", "rmse")),
    ("exp2_85_unseen_pearson", ("exp2_85", "unseen_ligands", "pearson_r")),
    ("exp2_68_rmse", ("exp2_68_no_imz", "overall", "rmse")),
    ("exp2_68_pearson", ("exp2_68_no_imz", "overall", "pearson_r")),
    ("exp2_68_r2", ("exp2_68_no_imz", "overall", "r2")),
    ("exp2_68_wl_weighted_r", ("exp2_68_no_imz", "within_ligand_mutant", "weighted_pearson_r")),
    ("exp2_68_wl_median_r", ("exp2_68_no_imz", "within_ligand_mutant", "median_pearson_r")),
]


def log(msg: str) -> None:
    print(f"[p2g] {msg}", flush=True)


def run_cmd(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    log(f"START {log_path}")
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


def shared_model_args(cfg: dict) -> list[str]:
    args = [
        "--mol_dict", str(MOL_DICT),
        "--graph_dict", str(GRAPH_DICT),
        "--protein_embedding_cache", str(PROT_CACHE),
        "--protein_embedding_dim", "2560",
        "--ligand_embedding_cache", str(LIG_CACHE),
        "--protein_key_map_csv", str(PROT_MAP),
        "--ligand_key_map_csv", str(LIG_MAP),
        "--ligand_pose_column", "ligand_pose_sdf",
        "--pocket_only", "0",
        "--protein_extra_node_feats", str(cfg["extra_feats"]),
        "--graph_pool_mode", "mean",
        "--modalities", "full",
        "--fusion_mode", "balanced_residual",
        "--dropout", "0.1",
    ]
    if cfg["node_meta"] is not None:
        args.extend(["--protein_node_meta_pkl", str(cfg["node_meta"])])
    return args


def validate_inputs(seeds: list[int], configs: list[str]) -> None:
    for req_file in (INIT_CKPT, MOL_DICT, GRAPH_DICT, NODE_META, IND_CSV, IND_NOIMZ_CSV):
        if not req_file.is_file():
            raise FileNotFoundError(f"missing required file: {req_file}")
    for cfg_name in configs:
        cfg = CONFIGS[cfg_name]
        cache_root = cfg["cache_root"]
        for static_cache in (
            cache_root / "independent_exp2_85",
            cache_root / "independent_exp2_68_no_imz",
        ):
            if not (static_cache / "graph_cache_manifest.json").is_file():
                raise FileNotFoundError(f"missing graph cache manifest: {static_cache}")
        for seed in seeds:
            sdir = ASSETS / "splits_exp2_85" / f"seed_{seed}"
            for split in ("train", "val", "test"):
                if not (sdir / f"{split}_geometry.csv").is_file():
                    raise FileNotFoundError(f"missing split csv: {sdir / f'{split}_geometry.csv'}")
                scache = cache_root / f"seed_{seed}" / split
                if not (scache / "graph_cache_manifest.json").is_file():
                    raise FileNotFoundError(f"missing split cache: {scache}")


def run_one(tag: str, cfg: dict, reinit_flag: bool, seed: int) -> dict:
    run_dir = ROOT / "runs" / tag / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    rep_dir = run_dir / "reports"
    log_dir = run_dir / "logs"
    breakdown_path = rep_dir / "breakdown.json"
    if breakdown_path.is_file():
        log(f"skip finished {tag} seed_{seed}")
        return json.loads(breakdown_path.read_text(encoding="utf-8"))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    sdir = ASSETS / "splits_exp2_85" / f"seed_{seed}"
    cache_root = cfg["cache_root"]
    tcache = cache_root / f"seed_{seed}" / "train"
    vcache = cache_root / f"seed_{seed}" / "val"
    tecache = cache_root / f"seed_{seed}" / "test"
    indcache = cache_root / "independent_exp2_85"
    noimzcache = cache_root / "independent_exp2_68_no_imz"

    report_path = rep_dir / "training_report.json"
    if not report_path.is_file():
        train_cmd = [
            str(PYTHON), "-u", str(TRAIN), "train",
            "--project", tag,
            "--run_name", f"seed_{seed}",
            "--train_csv_file", str(sdir / "train_geometry.csv"),
            "--validation_csv_file", str(sdir / "val_geometry.csv"),
            "--data", str(sdir / "test_geometry.csv"),
            "--train_cache", str(tcache),
            "--val_cache", str(vcache),
            "--test_cache", str(tecache),
            *shared_model_args(cfg),
            "--censored_loss",
            "--censored_weight", "1.0",
            "--censored_margin", cfg["margin"],
            "--checkpoint_dir", str(ckpt_dir),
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
            "--out", str(rep_dir / "test_predictions.csv"),
            "--metrics_out", str(report_path),
        ]
        if reinit_flag:
            train_cmd.append("--reinit_fusion_head")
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
            *shared_model_args(cfg),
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
    return json.loads(breakdown_path.read_text(encoding="utf-8"))


def dig(block: dict, path: tuple[str, ...]):
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def collect_row(arm: str, tag: str, cfg_name: str, mode_name: str, seed: int, br: dict) -> dict:
    report_path = ROOT / "runs" / tag / f"seed_{seed}" / "reports" / "training_report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    row = {
        "arm": arm,
        "tag": tag,
        "config": cfg_name,
        "transfer_mode": mode_name,
        "seed": seed,
        "best_epoch": rep.get("best_epoch"),
        "epochs_ran": len(rep.get("history", [])),
        "elapsed_s": rep.get("elapsed_s"),
    }
    for col, path in METRIC_PATHS:
        row[col] = dig(br, path)
    unseen_y = dig(br, ("exp2_85", "unseen_ligands", "y_mean"))
    unseen_p = dig(br, ("exp2_85", "unseen_ligands", "p_mean"))
    seen_y = dig(br, ("exp2_68_no_imz", "overall", "y_mean"))
    seen_p = dig(br, ("exp2_68_no_imz", "overall", "p_mean"))
    row["exp2_85_unseen_bias"] = (unseen_p - unseen_y) if (unseen_p is not None and unseen_y is not None) else None
    row["exp2_68_bias"] = (seen_p - seen_y) if (seen_p is not None and seen_y is not None) else None
    return row


def summarize_arms(frame: pd.DataFrame) -> dict:
    metric_cols = ["best_epoch", *[col for col, _ in METRIC_PATHS], "exp2_85_unseen_bias", "exp2_68_bias"]
    summary: dict = {"arms": {}}
    for arm, grp in frame.groupby("arm", sort=False):
        metrics_block = {}
        for col in metric_cols:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if len(vals) == 0:
                continue
            metrics_block[col] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "per_seed": [float(v) for v in vals.tolist()],
            }
        summary["arms"][arm] = {
            "n_seeds": int(grp["seed"].nunique()),
            "seeds": [int(s) for s in grp["seed"].tolist()],
            "metrics": metrics_block,
        }

    if P2F_SUMMARY.is_file():
        p2f = json.loads(P2F_SUMMARY.read_text(encoding="utf-8"))
        refs = {}
        for ref_name in ("ki_kd_p1a_m05", "ki_kd_p1b_feat4_m0", "docking_p1a_m05", "docking_p1b_feat4_m0", "docking_pg_p1a_m05"):
            if ref_name in p2f:
                refs[ref_name] = p2f[ref_name]
        summary["p2f_reference_summary"] = refs
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="20261112")
    parser.add_argument("--configs", default="p1a_m05,p1b_feat4_m0")
    parser.add_argument("--transfer_modes", default="keep,reinit")
    parser.add_argument("--arms", default="", help="Optional comma-separated arm names to run")
    parser.add_argument("--summary_name", default="p2g_docking_kdki_exp2_85_summary")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    modes = [m.strip() for m in args.transfer_modes.split(",") if m.strip()]
    arm_filter = {a.strip() for a in args.arms.split(",") if a.strip()}

    for c in configs:
        if c not in CONFIGS:
            raise ValueError(f"unknown config: {c}")
    for m in modes:
        if m not in TRANSFER_MODES:
            raise ValueError(f"unknown transfer mode: {m}")

    selected = []
    for cfg_name in configs:
        for mode_name in modes:
            arm = f"dkdki_{mode_name}_{cfg_name}"
            if arm_filter and arm not in arm_filter:
                continue
            selected.append((cfg_name, mode_name, arm))
    if not selected:
        raise ValueError(f"no arms matched filter: {sorted(arm_filter)}")

    validate_inputs(seeds, sorted({c for c, _, _ in selected}))

    rows = []
    for cfg_name, mode_name, arm in selected:
        cfg = CONFIGS[cfg_name]
        reinit_flag = TRANSFER_MODES[mode_name]["reinit_flag"]
        tag = f"p2g_{arm}_exp2_85"
        for seed in seeds:
            br = run_one(tag, cfg, reinit_flag, seed)
            rows.append(collect_row(arm, tag, cfg_name, mode_name, seed, br))

    frame = pd.DataFrame(rows)
    out_csv = ROOT / "runs" / f"{args.summary_name}.csv"
    out_json = ROOT / "runs" / f"{args.summary_name}.json"
    frame.to_csv(out_csv, index=False, encoding="utf-8-sig")
    summary = summarize_arms(frame)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {out_csv} and {out_json}")
    print(frame.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
