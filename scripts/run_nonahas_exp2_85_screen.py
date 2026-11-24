#!/usr/bin/env python
"""Fast seed_20261112 screen: adding non-AHAS 507 herbicide Kd/Ki rows to splits_exp2_85.

Compares 8 arms against the matched seed_20261112 AHAS-only baselines from p2f (docking)
and p2g (docking -> BindingNetv2-Kd-Ki):
  - init: docking (p2f) vs docking->kdki (p2g)
  - config: p1b_feat4_m0 (70D, m=0.0, keep fusion+head) vs p1a_m05 (66D, m=0.5, reinit for p2g)
  - non-AHAS sample weight: w=1.0 (unweighted) vs w=0.25 (downweighted)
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

DOCKING_CKPT = Path(r"D:\ml\gecbind\runs\checkpoints\docking_pretrain_full\best_val.pth")
DKDKI_CKPT = ROOT / "runs" / "bindingnet_kdki_docking_v2" / "seed_0" / "checkpoints" / "best_val.pth"

MOL_DICT = ASSETS / "herb_assets" / "herbicide_mol_dict_with_nonahas.pkl"
GRAPH_DICT = ASSETS / "pose_graph_dict_exp2_85_with_nonahas.pkl"
NODE_META = ASSETS / "protein_graph_node_meta_exp2_85_with_nonahas.pkl"
PROT_CACHE = ASSETS / "embedding_cache" / "proteins_pocket_delta20_2560_exp2_85_with_nonahas"
LIG_CACHE = ASSETS / "embedding_cache" / "ligands"
PROT_MAP = ASSETS / "herb_assets" / "protein_key_map.csv"
LIG_MAP = ASSETS / "herb_assets" / "ligand_key_map.csv"

IND_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_85_geometry.csv"
IND_NOIMZ_CSV = ASSETS / "independent_exp2_85" / "independent_exp2_68_no_imazapyr_geometry.csv"

CONFIGS = {
    "p1b_feat4_m0": {
        "eval_cache_root": ASSETS / "graph_cache_feat4_8A_exp2_85",
        "train_cache_root": ASSETS / "graph_cache_feat4_8A_exp2_85_with_nonahas",
        "extra_feats": 4,
        "margin": "0.0",
        "node_meta": NODE_META,
    },
    "p1a_m05": {
        "eval_cache_root": ASSETS / "graph_cache_geometry_exp2_85",
        "train_cache_root": ASSETS / "graph_cache_geometry_exp2_85_with_nonahas",
        "extra_feats": 0,
        "margin": "0.5",
        "node_meta": None,
    },
}

ARMS = [
    ("p2f_nonahas_w100_p1b_feat4_m0", "p1b_feat4_m0", DOCKING_CKPT, False, None, "p2f_docking_p1b_feat4_m0_exp2_85"),
    ("p2f_nonahas_w025_p1b_feat4_m0", "p1b_feat4_m0", DOCKING_CKPT, False, "sample_weight_w025", "p2f_docking_p1b_feat4_m0_exp2_85"),
    ("p2f_nonahas_w100_p1a_m05", "p1a_m05", DOCKING_CKPT, False, None, "p2f_docking_p1a_m05_exp2_85"),
    ("p2f_nonahas_w025_p1a_m05", "p1a_m05", DOCKING_CKPT, False, "sample_weight_w025", "p2f_docking_p1a_m05_exp2_85"),
    ("p2g_nonahas_w100_keep_p1b_feat4_m0", "p1b_feat4_m0", DKDKI_CKPT, False, None, "p2g_dkdki_keep_p1b_feat4_m0_exp2_85"),
    ("p2g_nonahas_w025_keep_p1b_feat4_m0", "p1b_feat4_m0", DKDKI_CKPT, False, "sample_weight_w025", "p2g_dkdki_keep_p1b_feat4_m0_exp2_85"),
    ("p2g_nonahas_w100_reinit_p1a_m05", "p1a_m05", DKDKI_CKPT, True, None, "p2g_dkdki_reinit_p1a_m05_exp2_85"),
    ("p2g_nonahas_w025_reinit_p1a_m05", "p1a_m05", DKDKI_CKPT, True, "sample_weight_w025", "p2g_dkdki_reinit_p1a_m05_exp2_85"),
]


def log(msg: str) -> None:
    print(f"[p2h] {msg}", flush=True)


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


def validate_inputs(seed: int) -> None:
    req_files = [
        DOCKING_CKPT, DKDKI_CKPT, MOL_DICT, GRAPH_DICT, NODE_META,
        IND_CSV, IND_NOIMZ_CSV, PROT_MAP, LIG_MAP,
        ASSETS / "splits_exp2_85_with_nonahas" / f"seed_{seed}" / "train_geometry_plus_nonahas.csv",
    ]
    for f in req_files:
        if not f.is_file():
            raise FileNotFoundError(f"missing required file: {f}")
    if not (PROT_CACHE / "manifest.json").is_file():
        raise FileNotFoundError(f"missing ESM cache manifest: {PROT_CACHE}")
    for cfg in CONFIGS.values():
        for d in (
            cfg["train_cache_root"] / f"seed_{seed}" / "train",
            cfg["eval_cache_root"] / f"seed_{seed}" / "val",
            cfg["eval_cache_root"] / f"seed_{seed}" / "test",
            cfg["eval_cache_root"] / "independent_exp2_85",
            cfg["eval_cache_root"] / "independent_exp2_68_no_imz",
        ):
            if not (d / "graph_cache_manifest.json").is_file():
                raise FileNotFoundError(f"missing graph cache manifest: {d}")


def run_one(arm_name: str, cfg_name: str, init_ckpt: Path, reinit_flag: bool, sw_col: str | None, seed: int) -> Path:
    cfg = CONFIGS[cfg_name]
    run_dir = ROOT / "runs" / arm_name / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    rep_dir = run_dir / "reports"
    log_dir = run_dir / "logs"
    breakdown_path = rep_dir / "breakdown.json"
    if breakdown_path.is_file():
        log(f"skip finished {arm_name} seed_{seed}")
        return run_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    train_csv = ASSETS / "splits_exp2_85_with_nonahas" / f"seed_{seed}" / "train_geometry_plus_nonahas.csv"
    sdir = ASSETS / "splits_exp2_85" / f"seed_{seed}"
    tcache = cfg["train_cache_root"] / f"seed_{seed}" / "train"
    vcache = cfg["eval_cache_root"] / f"seed_{seed}" / "val"
    tecache = cfg["eval_cache_root"] / f"seed_{seed}" / "test"
    indcache = cfg["eval_cache_root"] / "independent_exp2_85"
    noimzcache = cfg["eval_cache_root"] / "independent_exp2_68_no_imz"

    report_path = rep_dir / "training_report.json"
    if not report_path.is_file():
        train_cmd = [
            str(PYTHON), "-u", str(TRAIN), "train",
            "--project", arm_name,
            "--run_name", f"seed_{seed}",
            "--train_csv_file", str(train_csv),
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
            "--init_checkpoint", str(init_ckpt),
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
        if sw_col:
            train_cmd.extend(["--sample_weight_column", sw_col])
        run_cmd(train_cmd, log_dir / "train.log")

    eval_items = [
        ("train", train_csv, tcache, rep_dir / "train_predictions.csv"),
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
            "--train_csv", str(train_csv),
            "--files", *files_arg,
            "--out_json", str(breakdown_path),
        ],
        log_dir / "breakdown.log",
    )
    return run_dir


def _calc_extra_eval_fields(run_dir: Path) -> dict:
    out: dict = {}
    exp2_pred = run_dir / "reports" / "independent_exp2_85_predictions.csv"
    if exp2_pred.is_file():
        df = pd.read_csv(exp2_pred)
        rel = df["pKi_relation"].fillna("=").astype(str).str.strip()
        ex82 = df[rel != "<"]
        out["exp2_82_exact_rmse"] = float(np.sqrt(np.mean((ex82["Prediction"] - ex82["Affinity"]) ** 2)))
        imz = df[df["Ligand"].astype(str) == "HBLIG01788"]
        imz_ex = imz[imz["pKi_relation"].fillna("=").astype(str).str.strip() != "<"]
        out["imazapyr14_exact_rmse"] = float(np.sqrt(np.mean((imz_ex["Prediction"] - imz_ex["Affinity"]) ** 2)))
        out["imazapyr14_exact_r"] = float(np.corrcoef(imz_ex["Affinity"], imz_ex["Prediction"])[0, 1])
        out["imazapyr14_exact_bias"] = float((imz_ex["Prediction"] - imz_ex["Affinity"]).mean())
        cens3 = df[rel == "<"]
        bounds = cens3["pKi_value_or_bound"].to_numpy(dtype=np.float64)
        preds = cens3["Prediction"].to_numpy(dtype=np.float64)
        out["exp2_3_cens_sat"] = float(np.mean(preds <= bounds))
        out["exp2_3_cens_viol"] = float(np.mean(np.maximum(0.0, preds - bounds)))

    tr_pred = run_dir / "reports" / "train_predictions.csv"
    if tr_pred.is_file():
        tdf = pd.read_csv(tr_pred, low_memory=False)
        if "is_nonahas" in tdf.columns:
            na = tdf[tdf["is_nonahas"].astype(str) == "1"]
            ah = tdf[tdf["is_nonahas"].astype(str) != "1"]
            ah_ex = ah[ah["pKi_relation"].fillna("=").astype(str).str.strip() != "<"]
            out["train_ahas_exact_rmse"] = float(np.sqrt(np.mean((ah_ex["Prediction"] - ah_ex["Affinity"]) ** 2)))
            out["train_nonahas_rmse"] = float(np.sqrt(np.mean((na["Prediction"] - na["Affinity"]) ** 2)))
            out["train_nonahas_r"] = float(np.corrcoef(na["Affinity"], na["Prediction"])[0, 1])
    return out


def _dig(d: dict, *keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def collect_row(name: str, run_dir: Path, kind: str, baseline_name: str | None) -> dict:
    rep = json.loads((run_dir / "reports" / "training_report.json").read_text(encoding="utf-8"))
    br = json.loads((run_dir / "reports" / "breakdown.json").read_text(encoding="utf-8"))
    extra = _calc_extra_eval_fields(run_dir)
    unseen_y = _dig(br, "exp2_85", "unseen_ligands", "y_mean")
    unseen_p = _dig(br, "exp2_85", "unseen_ligands", "p_mean")
    seen_y = _dig(br, "exp2_68_no_imz", "overall", "y_mean")
    seen_p = _dig(br, "exp2_68_no_imz", "overall", "p_mean")
    row = {
        "arm": name,
        "kind": kind,
        "baseline_ref": baseline_name or "",
        "best_epoch": rep.get("best_epoch"),
        "epochs_ran": len(rep.get("history", [])),
        "elapsed_s": rep.get("elapsed_s"),
        "val_rmse": _dig(br, "val", "overall", "rmse"),
        "val_exact_rmse": _dig(br, "val", "exact", "rmse"),
        "test_rmse": _dig(br, "test", "overall", "rmse"),
        "test_r": _dig(br, "test", "overall", "pearson_r"),
        "test_exact_rmse": _dig(br, "test", "exact", "rmse"),
        "test_exact_r": _dig(br, "test", "exact", "pearson_r"),
        "test_wl_med_r": _dig(br, "test", "within_ligand_mutant", "median_pearson_r"),
        "test_bound_sat": _dig(br, "test", "pseudo_censor_check", "bound_satisfied_frac"),
        "exp2_85_rmse": _dig(br, "exp2_85", "overall", "rmse"),
        "exp2_85_r": _dig(br, "exp2_85", "overall", "pearson_r"),
        "exp2_85_r2": _dig(br, "exp2_85", "overall", "r2"),
        "exp2_85_ci": _dig(br, "exp2_85", "overall", "ci"),
        "exp2_82_exact_rmse": extra.get("exp2_82_exact_rmse"),
        "exp2_85_exact_r": _dig(br, "exp2_85", "exact", "pearson_r"),
        "exp2_68_rmse": _dig(br, "exp2_68_no_imz", "overall", "rmse"),
        "exp2_68_r": _dig(br, "exp2_68_no_imz", "overall", "pearson_r"),
        "exp2_68_wl_med_r": _dig(br, "exp2_68_no_imz", "within_ligand_mutant", "median_pearson_r"),
        "exp2_68_bias": (seen_p - seen_y) if (seen_p is not None and seen_y is not None) else None,
        "imz17_rmse": _dig(br, "exp2_85", "unseen_ligands", "rmse"),
        "imz17_bias": (unseen_p - unseen_y) if (unseen_p is not None and unseen_y is not None) else None,
        "imz14_exact_rmse": extra.get("imazapyr14_exact_rmse"),
        "imazapyr14_exact_r": extra.get("imazapyr14_exact_r"),
        "imazapyr14_exact_bias": extra.get("imazapyr14_exact_bias"),
        "exp2_3_cens_sat": extra.get("exp2_3_cens_sat"),
        "exp2_3_cens_viol": extra.get("exp2_3_cens_viol"),
        "train_ahas_exact_rmse": extra.get("train_ahas_exact_rmse"),
        "train_nonahas_rmse": extra.get("train_nonahas_rmse"),
        "train_nonahas_r": extra.get("train_nonahas_r"),
    }
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--arms", default="", help="Optional comma-separated arm names")
    args = ap.parse_args()

    arm_filter = {a.strip() for a in args.arms.split(",") if a.strip()}
    selected = [a for a in ARMS if not arm_filter or a[0] in arm_filter]
    if not selected:
        raise ValueError(f"no arms matched {arm_filter}")

    validate_inputs(args.seed)

    rows = []
    seen_baselines = set()
    for _, _, _, _, _, base_tag in selected:
        if base_tag not in seen_baselines:
            seen_baselines.add(base_tag)
            bdir = ROOT / "runs" / base_tag / f"seed_{args.seed}"
            if (bdir / "reports" / "breakdown.json").is_file():
                rows.append(collect_row(base_tag, bdir, "baseline_ahas_only", None))

    for arm_name, cfg_name, init_ckpt, reinit_flag, sw_col, base_tag in selected:
        rdir = run_one(arm_name, cfg_name, init_ckpt, reinit_flag, sw_col, args.seed)
        rows.append(collect_row(arm_name, rdir, "plus_nonahas_507", base_tag))

    frame = pd.DataFrame(rows)
    out_csv = ROOT / "runs" / f"p2h_nonahas_exp2_85_seed{args.seed}.csv"
    out_json = ROOT / "runs" / f"p2h_nonahas_exp2_85_seed{args.seed}.json"
    frame.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(
        json.dumps(frame.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"wrote {out_csv} and {out_json}")
    print(frame.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
