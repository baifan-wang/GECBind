from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(r"D:\ml\gecbind")
RUN = ROOT / "runs" / "herbicide_kdki_ahas_full_geometry_20261113"
SPLIT_RUN = ROOT / "runs" / "herbicide_kdki_ahas_five_splits_20261112"
HOLDOUT = ROOT / "runs" / "herbicide_finetuning_kdki_train42_20261112" / "multipoint_independent_validation_35.csv"
ASSET_RUN = ROOT / "runs" / "herbicide_kdki_ahas_nonahas_20261112"
MOL_DICT = ASSET_RUN / "assets" / "herbicide_mol_dict.pkl"
GRAPH_DICT = RUN / "assets" / "pose_graph_dict.pkl"
GRAPH_PYTHON = Path(r"D:\anaconda3\python.exe")
PROTEIN_CACHE = ROOT / "runs" / "herbicide_preparation" / "ahas_experiment2_graphs" / "embedding_cache" / "proteins"
LIGAND_CACHE = ASSET_RUN / "embedding_cache" / "ligands"
PROTEIN_MAP = ASSET_RUN / "data" / "protein_key_map.csv"
LIGAND_MAP = ASSET_RUN / "data" / "ligand_key_map.csv"
PRETRAINED = ROOT / "runs" / "checkpoints" / "bindingnet_ki_kd_pretrain_full" / "best_val.pth"
PYTHON = Path(r"D:\anaconda3\envs\pytorch290\python.exe")
PRECOMPUTE = ROOT / "precompute_graphs.py"
TRAIN = ROOT / "train.py"
SEEDS = (20261112, 20261113, 20261114, 20261115, 20261116)
DATASETS = ("train", "val", "test", "independent35")
METRICS = ("rmse", "mae", "pearson_r", "spearman_r", "r2", "ci")
FINAL_MANIFEST = RUN / "pose_manifest_2448_final.csv"


def log(message: str) -> None:
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def smiles_key(value: object) -> str:
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        raise ValueError(f"invalid SMILES: {value!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def pair_key(row: dict) -> tuple[str, str]:
    sequence = "".join(str(row["protein_sequence"]).split()).upper()
    smiles = row.get("canonical_smiles") or row.get("smiles")
    return sequence, smiles_key(smiles)


def build_pose_manifest() -> pd.DataFrame:
    worklist = pd.read_csv(RUN / "pair_worklist_2448.csv").fillna("")
    pose_frames = [
        pd.read_csv(RUN / "pose_manifest_penoxsulam_ecoli64.csv").fillna(""),
        pd.read_csv(RUN / "pose_manifest_ecoliAHASII_remaining.csv").fillna(""),
        pd.read_csv(RUN / "pose_manifest_At_special_docked.csv").fillna(""),
    ]
    at_tasks = pd.read_csv(RUN / "assets" / "At-special" / "pose_tasks.csv").fillna("")
    redocked_keys = {pair_key(row) for row in pose_frames[2].to_dict("records")}
    old_exact = at_tasks[at_tasks["pose_status"].eq("reused_exact_target_ligand_pose")]
    old_exact = old_exact[[pair_key(row) not in redocked_keys for row in old_exact.to_dict("records")]]
    pose_frames.append(old_exact)

    by_pair: dict[tuple[str, str], dict] = {}
    for frame in pose_frames:
        for row in frame.to_dict("records"):
            key = pair_key(row)
            path = str(row.get("ligand_pose_sdf", "")).strip()
            if not path or not Path(path).is_file():
                raise FileNotFoundError(f"missing pose SDF for {row.get('Protein')} / {row.get('Ligand')}: {path}")
            if key in by_pair:
                raise ValueError(f"duplicate final pose mapping: {row.get('Protein')} / {row.get('Ligand')}")
            by_pair[key] = row

    expected = {pair_key(row) for row in worklist.to_dict("records")}
    if len(expected) != 2448 or set(by_pair) != expected:
        missing, extra = expected - set(by_pair), set(by_pair) - expected
        raise ValueError(f"pose coverage mismatch: expected 2448 pairs; found {len(by_pair)}; missing={len(missing)}, extra={len(extra)}")

    final_rows = []
    for row in worklist.to_dict("records"):
        pose = by_pair[pair_key(row)]
        final_rows.append({
            **row,
            "ligand_pose_sdf": str(pose["ligand_pose_sdf"]),
            "pose_source": pose.get("pose_source", ""),
            "stereo_assumption": pose.get("stereo_assumption", ""),
            "receptor_path": pose.get("receptor_path", ""),
            "pocket_receptor_pdb": pose.get("pocket_receptor_pdb", ""),
            "selected_energy_kcal_mol": pose.get("selected_energy_kcal_mol", pose.get("selected_energy_kcal_mol", "")),
        })
    manifest = pd.DataFrame(final_rows)
    manifest.to_csv(FINAL_MANIFEST, index=False, encoding="utf-8-sig")
    return manifest


def attach_pose(source: Path, output: Path, pose_by_id: dict[str, str], expected_rows: int) -> pd.DataFrame:
    frame = pd.read_csv(source).fillna("")
    if len(frame) != expected_rows:
        raise ValueError(f"unexpected row count in {source}: {len(frame)} != {expected_rows}")
    original_ids = frame["ml_sample_id"].astype(str).tolist()
    paths = [pose_by_id.get(sample_id, "") for sample_id in original_ids]
    if any(not path for path in paths):
        absent = [sample_id for sample_id, path in zip(original_ids, paths) if not path]
        raise ValueError(f"pose missing for {len(absent)} records in {source}: {absent[:5]}")
    frame["ligand_pose_sdf"] = paths
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return frame


def stage_inputs(manifest: pd.DataFrame | None = None) -> dict[str, dict[str, Path]]:
    if manifest is None:
        manifest = build_pose_manifest()
    pose_by_id = dict(zip(manifest["ml_sample_id"].astype(str), manifest["ligand_pose_sdf"].astype(str)))
    active = manifest[manifest["record_set"].astype(str).eq("ahas_active_split_pool")]
    pool_ids = set(active["ml_sample_id"].astype(str))
    holdout = pd.read_csv(HOLDOUT).fillna("")
    if len(holdout) != 35 or pool_ids.intersection(holdout["ml_sample_id"].astype(str)):
        raise ValueError("independent35 must contain 35 records and no sample-ID overlap")
    pair_keys = {pair_key(row) for row in active.to_dict("records")}
    holdout_keys = {pair_key(row) for row in holdout.to_dict("records")}
    if pair_keys & holdout_keys:
        raise ValueError("independent35 input pair overlaps the training pool")
    holdout_paths = {sample_id: pose_by_id[sample_id] for sample_id in holdout["ml_sample_id"].astype(str)}

    result: dict[str, dict[str, Path]] = {}
    for seed in SEEDS:
        source_root = SPLIT_RUN / f"seed_{seed}" / "data"
        seed_root = RUN / f"seed_{seed}"
        result[str(seed)] = {}
        for dataset, count in (("train", 1933), ("val", 240), ("test", 240)):
            source = source_root / f"{dataset}_loss_eligible.csv"
            target = seed_root / "data" / f"{dataset}_geometry.csv"
            original = pd.read_csv(source).fillna("")
            staged = attach_pose(source, target, pose_by_id, count)
            if original["ml_sample_id"].astype(str).tolist() != staged["ml_sample_id"].astype(str).tolist() or not np.array_equal(
                pd.to_numeric(original["Affinity"], errors="raise").to_numpy(),
                pd.to_numeric(staged["Affinity"], errors="raise").to_numpy(),
            ):
                raise ValueError(f"split rows or labels changed while staging {source}")
            result[str(seed)][dataset] = target

    holdout_path = RUN / "independent35" / "data" / "independent35_geometry.csv"
    holdout_staged = attach_pose(HOLDOUT, holdout_path, holdout_paths, 35)
    if holdout_staged["ml_sample_id"].astype(str).tolist() != holdout["ml_sample_id"].astype(str).tolist():
        raise ValueError("independent35 row order changed while staging")
    result["independent35"] = {"independent35": holdout_path}
    return result


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    log(f"START {log_path.name}: {' '.join(command)}")
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        code = process.wait()
    if code:
        raise RuntimeError(f"command failed ({code}); see {log_path}")
    log(f"DONE {log_path.name}")


def precompute(csv_path: Path, cache_path: Path, log_path: Path) -> None:
    run_logged([
        str(PYTHON), "-u", str(PRECOMPUTE), "--csv_file", str(csv_path),
        "--mol_dict", str(MOL_DICT), "--graph_dict", str(GRAPH_DICT),
        "--out_dir", str(cache_path), "--pocket_only", "0", "--max_distance", "20",
        "--n_distance_bins", "20", "--num_workers", "2", "--protein_col", "Protein",
        "--compound_col", "Ligand", "--ligand_pose_column", "ligand_pose_sdf",
    ], log_path)


def train_one(seed: int, seed_root: Path) -> None:
    reports = seed_root / "reports"
    run_logged([
        str(PYTHON), "-u", str(TRAIN), "train", "--project", RUN.name,
        "--run_name", f"seed_{seed}", "--modalities", "full",
        "--mol_dict", str(MOL_DICT), "--graph_dict", str(GRAPH_DICT),
        "--protein_embedding_cache", str(PROTEIN_CACHE), "--ligand_embedding_cache", str(LIGAND_CACHE),
        "--protein_key_map_csv", str(PROTEIN_MAP), "--ligand_key_map_csv", str(LIGAND_MAP),
        "--init_checkpoint", str(PRETRAINED), "--checkpoint_dir", str(seed_root / "checkpoints"),
        "--train_csv_file", str(seed_root / "data" / "train_geometry.csv"),
        "--validation_csv_file", str(seed_root / "data" / "val_geometry.csv"),
        "--data", str(seed_root / "data" / "test_geometry.csv"),
        "--train_cache", str(seed_root / "graph_cache" / "train"),
        "--val_cache", str(seed_root / "graph_cache" / "val"),
        "--test_cache", str(seed_root / "graph_cache" / "test"),
        "--ligand_pose_column", "ligand_pose_sdf", "--epochs", "40", "--batch_size", "16",
        "--grad_accum", "4", "--num_workers", "0", "--seed", str(seed),
        "--lr_graph", "1e-5", "--lr_proj", "1e-4", "--lr_head", "1e-4",
        "--weight_decay", "1e-5", "--freeze_graph_epochs", "3", "--early_stop_patience", "6",
        "--grad_clip", "0.5", "--bn_calibration_samples", "4096", "--amp",
        "--out", str(reports / "test_predictions_train_end.csv"),
        "--metrics_out", str(reports / "training_report.json"),
    ], seed_root / "logs" / "train.log")


def predict(seed: int, seed_root: Path, dataset: str, csv_path: Path, cache_path: Path) -> dict:
    predictions = seed_root / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    raw = predictions / f"{dataset}_raw.csv"
    run_logged([
        str(PYTHON), "-u", str(TRAIN), "predict", "--modalities", "full", "--data", str(csv_path),
        "--cache_dir", str(cache_path), "--mol_dict", str(MOL_DICT), "--graph_dict", str(GRAPH_DICT),
        "--protein_embedding_cache", str(PROTEIN_CACHE), "--ligand_embedding_cache", str(LIGAND_CACHE),
        "--protein_key_map_csv", str(PROTEIN_MAP), "--ligand_key_map_csv", str(LIGAND_MAP),
        "--checkpoint_dir", str(seed_root / "checkpoints"), "--batch_size", "64", "--num_workers", "0",
        "--ligand_pose_column", "ligand_pose_sdf", "--out", str(raw),
    ], seed_root / "logs" / f"predict_{dataset}.log")
    log_text = (seed_root / "logs" / f"predict_{dataset}.log").read_text(encoding="utf-8", errors="replace")
    metric_line = next(line for line in log_text.splitlines() if "[predict] metrics:" in line)
    metrics = json.loads(metric_line.split("[predict] metrics:", 1)[1].strip())
    frame = pd.read_csv(raw)
    frame["Prediction_minus_label"] = pd.to_numeric(frame["Prediction"]) - pd.to_numeric(frame["Affinity"])
    frame["Absolute_error"] = frame["Prediction_minus_label"].abs()
    frame.to_csv(predictions / f"{dataset}_predictions.csv", index=False, encoding="utf-8-sig")
    if len(frame) != len(pd.read_csv(csv_path)):
        raise ValueError(f"prediction count mismatch: {seed}/{dataset}")
    return {"metrics": metrics, "n": len(frame), "raw": str(raw), "readable": str(predictions / f"{dataset}_predictions.csv")}


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    for path in (MOL_DICT, PROTEIN_MAP, LIGAND_MAP, PRETRAINED, PYTHON, GRAPH_PYTHON, TRAIN, PRECOMPUTE, HOLDOUT):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = build_pose_manifest()
    run_logged([
        str(GRAPH_PYTHON), "-u", str(RUN / "build_pose_graph_dict.py"),
    ], RUN / "logs" / "build_pose_graph_dict.log")
    if not GRAPH_DICT.is_file():
        raise FileNotFoundError(GRAPH_DICT)
    graph_audit = pd.read_csv(RUN / "assets" / "pose_graph_summary.csv").fillna("")
    graph_columns = [
        "ml_sample_id", "pocket_receptor_pdb", "protein_node_count_8A",
        "in_pocket_node_count_5A", "protein_edge_count_10A",
        "pose_interaction_edge_count_20A", "minimum_CA_pose_distance_A",
    ]
    manifest = manifest.drop(columns=["pocket_receptor_pdb"], errors="ignore").merge(
        graph_audit[graph_columns], on="ml_sample_id", how="left", validate="one_to_one"
    )
    if manifest["pose_interaction_edge_count_20A"].isna().any():
        raise ValueError("pose graph audit did not cover every final manifest row")
    manifest.to_csv(FINAL_MANIFEST, index=False, encoding="utf-8-sig")
    staged = stage_inputs(manifest)
    precompute(staged["independent35"]["independent35"], RUN / "independent35" / "graph_cache",
               RUN / "logs" / "precompute_independent35.log")
    all_metrics = []
    for seed in SEEDS:
        seed_root = RUN / f"seed_{seed}"
        for dataset in ("train", "val", "test"):
            precompute(staged[str(seed)][dataset], seed_root / "graph_cache" / dataset,
                       seed_root / "logs" / f"precompute_{dataset}.log")
        train_one(seed, seed_root)
        report = json.loads((seed_root / "reports" / "training_report.json").read_text(encoding="utf-8"))
        best_epoch = int(report["best_epoch"])
        stop_epoch = int(report["history"][-1]["epoch"])
        for dataset in DATASETS:
            csv_path = staged["independent35"]["independent35"] if dataset == "independent35" else staged[str(seed)][dataset]
            cache_path = RUN / "independent35" / "graph_cache" if dataset == "independent35" else seed_root / "graph_cache" / dataset
            result = predict(seed, seed_root, dataset, csv_path, cache_path)
            labels = pd.read_csv(csv_path)
            pseudo = labels.get("is_pseudo_label", pd.Series(False, index=labels.index)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
            all_metrics.append({
                "seed": seed, "dataset": dataset, "n": result["n"],
                **{key: float(result["metrics"][key]) for key in METRICS},
                "exact_n": int((~pseudo).sum()), "pseudo_n": int(pseudo.sum()),
                "best_epoch": best_epoch, "stop_epoch": stop_epoch,
                "prediction_csv": result["readable"],
            })
        per_run = [row for row in all_metrics if row["seed"] == seed]
        seed_root.joinpath("reports").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(per_run).to_csv(seed_root / "reports" / "dataset_metrics.csv", index=False, encoding="utf-8-sig")
        log(f"RUN_COMPLETE seed={seed} best_epoch={best_epoch} stop_epoch={stop_epoch}")
        write_aggregate(all_metrics)
    write_aggregate(all_metrics)
    (RUN / "COMPLETE.json").write_text(json.dumps({"seeds": SEEDS, "completed_at": dt.datetime.now().isoformat()}, indent=2) + "\n", encoding="utf-8")


def write_aggregate(rows: list[dict]) -> None:
    order = {name: idx for idx, name in enumerate(DATASETS)}
    frame = pd.DataFrame(rows)
    frame["_order"] = frame["dataset"].map(order)
    frame = frame.sort_values(["seed", "_order"]).drop(columns="_order")
    reports = RUN / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    frame.to_csv(reports / "five_run_metrics.csv", index=False, encoding="utf-8-sig")
    means = []
    for dataset in DATASETS:
        subset = frame[frame["dataset"].eq(dataset)]
        row = {"dataset": dataset, "runs": len(subset)}
        for col in ("n", *METRICS):
            vals = pd.to_numeric(subset[col], errors="raise").to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1))
        means.append(row)
    pd.DataFrame(means).to_csv(reports / "five_run_metrics_mean_std.csv", index=False, encoding="utf-8-sig")
    (reports / "five_run_metrics.json").write_text(
        json.dumps({"run_root": str(RUN), "seeds": SEEDS, "metrics_by_run_dataset": rows, "mean_std": means}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
