$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$IND_CSV = "$ASSETS\independent35\independent35_geometry.csv"
$MOL_DICT = "$ASSETS\herb_assets\herbicide_mol_dict_with_nonahas.pkl"
$GRAPH_DICT = "$ASSETS\pose_graph_dict_with_nonahas.pkl"
$NODE_META = "$ASSETS\protein_graph_node_meta_with_nonahas.pkl"
$PROT_CACHE = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560_with_nonahas"
$INIT_CKPT = "$ROOT\checkpoints\bindingnet_ki_kd_pretrain_full\best_val.pth"
$SEEDS = @(20261112, 20261113, 20261114, 20261115, 20261116)

function Ensure-GraphCache {
    param(
        [string]$CsvFile,
        [string]$OutDir,
        [int]$ExtraFeats
    )
    if (Test-Path "$OutDir\graph_cache_manifest.json") {
        Write-Host "Cache exists, skipping precompute: $OutDir"
        return
    }
    $cmdArgs = @(
        "$ROOT\precompute_graphs.py",
        "--csv_file", $CsvFile,
        "--mol_dict", $MOL_DICT,
        "--graph_dict", $GRAPH_DICT,
        "--out_dir", $OutDir,
        "--pocket_only", "0",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--ligand_pose_column", "ligand_pose_sdf",
        "--protein_extra_node_feats", "$ExtraFeats",
        "--num_workers", "8"
    )
    if ($ExtraFeats -gt 0) {
        $cmdArgs += @("--protein_node_meta_pkl", $NODE_META)
    }
    & $PY @cmdArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($S in $SEEDS) {
    $MERGE_DIR = "$ASSETS\splits_with_nonahas\seed_$S"
    Ensure-GraphCache -CsvFile "$MERGE_DIR\train_orig_plus_nonahas.csv"    -OutDir "$ASSETS\graph_cache_geometry_with_nonahas\seed_$S\train"         -ExtraFeats 0
    Ensure-GraphCache -CsvFile "$MERGE_DIR\train_cleaned_plus_nonahas.csv" -OutDir "$ASSETS\graph_cache_feat4_8A_cleaned_with_nonahas\seed_$S\train" -ExtraFeats 4
}

$configs = @(
    @{
        tag = "p2c_p1a_m05_nonahas"
        train_csv_name = "train_orig_plus_nonahas.csv"
        eval_split_root = "$ASSETS\splits"
        train_cache_root = "$ASSETS\graph_cache_geometry_with_nonahas"
        eval_cache_root = "$ASSETS\graph_cache_geometry"
        extra_feats = 0
        margin = "0.5"
    },
    @{
        tag = "p2c_p1b_feat4_m0_nonahas"
        train_csv_name = "train_cleaned_plus_nonahas.csv"
        eval_split_root = "$ASSETS\splits_cleaned"
        train_cache_root = "$ASSETS\graph_cache_feat4_8A_cleaned_with_nonahas"
        eval_cache_root = "$ASSETS\graph_cache_feat4_8A"
        extra_feats = 4
        margin = "0.0"
    }
)

foreach ($cfg in $configs) {
    $TAG = $cfg.tag
    $EX = $cfg.extra_feats
    $MARGIN = $cfg.margin

    foreach ($S in $SEEDS) {
        $TRAIN_CSV = "$ASSETS\splits_with_nonahas\seed_$S\$($cfg.train_csv_name)"
        $EVAL_DIR = "$($cfg.eval_split_root)\seed_$S"
        $TCACHE = "$($cfg.train_cache_root)\seed_$S\train"
        $VCACHE = "$($cfg.eval_cache_root)\seed_$S\val"
        $TECACHE = "$($cfg.eval_cache_root)\seed_$S\test"
        $INDCACHE = "$($cfg.eval_cache_root)\independent35"
        $RUN = "$ROOT\runs\$TAG\seed_$S"

        if (Test-Path "$RUN\reports\breakdown.json") {
            Write-Host "Already finished $TAG seed_$S, skipping."
            continue
        }

        New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null
        Write-Host "=== Running $TAG seed=$S (extra=$EX, margin=$MARGIN) ==="

        $trainArgs = @(
            "$ROOT\train.py", "train",
            "--project", $TAG,
            "--run_name", "seed_$S",
            "--train_csv_file", $TRAIN_CSV,
            "--validation_csv_file", "$EVAL_DIR\val_geometry.csv",
            "--data", "$EVAL_DIR\test_geometry.csv",
            "--train_cache", $TCACHE,
            "--val_cache", $VCACHE,
            "--test_cache", $TECACHE,
            "--mol_dict", $MOL_DICT,
            "--graph_dict", $GRAPH_DICT,
            "--protein_embedding_cache", $PROT_CACHE,
            "--protein_embedding_dim", "2560",
            "--ligand_embedding_cache", "$ASSETS\embedding_cache\ligands",
            "--protein_key_map_csv", "$ASSETS\herb_assets\protein_key_map.csv",
            "--ligand_key_map_csv", "$ASSETS\herb_assets\ligand_key_map.csv",
            "--ligand_pose_column", "ligand_pose_sdf",
            "--pocket_only", "0",
            "--protein_extra_node_feats", "$EX",
            "--graph_pool_mode", "mean",
            "--modalities", "full",
            "--fusion_mode", "balanced_residual",
            "--censored_loss",
            "--censored_weight", "1.0",
            "--censored_margin", $MARGIN,
            "--checkpoint_dir", "$RUN\checkpoints",
            "--init_checkpoint", $INIT_CKPT,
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
            "--seed", "$S",
            "--out", "$RUN\reports\test_predictions.csv",
            "--metrics_out", "$RUN\reports\training_report.json"
        )
        if ($EX -gt 0) {
            $trainArgs += @("--protein_node_meta_pkl", $NODE_META)
        }
        & $PY @trainArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        foreach ($p in @(
            @{ csv = "$EVAL_DIR\val_geometry.csv"; cache = $VCACHE; out = "$RUN\reports\val_predictions.csv" },
            @{ csv = $IND_CSV; cache = $INDCACHE; out = "$RUN\reports\independent35_predictions.csv" }
        )) {
            $predArgs = @(
                "$ROOT\train.py", "predict",
                "--data", $p.csv,
                "--cache_dir", $p.cache,
                "--mol_dict", $MOL_DICT,
                "--graph_dict", $GRAPH_DICT,
                "--protein_embedding_cache", $PROT_CACHE,
                "--protein_embedding_dim", "2560",
                "--ligand_embedding_cache", "$ASSETS\embedding_cache\ligands",
                "--protein_key_map_csv", "$ASSETS\herb_assets\protein_key_map.csv",
                "--ligand_key_map_csv", "$ASSETS\herb_assets\ligand_key_map.csv",
                "--ligand_pose_column", "ligand_pose_sdf",
                "--pocket_only", "0",
                "--protein_extra_node_feats", "$EX",
                "--graph_pool_mode", "mean",
                "--modalities", "full",
                "--fusion_mode", "balanced_residual",
                "--dropout", "0.1",
                "--batch_size", "64",
                "--checkpoint_dir", "$RUN\checkpoints",
                "--out", $p.out
            )
            if ($EX -gt 0) {
                $predArgs += @("--protein_node_meta_pkl", $NODE_META)
            }
            & $PY @predArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }

        & $PY "$ROOT\scripts\eval_ahas_breakdown.py" `
            --train_csv $TRAIN_CSV `
            --files "val=$RUN\reports\val_predictions.csv" "test=$RUN\reports\test_predictions.csv" "ind35=$RUN\reports\independent35_predictions.csv" `
            --out_json "$RUN\reports\breakdown.json"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $PY "$ROOT\scripts\aggregate_p2c_comparison.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
