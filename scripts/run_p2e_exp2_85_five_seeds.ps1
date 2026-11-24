$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$IND_CSV = "$ASSETS\independent_exp2_85\independent_exp2_85_geometry.csv"
$IND_NOIMZ_CSV = "$ASSETS\independent_exp2_85\independent_exp2_68_no_imazapyr_geometry.csv"
$PROT_CACHE = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560"
$INIT_CKPT = "$ROOT\checkpoints\bindingnet_ki_kd_pretrain_full\best_val.pth"
$SEEDS = @(20261112, 20261113, 20261114, 20261115, 20261116)

function Ensure-GraphCache {
    param(
        [string]$CsvFile,
        [string]$OutDir,
        [string]$GraphDict,
        [int]$ExtraFeats,
        [string]$NodeMetaPkl
    )
    if (Test-Path "$OutDir\graph_cache_manifest.json") {
        Write-Host "Cache exists, skipping precompute: $OutDir"
        return
    }
    $cmdArgs = @(
        "$ROOT\precompute_graphs.py",
        "--csv_file", $CsvFile,
        "--mol_dict", "$ASSETS\herb_assets\herbicide_mol_dict.pkl",
        "--graph_dict", $GraphDict,
        "--out_dir", $OutDir,
        "--pocket_only", "0",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--ligand_pose_column", "ligand_pose_sdf",
        "--protein_extra_node_feats", "$ExtraFeats",
        "--num_workers", "8"
    )
    if ($ExtraFeats -gt 0) {
        $cmdArgs += @("--protein_node_meta_pkl", $NodeMetaPkl)
    }
    & $PY @cmdArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Precompute independent_exp2_85 and independent_exp2_68_no_imazapyr caches
Ensure-GraphCache -CsvFile $IND_CSV -OutDir "$ASSETS\graph_cache_geometry_exp2_85\independent_exp2_85" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 0 -NodeMetaPkl ""
Ensure-GraphCache -CsvFile $IND_CSV -OutDir "$ASSETS\graph_cache_feat4_8A_exp2_85\independent_exp2_85" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 4 -NodeMetaPkl "$ASSETS\protein_graph_node_meta_extra106.pkl"

Ensure-GraphCache -CsvFile $IND_NOIMZ_CSV -OutDir "$ASSETS\graph_cache_geometry_exp2_85\independent_exp2_68_no_imz" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 0 -NodeMetaPkl ""
Ensure-GraphCache -CsvFile $IND_NOIMZ_CSV -OutDir "$ASSETS\graph_cache_feat4_8A_exp2_85\independent_exp2_68_no_imz" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 4 -NodeMetaPkl "$ASSETS\protein_graph_node_meta_extra106.pkl"

foreach ($S in $SEEDS) {
    $EX_DIR = "$ASSETS\splits_exp2_85\seed_$S"

    # 1) 66-dim geometry graph caches (Exp1->Train, Exp2->Ind85)
    Ensure-GraphCache -CsvFile "$EX_DIR\train_geometry.csv" -OutDir "$ASSETS\graph_cache_geometry_exp2_85\seed_$S\train" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 0 -NodeMetaPkl ""
    Ensure-GraphCache -CsvFile "$EX_DIR\val_geometry.csv"   -OutDir "$ASSETS\graph_cache_geometry_exp2_85\seed_$S\val"   -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 0 -NodeMetaPkl ""
    Ensure-GraphCache -CsvFile "$EX_DIR\test_geometry.csv"  -OutDir "$ASSETS\graph_cache_geometry_exp2_85\seed_$S\test"  -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 0 -NodeMetaPkl ""

    # 2) 70-dim feat4 graph caches (Exp1->Train, Exp2->Ind85)
    Ensure-GraphCache -CsvFile "$EX_DIR\train_geometry.csv" -OutDir "$ASSETS\graph_cache_feat4_8A_exp2_85\seed_$S\train" -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 4 -NodeMetaPkl "$ASSETS\protein_graph_node_meta_extra106.pkl"
    Ensure-GraphCache -CsvFile "$EX_DIR\val_geometry.csv"   -OutDir "$ASSETS\graph_cache_feat4_8A_exp2_85\seed_$S\val"   -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 4 -NodeMetaPkl "$ASSETS\protein_graph_node_meta_extra106.pkl"
    Ensure-GraphCache -CsvFile "$EX_DIR\test_geometry.csv"  -OutDir "$ASSETS\graph_cache_feat4_8A_exp2_85\seed_$S\test"  -GraphDict "$ASSETS\pose_graph_dict_extra106.pkl" -ExtraFeats 4 -NodeMetaPkl "$ASSETS\protein_graph_node_meta_extra106.pkl"
}

$configs = @(
    @{
        tag = "p2e_p1a_m05_exp2_85"
        split_root = "$ASSETS\splits_exp2_85"
        cache_root = "$ASSETS\graph_cache_geometry_exp2_85"
        graph_dict = "$ASSETS\pose_graph_dict_extra106.pkl"
        node_meta = ""
        extra_feats = 0
        margin = "0.5"
    },
    @{
        tag = "p2e_p1b_feat4_m0_exp2_85"
        split_root = "$ASSETS\splits_exp2_85"
        cache_root = "$ASSETS\graph_cache_feat4_8A_exp2_85"
        graph_dict = "$ASSETS\pose_graph_dict_extra106.pkl"
        node_meta = "$ASSETS\protein_graph_node_meta_extra106.pkl"
        extra_feats = 4
        margin = "0.0"
    }
)

foreach ($cfg in $configs) {
    $TAG = $cfg.tag
    $EX = $cfg.extra_feats
    $MARGIN = $cfg.margin
    $GDICT = $cfg.graph_dict
    $NMETA = $cfg.node_meta

    foreach ($S in $SEEDS) {
        $SDIR = "$($cfg.split_root)\seed_$S"
        $TCACHE = "$($cfg.cache_root)\seed_$S\train"
        $VCACHE = "$($cfg.cache_root)\seed_$S\val"
        $TECACHE = "$($cfg.cache_root)\seed_$S\test"
        $INDCACHE = "$($cfg.cache_root)\independent_exp2_85"
        $NOIMZCACHE = "$($cfg.cache_root)\independent_exp2_68_no_imz"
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
            "--train_csv_file", "$SDIR\train_geometry.csv",
            "--validation_csv_file", "$SDIR\val_geometry.csv",
            "--data", "$SDIR\test_geometry.csv",
            "--train_cache", $TCACHE,
            "--val_cache", $VCACHE,
            "--test_cache", $TECACHE,
            "--mol_dict", "$ASSETS\herb_assets\herbicide_mol_dict.pkl",
            "--graph_dict", $GDICT,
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
            $trainArgs += @("--protein_node_meta_pkl", $NMETA)
        }
        & $PY @trainArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        foreach ($p in @(
            @{ csv = "$SDIR\train_geometry.csv"; cache = $TCACHE; out = "$RUN\reports\train_predictions.csv" },
            @{ csv = "$SDIR\val_geometry.csv"; cache = $VCACHE; out = "$RUN\reports\val_predictions.csv" },
            @{ csv = $IND_CSV; cache = $INDCACHE; out = "$RUN\reports\independent_exp2_85_predictions.csv" },
            @{ csv = $IND_NOIMZ_CSV; cache = $NOIMZCACHE; out = "$RUN\reports\independent_exp2_68_no_imz_predictions.csv" }
        )) {
            $predArgs = @(
                "$ROOT\train.py", "predict",
                "--data", $p.csv,
                "--cache_dir", $p.cache,
                "--mol_dict", "$ASSETS\herb_assets\herbicide_mol_dict.pkl",
                "--graph_dict", $GDICT,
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
                $predArgs += @("--protein_node_meta_pkl", $NMETA)
            }
            & $PY @predArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }

        & $PY "$ROOT\scripts\eval_ahas_breakdown.py" `
            --train_csv "$SDIR\train_geometry.csv" `
            --files "train=$RUN\reports\train_predictions.csv" "val=$RUN\reports\val_predictions.csv" "test=$RUN\reports\test_predictions.csv" "exp2_85=$RUN\reports\independent_exp2_85_predictions.csv" "exp2_68_no_imz=$RUN\reports\independent_exp2_68_no_imz_predictions.csv" `
            --out_json "$RUN\reports\breakdown.json"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

Write-Host "=== All P2e exp2_85 5-seed runs completed ==="
