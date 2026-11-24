param(
    [string]$Seeds = "20261114",
    [string]$Pretrains = "docking,docking_pg",
    [string]$Configs = "p1a_m05"
)

$SeedList = $Seeds -split ',' | ForEach-Object { [int]$_.Trim() }
$PretrainList = $Pretrains -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
$ConfigList = $Configs -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$IND_CSV = "$ASSETS\independent_exp2_85\independent_exp2_85_geometry.csv"
$IND_NOIMZ_CSV = "$ASSETS\independent_exp2_85\independent_exp2_68_no_imazapyr_geometry.csv"
$PROT_CACHE = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560"

$pretrainMap = @{
    "docking"    = "D:\ml\gecbind\runs\checkpoints\docking_pretrain_full\best_val.pth"
    "docking_pg" = "D:\ml\gecbind\runs\checkpoints\docking_pg_pretrain_full\best_val.pth"
}

$configMap = @{
    "p1a_m05" = @{
        cache_root  = "$ASSETS\graph_cache_geometry_exp2_85"
        extra_feats = 0
        margin      = "0.5"
        node_meta   = ""
    }
    "p1b_feat4_m0" = @{
        cache_root  = "$ASSETS\graph_cache_feat4_8A_exp2_85"
        extra_feats = 4
        margin      = "0.0"
        node_meta   = "$ASSETS\protein_graph_node_meta_extra106.pkl"
    }
}

foreach ($pt in $PretrainList) {
    if (-not $pretrainMap.ContainsKey($pt)) { throw "Unknown pretrain: $pt" }
    $INIT_CKPT = $pretrainMap[$pt]
    if (-not (Test-Path $INIT_CKPT)) { throw "Missing checkpoint: $INIT_CKPT" }

    foreach ($cfgName in $ConfigList) {
        if (-not $configMap.ContainsKey($cfgName)) { throw "Unknown config: $cfgName" }
        $cfg = $configMap[$cfgName]
        $TAG = "p2f_${pt}_${cfgName}_exp2_85"
        $EX = $cfg.extra_feats
        $MARGIN = $cfg.margin
        $GDICT = "$ASSETS\pose_graph_dict_extra106.pkl"
        $NMETA = $cfg.node_meta

        foreach ($S in $SeedList) {
            $SDIR = "$ASSETS\splits_exp2_85\seed_$S"
            $TCACHE = "$($cfg.cache_root)\seed_$S\train"
            $VCACHE = "$($cfg.cache_root)\seed_$S\val"
            $TECACHE = "$($cfg.cache_root)\seed_$S\test"
            $INDCACHE = "$($cfg.cache_root)\independent_exp2_85"
            $NOIMZCACHE = "$($cfg.cache_root)\independent_exp2_68_no_imz"
            $RUN = "$ROOT\runs\$TAG\seed_$S"

            foreach ($req in @($TCACHE, $VCACHE, $TECACHE, $INDCACHE, $NOIMZCACHE)) {
                if (-not (Test-Path "$req\graph_cache_manifest.json")) {
                    throw "Missing graph cache manifest: $req"
                }
            }

            if (Test-Path "$RUN\reports\breakdown.json") {
                Write-Host "Already finished $TAG seed_$S, skipping."
                continue
            }

            New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null
            Write-Host "=== Running $TAG seed=$S (ckpt=$pt, extra=$EX, margin=$MARGIN) ==="

            $trainArgs = @(
                "-u", "$ROOT\train.py", "train",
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
                    "-u", "$ROOT\train.py", "predict",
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
}

Write-Host "=== Docking exp2_85 runs completed ==="
