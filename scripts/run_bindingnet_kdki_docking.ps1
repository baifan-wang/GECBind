param(
    [string]$Tag = "bindingnet_kdki_docking_v2",
    [int]$Epochs = 50,
    [int]$BatchSize = 64,
    [int]$WarmupEpochs = 3,
    [int]$EarlyStopPatience = 10,
    [int]$Seed = 0,
    [switch]$Resume,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$DATA_ROOT = "D:\ml\gecbind\data"
$CACHE_ROOT = "$ROOT\assets\bindingnet_kdki\graph_cache"

$TRAIN_CSV = "$DATA_ROOT\BindingNetv2-Kd-Ki_train_pocket_seq.csv"
$VAL_CSV   = "$DATA_ROOT\BindingNetv2-Kd-Ki_val_pocket_seq.csv"
$TEST_CSV  = "$DATA_ROOT\BindingNetv2-Kd-Ki_test_pocket_seq.csv"

$TCACHE  = "$CACHE_ROOT\train"
$VCACHE  = "$CACHE_ROOT\val"
$TECACHE = "$CACHE_ROOT\test"

$MOL_DICT   = "D:\ml\gecbind\bindingnet\mol_dict"
$GRAPH_DICT = "D:\ml\gecbind\bindingnet\kd_ki_graph_dict"
$PROT_CACHE = "D:\ml\gecbind\runs\embedding_cache\proteins"
$LIG_CACHE  = "D:\ml\gecbind\runs\embedding_cache\ligands"
$PROT_MAP   = "D:\ml\gecbind\artifacts\manifests\d01_mapping_all.csv"
$LIG_MAP    = "D:\ml\gecbind\artifacts\manifests\d02_ligand_cache_keys.csv"
$INIT_CKPT  = "D:\ml\gecbind\runs\checkpoints\docking_pretrain_full\best_val.pth"
$BASELINE   = "D:\ml\gecbind\runs\reports\bindingnet_pretrain_full_v2_metrics.json"

foreach ($req in @($TCACHE, $VCACHE, $TECACHE)) {
    if (-not (Test-Path "$req\graph_cache_manifest.json")) {
        throw "Missing graph cache manifest: $req"
    }
}
if (-not (Test-Path $INIT_CKPT)) {
    throw "Missing init checkpoint: $INIT_CKPT"
}

$RUN = "$ROOT\runs\$Tag\seed_$Seed"
New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null

Write-Host "=== Running $Tag seed=$Seed (epochs=$Epochs, bs=$BatchSize, warmup=$WarmupEpochs, patience=$EarlyStopPatience) ==="

$trainArgs = @(
    "-u", "$ROOT\train.py", "train",
    "--project", $Tag,
    "--run_name", "seed_$Seed",
    "--train_csv_file", $TRAIN_CSV,
    "--validation_csv_file", $VAL_CSV,
    "--data", $TEST_CSV,
    "--train_cache", $TCACHE,
    "--val_cache", $VCACHE,
    "--test_cache", $TECACHE,
    "--mol_dict", $MOL_DICT,
    "--graph_dict", $GRAPH_DICT,
    "--protein_embedding_cache", $PROT_CACHE,
    "--protein_embedding_dim", "1280",
    "--ligand_embedding_cache", $LIG_CACHE,
    "--ligand_embedding_dim", "768",
    "--protein_key_map_csv", $PROT_MAP,
    "--ligand_key_map_csv", $LIG_MAP,
    "--pocket_only", "0",
    "--protein_extra_node_feats", "0",
    "--graph_pool_mode", "mean",
    "--modalities", "full",
    "--fusion_mode", "balanced_residual",
    "--checkpoint_dir", "$RUN\checkpoints",
    "--init_checkpoint", $INIT_CKPT,
    "--epochs", "$Epochs",
    "--batch_size", "$BatchSize",
    "--grad_accum", "1",
    "--num_workers", "0",
    "--lr_graph", "1e-4",
    "--lr_proj", "5e-4",
    "--lr_head", "5e-4",
    "--weight_decay", "1e-5",
    "--dropout", "0.1",
    "--grad_clip", "5.0",
    "--freeze_graph_epochs", "0",
    "--lr_scheduler", "cosine",
    "--warmup_epochs", "$WarmupEpochs",
    "--min_lr_ratio", "0.05",
    "--bn_calibration_samples", "4096",
    "--early_stop_patience", "$EarlyStopPatience",
    "--early_stop_monitor", "val",
    "--best_metric", "val_rmse",
    "--alt_best_metric", "val_pearson",
    "--init_head_bias", "exact_mean",
    "--seed", "$Seed",
    "--out", "$RUN\reports\test_predictions.csv",
    "--metrics_out", "$RUN\reports\training_report.json"
)
if ($Resume) {
    $trainArgs += "--resume"
}

if (-not $SkipTrain) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PY @trainArgs 2>&1 | Tee-Object -FilePath "$RUN\train.log"
    $trainExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($trainExit -ne 0) { exit $trainExit }
} else {
    Write-Host "=== Skipping train (-SkipTrain), reusing existing checkpoints ==="
}

$predictJobs = @(
    @{ name = "train"; csv = $TRAIN_CSV; cache = $TCACHE; ckpt = "best_val.pth"; out = "$RUN\reports\train_predictions.csv" },
    @{ name = "val";   csv = $VAL_CSV;   cache = $VCACHE; ckpt = "best_val.pth"; out = "$RUN\reports\val_predictions.csv" }
)
if (Test-Path "$RUN\checkpoints\best_val_pearson.pth") {
    $predictJobs += @{ name = "test_best_pearson"; csv = $TEST_CSV; cache = $TECACHE; ckpt = "best_val_pearson.pth"; out = "$RUN\reports\test_predictions_best_pearson.csv" }
}

foreach ($p in $predictJobs) {
    if ($SkipTrain -and (Test-Path $p.out)) {
        Write-Host "=== Prediction already exists for $($p.name), skipping: $($p.out) ==="
        continue
    }
    Start-Sleep -Seconds 3
    Write-Host "=== Predicting $($p.name) ($($p.ckpt)) ==="
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PY -u "$ROOT\train.py" predict `
        --data $p.csv `
        --cache_dir $p.cache `
        --mol_dict $MOL_DICT `
        --graph_dict $GRAPH_DICT `
        --protein_embedding_cache $PROT_CACHE `
        --protein_embedding_dim 1280 `
        --ligand_embedding_cache $LIG_CACHE `
        --ligand_embedding_dim 768 `
        --protein_key_map_csv $PROT_MAP `
        --ligand_key_map_csv $LIG_MAP `
        --pocket_only 0 `
        --protein_extra_node_feats 0 `
        --graph_pool_mode mean `
        --modalities full `
        --fusion_mode balanced_residual `
        --dropout 0.1 `
        --batch_size $BatchSize `
        --checkpoint_dir "$RUN\checkpoints" `
        --ckpt_name $p.ckpt `
        --out $p.out 2>&1
    $predExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($predExit -ne 0) { exit $predExit }
}

$evalFiles = @(
    "train=$RUN\reports\train_predictions.csv",
    "val=$RUN\reports\val_predictions.csv",
    "test=$RUN\reports\test_predictions.csv"
)
if (Test-Path "$RUN\reports\test_predictions_best_pearson.csv") {
    $evalFiles += "test_best_pearson=$RUN\reports\test_predictions_best_pearson.csv"
}

& $PY -u "$ROOT\scripts\eval_bindingnet_kdki.py" `
    --files @evalFiles `
    --training_report "$RUN\reports\training_report.json" `
    --baseline_json $BASELINE `
    --out_json "$RUN\reports\breakdown.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
