$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$SEED_DIR = "$ASSETS\splits\seed_20261112"
$IND_CSV = "$ASSETS\independent35\independent35_geometry.csv"
$PROT_CACHE = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560"
$NODE_META = "$ASSETS\protein_graph_node_meta.pkl"
$INIT_CKPT = "$ROOT\checkpoints\bindingnet_ki_kd_pretrain_full\best_val.pth"

function Ensure-GraphCache {
    param(
        [string]$CsvFile,
        [string]$OutDir,
        [int]$PocketOnly,
        [int]$ExtraFeats,
        [string]$NodeMetaPkl
    )
    if (Test-Path "$OutDir\graph_cache_manifest.json") {
        Write-Host "Using existing cache: $OutDir"
        return
    }
    Write-Host "Precomputing $OutDir (pocket_only=$PocketOnly, extra_feats=$ExtraFeats)..."
    $cmdArgs = @(
        "$ROOT\precompute_graphs.py",
        "--csv_file", $CsvFile,
        "--mol_dict", "$ASSETS\herb_assets\herbicide_mol_dict.pkl",
        "--graph_dict", "$ASSETS\pose_graph_dict.pkl",
        "--out_dir", $OutDir,
        "--pocket_only", "$PocketOnly",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--ligand_pose_column", "ligand_pose_sdf",
        "--protein_extra_node_feats", "$ExtraFeats",
        "--num_workers", "8"
    )
    if ($ExtraFeats -gt 0 -and $NodeMetaPkl) {
        $cmdArgs += @("--protein_node_meta_pkl", $NodeMetaPkl)
    }
    & $PY @cmdArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$variants = @(
    @{
        name = "p1b_pocketonly_m05"
        cache_root = "$ASSETS\graph_cache_pocketonly"
        pocket_only = 1
        extra_feats = 0
        pool_mode = "mean"
    },
    @{
        name = "p1b_feat4_attn_8A_m05"
        cache_root = "$ASSETS\graph_cache_feat4_8A"
        pocket_only = 0
        extra_feats = 4
        pool_mode = "pocket_attn"
    },
    @{
        name = "p1b_feat4_attn_pocket_m05"
        cache_root = "$ASSETS\graph_cache_feat4_pocketonly"
        pocket_only = 1
        extra_feats = 4
        pool_mode = "pocket_attn"
    }
)

foreach ($v in $variants) {
    $NAME = $v.name
    $CROOT = $v.cache_root
    $POCK = $v.pocket_only
    $EX = $v.extra_feats
    $POOL = $v.pool_mode

    Ensure-GraphCache "$SEED_DIR\train_geometry.csv" "$CROOT\seed_20261112\train" $POCK $EX $NODE_META
    Ensure-GraphCache "$SEED_DIR\val_geometry.csv"   "$CROOT\seed_20261112\val"   $POCK $EX $NODE_META
    Ensure-GraphCache "$SEED_DIR\test_geometry.csv"  "$CROOT\seed_20261112\test"  $POCK $EX $NODE_META
    Ensure-GraphCache $IND_CSV                        "$CROOT\independent35"       $POCK $EX $NODE_META

    $RUN = "$ROOT\runs\$NAME"
    New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null

    Write-Host "=== Running $NAME (pocket_only=$POCK, extra_feats=$EX, pool=$POOL) ==="
    & $PY "$ROOT\train.py" train `
        --project p1b_ahas_graph `
        --run_name $NAME `
        --train_csv_file "$SEED_DIR\train_geometry.csv" `
        --validation_csv_file "$SEED_DIR\val_geometry.csv" `
        --data "$SEED_DIR\test_geometry.csv" `
        --train_cache "$CROOT\seed_20261112\train" `
        --val_cache "$CROOT\seed_20261112\val" `
        --test_cache "$CROOT\seed_20261112\test" `
        --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
        --graph_dict "$ASSETS\pose_graph_dict.pkl" `
        --protein_embedding_cache $PROT_CACHE `
        --protein_embedding_dim 2560 `
        --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
        --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
        --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
        --ligand_pose_column ligand_pose_sdf `
        --pocket_only $POCK `
        --protein_extra_node_feats $EX `
        --graph_pool_mode $POOL `
        --modalities full `
        --fusion_mode balanced_residual `
        --censored_loss `
        --censored_weight 1.0 `
        --censored_margin 0.5 `
        --checkpoint_dir "$RUN\checkpoints" `
        --init_checkpoint $INIT_CKPT `
        --epochs 120 `
        --batch_size 64 `
        --grad_accum 1 `
        --lr_graph 1e-4 `
        --lr_proj 5e-4 `
        --lr_head 5e-4 `
        --weight_decay 1e-5 `
        --grad_clip 5.0 `
        --freeze_graph_epochs 0 `
        --lr_scheduler cosine `
        --warmup_epochs 5 `
        --min_lr_ratio 0.05 `
        --early_stop_patience 20 `
        --early_stop_monitor val `
        --best_metric val_rmse `
        --init_head_bias exact_mean `
        --seed 20261112 `
        --out "$RUN\reports\test_predictions.csv" `
        --metrics_out "$RUN\reports\training_report.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    foreach ($p in @(
        @{ csv = "$SEED_DIR\val_geometry.csv"; cache = "$CROOT\seed_20261112\val"; out = "$RUN\reports\val_predictions.csv" },
        @{ csv = $IND_CSV; cache = "$CROOT\independent35"; out = "$RUN\reports\independent35_predictions.csv" }
    )) {
        & $PY "$ROOT\train.py" predict `
            --data $p.csv `
            --cache_dir $p.cache `
            --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
            --graph_dict "$ASSETS\pose_graph_dict.pkl" `
            --protein_embedding_cache $PROT_CACHE `
            --protein_embedding_dim 2560 `
            --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
            --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
            --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
            --ligand_pose_column ligand_pose_sdf `
            --pocket_only $POCK `
            --protein_extra_node_feats $EX `
            --graph_pool_mode $POOL `
            --modalities full `
            --fusion_mode balanced_residual `
            --batch_size 64 `
            --checkpoint_dir "$RUN\checkpoints" `
            --out $p.out
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

Write-Host "=== TEST BREAKDOWN ==="
& $PY "$ROOT\scripts\eval_ahas_breakdown.py" --train_csv "$SEED_DIR\train_geometry.csv" --files `
    p1a_m05="$ROOT\runs\p1a_m05_delta2560\reports\test_predictions.csv" `
    p1b_pocket="$ROOT\runs\p1b_pocketonly_m05\reports\test_predictions.csv" `
    p1b_f4attn8A="$ROOT\runs\p1b_feat4_attn_8A_m05\reports\test_predictions.csv" `
    p1b_f4attnPock="$ROOT\runs\p1b_feat4_attn_pocket_m05\reports\test_predictions.csv"

Write-Host "=== IND35 BREAKDOWN ==="
& $PY "$ROOT\scripts\eval_ahas_breakdown.py" --train_csv "$SEED_DIR\train_geometry.csv" --files `
    p1a_m05="$ROOT\runs\p1a_m05_delta2560\reports\independent35_predictions.csv" `
    p1b_pocket="$ROOT\runs\p1b_pocketonly_m05\reports\independent35_predictions.csv" `
    p1b_f4attn8A="$ROOT\runs\p1b_feat4_attn_8A_m05\reports\independent35_predictions.csv" `
    p1b_f4attnPock="$ROOT\runs\p1b_feat4_attn_pocket_m05\reports\independent35_predictions.csv"
