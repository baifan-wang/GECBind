$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$SEED_DIR = "$ASSETS\splits\seed_20261112"
$CACHE_DIR = "$ASSETS\graph_cache_geometry\seed_20261112"
$IND_CSV = "$ASSETS\independent35\independent35_geometry.csv"
$IND_CACHE = "$ASSETS\graph_cache_geometry\independent35"
$INIT_CKPT = "$ROOT\checkpoints\bindingnet_ki_kd_pretrain_full\best_val.pth"

$configs = @(
    @{
        name = "p0b_v2_fullseq"
        prot_cache = "$ASSETS\embedding_cache\proteins_fullseq_baseline"
        prot_dim = 1280
    },
    @{
        name = "p0b_v2_pocket1280"
        prot_cache = "$ASSETS\embedding_cache\proteins_pocket_pool_1280"
        prot_dim = 1280
    },
    @{
        name = "p0b_v2_delta2560"
        prot_cache = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560"
        prot_dim = 2560
    }
)

foreach ($cfg in $configs) {
    $NAME = $cfg.name
    $PROT_CACHE = $cfg.prot_cache
    $PROT_DIM = $cfg.prot_dim
    $RUN = "$ROOT\runs\$NAME"

    Write-Host "=== Running $NAME (prot_dim=$PROT_DIM, cache=$PROT_CACHE) ==="
    New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null

    & $PY "$ROOT\train.py" train `
        --project p0b_ahas_ablation `
        --run_name $NAME `
        --train_csv_file "$SEED_DIR\train_geometry.csv" `
        --validation_csv_file "$SEED_DIR\val_geometry.csv" `
        --data "$SEED_DIR\test_geometry.csv" `
        --train_cache "$CACHE_DIR\train" `
        --val_cache "$CACHE_DIR\val" `
        --test_cache "$CACHE_DIR\test" `
        --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
        --graph_dict "$ASSETS\pose_graph_dict.pkl" `
        --protein_embedding_cache $PROT_CACHE `
        --protein_embedding_dim $PROT_DIM `
        --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
        --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
        --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
        --ligand_pose_column ligand_pose_sdf `
        --modalities full `
        --fusion_mode balanced_residual `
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
        --init_head_bias train_mean `
        --seed 20261112 `
        --out "$RUN\reports\test_predictions.csv" `
        --metrics_out "$RUN\reports\training_report.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    foreach ($p in @(
        @{ csv = "$SEED_DIR\val_geometry.csv"; cache = "$CACHE_DIR\val"; out = "$RUN\reports\val_predictions.csv" },
        @{ csv = $IND_CSV; cache = $IND_CACHE; out = "$RUN\reports\independent35_predictions.csv" }
    )) {
        & $PY "$ROOT\train.py" predict `
            --data $p.csv `
            --cache_dir $p.cache `
            --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
            --graph_dict "$ASSETS\pose_graph_dict.pkl" `
            --protein_embedding_cache $PROT_CACHE `
            --protein_embedding_dim $PROT_DIM `
            --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
            --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
            --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
            --ligand_pose_column ligand_pose_sdf `
            --modalities full `
            --fusion_mode balanced_residual `
            --batch_size 64 `
            --checkpoint_dir "$RUN\checkpoints" `
            --out $p.out
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    & $PY "$ROOT\scripts\eval_ahas_breakdown.py" `
        --train_csv "$SEED_DIR\train_geometry.csv" `
        --files "val=$RUN\reports\val_predictions.csv" "test=$RUN\reports\test_predictions.csv" "ind35=$RUN\reports\independent35_predictions.csv" `
        --out_json "$RUN\reports\breakdown_summary.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== All 3 P0-B ablations completed ==="
