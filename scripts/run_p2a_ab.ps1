$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$ASSETS = "$ROOT\assets\ahas_2448"
$CLEAN_SEED = "$ASSETS\splits_cleaned\seed_20261112"
$ORIG_SEED = "$ASSETS\splits\seed_20261112"
$IND_CSV = "$ASSETS\independent35\independent35_geometry.csv"
$PROT_CACHE = "$ASSETS\embedding_cache\proteins_pocket_delta20_2560"
$INIT_CKPT = "$ROOT\checkpoints\bindingnet_ki_kd_pretrain_full\best_val.pth"

# Precompute cleaned train graph caches (66-dim and 70-dim) for seed_20261112
& $PY "$ROOT\precompute_graphs.py" `
    --csv_file "$CLEAN_SEED\train_geometry.csv" `
    --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
    --graph_dict "$ASSETS\pose_graph_dict_cleaned.pkl" `
    --out_dir "$ASSETS\graph_cache_geometry_cleaned\seed_20261112\train" `
    --pocket_only 0 `
    --max_distance 20 `
    --n_distance_bins 20 `
    --ligand_pose_column ligand_pose_sdf `
    --num_workers 8
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PY "$ROOT\precompute_graphs.py" `
    --csv_file "$CLEAN_SEED\train_geometry.csv" `
    --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
    --graph_dict "$ASSETS\pose_graph_dict_cleaned.pkl" `
    --out_dir "$ASSETS\graph_cache_feat4_8A_cleaned\seed_20261112\train" `
    --pocket_only 0 `
    --max_distance 20 `
    --n_distance_bins 20 `
    --ligand_pose_column ligand_pose_sdf `
    --protein_extra_node_feats 4 `
    --protein_node_meta_pkl "$ASSETS\protein_graph_node_meta_cleaned.pkl" `
    --num_workers 8
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$runs = @(
    @{
        name = "p2a_p1a_m05_clean"
        train_cache = "$ASSETS\graph_cache_geometry_cleaned\seed_20261112\train"
        cache_root = "$ASSETS\graph_cache_geometry"
        extra_feats = 0
        margin = "0.5"
    },
    @{
        name = "p2a_p1b_feat4_m0_clean"
        train_cache = "$ASSETS\graph_cache_feat4_8A_cleaned\seed_20261112\train"
        cache_root = "$ASSETS\graph_cache_feat4_8A"
        extra_feats = 4
        margin = "0.0"
    }
)

foreach ($r in $runs) {
    $NAME = $r.name
    $CROOT = $r.cache_root
    $EX = $r.extra_feats
    $MARGIN = $r.margin
    $RUN = "$ROOT\runs\$NAME"
    New-Item -ItemType Directory -Path "$RUN\checkpoints","$RUN\reports" -Force | Out-Null

    Write-Host "=== Running $NAME (extra=$EX, margin=$MARGIN, cleaned_train=1) ==="
    & $PY "$ROOT\train.py" train `
        --project p2a_ahas_clean_ab `
        --run_name $NAME `
        --train_csv_file "$CLEAN_SEED\train_geometry.csv" `
        --validation_csv_file "$CLEAN_SEED\val_geometry.csv" `
        --data "$CLEAN_SEED\test_geometry.csv" `
        --train_cache $r.train_cache `
        --val_cache "$CROOT\seed_20261112\val" `
        --test_cache "$CROOT\seed_20261112\test" `
        --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
        --graph_dict "$ASSETS\pose_graph_dict_cleaned.pkl" `
        --protein_embedding_cache $PROT_CACHE `
        --protein_embedding_dim 2560 `
        --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
        --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
        --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
        --ligand_pose_column ligand_pose_sdf `
        --pocket_only 0 `
        --protein_extra_node_feats $EX `
        --graph_pool_mode mean `
        --modalities full `
        --fusion_mode balanced_residual `
        --censored_loss `
        --censored_weight 1.0 `
        --censored_margin $MARGIN `
        --checkpoint_dir "$RUN\checkpoints" `
        --init_checkpoint $INIT_CKPT `
        --epochs 120 `
        --batch_size 64 `
        --grad_accum 1 `
        --lr_graph 1e-4 `
        --lr_proj 5e-4 `
        --lr_head 5e-4 `
        --weight_decay 1e-5 `
        --dropout 0.1 `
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
        @{ csv = "$CLEAN_SEED\val_geometry.csv"; cache = "$CROOT\seed_20261112\val"; out = "$RUN\reports\val_predictions.csv" },
        @{ csv = $IND_CSV; cache = "$CROOT\independent35"; out = "$RUN\reports\independent35_predictions.csv" }
    )) {
        & $PY "$ROOT\train.py" predict `
            --data $p.csv `
            --cache_dir $p.cache `
            --mol_dict "$ASSETS\herb_assets\herbicide_mol_dict.pkl" `
            --graph_dict "$ASSETS\pose_graph_dict_cleaned.pkl" `
            --protein_embedding_cache $PROT_CACHE `
            --protein_embedding_dim 2560 `
            --ligand_embedding_cache "$ASSETS\embedding_cache\ligands" `
            --protein_key_map_csv "$ASSETS\herb_assets\protein_key_map.csv" `
            --ligand_key_map_csv "$ASSETS\herb_assets\ligand_key_map.csv" `
            --ligand_pose_column ligand_pose_sdf `
            --pocket_only 0 `
            --protein_extra_node_feats $EX `
            --graph_pool_mode mean `
            --modalities full `
            --fusion_mode balanced_residual `
            --dropout 0.1 `
            --batch_size 64 `
            --checkpoint_dir "$RUN\checkpoints" `
            --out $p.out
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    & $PY "$ROOT\scripts\eval_ahas_breakdown.py" `
        --train_csv "$CLEAN_SEED\train_geometry.csv" `
        --files "val=$RUN\reports\val_predictions.csv" "test=$RUN\reports\test_predictions.csv" "ind35=$RUN\reports\independent35_predictions.csv" `
        --out_json "$RUN\reports\breakdown.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== P2a cleaned A/B runs completed ==="
