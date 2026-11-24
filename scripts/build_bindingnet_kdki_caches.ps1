param(
    [int]$NumWorkers = 4
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "d:\ml\gecbind_v2"

$PY = "D:\anaconda3\envs\pytorch290\python.exe"
$ROOT = "d:\ml\gecbind_v2"
$DATA_ROOT = "D:\ml\gecbind\data"
$MOL_DICT = "D:\ml\gecbind\bindingnet\mol_dict"
$GRAPH_DICT = "D:\ml\gecbind\bindingnet\kd_ki_graph_dict"
$CACHE_ROOT = "$ROOT\assets\bindingnet_kdki\graph_cache"

$splits = @(
    @{ name = "val";   csv = "$DATA_ROOT\BindingNetv2-Kd-Ki_val_pocket_seq.csv";   expected = 18919 },
    @{ name = "test";  csv = "$DATA_ROOT\BindingNetv2-Kd-Ki_test_pocket_seq.csv";  expected = 18937 },
    @{ name = "train"; csv = "$DATA_ROOT\BindingNetv2-Kd-Ki_train_pocket_seq.csv"; expected = 155354 }
)

foreach ($sp in $splits) {
    $outDir = "$CACHE_ROOT\$($sp.name)"
    $manifest = "$outDir\graph_cache_manifest.json"
    if (Test-Path $manifest) {
        $nCached = & $PY -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('n_samples'))" $manifest
        if ([int]$nCached -eq $sp.expected) {
            Write-Host "[$($sp.name)] valid cache already exists (n_samples=$nCached), skipping."
            continue
        }
        throw "[$($sp.name)] existing manifest has n_samples=$nCached != expected $($sp.expected) in $outDir"
    }

    Write-Host "=== Building 66D graph cache for $($sp.name) (expected=$($sp.expected), workers=$NumWorkers) ==="
    & $PY -u "$ROOT\precompute_graphs.py" `
        --csv_file $sp.csv `
        --mol_dict $MOL_DICT `
        --graph_dict $GRAPH_DICT `
        --out_dir $outDir `
        --pocket_only 0 `
        --max_distance 20 `
        --n_distance_bins 20 `
        --num_workers $NumWorkers
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "All BindingNetv2-Kd-Ki graph caches built and verified."
