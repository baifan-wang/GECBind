#!/usr/bin/env python
"""Precompute 66d graph caches for all 5 Track B seeds (train/val/test)."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = r"D:\anaconda3\envs\pytorch290\python.exe"
ASSETS = ROOT / "assets" / "ic50_10328"
AHAS_HERB = ROOT / "assets" / "ahas_2448" / "herb_assets"
MOL_DICT = AHAS_HERB / "herbicide_mol_dict.pkl"
GRAPH_DICT = ASSETS / "herbicide_graph_dict_reference_augmented.pkl"
SEEDS = [20261112, 20261113, 20261114, 20261115, 20261116]


def ensure_cache(csv_path: Path, out_dir: Path) -> None:
    if (out_dir / "graph_cache_manifest.json").is_file():
        print(f"[skip] {out_dir}", flush=True)
        return
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
    cmd = [
        PY, str(ROOT / "precompute_graphs.py"),
        "--csv_file", str(csv_path),
        "--mol_dict", str(MOL_DICT),
        "--graph_dict", str(GRAPH_DICT),
        "--out_dir", str(out_dir),
        "--pocket_only", "0",
        "--max_distance", "20",
        "--n_distance_bins", "20",
        "--num_workers", "8",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"precompute failed for {csv_path}")


def main() -> None:
    t0 = time.time()
    for s in SEEDS:
        sdir = ASSETS / "splits_5seed" / f"seed_{s}"
        cdir = ASSETS / "graph_cache_5seed" / f"seed_{s}"
        for split in ("train", "val", "test"):
            ensure_cache(sdir / f"{split}.csv", cdir / split)
    print(f"All Track B graph caches ready in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
