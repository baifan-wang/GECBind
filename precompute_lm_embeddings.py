#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
precompute_lm_embeddings.py

Offline ESM-2 / ChemBERTa-2 embedding cache builder (plan section 7).

Shared infrastructure in this file: stable hashing, sequence/SMILES
normalization, deterministic key ordering, shard I/O, resume support,
manifest/index validation, and coverage/verification helpers.

Mode-specific implementations live in two clearly delimited regions:
  - L01 (ESM):      run_esm / compute_esm_embedding / esm_tests
  - L02 (ChemBERTa): run_chemberta / compute_chemberta_embedding / chemberta_tests

Usage:
  python precompute_lm_embeddings.py --lm esm       --out_dir CACHE --limit 0
  python precompute_lm_embeddings.py --lm chemberta --out_dir CACHE --limit 0

Rules (do not violate):
  * never write to data/, the local model dirs, or existing graph caches;
  * cache keys are stable content hashes of normalized inputs;
  * no silent truncation of sequences or SMILES;
  * no silent sample dropping, no zero-fill, no strict=False;
  * existing caches with different rules/model revision are refused, not
    overwritten (pass a new --out_dir instead).
"""

from __future__ import annotations

import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from rdkit import Chem


SCRIPT_VERSION = "lm_embedding"
SHARD_SCHEMA_VERSION = "shard"
INDEX_SCHEMA_VERSION = "index"
MANIFEST_SCHEMA_VERSION = "lm_cache_manifest"

WORKSPACE = "/mnt/d/ml/gecbind"
ESM_MODEL_DIR = os.path.join(WORKSPACE, "esm2_t33_650M_UR50D")
CHEMBERTA_MODEL_DIR = os.path.join(WORKSPACE, "ChemBERTa-100M-MLM")
MANIFESTS_DIR = os.path.join(WORKSPACE, "artifacts", "manifests")

MAPPING_FILES = {
    "train": os.path.join(MANIFESTS_DIR, "d01_mapping_train.csv"),
    "val": os.path.join(MANIFESTS_DIR, "d01_mapping_val.csv"),
    "test": os.path.join(MANIFESTS_DIR, "d01_mapping_test.csv"),
}
ROWS_FILES = {
    "train": os.path.join(MANIFESTS_DIR, "d01_rows_train.csv"),
    "val": os.path.join(MANIFESTS_DIR, "d01_rows_val.csv"),
    "test": os.path.join(MANIFESTS_DIR, "d01_rows_test.csv"),
}
LIGAND_CANONICAL_FILE = os.path.join(MANIFESTS_DIR, "d01_ligand_canonical.csv")


# --------------------------------------------------------------------------
# Stable hashing and normalization (shared, frozen rules)
# --------------------------------------------------------------------------

def stable_sha256(text: str) -> str:
    """Stable content hash for a normalized string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_sequence(seq: str) -> str:
    """Protein sequence normalization rule (frozen with D01):
    strip surrounding whitespace; keep letters as-is (D01 verified clean,
    uppercase, no stops).  Never lowercases or rewrites residues."""
    if not isinstance(seq, str):
        raise TypeError(f"sequence is not str: {type(seq)}")
    out = seq.strip()
    if not out:
        raise ValueError("empty sequence")
    return out


def canonical_smiles(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    """RDKit canonical isomeric SMILES (frozen with D01: salts kept,
    stereochemistry kept). Returns (canonical, error)."""
    if not isinstance(smiles, str):
        return None, f"not str: {type(smiles)}"
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, f"RDKit parse failed: {smiles!r}"
    try:
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception as exc:  # noqa: BLE001 - record, never crash a batch
        return None, f"MolToSmiles failed: {exc!r}"
    if not canon:
        return None, "empty canonical SMILES"
    return canon, None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash_of_keys(keys: List[str]) -> str:
    """Hash of the deterministic, sorted key list (input content hash)."""
    h = hashlib.sha256()
    for k in sorted(keys):
        h.update(k.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    """Minimal CSV reader returning rows of strings (avoids pandas churn)."""
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        header = [c.strip() for c in next(fh).rstrip("\n").split(",")]
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            # Split respecting simple quoting used by D01 CSVs.
            fields: List[str] = []
            cur = []
            in_q = False
            for ch in line:
                if ch == '"':
                    in_q = not in_q
                    cur.append(ch)
                elif ch == "," and not in_q:
                    fields.append("".join(cur).strip().strip('"'))
                    cur = []
                else:
                    cur.append(ch)
            fields.append("".join(cur).strip().strip('"'))
            if len(fields) != len(header):
                raise ValueError(
                    f"CSV row has {len(fields)} fields, expected {len(header)}: {path}")
            rows.append(dict(zip(header, fields)))
    return rows


# --------------------------------------------------------------------------
# Shard / index / manifest I/O (shared)
# --------------------------------------------------------------------------

def save_shard(path: str, keys: List[str], embeddings: "torch.Tensor",
               dtype: str) -> Dict[str, object]:
    import torch
    keys_copy = list(keys)
    emb = embeddings.detach().cpu().to(torch.float16 if dtype == "float16"
                                       else torch.float32)
    payload = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "keys": keys_copy,
        "embeddings": emb.contiguous(),
        "dtype": dtype,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return {"file": os.path.basename(path), "n": len(keys_copy)}


def load_shard(path: str) -> Tuple[List[str], "torch.Tensor"]:
    import torch
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing shard: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != SHARD_SCHEMA_VERSION:
        raise ValueError(f"shard schema mismatch: {path}")
    keys = payload["keys"]
    emb = payload["embeddings"]
    if len(keys) != emb.shape[0]:
        raise ValueError(f"shard key/embedding count mismatch: {path}")
    if emb.ndim != 2:
        raise ValueError(f"shard embedding must be 2D: {path}")
    if not bool(torch.isfinite(emb).all()):
        raise ValueError(f"shard contains non-finite values: {path}")
    return keys, emb


def build_index(index_path: str, shards: List[Dict[str, object]]) -> Dict[str, object]:
    index = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "shards": shards,
        "total_keys": sum(int(s["n"]) for s in shards),
    }
    tmp = index_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1, sort_keys=True)
    os.replace(tmp, index_path)
    return index


def load_index(index_path: str) -> Optional[Dict[str, object]]:
    if not os.path.exists(index_path):
        return None
    with open(index_path, "r", encoding="utf-8") as fh:
        index = json.load(fh)
    if index.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(f"index schema mismatch: {index_path}")
    return index


def done_keys_from_index(index: Optional[Dict[str, object]]) -> set:
    keys: set = set()
    if not index:
        return keys
    for shard in index["shards"]:
        keys.update(shard["keys"])
    return keys


def key_to_shard_map(index: Optional[Dict[str, object]]) -> Dict[str, Tuple[str, int]]:
    out: Dict[str, Tuple[str, int]] = {}
    if not index:
        return out
    for shard in index["shards"]:
        for row, key in enumerate(shard["keys"]):
            out[key] = (shard["file"], row)
    return out


# --------------------------------------------------------------------------
# Manifest validation (shared)
# --------------------------------------------------------------------------

RULE_KEYS = (
    "lm", "model_name", "model_revision", "tokenizer_revision",
    "pooling", "exclude_bos_eos", "max_length", "long_input_strategy",
    "cache_dtype", "sequence_normalization", "smiles_normalization",
    "input_content_hash", "script_version",
)


def validate_manifest_rules(manifest: Optional[Dict[str, object]],
                            rules: Dict[str, object]) -> None:
    """Refuse to reuse a cache whose frozen rules differ."""
    if manifest is None:
        return
    for key in RULE_KEYS:
        if key not in rules:
            continue
        got = manifest.get(key)
        want = rules[key]
        if got != want:
            raise ValueError(
                f"cache rule mismatch for '{key}': cache={got!r} want={want!r}; "
                "refusing to reuse. Use a new --out_dir.")


def save_manifest(cache_dir: str, kind: str, manifest: Dict[str, object]) -> str:
    path = os.path.join(cache_dir, kind, "manifest.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return path


def load_manifest(cache_dir: str, kind: str) -> Optional[Dict[str, object]]:
    path = os.path.join(cache_dir, kind, "manifest.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"manifest schema mismatch: {path}")
    return manifest


# --------------------------------------------------------------------------
# Coverage helpers (shared)
# --------------------------------------------------------------------------

def report_coverage(name: str, expected: List[str], index_keys: set) -> Dict[str, object]:
    missing = sorted(set(expected) - index_keys)
    return {
        "scope": name,
        "n_expected": len(expected),
        "n_unique_expected": len(set(expected)),
        "n_covered": len(set(expected) & index_keys),
        "n_missing": len(missing),
        "missing_keys": missing[:50],
        "coverage": (len(set(expected) & index_keys) / len(set(expected)))
        if expected else 1.0,
    }


def load_expected_esm_keys(splits: List[str]) -> Dict[str, List[str]]:
    """Per-split expected ESM keys: every full_sequence_sha256 referenced by
    pocket rows (d01_rows_*), so row-level lookup is guaranteed later."""
    expected: Dict[str, List[str]] = {}
    for split in splits:
        keys = [r["full_sequence_sha256"] for r in read_csv_rows(ROWS_FILES[split])]
        expected[split] = keys
    return expected


def load_expected_chemberta_keys(splits: List[str]) -> Dict[str, List[str]]:
    """Per-split expected ChemBERTa keys: canonical SMILES sha of every
    pocket-row ligand (pocket CSV Ligand -> d01_ligand_canonical.csv)."""
    lig_canon = {}
    for r in read_csv_rows(LIGAND_CANONICAL_FILE):
        lig_canon[r["Ligand"]] = r["canonical_smiles"]
    expected: Dict[str, List[str]] = {}
    pocket_dir = os.path.join(WORKSPACE, "data")
    pocket_files = {
        "train": os.path.join(pocket_dir, "BindingNetv2-Kd-Ki_train_pocket_seq.csv"),
        "val": os.path.join(pocket_dir, "BindingNetv2-Kd-Ki_val_pocket_seq.csv"),
        "test": os.path.join(pocket_dir, "BindingNetv2-Kd-Ki_test_pocket_seq.csv"),
    }
    for split in splits:
        keys = []
        for r in read_csv_rows(pocket_files[split]):
            ligand = r["Ligand"].strip()
            canon = lig_canon.get(ligand)
            if canon is None:
                raise KeyError(f"ligand {ligand!r} missing from d01_ligand_canonical.csv")
            keys.append(stable_sha256(canon))
        expected[split] = keys
    return expected


def verify_cached_samples(cache_dir: str, kind: str, keys: List[str],
                          compute_embedding, max_abs_diff: float,
                          limit: int = 20, seed: int = 0) -> Dict[str, object]:
    """Recompute embeddings for sampled keys and compare with cache.
    `compute_embedding(key)` must return a 1-D float32 tensor."""
    import random
    import torch
    key_map = key_to_shard_map(load_index(os.path.join(cache_dir, kind, "index.json")))
    sampled = sorted(set(keys) & set(key_map))
    rng = random.Random(seed)
    rng.shuffle(sampled)
    sampled = sampled[:limit]
    results = []
    max_diff = 0.0
    for key in sampled:
        shard_file, row = key_map[key]
        _, emb = load_shard(os.path.join(cache_dir, kind, shard_file))
        cached = emb[row].to(torch.float32)
        recomputed = compute_embedding(key).to(torch.float32).cpu()
        diff = float((cached - recomputed).abs().max())
        max_diff = max(max_diff, diff)
        results.append({"key": key, "max_abs_diff": diff,
                        "ok": diff <= max_abs_diff})
    return {
        "n_sampled": len(results),
        "max_abs_diff": max_diff,
        "tolerance": max_abs_diff,
        "all_within_tolerance": all(r["ok"] for r in results),
        "results": results,
    }


# ==========================================================================
# BEGIN L01 (ESM) IMPLEMENTATION REGION
# ==========================================================================

ESM_MAX_RESIDUES = 1022  # max_position_embeddings 1026 minus <cls>/<eos>


def esm_window_starts(L: int, W: int, OV: int) -> List[int]:
    """Sliding-window starts covering residues [0, L) with overlap OV.
    Step is W - OV; the final window is pinned to the tail so the whole
    sequence is covered.  Overlapped residues are averaged downstream."""
    if W <= 0:
        raise ValueError(f"window_size must be positive: {W}")
    if OV < 0 or OV >= W:
        raise ValueError(f"overlap must be in [0, window_size): {OV}")
    if L <= W:
        return [0]
    step = W - OV
    starts = [0]
    s = step
    while s + W <= L:
        starts.append(s)
        s += step
    if starts[-1] + W < L:
        starts.append(L - W)
    return starts


def _esm_batch_reps(model, tokenizer, seqs: List[str], device: str,
                    padding: bool) -> List["torch.Tensor"]:
    """Forward a batch of sequences; return per-sequence residue reps
    (L_i, D) in float32 with special tokens removed.  With padding=True the
    attention mask is used, so padded-batch results equal single forwards."""
    import torch
    enc = tokenizer(seqs, add_special_tokens=True, padding=padding,
                    return_tensors="pt").to(device)
    out = model(**enc).last_hidden_state  # (B, T, D)
    reps = []
    for i in range(out.shape[0]):
        valid = enc["attention_mask"][i].bool()
        reps.append(out[i][valid][1:-1].float())  # drop <cls> and <eos>
    return reps


def _esm_windowed_rep(model, tokenizer, seq: str, starts: List[int],
                      W: int, device: str) -> "torch.Tensor":
    """Stitch per-window residue reps into a full-length rep (L, D) float32,
    averaging overlaps."""
    import torch
    D = model.config.hidden_size
    L = len(seq)
    sums = torch.zeros(L, D, dtype=torch.float32, device=device)
    counts = torch.zeros(L, dtype=torch.float32, device=device)
    for s in starts:
        rep = _esm_batch_reps(model, tokenizer, [seq[s:s + W]], device,
                              padding=False)[0]
        n = rep.shape[0]
        sums[s:s + n] += rep
        counts[s:s + n] += 1.0
    return sums / counts.clamp(min=1.0).unsqueeze(1)


def run_esm(args: argparse.Namespace) -> Dict[str, object]:
    import glob
    import json
    import torch
    from transformers import AutoTokenizer, EsmModel

    # ---- 1. Load D01 mapping inputs and verify content hashes ----------
    seq_by_key: Dict[str, str] = {}
    split_seqs: Dict[str, Dict[str, str]] = {}
    for split in args.splits:
        split_map: Dict[str, str] = {}
        for r in read_csv_rows(MAPPING_FILES[split]):
            seq = normalize_sequence(r["full_sequence"])
            key = r["full_sequence_sha256"]
            if stable_sha256(seq) != key:
                raise ValueError(
                    f"d01 mapping hash mismatch for {r['UniProt']} "
                    f"(row sha {key}, recomputed {stable_sha256(seq)})")
            if key in split_map and split_map[key] != seq:
                raise ValueError(f"same key maps to different sequences: {key}")
            split_map[key] = seq
        split_seqs[split] = split_map
        for k, s in split_map.items():
            seq_by_key.setdefault(k, s)

    all_keys = sorted(seq_by_key)
    selected = all_keys if args.limit <= 0 else all_keys[:args.limit]
    expected = load_expected_esm_keys(args.splits)

    cache_dir = os.path.join(args.out_dir, "proteins")
    os.makedirs(cache_dir, exist_ok=True)

    # ---- 2. Frozen rules; refuse mismatched existing caches ------------
    model_revision = sha256_file(os.path.join(ESM_MODEL_DIR, "model.safetensors"))
    tokenizer_revision = "|".join(
        sha256_file(os.path.join(ESM_MODEL_DIR, f))
        for f in ("vocab.txt", "special_tokens_map.json", "tokenizer_config.json"))
    rules = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "lm": "esm",
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "pooling": "mean_pool_residues_no_specials",
        "exclude_bos_eos": True,
        "max_length": ESM_MAX_RESIDUES,
        "long_input_strategy": f"overlap_window_avg(W={args.window_size},OV={args.overlap})",
        "window_size": args.window_size,
        "overlap": args.overlap,
        "cache_dtype": args.cache_dtype,
        "sequence_normalization": "strip_keep_upper_no_rewrite",
        "smiles_normalization": "n/a",
        "input_content_hash": content_hash_of_keys(selected),
        "script_version": SCRIPT_VERSION,
    }
    manifest = load_manifest(args.out_dir, "proteins")
    validate_manifest_rules(manifest, rules)
    index = load_index(os.path.join(cache_dir, "index.json"))
    done = done_keys_from_index(index)
    if index:
        for shard in index["shards"]:
            shard_path = os.path.join(cache_dir, shard["file"])
            load_shard(shard_path)  # validates schema, counts, finiteness
    pending = [k for k in selected if k not in done]

    report: Dict[str, object] = {
        "task": "L01",
        "status": "pending",
        "script_version": SCRIPT_VERSION,
        "model_name": "esm2_t33_650M_UR50D",
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "n_unique_global": len(seq_by_key),
        "n_selected": len(selected),
        "n_done": len(done & set(selected)),
        "n_pending": len(pending),
        "limit": args.limit,
    }

    # ---- 3. Load model once (only if work or verification remains) -----
    model = None
    tokenizer = None
    if pending or args.verify > 0:
        tokenizer = AutoTokenizer.from_pretrained(ESM_MODEL_DIR)
        model = EsmModel.from_pretrained(ESM_MODEL_DIR).to(args.device)
        if args.infer_dtype == "bf16":
            model = model.to(torch.bfloat16)
        elif args.infer_dtype == "fp16":
            model = model.to(torch.float16)
        model.eval()

    # ---- 4. Compute pending embeddings (resumable) ---------------------
    shard_size = args.max_shard_keys if args.max_shard_keys > 0 else 128
    max_batch_tokens = 8192
    max_batch_size = 16
    keys_buf: List[str] = []
    emb_buf: List[torch.Tensor] = []
    stats: Dict[str, Dict[str, object]] = {}
    next_shard = len(glob.glob(os.path.join(cache_dir, "shard_*.pt")))

    def flush() -> None:
        nonlocal next_shard
        if not keys_buf:
            return
        shard_path = os.path.join(
            cache_dir, f"shard_{next_shard:05d}.pt")
        save_shard(shard_path, keys_buf, torch.stack(emb_buf), args.cache_dtype)
        next_shard += 1
        keys_buf.clear()
        emb_buf.clear()

    if pending:
        short = sorted((k for k in pending if len(seq_by_key[k]) <= ESM_MAX_RESIDUES),
                       key=lambda k: len(seq_by_key[k]))
        long = [k for k in pending if len(seq_by_key[k]) > ESM_MAX_RESIDUES]
        batches: List[List[str]] = []
        cur, cur_tok = [], 0
        for k in short:
            n = len(seq_by_key[k])
            if cur and (cur_tok + n > max_batch_tokens or len(cur) >= max_batch_size):
                batches.append(cur)
                cur, cur_tok = [], 0
            cur.append(k)
            cur_tok += n
        if cur:
            batches.append(cur)
        for k in long:
            batches.append([k])

        with torch.no_grad():
            for batch in batches:
                seqs = [seq_by_key[k] for k in batch]
                if len(batch) == 1 and len(seqs[0]) > ESM_MAX_RESIDUES:
                    seq = seqs[0]
                    starts = esm_window_starts(len(seq), args.window_size,
                                               args.overlap)
                    rep = _esm_windowed_rep(model, tokenizer, seq, starts,
                                            args.window_size, args.device)
                    stats[batch[0]] = {
                        "seq_len": len(seq),
                        "n_windows": len(starts),
                        "windowed": True,
                    }
                    emb = rep.mean(dim=0)
                else:
                    reps = _esm_batch_reps(model, tokenizer, seqs, args.device,
                                           padding=True)
                    for k, rep in zip(batch, reps):
                        stats[k] = {
                            "seq_len": int(rep.shape[0]),
                            "n_windows": 1,
                            "windowed": False,
                        }
                        emb = rep.mean(dim=0)
                        keys_buf.append(k)
                        emb_buf.append(
                            emb.to(torch.float16 if args.cache_dtype == "float16"
                                   else torch.float32).cpu())
                    if len(keys_buf) >= shard_size:
                        flush()
                    continue
                keys_buf.append(batch[0])
                emb_buf.append(
                    emb.to(torch.float16 if args.cache_dtype == "float16"
                           else torch.float32).cpu())
                if len(keys_buf) >= shard_size:
                    flush()
        flush()

    # ---- 5. Rebuild index from all shard files and validate ------------
    shard_files = sorted(glob.glob(os.path.join(cache_dir, "shard_*.pt")))
    shards: List[Dict[str, object]] = []
    index_keys: set = set()
    for f in shard_files:
        keys, emb = load_shard(f)
        index_keys.update(keys)
        h = hashlib.sha256()
        h.update(json.dumps(keys, sort_keys=True).encode("utf-8"))
        h.update(emb.numpy().tobytes())
        shards.append({"file": os.path.basename(f), "n": len(keys),
                       "keys": keys, "sha256": h.hexdigest()})
    build_index(os.path.join(cache_dir, "index.json"), shards)

    # ---- 6. Key stats (cheap; rebuilt from inputs for full index) ------
    full_stats: Dict[str, Dict[str, object]] = {}
    for k in sorted(index_keys):
        seq = seq_by_key[k]
        if len(seq) > ESM_MAX_RESIDUES:
            starts = esm_window_starts(len(seq), args.window_size, args.overlap)
            full_stats[k] = {"seq_len": len(seq), "n_windows": len(starts),
                             "windowed": True}
        else:
            full_stats[k] = {"seq_len": len(seq), "n_windows": 1,
                             "windowed": False}
    with open(os.path.join(cache_dir, "key_stats.json"), "w",
              encoding="utf-8") as fh:
        json.dump(full_stats, fh, indent=1, sort_keys=True)

    # ---- 7. Coverage report (per split, from d01_rows) -----------------
    coverage = {}
    for split in args.splits:
        cov = report_coverage(split, expected[split], index_keys)
        coverage[split] = cov

    # ---- 8. Failed records (expect none; never silently dropped) -------
    failed_path = os.path.join(cache_dir, "failed_records.csv")
    with open(failed_path, "w", encoding="utf-8") as fh:
        fh.write("key,reason\n")

    # ---- 9. Manifest ----------------------------------------------------
    windowed_keys = [k for k, s in full_stats.items() if s["windowed"]]
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **rules,
        "model_config_sha256": sha256_file(
            os.path.join(ESM_MODEL_DIR, "config.json")),
        "input_files": {
            split: {"path": MAPPING_FILES[split], "sha256": sha256_file(MAPPING_FILES[split])}
            for split in args.splits
        },
        "counts": {
            "per_split": {
                split: {
                    "n_entity_rows": len(split_seqs[split]),
                    "n_unique_sequences": len(set(split_seqs[split])),
                    "n_expected_pocket_rows": len(expected[split]),
                    "n_covered_pocket_rows": coverage[split]["n_covered"],
                }
                for split in args.splits
            },
            "global": {
                "n_unique_sequences": len(seq_by_key),
                "n_selected": len(selected),
                "n_embedded": len(index_keys),
                "n_failed": 0,
            },
            "limit": args.limit,
        },
        "window_stats": {
            "n_windowed": len(windowed_keys),
            "n_total_windows": sum(int(s["n_windows"]) for s in full_stats.values()),
            "max_seq_len": max(len(seq_by_key[k]) for k in index_keys) if index_keys else 0,
        },
        "shards": {"count": len(shards), "total_keys": sum(int(s["n"]) for s in shards)},
        "coverage": coverage,
        "failed_records": {"path": "failed_records.csv", "n_rows": 0},
        "verification": None,
    }
    manifest_path = save_manifest(args.out_dir, "proteins", manifest)

    # ---- 10. Sample recomputation --------------------------------------
    if args.verify > 0 and model is not None and index_keys:
        cfg = {"seq_by_key": seq_by_key,
               "window_size": args.window_size,
               "overlap": args.overlap}
        verification = verify_cached_samples(
            args.out_dir, "proteins", sorted(index_keys),
            lambda k: compute_esm_embedding(k, model, tokenizer, cfg),
            max_abs_diff=args.verify_tolerance,
            limit=args.verify, seed=args.seed)
        manifest["verification"] = verification
        manifest_path = save_manifest(args.out_dir, "proteins", manifest)

    if args.limit > 0:
        # Pilot mode: gate on selected keys + verification only; full-input
        # coverage is reported but intentionally not required.
        ok = (len(index_keys) == len(selected)
              and manifest["counts"]["global"]["n_failed"] == 0)
        if args.verify > 0 and manifest.get("verification"):
            ok = ok and bool(
                manifest["verification"]["all_within_tolerance"])
    else:
        ok = (all(c["n_missing"] == 0 for c in coverage.values())
              and len(index_keys) == len(selected)
              and manifest["counts"]["global"]["n_failed"] == 0)
        if args.verify > 0 and manifest.get("verification"):
            ok = ok and bool(
                manifest["verification"]["all_within_tolerance"])
    report.update({
        "status": "PASS" if ok else "PARTIAL",
        "n_embedded": len(index_keys),
        "coverage": coverage,
        "window_stats": manifest["window_stats"],
        "verification": manifest["verification"],
        "cache_dir": cache_dir,
        "manifest_path": manifest_path,
        "n_shards": len(shards),
    })
    return report


def compute_esm_embedding(key: str, model, tokenizer, cfg: Dict[str, object]
                          ) -> "torch.Tensor":
    """Single-key ESM embedding (float32 1-D), used for cache verification.
    Uses the same window/stitch/pool path as the cache pipeline."""
    import torch
    seq = normalize_sequence(cfg["seq_by_key"][key])
    device = next(model.parameters()).device
    W = int(cfg["window_size"])
    OV = int(cfg["overlap"])
    starts = esm_window_starts(len(seq), W, OV)
    with torch.no_grad():
        if len(seq) <= ESM_MAX_RESIDUES:
            rep = _esm_batch_reps(model, tokenizer, [seq], str(device),
                                  padding=False)[0]
        else:
            rep = _esm_windowed_rep(model, tokenizer, seq, starts, W,
                                    str(device))
    return rep.mean(dim=0)


# ==========================================================================
# END L01 (ESM) IMPLEMENTATION REGION
# ==========================================================================


# ==========================================================================
# BEGIN L02 (ChemBERTa) IMPLEMENTATION REGION
# ==========================================================================

CB_MAX_LENGTH = 512  # max_position_embeddings; tokens include <s> and </s>
CB_UNK_ID = 3


def _cb_batch_reps(model, tokenizer, canons: List[str], device: str,
                   padding: bool) -> List["torch.Tensor"]:
    """Forward a batch of canonical SMILES; return per-molecule token reps
    (T_i, D) float32 with special tokens removed.  With padding=True the
    attention mask is used so padded-batch results equal single forwards."""
    import torch
    enc = tokenizer(canons, add_special_tokens=True, padding=padding,
                    truncation=False, return_tensors="pt").to(device)
    out = model(**enc).last_hidden_state  # (B, T, D)
    reps = []
    for i in range(out.shape[0]):
        valid = enc["attention_mask"][i].bool()
        reps.append(out[i][valid][1:-1].float())  # drop <s> and </s>
    return reps


def run_chemberta(args: argparse.Namespace) -> Dict[str, object]:
    import glob
    import json
    import torch
    from transformers import AutoTokenizer, RobertaModel

    # ---- 1. Load D01 canonical SMILES mapping --------------------------
    canon_by_key: Dict[str, str] = {}
    for r in read_csv_rows(LIGAND_CANONICAL_FILE):
        canon = r["canonical_smiles"].strip()
        if not canon:
            raise ValueError("empty canonical SMILES in d01_ligand_canonical.csv")
        key = stable_sha256(canon)
        if key in canon_by_key and canon_by_key[key] != canon:
            raise ValueError(f"canonical SMILES collision for key {key}")
        canon_by_key[key] = canon

    all_keys = sorted(canon_by_key)
    selected = all_keys if args.limit <= 0 else all_keys[:args.limit]
    expected = load_expected_chemberta_keys(args.splits)

    cache_dir = os.path.join(args.out_dir, "ligands")
    os.makedirs(cache_dir, exist_ok=True)

    # ---- 2. Frozen rules; refuse mismatched existing caches ------------
    model_revision = sha256_file(
        os.path.join(CHEMBERTA_MODEL_DIR, "model.safetensors"))
    tokenizer_revision = "|".join(
        sha256_file(os.path.join(CHEMBERTA_MODEL_DIR, f))
        for f in ("vocab.json", "merges.txt", "tokenizer.json",
                  "special_tokens_map.json", "tokenizer_config.json"))
    rules = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "lm": "chemberta",
        "model_name": "ChemBERTa-100M-MLM",
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "pooling": "mean_pool_tokens_no_specials",
        "exclude_bos_eos": True,
        "max_length": CB_MAX_LENGTH,
        "long_input_strategy": "no_truncation_exceptions",
        "cache_dtype": args.cache_dtype,
        "infer_dtype": args.infer_dtype,
        "sequence_normalization": "n/a",
        "smiles_normalization": "rdkit_canonical_isomeric",
        "input_content_hash": content_hash_of_keys(selected),
        "script_version": SCRIPT_VERSION,
    }
    manifest = load_manifest(args.out_dir, "ligands")
    validate_manifest_rules(manifest, rules)
    index = load_index(os.path.join(cache_dir, "index.json"))
    done = done_keys_from_index(index)
    if index:
        for shard in index["shards"]:
            load_shard(os.path.join(cache_dir, shard["file"]))
    pending = [k for k in selected if k not in done]

    report: Dict[str, object] = {
        "task": "L02",
        "status": "pending",
        "script_version": SCRIPT_VERSION,
        "model_name": "ChemBERTa-100M-MLM",
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "n_unique_global": len(canon_by_key),
        "n_selected": len(selected),
        "n_done": len(done & set(selected)),
        "n_pending": len(pending),
        "limit": args.limit,
    }

    # ---- 3. Tokenizer pre-scan: lengths and <unk>, never truncate ------
    tokenizer = None
    model = None
    if selected:
        tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_DIR)
        failures: Dict[str, str] = {}
        tok_lengths: Dict[str, int] = {}
        for start in range(0, len(selected), 8192):
            chunk = selected[start:start + 8192]
            canons = [canon_by_key[k] for k in chunk]
            enc = tokenizer(canons, add_special_tokens=True, padding=False,
                            truncation=False)
            for k, ids in zip(chunk, enc["input_ids"]):
                n = len(ids)
                tok_lengths[k] = n
                if n > CB_MAX_LENGTH:
                    failures[k] = f"token_length_{n}_gt_{CB_MAX_LENGTH}"
                elif CB_UNK_ID in ids:
                    failures[k] = "unk_token"
        n_over_limit = sum(
            1 for k in selected if tok_lengths.get(k, 0) > CB_MAX_LENGTH)
        n_unk = sum(
            1 for k in selected if failures.get(k) == "unk_token")
    else:
        failures = {}
        tok_lengths = {}
        n_over_limit = 0
        n_unk = 0

    # ---- 4. Load model once (only if work or verification remains) -----
    if pending or args.verify > 0:
        model = RobertaModel.from_pretrained(CHEMBERTA_MODEL_DIR).to(args.device)
        if args.infer_dtype == "bf16":
            model = model.to(torch.bfloat16)
        elif args.infer_dtype == "fp16":
            model = model.to(torch.float16)
        model.eval()

    # ---- 5. Compute pending embeddings (resumable) ---------------------
    shard_size = args.max_shard_keys if args.max_shard_keys > 0 else 4096
    batch_size = args.batch_size if args.batch_size > 0 else 256
    keys_buf: List[str] = []
    emb_buf: List[torch.Tensor] = []
    next_shard = len(glob.glob(os.path.join(cache_dir, "shard_*.pt")))

    def flush() -> None:
        nonlocal next_shard
        if not keys_buf:
            return
        shard_path = os.path.join(cache_dir, f"shard_{next_shard:05d}.pt")
        save_shard(shard_path, keys_buf, torch.stack(emb_buf), args.cache_dtype)
        next_shard += 1
        keys_buf.clear()
        emb_buf.clear()

    ok_pending = [k for k in pending if k not in failures]
    if ok_pending:
        with torch.no_grad():
            for start in range(0, len(ok_pending), batch_size):
                batch = ok_pending[start:start + batch_size]
                reps = _cb_batch_reps(
                    model, tokenizer,
                    [canon_by_key[k] for k in batch], args.device, padding=True)
                for k, rep in zip(batch, reps):
                    keys_buf.append(k)
                    emb_buf.append(
                        rep.mean(dim=0).to(
                            torch.float16 if args.cache_dtype == "float16"
                            else torch.float32).cpu())
                    if len(keys_buf) >= shard_size:
                        flush()
        flush()

    # ---- 6. Rebuild index from all shard files and validate ------------
    shard_files = sorted(glob.glob(os.path.join(cache_dir, "shard_*.pt")))
    shards: List[Dict[str, object]] = []
    index_keys: set = set()
    for f in shard_files:
        keys, emb = load_shard(f)
        index_keys.update(keys)
        h = hashlib.sha256()
        h.update(json.dumps(keys, sort_keys=True).encode("utf-8"))
        h.update(emb.numpy().tobytes())
        shards.append({"file": os.path.basename(f), "n": len(keys),
                       "keys": keys, "sha256": h.hexdigest()})
    build_index(os.path.join(cache_dir, "index.json"), shards)

    # ---- 7. Coverage report (per split, from pocket CSVs) --------------
    coverage = {}
    for split in args.splits:
        cov = report_coverage(split, expected[split], index_keys)
        coverage[split] = cov

    # ---- 8. Failed records (never silently dropped) --------------------
    failed_path = os.path.join(cache_dir, "failed_records.csv")
    with open(failed_path, "w", encoding="utf-8") as fh:
        fh.write("key,reason\n")
        for k in sorted(failures):
            fh.write(f"{k},{failures[k]}\n")

    # ---- 9. Manifest ----------------------------------------------------
    embedded_lengths = [tok_lengths[k] for k in index_keys
                        if k in tok_lengths]
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **rules,
        "model_config_sha256": sha256_file(
            os.path.join(CHEMBERTA_MODEL_DIR, "config.json")),
        "input_files": {
            "ligand_canonical": {
                "path": LIGAND_CANONICAL_FILE,
                "sha256": sha256_file(LIGAND_CANONICAL_FILE),
            },
            "pocket": {
                split: {
                    "path": os.path.join(WORKSPACE, "data",
                                         f"BindingNetv2-Kd-Ki_{split}_pocket_seq.csv"),
                    "sha256": sha256_file(os.path.join(
                        WORKSPACE, "data",
                        f"BindingNetv2-Kd-Ki_{split}_pocket_seq.csv")),
                }
                for split in args.splits
            },
        },
        "counts": {
            "per_split": {
                split: {
                    "n_expected_pocket_rows": len(expected[split]),
                    "n_covered_pocket_rows": coverage[split]["n_covered"],
                    "n_unique_expected": len(set(expected[split])),
                }
                for split in args.splits
            },
            "global": {
                "n_unique_canonical_smiles": len(canon_by_key),
                "n_selected": len(selected),
                "n_embedded": len(index_keys),
                "n_failed": len(failures),
                "n_over_limit": n_over_limit,
                "n_unk": n_unk,
            },
            "limit": args.limit,
        },
        "token_stats": {
            "max_length": CB_MAX_LENGTH,
            "n_over_limit": n_over_limit,
            "n_unk": n_unk,
            "n_tokenized": len(tok_lengths),
            "min_tokens": min(tok_lengths.values()) if tok_lengths else 0,
            "max_tokens": max(tok_lengths.values()) if tok_lengths else 0,
            "mean_tokens": (sum(tok_lengths.values()) / len(tok_lengths))
            if tok_lengths else 0.0,
            "mean_tokens_embedded": (sum(embedded_lengths) / len(embedded_lengths))
            if embedded_lengths else 0.0,
        },
        "shards": {"count": len(shards),
                   "total_keys": sum(int(s["n"]) for s in shards)},
        "coverage": coverage,
        "failed_records": {"path": "failed_records.csv",
                           "n_rows": len(failures)},
        "verification": None,
    }
    manifest_path = save_manifest(args.out_dir, "ligands", manifest)

    # ---- 10. Sample recomputation --------------------------------------
    if args.verify > 0 and model is not None and index_keys:
        cfg = {"canon_by_key": canon_by_key}
        verification = verify_cached_samples(
            args.out_dir, "ligands", sorted(index_keys),
            lambda k: compute_chemberta_embedding(k, model, tokenizer, cfg),
            max_abs_diff=args.verify_tolerance,
            limit=args.verify, seed=args.seed)
        manifest["verification"] = verification
        manifest_path = save_manifest(args.out_dir, "ligands", manifest)

    if args.limit > 0:
        ok = (len(index_keys) == len(selected) - len(failures)
              and len(failures) == 0
              and manifest["counts"]["global"]["n_failed"] == 0)
        if args.verify > 0 and manifest.get("verification"):
            ok = ok and bool(
                manifest["verification"]["all_within_tolerance"])
    else:
        ok = (all(c["n_missing"] == 0 for c in coverage.values())
              and len(index_keys) == len(selected) - len(failures)
              and len(failures) == 0
              and manifest["counts"]["global"]["n_failed"] == 0)
        if args.verify > 0 and manifest.get("verification"):
            ok = ok and bool(
                manifest["verification"]["all_within_tolerance"])
    report.update({
        "status": "PASS" if ok else "PARTIAL",
        "n_embedded": len(index_keys),
        "coverage": coverage,
        "token_stats": manifest["token_stats"],
        "verification": manifest["verification"],
        "cache_dir": cache_dir,
        "manifest_path": manifest_path,
        "n_shards": len(shards),
    })
    return report


def compute_chemberta_embedding(key: str, model, tokenizer, cfg: Dict[str, object]
                                ) -> "torch.Tensor":
    """Single-key ChemBERTa embedding (float32 1-D) for cache verification.
    Uses the same tokenize/pool path as the cache pipeline."""
    import torch
    canon = cfg["canon_by_key"][key]
    device = next(model.parameters()).device
    with torch.no_grad():
        rep = _cb_batch_reps(model, tokenizer, [canon], str(device),
                             padding=False)[0]
    return rep.mean(dim=0)


# ==========================================================================
# END L02 (ChemBERTa) IMPLEMENTATION REGION
# ==========================================================================


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline LM embedding cache builder")
    p.add_argument("--lm", choices=["esm", "chemberta"], required=True)
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--out_dir", default="/mnt/d/ml/gecbind/runs/embedding_cache")
    p.add_argument("--limit", type=int, default=0,
                   help="process only the first N unique keys (deterministic); 0=all")
    p.add_argument("--batch_size", type=int, default=0,
                   help="0 = mode default (esm 8, chemberta 256)")
    p.add_argument("--device", default="cuda")
    # fp32 default (deviation from plan's "prefer bf16"): bf16 rounding depends
    # on batch composition (padded vs single forward differed by ~0.125 abs,
    # exceeding the section 7.6 sampling-recompute tolerance of 0.05). fp32
    # gives ~5e-6 differences and deterministic caches; runtime is acceptable
    # at this scale. Cache dtype remains float16 regardless.
    p.add_argument("--infer_dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--cache_dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--max_shard_keys", type=int, default=0,
                   help="0 = mode default (esm 128, chemberta 4096)")
    p.add_argument("--verify", type=int, default=20,
                   help="sample recomputation count after run; 0 disables")
    p.add_argument("--verify_tolerance", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    # ESM long-sequence window parameters (frozen in manifest).
    p.add_argument("--window_size", type=int, default=1000)
    p.add_argument("--overlap", type=int, default=100)
    args = p.parse_args(argv)
    args.splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.lm == "esm":
        report = run_esm(args)
    else:
        report = run_chemberta(args)
    summary_path = os.path.join(args.out_dir, f"summary_{args.lm}.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
