#!/usr/bin/env python
"""LM 嵌入缓存共享基础设施（L01/L02/D02 共用，不加载任何大模型）。

冻结的缓存约定：

    embedding_cache/
    ├── proteins/            # L01 独占子树
    │   ├── manifest.json    # 模态 manifest（模型/规则/输入哈希/统计）
    │   ├── index.json       # 键 -> [shard_idx, row] 查找表
    │   └── shard_XXXXX.pt   # {"keys": [...], "embeddings": Tensor[B, D]}
    ├── ligands/             # L02 独占子树，结构同上
    └── manifest.json        # 根 manifest（L01/L02 均 PASS 后由编排者合成）

键规则（稳定哈希，不依赖行号）：
    protein key = sha256(strip 后的全长序列)
    ligand  key = sha256(strip 后的 canonical isomeric SMILES)

所有 JSON 均为 UTF-8 明文；.pt 用 torch.save；禁止用 pickle 作为唯一说明文件。
"""
from __future__ import annotations

import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import hashlib
import json
import os
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

EMBEDDING_CACHE_SCHEMA_VERSION = "embedding_cache"
INDEX_SCHEMA_VERSION = "embedding_index"
DEFAULT_SHARD_SIZE = 4096


def sha256_text(text: str) -> str:
    """字符串的稳定 SHA-256（UTF-8）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_files(paths: Sequence[str]) -> str:
    """对一组文件做稳定排序哈希：sha256(relpath:filehash...)。

    relpath 取 basename，调用方应保证路径集在同一目录（模型目录等）。
    """
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b":")
        h.update(sha256_file(p).encode("utf-8"))
        h.update(b";")
    return h.hexdigest()


def write_json_atomic(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def protein_key(sequence: str) -> str:
    """蛋白缓存键：sha256(strip 后序列)。"""
    return sha256_text(sequence.strip())


def smiles_key(canonical_smiles: str) -> str:
    """配体缓存键：sha256(strip 后 canonical SMILES)。"""
    return sha256_text(canonical_smiles.strip())


def save_shard(path: str, keys: Sequence[str], embeddings: torch.Tensor,
               meta: Optional[Dict[str, Any]] = None) -> None:
    """原子写一个分片。embeddings 为 [B, D]，keys 长度必须等于 B。"""
    assert len(keys) == embeddings.shape[0], f"keys {len(keys)} != rows {embeddings.shape[0]}"
    obj: Dict[str, Any] = {"keys": list(keys), "embeddings": embeddings.detach().cpu()}
    if meta:
        obj["meta"] = meta
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".pt.tmp")
    os.close(fd)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_shard(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def existing_shard_paths(out_dir: str) -> List[str]:
    if not os.path.isdir(out_dir):
        return []
    return sorted(
        os.path.join(out_dir, p)
        for p in os.listdir(out_dir)
        if p.startswith("shard_") and p.endswith(".pt")
    )


def write_index(out_dir: str, shard_files: Sequence[str],
                keys_by_shard: Sequence[Sequence[str]],
                embedding_dim: int, dtype: str, modality: str,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """写 index.json；返回写入的内容（便于随后放入 manifest 的统计）。"""
    key_lookup: Dict[str, List[int]] = {}
    n_items = 0
    for sidx, keys in enumerate(keys_by_shard):
        for pos, k in enumerate(keys):
            if k in key_lookup:
                raise ValueError(f"duplicate key {k} in shard {sidx}")
            key_lookup[k] = [sidx, pos]
            n_items += 1
    index = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "modality": modality,
        "n_items": n_items,
        "embedding_dim": int(embedding_dim),
        "dtype": dtype,
        "shard_files": [os.path.basename(p) for p in shard_files],
        "n_shards": len(shard_files),
        "key_lookup": key_lookup,
    }
    if extra:
        index.update(extra)
    write_json_atomic(os.path.join(out_dir, "index.json"), index)
    return index


def validate_embedding_cache(out_dir: str, expected_keys: Optional[Sequence[str]] = None,
                             expected_dim: Optional[int] = None,
                             expected_dtype: Optional[str] = None) -> Dict[str, Any]:
    """校验缓存：index 与 shard 一致、形状/dtype/有限性、键覆盖、无重复。

    任何不一致直接抛 ValueError；返回统计 dict（供 manifest 使用）。
    """
    index_path = os.path.join(out_dir, "index.json")
    if not os.path.exists(index_path):
        raise ValueError(f"missing index: {index_path}")
    index = read_json(index_path)
    if index.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(f"unexpected index schema {index.get('schema_version')}")
    dim = index["embedding_dim"]
    dtype = index["dtype"]
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"dim mismatch: index {dim} != expected {expected_dim}")
    if expected_dtype is not None and dtype != expected_dtype:
        raise ValueError(f"dtype mismatch: index {dtype} != expected {expected_dtype}")

    seen: Dict[str, int] = {}
    loaded: Dict[int, Dict[str, Any]] = {}
    for sidx, shard_name in enumerate(index["shard_files"]):
        shard_path = os.path.join(out_dir, shard_name)
        if not os.path.exists(shard_path):
            raise ValueError(f"missing shard file: {shard_path}")
        obj = load_shard(shard_path)
        loaded[sidx] = obj
        keys = obj["keys"]
        emb = obj["embeddings"]
        if len(keys) != emb.shape[0]:
            raise ValueError(f"shard {shard_name}: keys {len(keys)} != rows {emb.shape[0]}")
        if emb.ndim != 2 or emb.shape[1] != dim:
            raise ValueError(
                f"shard {shard_name}: shape {tuple(emb.shape)} != [*, {dim}]")
        if str(emb.dtype).replace("torch.", "") != dtype:
            raise ValueError(
                f"shard {shard_name}: dtype {emb.dtype} != {dtype}")
        if not bool(torch.isfinite(emb).all()):
            raise ValueError(f"shard {shard_name}: non-finite embedding")
        for k in keys:
            if not isinstance(k, str):
                raise ValueError(f"shard {shard_name}: non-str key {k!r}")
            if k in seen:
                raise ValueError(f"duplicate key {k} in {seen[k]} and {sidx}")
            seen[k] = sidx

    loc = index["key_lookup"]
    if len(loc) != len(seen):
        raise ValueError(f"index lookup {len(loc)} != actual keys {len(seen)}")
    for k, (sidx, pos) in loc.items():
        if seen.get(k) != sidx:
            raise ValueError(f"key {k}: index shard {sidx} != actual {seen.get(k)}")
        if not (0 <= pos < len(loaded[sidx]["keys"])):
            raise ValueError(f"key {k}: pos {pos} out of range")

    report = {
        "n_items": len(seen),
        "n_shards": len(index["shard_files"]),
        "embedding_dim": dim,
        "dtype": dtype,
        "index_sha256": sha256_file(index_path),
        "valid": True,
    }
    if expected_keys is not None:
        exp = set(expected_keys)
        missing = sorted(exp - set(seen))
        report["n_expected"] = len(exp)
        report["n_missing"] = len(missing)
        report["missing_keys"] = missing[:20]
        if missing:
            raise ValueError(f"{len(missing)} expected keys missing, e.g. {missing[:5]}")
    return report


def build_manifest(required: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """组装模态 manifest；缺失必填字段直接失败。"""
    mandatory = {
        "schema_version",
        "modality",
        "script_version",
        "model",
        "tokenizer",
        "pooling",
        "max_length",
        "long_input_strategy",
        "cache_dtype",
        "normalization_rules",
        "input_files",
        "input_content_hash",
        "generated_at",
        "stats",
    }
    missing = sorted(m for m in mandatory if m not in required)
    if missing:
        raise ValueError(f"manifest missing required fields: {missing}")
    if required.get("schema_version") != EMBEDDING_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"unexpected schema version {required.get('schema_version')!r}; "
            f"expected {EMBEDDING_CACHE_SCHEMA_VERSION!r}")
    m: Dict[str, Any] = dict(required)
    if extra:
        m.update(extra)
    return m


def write_manifest(out_dir: str, manifest: Dict[str, Any]) -> str:
    path = os.path.join(out_dir, "manifest.json")
    write_json_atomic(path, manifest)
    return path


def acquire_lock(out_dir: str, timeout_s: float = 30.0) -> str:
    """简单 O_EXCL 锁，防止同一子树并发写。返回锁文件路径，用完应 remove。"""
    os.makedirs(out_dir, exist_ok=True)
    lock_path = os.path.join(out_dir, ".lock")
    import time
    start = time.time()
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            with open(lock_path, "w", encoding="utf-8") as f:
                f.write(f"pid={os.getpid()}\n")
            return lock_path
        except FileExistsError:
            if time.time() - start > timeout_s:
                raise RuntimeError(f"cache dir locked: {out_dir}")
            time.sleep(1.0)


def release_lock(lock_path: str) -> None:
    try:
        os.remove(lock_path)
    except FileNotFoundError:
        pass


def chunks(seq: Sequence[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), size):
        yield list(seq[i:i + size])
