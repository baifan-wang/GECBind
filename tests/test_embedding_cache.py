"""共享 LM 嵌入缓存（proteins/ligands 两棵子树）的只读一致性测试。

不加载任何大模型；直接校验缓存 manifest/index/shard 三者的字段、
计数与覆盖关系。缓存路径是 WSL ext4 上的正式缓存。
"""
import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from precompute_lm_embeddings import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    load_index,
    load_manifest,
    load_shard,
)

CACHE_ROOT = "/mnt/d/ml/gecbind/runs/embedding_cache"

EXPECTED = {
    "proteins": {"dim": 1280, "n": 1287, "rows": (155354, 18919, 18937)},
    "ligands": {"dim": 768, "n": 110212, "rows": (155354, 18919, 18937)},
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.mark.parametrize("kind", ["proteins", "ligands"])
def test_cache_consistency(kind):
    dirpath = os.path.join(CACHE_ROOT, kind)
    manifest = load_manifest(CACHE_ROOT, kind)
    assert manifest is not None
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["cache_dtype"] == "float16"
    index = load_index(os.path.join(dirpath, "index.json"))
    assert index is not None
    shards = index["shards"]
    assert len(shards) == manifest["shards"]["count"]
    total = 0
    keys = set()
    for shard in shards:
        k, e = load_shard(os.path.join(dirpath, shard["file"]))
        assert e.ndim == 2 and e.shape[1] == EXPECTED[kind]["dim"]
        assert str(e.dtype).endswith("float16")
        assert len(k) == e.shape[0] == shard["n"]
        total += len(k)
        keys.update(k)
    assert total == EXPECTED[kind]["n"]
    assert len(keys) == total
    assert manifest["counts"]["global"]["n_embedded"] == total
    assert manifest["failed_records"]["n_rows"] == 0
    for split, rows in zip(("train", "val", "test"), EXPECTED[kind]["rows"]):
        cov = manifest["coverage"][split]
        assert cov["n_missing"] == 0
        assert cov["n_expected"] == rows
    # 两个子树的 input_content_hash 必须存在且为 64 位 hex
    assert len(manifest["input_content_hash"]) == 64


def test_root_manifest_exists_and_references_subtrees():
    root_path = os.path.join(CACHE_ROOT, "manifest.json")
    assert os.path.exists(root_path)
    import json
    with open(root_path, "r", encoding="utf-8") as f:
        root = json.load(f)
    assert root["schema_version"] == "lm_cache_root_manifest"
    for kind in ("proteins", "ligands"):
        ref = root[kind]
        assert os.path.exists(ref["manifest_path"])
        assert sha256_file(ref["manifest_path"]) == ref["manifest_sha256"]
        assert ref["n_embedded"] == EXPECTED[kind]["n"]
