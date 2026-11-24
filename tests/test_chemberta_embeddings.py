"""L02 ChemBERTa 嵌入缓存的模型无关单元测试。

真实模型集成（较慢）默认跳过；设置 RUN_CHEMBERTA_INTEGRATION=1 后运行。
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from precompute_lm_embeddings import (  # noqa: E402
    CB_MAX_LENGTH,
    CB_UNK_ID,
    LIGAND_CANONICAL_FILE,
    ROWS_FILES,
    WORKSPACE,
    _cb_batch_reps,
    build_index,
    done_keys_from_index,
    key_to_shard_map,
    load_expected_chemberta_keys,
    load_index,
    load_shard,
    read_csv_rows,
    save_shard,
    stable_sha256,
    validate_manifest_rules,
)


def test_stable_sha256_is_content_hash():
    assert stable_sha256("O=C([O-])[C@]1(O)CC1") == stable_sha256(
        "O=C([O-])[C@]1(O)CC1")
    assert stable_sha256("  O=C  ") != stable_sha256("O=C")


def test_canonical_table_reads_and_key_rule(tmp_path):
    rows = read_csv_rows(LIGAND_CANONICAL_FILE)
    assert len(rows) == 111972  # 110212 unique canonical + header 1
    ligs = {r["Ligand"] for r in rows}
    canons = {r["canonical_smiles"] for r in rows}
    assert len(ligs) == 111972
    assert len(canons) == 110212
    assert all(r["canonical_smiles"] == r["canonical_smiles"].strip()
               for r in rows)
    # key = sha256(strip(canonical))
    for r in rows[:50]:
        assert stable_sha256(r["canonical_smiles"]) == stable_sha256(
            r["canonical_smiles"].strip())


def test_expected_chemberta_keys_full_coverage():
    expected = load_expected_chemberta_keys(["train", "val", "test"])
    assert len(expected["train"]) == 155354
    assert len(expected["val"]) == 18919
    assert len(expected["test"]) == 18937
    # 唯一 canonical 键数 ≤ 唯一 CHEMBL id 数（存在多 id 同 canonical）
    assert len(set(expected["train"])) == 94088
    assert len(set(expected["val"])) == 16018
    assert len(set(expected["test"])) == 16070


class _FakeTokenizer:
    """Records kwargs; returns 3 tokens per input with pad id 1."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append(kwargs)
        n = len(texts)
        from transformers import BatchEncoding
        return BatchEncoding({
            "input_ids": torch.tensor([[0, 5 + i, 2] for i in range(n)]),
            "attention_mask": torch.tensor(
                [[1, 1, 1] for _ in range(n)]),
        })


class _FakeModel:
    def __call__(self, **enc):
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        B, T = ids.shape
        out = torch.zeros(B, T, 768)
        for b in range(B):
            for t in range(T):
                d = (t * 7 + int(ids[b, t])) % 768
                out[b, t, d] = 1.0
        return type("Out", (), {"last_hidden_state": out})()


def test_batch_reps_no_truncation_and_specials_dropped():
    tok = _FakeTokenizer()
    model = _FakeModel()
    reps = _cb_batch_reps(model, tok, ["CCO", "c1ccccc1"], "cpu",
                          padding=False)
    assert len(tok.calls) == 1
    assert tok.calls[0]["truncation"] is False
    assert tok.calls[0]["add_special_tokens"] is True
    assert len(reps) == 2
    assert all(r.ndim == 2 and r.shape[1] == 768 for r in reps)
    # special tokens removed: single no-padding reps have exactly 1 token row
    assert reps[0].shape[0] == 1
    assert reps[1].shape[0] == 1


def test_batch_reps_padded_equals_single():
    import transformers
    tok = transformers.RobertaTokenizer.from_pretrained(
        os.path.join(WORKSPACE, "ChemBERTa-100M-MLM"))
    model = _FakeModel()
    canons = ["CCO", "c1ccccc1CC(C)(C)O", "O=C([O-])[C@]1(O)C=C[C@@H](O)C1"]
    padded = _cb_batch_reps(model, tok, canons, "cpu", padding=True)
    singles = [_cb_batch_reps(model, tok, [c], "cpu", padding=False)[0]
               for c in canons]
    for p, s in zip(padded, singles):
        assert p.shape == s.shape
        assert torch.equal(p, s)


def test_shard_index_roundtrip_and_resume():
    import tempfile
    keys = [stable_sha256(f"c{i}") for i in range(12)]
    emb = torch.randn(12, 768, dtype=torch.float16)
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, ks in enumerate((keys[:5], keys[5:10], keys[10:])):
            p = os.path.join(d, f"shard_{i:05d}.pt")
            save_shard(p, ks, emb[5 * i:5 * i + len(ks)], "float16")
            paths.append(p)
        index = build_index(os.path.join(d, "index.json"), [
            {"file": os.path.basename(paths[0]), "n": 5, "keys": keys[:5]},
            {"file": os.path.basename(paths[1]), "n": 5, "keys": keys[5:10]},
            {"file": os.path.basename(paths[2]), "n": 2, "keys": keys[10:]},
        ])
        assert index["total_keys"] == 12
        loaded = load_index(os.path.join(d, "index.json"))
        assert done_keys_from_index(loaded) == set(keys)
        km = key_to_shard_map(loaded)
        assert all(k in km for k in keys)
        assert len(km) == 12
        k0, r0 = km[keys[0]]
        _, e0 = load_shard(os.path.join(d, k0))
        assert torch.equal(e0[r0], emb[0])


def test_manifest_rule_mismatch_rejected():
    rules = {
        "lm": "chemberta",
        "model_name": "ChemBERTa-100M-MLM",
        "model_revision": "a",
        "tokenizer_revision": "b",
        "pooling": "mean_pool_tokens_no_specials",
        "exclude_bos_eos": True,
        "max_length": CB_MAX_LENGTH,
        "long_input_strategy": "no_truncation_exceptions",
        "cache_dtype": "float16",
        "sequence_normalization": "n/a",
        "smiles_normalization": "rdkit_canonical_isomeric",
        "input_content_hash": "h1",
        "script_version": "v",
    }
    # same rules pass
    validate_manifest_rules(dict(rules), rules)
    # changed pooling or input hash is rejected
    bad = dict(rules, pooling="other")
    with pytest.raises(ValueError):
        validate_manifest_rules(bad, rules)
    bad2 = dict(rules, input_content_hash="h2")
    with pytest.raises(ValueError):
        validate_manifest_rules(bad2, rules)
    # missing manifest (fresh cache) passes
    validate_manifest_rules(None, rules)


@pytest.mark.skipif(
    os.environ.get("RUN_CHEMBERTA_INTEGRATION") != "1",
    reason="real-model integration test (set RUN_CHEMBERTA_INTEGRATION=1)")
def test_real_model_integration():
    import transformers
    tok = transformers.RobertaTokenizer.from_pretrained(
        os.path.join(WORKSPACE, "ChemBERTa-100M-MLM"))
    model = transformers.RobertaModel.from_pretrained(
        os.path.join(WORKSPACE, "ChemBERTa-100M-MLM")).eval()
    canons = ["CCO", "O=C([O-])[C@]1(O)C=C[C@@H](O)C1",
              "c1ccc2ccccc2c1C(=O)NCCN"]
    with torch.no_grad():
        reps = _cb_batch_reps(model, tok, canons, "cpu", padding=True)
    assert len(reps) == 3
    for c, rep in zip(canons, reps):
        ids = tok(c, add_special_tokens=True, truncation=False)["input_ids"]
        assert rep.shape[0] == len(ids) - 2  # <s>, </s> dropped
        assert rep.shape[1] == 768
        assert bool(torch.isfinite(rep).all())
        assert len(ids) <= CB_MAX_LENGTH
        assert CB_UNK_ID not in ids
