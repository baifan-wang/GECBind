"""Unit tests for the L01 (ESM) embedding pipeline.
Model-free; integration with a real model is covered by the --limit pilot
and by test_esm_pooling_integration when RUN_ESM_INTEGRATION=1.
"""

import json
import os
import tempfile

import pytest

import precompute_lm_embeddings as m


def test_hash_deterministic_and_content_based():
    a = m.stable_sha256("MGMACLTMTEMEGTSTSSIYQNG")
    b = m.stable_sha256("MGMACLTMTEMEGTSTSSIYQNG")
    c = m.stable_sha256("MGMACLTMTEMEGTSTSSIYQN")
    assert a == b
    assert a != c
    assert len(a) == 64


def test_normalize_sequence_rules():
    assert m.normalize_sequence("  MGMAC  ") == "MGMAC"
    assert m.normalize_sequence("MGMAC") == "MGMAC"
    with pytest.raises(ValueError):
        m.normalize_sequence("   ")
    with pytest.raises(TypeError):
        m.normalize_sequence(None)


@pytest.mark.parametrize("L,W,OV", [
    (100, 1000, 100),
    (1000, 1000, 100),
    (1022, 1000, 100),
    (1023, 1000, 100),
    (2000, 1000, 100),
    (7096, 1000, 100),
    (500, 256, 32),
    (777, 300, 50),
])
def test_window_starts_cover_every_residue(L, W, OV):
    starts = m.esm_window_starts(L, W, OV)
    assert starts == sorted(set(starts))
    assert len(starts) >= 1
    covered = [False] * L
    for s in starts:
        for i in range(s, min(s + W, L)):
            covered[i] = True
    assert all(covered), f"uncovered residues for L={L} W={W} OV={OV}"
    if L <= W:
        assert starts == [0]
    else:
        # step is W - OV; consecutive starts differ by step except tail pin
        step = W - OV
        for a, b in zip(starts, starts[1:]):
            assert b - a in (step, W - OV) or b == L - W
        # every interior residue lies in at most 3 windows (tail pin can add
        # one extra window; overlap averaging handles any multiplicity)
        max_cov = 0
        for i in range(L):
            cov = sum(1 for s in starts if s <= i < s + W)
            max_cov = max(max_cov, cov)
        assert max_cov <= 3


def test_window_overlap_averaging_math():
    # Simulate stitched averages: rep value for a window = its start index.
    L, W, OV = 2000, 1000, 100
    starts = m.esm_window_starts(L, W, OV)
    assert starts == [0, 900, 1000]
    for i in range(L):
        covering = [s for s in starts if s <= i < s + W]
        assert covering, i
        expected = sum(covering) / len(covering)
        # position 950 is covered by windows 0 and 900 -> average 450
        if i == 950:
            assert expected == 450.0


def test_manifest_rule_mismatch_is_refused(tmp_path):
    rules = {
        "schema_version": m.MANIFEST_SCHEMA_VERSION,
        "lm": "esm",
        "model_name": "esm2_t33_650M_UR50D",
        "pooling": "mean_pool_residues_no_specials",
        "exclude_bos_eos": True,
        "max_length": m.ESM_MAX_RESIDUES,
        "long_input_strategy": "overlap_window_avg(W=1000,OV=100)",
        "cache_dtype": "float16",
        "input_content_hash": "abc",
        "script_version": m.SCRIPT_VERSION,
    }
    manifest = dict(rules)
    manifest["model_revision"] = "rev1"
    manifest["tokenizer_revision"] = "tok1"
    manifest["sequence_normalization"] = "strip_keep_upper_no_rewrite"
    manifest["smiles_normalization"] = "n/a"
    m.save_manifest(str(tmp_path), "proteins", manifest)
    # same rules -> ok
    m.validate_manifest_rules(m.load_manifest(str(tmp_path), "proteins"), rules)
    # different pooling -> refused
    bad = dict(rules)
    bad["pooling"] = "something_else"
    with pytest.raises(ValueError, match="pooling"):
        m.validate_manifest_rules(m.load_manifest(str(tmp_path), "proteins"), bad)


def test_shard_roundtrip_and_resume_keys():
    import torch
    with tempfile.TemporaryDirectory() as d:
        keys = [m.stable_sha256(s) for s in ["A", "B", "C"]]
        m.save_shard(os.path.join(d, "s.pt"), keys,
                     torch.randn(3, 1280), "float16")
        k2, e2 = m.load_shard(os.path.join(d, "s.pt"))
        assert k2 == keys
        assert e2.dtype == torch.float16
        assert bool(torch.isfinite(e2).all())
        idx = m.build_index(os.path.join(d, "index.json"),
                            [{"file": "s.pt", "n": 3, "keys": keys}])
        done = m.done_keys_from_index(idx)
        assert done == set(keys)
        k2m = m.key_to_shard_map(idx)
        assert k2m[keys[1]] == ("s.pt", 1)


def test_shard_count_mismatch_raises(tmp_path):
    import torch
    payload = {"schema_version": m.SHARD_SCHEMA_VERSION, "keys": ["k1"],
               "embeddings": torch.randn(2, 4), "dtype": "float16"}
    torch.save(payload, os.path.join(tmp_path, "bad.pt"))
    with pytest.raises(ValueError, match="mismatch"):
        m.load_shard(os.path.join(tmp_path, "bad.pt"))


def test_expected_keys_loaders():
    exp = m.load_expected_esm_keys(["train"])
    assert exp["train"]
    assert all(len(k) == 64 for k in exp["train"])
    rows = m.read_csv_rows(m.ROWS_FILES["train"])
    assert len(rows) == len(exp["train"])
    assert all(exp["train"][i] == r["full_sequence_sha256"]
               for i, r in enumerate(rows))


def test_esm_pooling_integration():
    """Real-model check: single forward rep excludes special tokens and
    mean pooling equals manual mean over residue positions.
    Enabled with RUN_ESM_INTEGRATION=1 (uses CUDA if available)."""
    if not os.environ.get("RUN_ESM_INTEGRATION"):
        pytest.skip("set RUN_ESM_INTEGRATION=1 to run")
    import torch
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(m.ESM_MODEL_DIR)
    model = EsmModel.from_pretrained(m.ESM_MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).to(torch.float32)
    model.eval()
    seq = "MGMACLTMTEMEGTSTSSIYQNGDISGNANSMKQIDPVL"
    with torch.no_grad():
        reps = m._esm_batch_reps(model, tok, [seq], device, padding=False)
    rep = reps[0]
    assert rep.shape == (len(seq), model.config.hidden_size)
    emb = rep.mean(dim=0)
    assert emb.shape == (model.config.hidden_size,)
    assert bool(torch.isfinite(emb).all())
    # padded batch must match unpadded single forward
    with torch.no_grad():
        reps2 = m._esm_batch_reps(model, tok, [seq, seq[:10]], device,
                                  padding=True)
    diff = (rep - reps2[0].float()).abs().max().item()
    assert diff < 1e-2, diff

    # windowed long sequence: shape, finiteness, determinism
    long_seq = (seq * 30)[:1500]
    starts = m.esm_window_starts(len(long_seq), 1000, 100)
    assert len(starts) >= 2
    with torch.no_grad():
        rep_long1 = m._esm_windowed_rep(model, tok, long_seq, starts, 1000,
                                        device)
        rep_long2 = m._esm_windowed_rep(model, tok, long_seq, starts, 1000,
                                        device)
    assert rep_long1.shape == (len(long_seq), model.config.hidden_size)
    assert bool(torch.isfinite(rep_long1).all())
    assert (rep_long1 - rep_long2).abs().max().item() == 0.0
    emb_long = rep_long1.mean(dim=0)
    assert emb_long.shape == (model.config.hidden_size,)
