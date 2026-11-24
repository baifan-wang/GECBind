#!/usr/bin/env python
"""AHAS 突变局部 ESM 嵌入（实验特征）。

对每个 AHAS 蛋白（如 ecAHASII_M460F）：从源 CSV 取全长序列与突变列表，
在每个突变位点 ±W 残基窗口上计算 ESM-2 mean-pool 嵌入（多突变取平均）；
WT 蛋白退化为全长序列嵌入。随后把"原口袋序列嵌入（1280）+ 突变局部嵌入
（1280）"拼接成 2560 维蛋白嵌入缓存，键与原蛋白缓存一致（sha256(口袋序列)）。

输出: runs/embedding_cache_ahas_concat/proteins/
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import hashlib
import json
import os
import re

import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel


WORKSPACE = os.path.dirname(os.path.abspath(__file__))
ML_CSV = os.path.join(WORKSPACE, "ahas", "ml_affinity_core_AHAS_Ki.csv")
D01 = os.path.join(WORKSPACE, "artifacts", "manifests",
                   "d01_ahas_mapping_all.csv")
SRC_PROT_CACHE = os.path.join(WORKSPACE, "runs", "embedding_cache_ahas",
                              "proteins")
OUT_DIR = os.path.join(WORKSPACE, "runs", "embedding_cache_ahas_concat",
                       "proteins")
OUT_KEYMAP = os.path.join(WORKSPACE, "runs", "embedding_cache_ahas_concat",
                          "d01_mapping.csv")
ESM_DIR = os.path.join(WORKSPACE, "esm2_t33_650M_UR50D")
WINDOW = 20
SHARD_SIZE = 8192

PREFIX = {"P0DP90": "ecAHASII_", "P17597": "atAHAS_", "P07342": None}
MUT_RE = re.compile(r"([A-Za-z]+)(\d+)([A-Za-z]+)")


def clean_protein_name(pn):
    if pn is None:
        return None
    pn = re.sub(r"[-_]pET$", "", pn, flags=re.I)
    pn = re.sub(r"\s*-\s*", "_", pn)
    return pn


def parse_mutations(mut_str: str):
    if not isinstance(mut_str, str) or not mut_str.strip():
        return []
    cleaned = re.sub(r"[-_]pET$", "", mut_str, flags=re.I)
    cleaned = re.sub(r"\s*-\s*", "_", cleaned)
    out = []
    for tok in cleaned.split("_"):
        m = MUT_RE.fullmatch(tok.strip())
        if m:
            out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mean_pool_esm(model, tokenizer, seqs, device):
    """与 L01 管线一致：去 <cls>/<eos> 后对残基 mean pool（float32）。"""
    enc = tokenizer(seqs, add_special_tokens=True, padding=False,
                    return_tensors="pt").to(device)
    out = model(**enc).last_hidden_state
    reps = []
    for i in range(out.shape[0]):
        valid = enc["attention_mask"][i].bool()
        reps.append(out[i][valid][1:-1].mean(dim=0))
    return torch.stack(reps)


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(ESM_DIR)
    model = EsmModel.from_pretrained(ESM_DIR).to(device).eval()

    # 1) 源 CSV -> 蛋白名 -> (全长序列, 突变列表)
    ml = pd.read_csv(ML_CSV)
    name2info = {}
    for _, r in ml.iterrows():
        pref = PREFIX.get(str(r["target_uniprot"]))
        if pref is None:
            continue
        mut = r["mutation"] if isinstance(r["mutation"], str) else "WT"
        name = clean_protein_name(pref + mut)
        name2info.setdefault(name, {
            "seq": str(r["protein_sequence"]).strip(),
            "muts": parse_mutations(mut),
        })
    print(f"[mut] unique proteins: {len(name2info)}")

    # 2) 计算每个蛋白的突变局部嵌入（多突变取窗口嵌入均值）
    names = sorted(name2info)
    local = {}
    with torch.no_grad():
        for i, name in enumerate(names):
            info = name2info[name]
            seq = info["seq"]
            if info["muts"]:
                windows = []
                for ref, pos, alt in info["muts"]:
                    s = max(0, pos - 1 - WINDOW)
                    e = min(len(seq), pos - 1 + WINDOW + 1)
                    if not (0 <= s < e <= len(seq)) or len(seq[s:e]) < 5:
                        raise ValueError(f"bad window {name} {ref}{pos}{alt} "
                                         f"len={len(seq)}")
                    windows.append(seq[s:e])
                emb = mean_pool_esm(model, tokenizer, windows, device)
                local[name] = emb.mean(dim=0).float().cpu()
            else:  # WT：全长序列嵌入（与基线同语义）
                emb = mean_pool_esm(model, tokenizer, [seq], device)
                local[name] = emb[0].float().cpu()
            if (i + 1) % 50 == 0:
                print(f"[mut] {i + 1}/{len(names)} proteins", flush=True)
    print("[mut] local embeddings done")

    # 3) 读原蛋白缓存（口袋序列嵌入），按 d01 行拼接并写新缓存
    with open(os.path.join(SRC_PROT_CACHE, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    full_emb = {}
    for sh in index["shards"]:
        payload = torch.load(os.path.join(SRC_PROT_CACHE, sh["file"]),
                             map_location="cpu", weights_only=False)
        for k, v in zip(payload["keys"], payload["embeddings"]):
            full_emb[k] = v
    print(f"[mut] source protein cache keys: {len(full_emb)}")

    d01 = pd.read_csv(D01)
    missing_local = 0
    keys, rows = [], []
    keymap_rows = []
    for _, r in d01.iterrows():
        protein = str(r["Protein"])
        seq_sha = str(r["full_sequence_sha256"]).strip()
        full = full_emb.get(seq_sha)
        if full is None:
            raise ValueError(f"missing full embedding for {r['Protein']}")
        loc = local.get(protein)
        if loc is None:
            loc = full
            missing_local += 1
        concat = torch.cat([full.float().cpu(), loc.float().cpu()]).half()
        # 逐行唯一键：同一口袋序列可能被不同蛋白共享，键必须唯一
        key = sha256_text(f"{protein}|{seq_sha}")
        keys.append(key)
        rows.append(concat)
        keymap_rows.append({"UniProt": str(r["UniProt"]),
                            "full_sequence_sha256": key})
    emb = torch.stack(rows).contiguous()
    print(f"[mut] concat cache {emb.shape} unique_keys="
          f"{len(set(keys))} (missing_local={missing_local})")

    pd.DataFrame(keymap_rows).to_csv(OUT_KEYMAP, index=False)
    print(f"[mut] keymap written: {OUT_KEYMAP} ({len(keymap_rows)} rows)")

    os.makedirs(OUT_DIR, exist_ok=True)
    shards_meta = []
    for i in range(0, len(keys), SHARD_SIZE):
        ks = keys[i:i + SHARD_SIZE]
        arr = emb[i:i + SHARD_SIZE]
        path = os.path.join(OUT_DIR, f"shard_{i // SHARD_SIZE:05d}.pt")
        torch.save({"schema_version": "shard", "keys": ks,
                    "embeddings": arr, "dtype": "float16"}, path)
        h = hashlib.sha256()
        h.update(json.dumps(ks, sort_keys=True).encode("utf-8"))
        h.update(arr.numpy().tobytes())
        shards_meta.append({"file": os.path.basename(path), "n": len(ks),
                            "keys": ks, "sha256": h.hexdigest()})
    with open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema_version": "index", "shards": shards_meta,
                   "total_keys": len(keys)}, fh, indent=1, sort_keys=True)
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        with open(os.path.join(SRC_PROT_CACHE, "manifest.json"),
                  encoding="utf-8") as sfh:
            src_manifest = json.load(sfh)
        json.dump({"schema_version": "lm_cache_manifest",
                   "cache_dtype": "float16",
                   "lm": "esm",
                   "model_name": "esm2_t33_650M_UR50D",
                   "model_revision": src_manifest.get("model_revision"),
                   "tokenizer_revision": src_manifest.get("tokenizer_revision"),
                   "pooling": "mean_pool_residues_no_specials",
                   "exclude_bos_eos": True,
                   "note": "concat(full pocket-seq ESM, mutation-local ESM)"},
                  fh, indent=1, sort_keys=True)
    print(f"[mut] written {len(keys)} keys -> {OUT_DIR}")


if __name__ == "__main__":
    main()
