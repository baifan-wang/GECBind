#!/usr/bin/env python
"""预计算图张量缓存（atomfeat 特征）

遍历训练 CSV，为每个样本构建紧凑图表示并保存到磁盘。
训练时 Dataset 直接从缓存加载，跳过图构建 (parse_protein_graph + cdist + O(n^2) 加边)。

用法:
    python precompute_graphs.py \
        --csv_file data/BindingNetv2-Kd-Ki_train_pocket_seq.csv \
        --mol_dict data/mol_dict \
        --graph_dict data/kd_ki_graph_dict \
        --out_dir cache_graphs \
        --pocket_only 0 \
        --max_distance 20 --n_distance_bins 20

紧凑格式 (每图一个 dict):
    h:          float32 [n, 66]          节点特征 (node_type 2 | 蛋白 23 | atomfeat 41)
    ei:         int64   [m, 2]           边索引
    prot_bond:  bool    [m1]             蛋白边共价键标志
    prot_bin:   uint8   [m1]             蛋白边距离分箱
    comp_type:  uint8   [m2]             配体边键类型
    n1, n2:     int     (m1=m1, m2=m2, m3=m-m1-m2 交互边)
"""
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import datetime
import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch
from rdkit import RDLogger

from atom_features import (
    ATOM_FEATURE_SCHEMA_VERSION,
    atom_feature_schema_hash,
)
from my_dataset import (
    ComplexTensorConverter,
    DATASET_VERSION,
    GRAPH_CACHE_MANIFEST_NAME,
    GRAPH_CACHE_SCHEMA_VERSION,
    POSE_DISTANCE_GEOMETRY_SCHEMA,
    POSE_SELECTION_POLICY,
    current_graph_cache_expected,
    load_protein_node_meta,
    resolve_ligand_pose_sdf_path,
    validate_graph_cache_manifest,
)

CHUNK_SIZE = 20000  # 每文件图数
SCRIPT_VERSION = "precompute_graphs_atomfeat"

RDLogger.DisableLog('rdApp.*')

# 每个 worker 进程的全局状态 (initializer 中初始化)
_G = {}


def _init_worker(mol_dict_path, graph_dict_path, out_dir, max_distance,
                 n_distance_bins, pocket_only, ligand_pose_column=None,
                 protein_extra_node_feats=0, protein_node_meta_pkl=None):
    # 多进程下限制 torch 线程，避免 8 worker × 12 线程争抢 CPU
    torch.set_num_threads(1)
    mol_dict = pickle.load(open(mol_dict_path, 'rb'))
    _G['graph_dict'] = pickle.load(open(graph_dict_path, 'rb'))
    _G['out_dir'] = out_dir
    node_meta = load_protein_node_meta(protein_node_meta_pkl) if protein_node_meta_pkl else None
    _G['conv'] = ComplexTensorConverter(mol_dict, max_distance=max_distance,
                                        n_distance_bins=n_distance_bins,
                                        pocket_only=pocket_only,
                                        ligand_pose_column=ligand_pose_column,
                                        protein_extra_node_feats=protein_extra_node_feats,
                                        protein_node_meta=node_meta)


def build_chunk(args):
    """构建一批图并直接写盘。返回任务索引，避免结果 IPC。"""
    task_idx, pairs = args
    out = []
    for sample in pairs:
        if len(sample) == 3:
            protein, smiles, pose_path = sample
        else:
            protein, smiles = sample
            pose_path = None
        key = f'{protein}_{smiles}.graph'
        if key in _G['graph_dict']:
            graph_content = _G['graph_dict'][key]
        elif (protein + '.graph') in _G['graph_dict']:
            key = protein + '.graph'
            graph_content = _G['graph_dict'][key]
        else:
            raise KeyError(f'no graph for {protein}_{smiles}')
        h, ei, ea, _ = _G['conv'](graph_content, smiles, pose_path, graph_key=key)

        n_prot_feats = _G['conv'].n_edge_feats_prot
        inter_mask = ea[:, -1] > 0
        comp_mask = ea[:, n_prot_feats:-1].sum(1) > 0
        prot_mask = ~(inter_mask | comp_mask)
        prot_rows = torch.nonzero(prot_mask, as_tuple=False).flatten()
        comp_rows = torch.nonzero(comp_mask, as_tuple=False).flatten()
        inter_rows = torch.nonzero(inter_mask, as_tuple=False).flatten()
        n1, n2, n3 = len(prot_rows), len(comp_rows), len(inter_rows)
        if n1 + n2 + n3 != len(ei):
            raise ValueError("edge channels do not classify every graph edge")
        edge_order = torch.cat([prot_rows, comp_rows, inter_rows])
        if not torch.equal(edge_order, torch.arange(len(ei))):
            raise ValueError("converter edge groups must remain protein, ligand, interaction")

        prot_ea = ea[prot_rows, :n_prot_feats]
        prot_bond = prot_ea[:, 0] > 0
        prot_bin = prot_ea[:, 1:].argmax(1).to(torch.uint8)

        comp_ea = ea[comp_rows, n_prot_feats:-1]
        comp_type = comp_ea.argmax(1).to(torch.uint8)

        item = {
            'h': h,
            'ei': ei[edge_order].to(torch.int32),  # 省一半磁盘；展开时转回 int64
            'prot_bond': prot_bond,
            'prot_bin': prot_bin,
            'comp_type': comp_type,
            'n1': n1,
            'n2': n2,
            'n3': n3,
        }
        if _G['conv'].ligand_pose_column:
            inter_ea = ea[inter_rows, :n_prot_feats]
            if n3 and torch.any(inter_ea[:, 1:].sum(1) == 0):
                raise ValueError("geometric interaction edge has no distance bin")
            item['inter_bin'] = inter_ea[:, 1:].argmax(1).to(torch.uint8)
        out.append(item)
    torch.save(out, os.path.join(_G['out_dir'], f'task_{task_idx:05d}.pt'))
    # 清空转换器内存缓存，防止 worker 内存无限增长 (8 worker × 11GB = OOM)
    _G['conv'].cache.clear()
    return task_idx


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir, args, n_total):
    """写入图缓存 manifest：schema、特征版本、输入哈希、转换参数。"""
    import rdkit
    conv = ComplexTensorConverter(
        {},
        max_distance=args.max_distance,
        n_distance_bins=args.n_distance_bins,
        pocket_only=bool(args.pocket_only),
        ligand_pose_column=args.ligand_pose_column,
        protein_extra_node_feats=args.protein_extra_node_feats,
    )
    manifest = {
        **current_graph_cache_expected(conv),
        "schema_version": GRAPH_CACHE_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "script_version": SCRIPT_VERSION,
        "atom_feature_schema_version": ATOM_FEATURE_SCHEMA_VERSION,
        "atom_feature_schema_hash": atom_feature_schema_hash(),
        "n_node_feats": conv.n_node_feats,
        "protein_extra_node_feats": conv.protein_extra_node_feats,
        "n_edge_feats": conv.n_edge_feats,
        "n_edge_feats_prot": conv.n_edge_feats_prot,
        "n_edge_feats_comp": conv.n_edge_feats_comp,
        "max_distance": args.max_distance,
        "n_distance_bins": args.n_distance_bins,
        "pocket_only": bool(args.pocket_only),
        "converter_params": {
            "pocket_only": bool(args.pocket_only),
            "max_distance": args.max_distance,
            "n_distance_bins": args.n_distance_bins,
        },
        "rdkit_version": rdkit.__version__,
        "inputs": {
            "csv_file": os.path.abspath(args.csv_file),
            "csv_sha256": sha256_file(args.csv_file),
            "mol_dict": os.path.abspath(args.mol_dict),
            "mol_dict_sha256": sha256_file(args.mol_dict),
            "graph_dict": os.path.abspath(args.graph_dict),
            "graph_dict_sha256": sha256_file(args.graph_dict),
        },
        "n_samples": int(n_total),
        "limit": args.limit if args.limit else None,
        "geometry": {
            "schema": (POSE_DISTANCE_GEOMETRY_SCHEMA
                       if args.ligand_pose_column else "none"),
            "ligand_pose_column": args.ligand_pose_column,
            "pose_selection_policy": (POSE_SELECTION_POLICY
                                      if args.ligand_pose_column else "none"),
            "row_bindings": getattr(args, "ligand_pose_bindings", None),
        },
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out_path = os.path.join(args.out_dir, GRAPH_CACHE_MANIFEST_NAME)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    print(f"[precompute] wrote manifest {out_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_file', required=True)
    parser.add_argument('--mol_dict', required=True)
    parser.add_argument('--graph_dict', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--pocket_only', type=int, default=0)
    parser.add_argument('--max_distance', type=int, default=20)
    parser.add_argument('--n_distance_bins', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0, help='调试用: 只处理前 N 条')
    parser.add_argument('--protein_col', type=str, default='Protein')
    parser.add_argument('--compound_col', type=str, default='Ligand')
    parser.add_argument(
        '--ligand_pose_column', type=str, default=None,
        help='按行读取单记录 ligand pose SDF 的CSV列；启用后每行必须有pose',
    )
    parser.add_argument('--protein_extra_node_feats', type=int, default=0)
    parser.add_argument('--protein_node_meta_pkl', type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv_file)
    if args.limit:
        df = df.head(args.limit)
    n_total = len(df)
    print(f'Samples: {n_total}')

    # pose模式是显式数据合同；任何缺列/缺路径/坏路径都不能静默退回旧图。
    if args.ligand_pose_column:
        if args.ligand_pose_column not in df.columns:
            raise ValueError(
                f"geometry mode requires CSV column {args.ligand_pose_column!r}"
            )
        samples = []
        for row_idx, row in df.iterrows():
            pose_path = resolve_ligand_pose_sdf_path(
                row[args.ligand_pose_column], args.csv_file
            )
            if not os.path.isfile(pose_path):
                raise FileNotFoundError(f"pose SDF missing at CSV row {row_idx}: {pose_path}")
            samples.append((row[args.protein_col], row[args.compound_col], pose_path))
        args.ligand_pose_bindings = [
            [str(protein), str(ligand), pose_path]
            for protein, ligand, pose_path in samples
        ]
    else:
        # 旧数据仍只需 (protein, compound)，保留原图构建路线。
        samples = [(row[args.protein_col], row[args.compound_col]) for _, row in df.iterrows()]
        args.ligand_pose_bindings = None
    assert len(samples) == n_total

    os.makedirs(args.out_dir, exist_ok=True)
    existing_tasks = [
        f for f in os.listdir(args.out_dir)
        if f.startswith('task_') and f.endswith('.pt')
    ]
    manifest_path = os.path.join(args.out_dir, GRAPH_CACHE_MANIFEST_NAME)
    if existing_tasks:
        if not os.path.isfile(manifest_path):
            raise ValueError(
                "output directory has graph tasks but no manifest; use a new cache directory"
            )
        with open(manifest_path, "r", encoding="utf-8") as handle:
            existing_manifest = json.load(handle)
        validate_graph_cache_manifest(
            existing_manifest, current_graph_cache_expected(
                    ComplexTensorConverter(
                        {}, max_distance=args.max_distance,
                        n_distance_bins=args.n_distance_bins,
                        pocket_only=bool(args.pocket_only),
                        ligand_pose_column=args.ligand_pose_column,
                        protein_extra_node_feats=args.protein_extra_node_feats,
                    )
                )
        )
        if existing_manifest.get("n_samples") != n_total:
            raise ValueError("output directory cache row count does not match the input CSV")
        if args.ligand_pose_column:
            old_bindings = (existing_manifest.get("geometry") or {}).get("row_bindings")
            if old_bindings != args.ligand_pose_bindings:
                raise ValueError(
                    "output directory pose paths or Protein/Ligand row bindings changed; "
                    "use a new cache directory"
                )
    t0 = time.time()
    TASK_CHUNK = 512  # 每个 worker 任务处理的图数
    n_tasks = (n_total + TASK_CHUNK - 1) // TASK_CHUNK
    with ProcessPoolExecutor(
            max_workers=args.num_workers,
            initializer=_init_worker,
            initargs=(args.mol_dict, args.graph_dict, args.out_dir,
                      args.max_distance, args.n_distance_bins,
                      bool(args.pocket_only), args.ligand_pose_column,
                      args.protein_extra_node_feats, args.protein_node_meta_pkl)) as ex:
        pending = []
        for i in range(n_tasks):
            out_path = os.path.join(args.out_dir, f'task_{i:05d}.pt')
            if os.path.exists(out_path):
                continue
            pending.append((i, ex.submit(
                build_chunk, (i, samples[i * TASK_CHUNK:(i + 1) * TASK_CHUNK]))))
        print(f'{n_tasks - len(pending)} tasks skipped (already done)', flush=True)
        last_print = 0
        for rank, (i, fut) in enumerate(pending):
            fut.result()  # 等顺序完成，保证文件按序落盘
            done = min((i + 1) * TASK_CHUNK, n_total)
            if time.time() - last_print >= 10 or rank == len(pending) - 1:
                elapsed = time.time() - t0
                rate = done / elapsed
                remain = n_total - done
                print(f'[{done}/{n_total}] ({rate:.0f} graphs/s, '
                      f'ETA {remain/max(rate,1)/60:.1f} min)', flush=True)
                last_print = time.time()

    # 校验任务文件数量与实际样本一致
    task_files = [f for f in os.listdir(args.out_dir) if f.startswith('task_') and f.endswith('.pt')]
    total_cached = 0
    for tf in sorted(task_files):
        items = torch.load(os.path.join(args.out_dir, tf), mmap=True, weights_only=False)
        total_cached += len(items)
    if total_cached != n_total:
        raise RuntimeError(
            f'cache sample mismatch: {total_cached} cached != {n_total} csv rows '
            f'({args.out_dir})'
        )

    write_manifest(args.out_dir, args, n_total)
    print(f'Done. {n_tasks} files in {args.out_dir}, '
          f'total {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
