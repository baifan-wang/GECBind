# GECBind: Graph–ESM–ChemBERTa Fusion for Protein–Ligand Binding Affinity Prediction

Official frozen code, curated datasets, precomputed embeddings, trained model weights, and statistical reproduction package for the manuscript:

> **GECBind: Graph–ESM–ChemBERTa Fusion with Docking-Score Pretraining and Censored Regression for *In Vitro* Herbicide Target-Site Inhibition and Mutational Resistance Prediction**  
> Baifan Wang\*, Congwei Niu, and Zhen Xi  
> *State Key Laboratory of Elemento-Organic Chemistry and Department of Chemical Biology, National Pesticide Engineering Research Center (Tianjin), Nankai University, No. 94 Weijin Road, Tianjin, 300071, China*  
> *Corresponding author: Baifan Wang (E-mail: baifan_wang@outlook.com; Tel: +86 022-23504782; Fax: +86 022-23504782)*

---

## 1. Architecture Overview (`G – E – C – Bind`)

The name **GECBind** directly maps to its four core components:

- **`G` — 2D/3D Complex Graph Encoder (`my_model.py`, `atom_features.py`, `precompute_graphs.py`)**: An 8-layer edge-updated invariant Graph Convolutional Network (GCL) operating on heterogeneous 8.0 Å binding-pocket Cα + ligand heavy-atom graphs (`66D` non-pose 2D-topology nodes for general-domain pretraining and multi-target $p\text{IC}_{50}$; `70D` 3D-pose nodes with 20-bin Euclidean distance edges and four local structural/mutational features for AHAS $pK_i$).
- **`E` — Frozen ESM-2 650M Protein Embeddings (`precompute_lm_embeddings.py`, `scripts/build_ahas_esm_caches.py`)**: Family-aligned 8.0 Å pocket pooling (`1280D` for multi-target $p\text{IC}_{50}$) or pocket pooling concatenated with clustered additive ±20-residue local $\Delta$-ESM-2 mutation shifts (`2560D` for mutant-rich AHAS panels) to prevent point-mutation dilution.
- **`C` — Frozen ChemBERTa-2 100M Ligand Embeddings (`precompute_lm_embeddings.py`)**: Final-layer mean-pooled `768D` embeddings over RDKit canonical isomeric SMILES.
- **`Bind` — Variance-Balanced Residual Fusion & Censored Regression (`my_model.py`, `train_common.py`)**: Per-branch LayerNorm with learnable scalar gates, outer-LayerNorm-free gated bottleneck fusion, linear skip-connected affinity head with `exact_mean` bias initialization, and Tobit-inspired one-sided censored Hinge-MSE loss for right-censored bioassays ($K_i > K_{\max}$ or $\text{IC}_{50} > C_{\max}$).

---

## 2. Repository Structure

```text
GECBind/
├── atom_features.py               # 66D/70D node and 27D edge complex graph featurization
├── my_dataset.py                  # PyTorch Geometric dataset, collate, and manifest verification
├── my_model.py                    # GECBind architecture (GCL + BalancedFusionMLP + BalancedAffinityHead)
├── train.py                       # Unified CLI entry point for training and inference (train / predict)
├── train_common.py                # Training loop, censored Hinge-MSE loss, BN recalibration, metrics
├── fine_tune.py                   # Transfer-learning entry point
├── precompute_graphs.py           # Offline 2D/3D complex graph cache generator
├── precompute_lm_embeddings.py    # Offline ESM-2 650M & ChemBERTa-2 100M embedding cache generator
├── lm_embedding_common.py         # Deterministic hashing and sharding utilities for LM caches
├── utils.py                       # Reproducibility, seed control, and evaluation helpers
├── scripts/                       # Dataset prep, 5-seed AHAS, cross-species blind, 65x27 atlas & pIC50 scripts
│   └── ic50/                      # Multi-target 8-family pIC50 Track A & Track B scripts
├── reproducibility/               # Paper metric audit, baseline scripts, Figures 1–8 generators, summary tables
├── data/                          # Compact manifests, external/blind panels, 65x27 matrices & pretraining audits
│   ├── ahas/                      # AHAS manifests and external Arabidopsis validation panel (exp2_85)
│   ├── cross_species_blind/       # Zero-species-overlap blind validation benchmarks & 5-seed summary tables
│   ├── targetome_65x27/           # 65-target x 27-herbicide manifests, validation sets & predicted pKi/ΔpKi/SD matrices
│   ├── ic50/                      # Eight-family pIC50 split summaries and pocket-alignment audits
│   └── audits/pretraining/        # BindingNet v2 pocket-QC stats & cross-corpus overlap-removal manifests/CSVs
├── tests/                         # Unit tests covering fusion, censored loss, graph schema, and training
├── requirements.txt               # Python package dependencies
├── SHA256SUMS.txt                 # Cryptographic checksums for frozen source files and Release v1.0.0 archives
└── LICENSE                        # MIT License
```

---

## 3. Environment Setup

Tested on Python 3.10+ with PyTorch 2.5–2.9 (CUDA 12.x, `bfloat16` mixed precision).

```bash
conda create -n gecbind python=3.10 -y
conda activate gecbind

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install GECBind dependencies
pip install -r requirements.txt

# Verify installation with unit tests
pytest tests/
```

---

## 4. Downloading Frozen Data, Embeddings, Checkpoints, and Predictions (Release `v1.0.0`)

Large binary assets are packaged into eleven archives attached to **GitHub Release `v1.0.0`** to keep `git clone` lightweight. Download and unpack them directly in the repository root:

| Archive | Contents | Unpacks To |
|---|---|---|
| `GECBind_pretrained_checkpoints_v1.0.0.tar.gz` | AutoDock Vina docking (`docking_pretrain_full`, `docking_pg_pretrain_full`; $\le 500$ ligands/receptor), BindingNet v2 $K_d/K_i$ ($193,024$ rows) & $\text{IC}_{50}$ ($465,087$ rows), and `Docking → Kd/Ki` checkpoints | `checkpoints/`, `runs/bindingnet_kdki_docking_v2/` |
| `GECBind_ahas_exp2_85_docking_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for primary **Docking + 70D (`m=0.0`)** and **Docking + 66D (`m=0.5`)** on `splits_exp2_85` | `runs/p2f_docking_p1{a,b}_*` |
| `GECBind_ahas_exp2_85_dockpg_scratch_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for `Docking_pg + 66D` and **From-Scratch GECBind (70D, `m=0.0`)** on `splits_exp2_85` | `runs/p2f_docking_pg_*`, `runs/p2s_scratch_*` |
| `GECBind_ahas_exp2_85_kikd_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for `BindingNet Kd/Ki` initialization (`66D` & `70D`) on `splits_exp2_85` | `runs/p2e_*` |
| `GECBind_ahas_remediation_p2b_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for `splits_cleaned` AHAS remediation (`66D` & `70D`) | `runs/p2b_*` |
| `GECBind_ahas_remediation_p2c_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for the `+507 non-AHAS` WT augmentation control | `runs/p2c_*` |
| `GECBind_ahas_twostage_p2g_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for two-stage `Docking → Kd/Ki → AHAS` transfer | `runs/p2g_*` |
| `GECBind_ic50_checkpoints_v1.0.0.tar.gz` | 5-seed `best_val.pth` weights for Track B (`B0–B3` + `Docking B1`) and Track A across eight herbicide target families | `runs/ic50_track_*` |
| `GECBind_datasets_and_embeddings_v1.0.0.tar.gz` | Curated AHAS (`splits_cleaned`, `splits_exp2_85`, `ind35`, `exp2_85`, docked 3D poses, receptors, `pose_graph_dict*.pkl`, `embedding_cache/`) and eight-family `ic50_10328` splits, reference pocket graphs, and LM caches | `assets/ahas_2448/`, `assets/ic50_10328/` |
| `GECBind_paper_predictions_v1.0.0.tar.gz` | Row-level validation, test, and external prediction CSVs + `training_report.json` + `breakdown.json` for all internal/external paper arms and summary JSON tables | `runs/`, `manuscript/tables/` |
| `GECBind_cross_species_and_targetome_v1.0.0.tar.gz` | Cross-kingdom zero-species-overlap AHAS blind benchmark & 65-target × 27-herbicide targetome structures, 3D pocket graph dicts, LM embedding caches, and frozen 5-seed predictions | `assets/cross_species_blind/`, `assets/targetome_65x27/`, `runs/cross_species_blind/`, `runs/targetome_65x27_atlas/` |

```bash
# Example using GitHub CLI (after gh auth login)
gh release download v1.0.0 --dir release_downloads

# Verify SHA-256 checksums
sha256sum -c SHA256SUMS.txt --ignore-missing

# Extract all archives into the repository root
for f in release_downloads/GECBind_*_v1.0.0.tar.gz; do
    tar -xzf "$f"
done
```

> **Public Foundation Models**: Offline ESM-2 and ChemBERTa-2 embeddings for all benchmark proteins and ligands are already included in `GECBind_datasets_and_embeddings_v1.0.0.tar.gz`. To embed *new* proteins or ligands from scratch, download [`facebook/esm2_t33_650M_UR50D`](https://huggingface.co/facebook/esm2_t33_650M_UR50D) and [`DeepChem/ChemBERTa-100M-MLM`](https://huggingface.co/DeepChem/ChemBERTa-100M-MLM) from HuggingFace and run `precompute_lm_embeddings.py`.

---

## 5. Quick Start: Inference & Reproduction

### 5.1. Step 1 — Precompute Graph Caches (from Unpacked Datasets)

Graph caches are deterministically built from `assets/` via `precompute_graphs.py` (omitted from Release tarballs to save ~15 GB):

```bash
# Example: build 70D 3D-pose graph caches for AHAS seed 20261112 and external panel exp2_85
for SPLIT in train val test; do
  python precompute_graphs.py     --csv_file assets/ahas_2448/splits_exp2_85/seed_20261112/${SPLIT}_geometry.csv     --mol_dict assets/ahas_2448/herb_assets/herbicide_mol_dict.pkl     --graph_dict assets/ahas_2448/pose_graph_dict_extra106.pkl     --protein_node_meta_pkl assets/ahas_2448/protein_graph_node_meta_extra106.pkl     --protein_extra_node_feats 4     --ligand_pose_column ligand_pose_sdf     --pocket_only 0 --max_distance 20 --n_distance_bins 20     --out_dir assets/ahas_2448/graph_cache_feat4_8A_exp2_85/seed_20261112/${SPLIT}
done

python precompute_graphs.py   --csv_file assets/ahas_2448/independent_exp2_85/independent_exp2_85_geometry.csv   --mol_dict assets/ahas_2448/herb_assets/herbicide_mol_dict.pkl   --graph_dict assets/ahas_2448/pose_graph_dict_extra106.pkl   --protein_node_meta_pkl assets/ahas_2448/protein_graph_node_meta_extra106.pkl   --protein_extra_node_feats 4   --ligand_pose_column ligand_pose_sdf   --pocket_only 0 --max_distance 20 --n_distance_bins 20   --out_dir assets/ahas_2448/graph_cache_feat4_8A_exp2_85/independent_exp2_85
```

### 5.2. Inference on External *A. thaliana* AHAS Panel (`exp2_85`)

Run inference with the released Docking-pretrained 70D checkpoint (`seed_20261112`):

```bash
python train.py predict   --modalities full   --data assets/ahas_2448/independent_exp2_85/independent_exp2_85_geometry.csv   --cache_dir assets/ahas_2448/graph_cache_feat4_8A_exp2_85/independent_exp2_85   --mol_dict assets/ahas_2448/herb_assets/herbicide_mol_dict.pkl   --graph_dict assets/ahas_2448/pose_graph_dict_extra106.pkl   --protein_embedding_cache assets/ahas_2448/embedding_cache/proteins_pocket_delta20_2560   --protein_embedding_dim 2560   --ligand_embedding_cache assets/ahas_2448/embedding_cache/ligands   --protein_key_map_csv assets/ahas_2448/herb_assets/protein_key_map.csv   --ligand_key_map_csv assets/ahas_2448/herb_assets/ligand_key_map.csv   --ligand_pose_column ligand_pose_sdf   --protein_extra_node_feats 4   --protein_node_meta_pkl assets/ahas_2448/protein_graph_node_meta_extra106.pkl   --checkpoint_dir runs/p2f_docking_p1b_feat4_m0_exp2_85/seed_20261112/checkpoints   --out pred_exp2_85_seed20261112.csv
```

### 5.3. Training GECBind from Pretrained Checkpoints

#### A. AHAS 3D-Pose Fine-Tuning (Docking-Pretrained 70D, Censored Hinge-MSE $m=0.0$)

```bash
python train.py train   --project p2f_docking_p1b_feat4_m0_exp2_85   --run_name seed_20261112   --train_csv_file assets/ahas_2448/splits_exp2_85/seed_20261112/train_geometry.csv   --validation_csv_file assets/ahas_2448/splits_exp2_85/seed_20261112/val_geometry.csv   --data assets/ahas_2448/splits_exp2_85/seed_20261112/test_geometry.csv   --train_cache assets/ahas_2448/graph_cache_feat4_8A_exp2_85/seed_20261112/train   --val_cache assets/ahas_2448/graph_cache_feat4_8A_exp2_85/seed_20261112/val   --test_cache assets/ahas_2448/graph_cache_feat4_8A_exp2_85/seed_20261112/test   --mol_dict assets/ahas_2448/herb_assets/herbicide_mol_dict.pkl   --graph_dict assets/ahas_2448/pose_graph_dict_extra106.pkl   --protein_embedding_cache assets/ahas_2448/embedding_cache/proteins_pocket_delta20_2560   --protein_embedding_dim 2560   --ligand_embedding_cache assets/ahas_2448/embedding_cache/ligands   --protein_key_map_csv assets/ahas_2448/herb_assets/protein_key_map.csv   --ligand_key_map_csv assets/ahas_2448/herb_assets/ligand_key_map.csv   --ligand_pose_column ligand_pose_sdf   --pocket_only 0 --protein_extra_node_feats 4   --protein_node_meta_pkl assets/ahas_2448/protein_graph_node_meta_extra106.pkl   --graph_pool_mode mean --modalities full   --fusion_mode balanced_residual   --censored_loss --censored_weight 1.0 --censored_margin 0.0   --init_checkpoint checkpoints/docking_pretrain_full/best_val.pth   --checkpoint_dir runs/p2f_docking_p1b_feat4_m0_exp2_85/seed_20261112/checkpoints   --epochs 120 --batch_size 64 --grad_accum 1   --lr_graph 1e-4 --lr_proj 5e-4 --lr_head 5e-4   --weight_decay 1e-5 --dropout 0.1 --grad_clip 5.0   --freeze_graph_epochs 0 --lr_scheduler cosine --warmup_epochs 5 --min_lr_ratio 0.05   --early_stop_patience 20 --best_metric val_rmse --init_head_bias exact_mean   --bn_calibration_samples 4096 --seed 20261112
```

#### B. Multi-Target Eight-Family Herbicide $p\text{IC}_{50}$ (Track B, 5 Seeds)

```bash
# Build 5-seed pair- and assay-group-disjoint caches, then run Track B
python scripts/ic50/prepare_track_b_caches.py
python scripts/ic50/run_ic50_track_b.py
```

#### C. Zero-Species-Overlap Cross-Kingdom AHAS Blind Validation & 65 × 27 Targetome Atlas

Machine-readable CSV matrices (`gecbind_targetome_65x27_pKi.csv`, `gecbind_targetome_65x27_delta_vs_AtWT.csv`, `gecbind_targetome_65x27_sd.csv`, and `gecbind_targetome_65x27_pKi_scratch.csv`) and blind-validation summary tables are tracked directly under `data/targetome_65x27/matrices/` and `data/cross_species_blind/`. After unpacking `GECBind_cross_species_and_targetome_v1.0.0.tar.gz` and the checkpoint archives, full zero-retraining inference can be reproduced via:

```bash
python scripts/run_cross_species_blind_eval.py
python scripts/run_targetome_65x27_atlas.py
```

#### D. Reproducing All Tables, Baselines, and Figures from Released Predictions

After unpacking the Release `v1.0.0` prediction and dataset archives:

```bash
# Recompute exact vs. censored metrics, ΔpKi shifts, paired t-tests, and 10,000-replicate block bootstrap
python reproducibility/recompute_review_metrics.py

# Re-run 5-seed non-pretrained tabular/LM baselines (Per-Herbicide Mean, Ridge, HistGBDT)
python reproducibility/run_tabular_baselines_5seed.py

# Regenerate all publication figures (Figures 1–8)
python reproducibility/generate_fig_curation.py
python reproducibility/generate_all_figures.py
python reproducibility/generate_v4_figures.py
python reproducibility/generate_fig6_targetome_v4.py
```

---

## 6. Key Benchmark Results Summary

| Benchmark & Evaluation Split | Primary Model | Primary Exact / Blind Metric (5-Seed Mean ± SD) | Comparator |
|---|---|---|---|
| Internal AHAS $pK_i$ (`splits_cleaned`, $n=2,415$) | GECBind (70D, $m=0.0$) | **RMSE = 0.9434 ± 0.0417** ($R^2 = 0.4587$) | Unremediated baseline: 1.2673 ($R^2 = 0.0271$, $p = 5.71 \times 10^{-4}$) |
| External *A. thaliana* AHAS (`exp2_85`, Exact-82) | GECBind (Docking + 70D) | **RMSE = 0.8218 ± 0.0773** ($r = 0.7711$, $\Delta pK_i$ RMSE = **1.0298**) | BindingNet $K_d/K_i$ init: 1.1683 ($p = 7.42 \times 10^{-4}$); Scratch: 0.9615 ($p = 0.0136$) |
| Unseen-Species AHAS Blind (`n=21` Mut–WT; `n=21` *in vivo* plant) | Frozen GECBind (Docking + 70D) | **Enzymatic AUROC = 0.80 ± 0.05** (ens. **0.83**, **90.0%** dir.); **Plant *in vivo* AUROC = 0.86 ± 0.07** (ens. **0.91**) | BindingNet $K_d/K_i$ init: 0.70 ± 0.05 (ens. 0.74, $p = 0.049$); Plant *in vivo* ens. 0.76 |
| Cross-Kingdom AHAS Targetome Atlas ($65 \times 27 = 1,755$) | Frozen GECBind (Docking + 70D, 5-seed ens.) | WT crops **5.41 ± 0.68** vs. WT weeds **5.38 ± 0.68**; Res. weeds **4.34 ± 0.90**; Fungi **5.63 ± 0.63**; Bacteria **3.62 ± 0.93** | Unified 5-family profiling without per-chemotype refitting |
| Eight-Family Herbicide $p\text{IC}_{50}$ (`ic50_10328`, Track B) | GECBind (Docking B1, 1280D) | **Micro RMSE = 0.5182 ± 0.0150** ($R^2 = 0.7699$) | Legacy B0: 0.6189; BN-IC50 B1: 0.5392 ($p = 1.49 \times 10^{-3}$) |

---

## 7. Citation & License

This repository is released under the **MIT License**. If you use GECBind, its curated herbicide resistance datasets, or pretrained weights in your research, please cite:

```bibtex
@article{wang2026gecbind,
  title   = {GECBind: Graph--ESM--ChemBERTa Fusion with Docking-Score Pretraining and Censored Regression for In Vitro Herbicide Target-Site Inhibition and Mutational Resistance Prediction},
  author  = {Wang, Baifan and Niu, Congwei and Xi, Zhen},
  journal = {Journal of Agricultural and Food Chemistry},
  year    = {2026}
}
```

## 8. Acknowledgments

This work was supported by the National Key Research and Development Program of China (No. 2023YFD1700500 to Z.X.). We are grateful to the National Supercomputing Center in Tianjin for providing computational resources.
