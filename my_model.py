import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F
import hashlib
import json
import os
from typing import Optional

from atom_features import atom_feature_schema_hash
from my_dataset import ComplexTensorConverter, DATASET_VERSION
from utils import GNN

MULTIMODAL_MODEL_ARCH = "multimodal_affinity"
GRAPH_ONLY_MODEL_ARCH = "multimodal_affinity_graph_only"
VALID_MODALITIES = ("graph", "graph_esm", "graph_chemberta", "full")
VALID_FUSION_MODES = ("legacy", "balanced_residual")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def embedding_manifest_sha256(cache_dir: str) -> str:
    """嵌入缓存 manifest.json 文件内容哈希（与 L01/L02 记录一致）。"""
    return sha256_file(os.path.join(cache_dir, "manifest.json"))


def embedding_model_metadata(manifest: Optional[dict], embedding_dim: Optional[int]) -> Optional[dict]:
    """从嵌入缓存 manifest 提取 checkpoint 元数据（计划 9.3）。"""
    if manifest is None:
        return None
    return {
        "model_name": manifest.get("model_name"),
        "model_revision": manifest.get("model_revision"),
        "tokenizer_revision": manifest.get("tokenizer_revision"),
        "pooling": manifest.get("pooling"),
        "exclude_bos_eos": manifest.get("exclude_bos_eos"),
        "max_length": manifest.get("max_length"),
        "long_input_strategy": manifest.get("long_input_strategy"),
        "cache_dtype": manifest.get("cache_dtype"),
        "embedding_dim": embedding_dim,
        "manifest_sha256": manifest.get("manifest_sha256"),
    }

class BS1SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d；batch size 1 训练时显式回退到 running statistics。

    P04: 计划 5.3 要求 batch size 1 训练前向/反向通过，而 BatchNorm1d 在
    batch size 1 训练模式会抛错。此模块在 self.training 且 batch size == 1 时
    使用 F.batch_norm(training=False)（running stats），其余行为与标准 BN 一致。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,  # 不更新 running stats
                0.0,
                self.eps,
            )
        return super().forward(x)


class ResidualBlock(nn.Module):
    """优化的残差块，具有更高效的内存使用和计算"""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.activation = nn.SiLU()
        # 使用更高效的短路连接实现
        self.shortcut = (
            nn.Linear(in_features, out_features) 
            if in_features != out_features 
            else nn.Identity()
        )
        # 保持原始 BatchNorm 语义（LayerNorm 逐样本归一化会导致表示塌缩，
        # 见 run_records/p04.md）；bs=1 由 BS1SafeBatchNorm1d 显式处理
        self.bn = BS1SafeBatchNorm1d(out_features)
        
        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """使用Kaiming初始化"""
        nn.init.kaiming_normal_(self.fc.weight, mode='fan_in', nonlinearity='leaky_relu')
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
        if isinstance(self.shortcut, nn.Linear):
            nn.init.kaiming_normal_(self.shortcut.weight, mode='fan_in', nonlinearity='linear')
            if self.shortcut.bias is not None:
                nn.init.zeros_(self.shortcut.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.fc(x)
        out = self.bn(out)  # 在激活前应用BN
        out = self.activation(out)
        return out + identity

class MyEncoderComplex(nn.Module):
    """优化的复合编码器，具有更高效的GNN处理和残差连接"""
    def __init__(
        self,
        n_node_feats: int,
        n_edge_feats: int,
        n_graph_layers: int,
        n_hidden_feats: int,
        n_out_feats: int,
        n_residual_blocks: int = 5,
        graph_pool_mode: str = "mean",
    ):
        super().__init__()
        if graph_pool_mode not in ("mean", "pocket_attn"):
            raise ValueError(f"invalid graph_pool_mode={graph_pool_mode!r}")
        self.nfeat = n_hidden_feats
        self.graph_pool_mode = graph_pool_mode
        
        # 优化GNN初始化
        self.gnn = GNN(
            n_node_feats, 
            n_edge_feats, 
            self.nfeat, 
            out_node_nf=self.nfeat, 
            n_layers=n_graph_layers
        )

        if self.graph_pool_mode == "pocket_attn":
            self.pool_attn = nn.Linear(self.nfeat, 1)
            self.pool_proj = nn.Sequential(
                nn.Linear(3 * self.nfeat, self.nfeat),
                nn.SiLU(),
                nn.Linear(self.nfeat, self.nfeat),
                nn.LayerNorm(self.nfeat),
            )
            self.pool_residual_scale = nn.Parameter(torch.tensor(0.1))
        
        # 使用ModuleList代替Sequential，更灵活高效
        self.res_blocks = nn.ModuleList([
            ResidualBlock(self.nfeat, self.nfeat) 
            for _ in range(n_residual_blocks)
        ])
        
        self.final_fc = nn.Linear(self.nfeat, n_out_feats)
        
        # 初始化最终层权重
        nn.init.kaiming_normal_(self.final_fc.weight, mode='fan_in', nonlinearity='linear')
        if self.final_fc.bias is not None:
            nn.init.zeros_(self.final_fc.bias)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None):
        h_in = h
        # GNN处理
        h = self.gnn(h_in, edge_index, edge_attr, node_mask, edge_mask)[0]
        
        # 优化池化操作
        if node_mask is not None:
            h_mean = (h * node_mask).sum(dim=1) / node_mask.sum(dim=1).clamp(min=1.0)
        else:
            h_mean = torch.mean(h, dim=1)

        if self.graph_pool_mode == "pocket_attn":
            nm = node_mask if node_mask is not None else torch.ones_like(h_in[:, :, :1])
            is_prot = (h_in[:, :, 0:1] > 0.5).float() * nm
            is_lig = (h_in[:, :, 1:2] > 0.5).float() * nm
            if h_in.shape[-1] > 66:
                pocket_nodes = (h_in[:, :, 66:67] > 0.5).float() * is_prot
                has_pocket = pocket_nodes.sum(dim=1, keepdim=True) > 0.5
                prot_core = torch.where(has_pocket, pocket_nodes, is_prot)
            else:
                prot_core = is_prot
            h_prot = (h * prot_core).sum(dim=1) / prot_core.sum(dim=1).clamp(min=1.0)
            h_lig = (h * is_lig).sum(dim=1) / is_lig.sum(dim=1).clamp(min=1.0)
            attn_logits = self.pool_attn(h).masked_fill(nm < 0.5, -1e4)
            attn_weights = torch.softmax(attn_logits, dim=1) * nm
            attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            h_attn = (h * attn_weights).sum(dim=1)
            h_focus = self.pool_proj(torch.cat([h_attn, h_prot, h_lig], dim=-1))
            h = h_mean + self.pool_residual_scale * h_focus
        else:
            h = h_mean
        
        # 残差块处理
        for block in self.res_blocks:
            h = block(h)
            
        return self.final_fc(h)

def create_model(config, mol_dict=None):
    complexTensorConverter = ComplexTensorConverter(
        mol_dict if mol_dict is not None else {},
        max_distance=config.max_distance,
        n_distance_bins=config.n_distance_bins
    )
    return MyEncoderComplex(
        n_node_feats=complexTensorConverter.n_node_feats,
        n_edge_feats=complexTensorConverter.n_edge_feats,
        n_graph_layers=config.n_graph_layers,
        n_hidden_feats=config.n_hidden_feats,
        n_out_feats=config.n_latent_feats,
        n_residual_blocks=getattr(config, 'n_residual_blocks', 5)  # 提供默认值
    )



class MyDecoderC(nn.Module):
    """基于多层全连接网络的解码器，优化后的实现
    
    优化点：
    1. 使用ModuleList代替Sequential，更灵活且更符合PyTorch最佳实践
    2. 添加了批量归一化层(BatchNorm)以提高训练稳定性
    3. 实现了权重初始化
    4. 添加了类型提示
    5. 优化了层构建逻辑
    """
    def __init__(self, n_in_feats: int, n_hidden_feats: int, n_out_feats: int, n_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # 输入层
        self.layers.append(nn.Linear(n_in_feats, n_hidden_feats))
        self.layers.append(BS1SafeBatchNorm1d(n_hidden_feats))
        self.layers.append(nn.SiLU())
        
        # 隐藏层
        for _ in range(n_layers - 2):
            self.layers.append(nn.Linear(n_hidden_feats, n_hidden_feats))
            self.layers.append(BS1SafeBatchNorm1d(n_hidden_feats))
            self.layers.append(nn.SiLU())
        
        # 输出层
        self.layers.append(nn.Linear(n_hidden_feats, n_out_feats))
        
        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """使用Kaiming初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        for layer in self.layers:
            h = layer(h)
        return h


# ---------------------------------------------------------------------------
# M01: 统一多模态模型（计划 4.2 / 9）
# ---------------------------------------------------------------------------


class ProjectionBlock(nn.Module):
    """语言嵌入投影：LayerNorm → Linear → SiLU（计划 4.2，bs=1 安全）。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc = nn.Linear(in_dim, out_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.fc(self.norm(x))))


class FusionResidualMLP(nn.Module):
    """残差 MLP：shortcut 投影 + 双层 MLP，输出 LayerNorm（bs=1 安全）。"""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.shortcut = nn.Linear(in_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.shortcut(x) + self.mlp(x))


class AffinityHead(nn.Module):
    """亲和力回归头：512 → hidden → 1（LayerNorm，bs=1 安全）。"""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class BalancedFusionMLP(nn.Module):
    """分支均衡融合块：分支独立归一化 + 可学习尺度权重 + 有界非线性残差与线性直通。"""

    def __init__(self, branch_dim: int, n_branches: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.branch_dim = branch_dim
        self.n_branches = n_branches
        self._branch_norm_scale = float(n_branches) ** -0.5
        in_dim = branch_dim * n_branches
        bottleneck_dim = max(hidden_dim // 2, 1)
        self.branch_norms = nn.ModuleList([nn.LayerNorm(branch_dim) for _ in range(n_branches)])
        self.branch_scales = nn.Parameter(torch.ones(n_branches))
        self.shortcut = nn.Linear(in_dim, hidden_dim)
        # 仅对非线性残差支路做瓶颈+LayerNorm+小尺度门控，防止分布外样本幅度爆炸同时保留 shortcut 线性可读性
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.residual_scale = nn.Parameter(torch.full((hidden_dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, self.branch_dim, dim=-1)
        balanced = torch.cat(
            [norm(c) * scale for norm, c, scale in zip(self.branch_norms, chunks, self.branch_scales)],
            dim=-1,
        ) * self._branch_norm_scale
        return self.shortcut(balanced) + self.residual_scale * self.mlp(balanced)


class BalancedAffinityHead(nn.Module):
    """带线性直通跳连的回归头（保留线性可读性与绝对幅度信号）。"""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.skip_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # 放最后保证 calibrate_head_bias 更新 linear_skip.bias
        self.linear_skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_skip(self.skip_dropout(x)) + self.mlp(x)


class MultimodalAffinityModel(nn.Module):
    """统一多模态模型（计划 4.1/4.2/9）。

    - graph_only=True：只用图分支 → affinity head（E01 的 A 臂）。
    - 三路组合：图 embedding + ESM/ChemBERTa 投影 → 拼接 → 残差 MLP → head。
    - 训练/验证/预测共用同一 forward 入口。
    - 关键元数据保存在 self.config_meta，加载时严格校验（计划 9.3）。
    """

    def __init__(
        self,
        config,
        protein_embedding_manifest: Optional[dict] = None,
        ligand_embedding_manifest: Optional[dict] = None,
    ):
        super().__init__()
        # modalities: graph | graph_esm | graph_chemberta | full
        if getattr(config, "graph_only", False):
            self.modalities = "graph"
        else:
            self.modalities = getattr(config, "modalities", "full")
        if self.modalities not in VALID_MODALITIES:
            raise ValueError(f"invalid modalities={self.modalities!r}")
        self.graph_only = self.modalities == "graph"
        self.n_node_feats = int(getattr(config, "n_node_feats", 66))
        self.n_edge_feats = int(getattr(config, "n_edge_feats", 27))
        self.n_graph_layers = int(getattr(config, "n_graph_layers", 8))
        self.n_hidden_feats = int(getattr(config, "n_hidden_feats", 64))
        self.n_latent_feats = int(getattr(config, "n_latent_feats", 512))
        self.n_residual_blocks = int(getattr(config, "n_residual_blocks", 5))
        self.protein_embedding_dim = int(getattr(config, "protein_embedding_dim", 1280))
        self.ligand_embedding_dim = int(getattr(config, "ligand_embedding_dim", 768))
        self.fusion_dim = int(getattr(config, "fusion_dim", 512))
        self.head_hidden = int(getattr(config, "head_hidden", 128))
        self.dropout = float(getattr(config, "dropout", 0.1))
        self.fusion_mode = str(getattr(config, "fusion_mode", "legacy"))
        self.graph_pool_mode = str(getattr(config, "graph_pool_mode", "mean"))
        if self.fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(f"invalid fusion_mode={self.fusion_mode!r}")
        if self.n_latent_feats != self.fusion_dim:
            raise ValueError(
                "n_latent_feats must equal fusion_dim: graph embeddings are passed "
                f"directly to fusion/head ({self.n_latent_feats} != {self.fusion_dim})"
            )

        self.graph_encoder = MyEncoderComplex(
            n_node_feats=self.n_node_feats,
            n_edge_feats=self.n_edge_feats,
            n_graph_layers=self.n_graph_layers,
            n_hidden_feats=self.n_hidden_feats,
            n_out_feats=self.n_latent_feats,
            n_residual_blocks=self.n_residual_blocks,
            graph_pool_mode=self.graph_pool_mode,
        )
        self.use_protein = self.modalities in ("graph_esm", "full")
        self.use_ligand = self.modalities in ("graph_chemberta", "full")
        if self.use_protein:
            self.protein_projection = ProjectionBlock(
                self.protein_embedding_dim, self.fusion_dim, self.dropout
            )
        if self.use_ligand:
            self.ligand_projection = ProjectionBlock(
                self.ligand_embedding_dim, self.fusion_dim, self.dropout
            )
        n_modalities = 1 + int(self.use_protein) + int(self.use_ligand)
        if n_modalities > 1:
            if self.fusion_mode == "balanced_residual":
                self.fusion = BalancedFusionMLP(
                    self.fusion_dim, n_modalities, self.fusion_dim, self.dropout
                )
            else:
                self.fusion = FusionResidualMLP(
                    self.fusion_dim * n_modalities, self.fusion_dim, self.dropout
                )
        if self.fusion_mode == "balanced_residual":
            self.head = BalancedAffinityHead(self.fusion_dim, self.head_hidden, self.dropout)
        else:
            self.head = AffinityHead(self.fusion_dim, self.head_hidden, self.dropout)
        self.use_delta_aux = bool(getattr(config, "delta_aux", False))
        self.delta_head = (
            torch.nn.Linear(self.fusion_dim, 1) if self.use_delta_aux else None
        )

        self.config_meta = self._build_config_meta(
            config, protein_embedding_manifest, ligand_embedding_manifest
        )

    def _build_config_meta(self, config, pe_manifest, le_manifest):
        meta = {
            "model_arch": (
                GRAPH_ONLY_MODEL_ARCH if self.graph_only else MULTIMODAL_MODEL_ARCH
            ),
            "modalities": self.modalities,
            "graph_only": self.graph_only,
            "n_node_feats": self.n_node_feats,
            "n_edge_feats": self.n_edge_feats,
            "n_graph_layers": self.n_graph_layers,
            "n_hidden_feats": self.n_hidden_feats,
            "n_latent_feats": self.n_latent_feats,
            "n_residual_blocks": self.n_residual_blocks,
            "protein_embedding_dim": self.protein_embedding_dim,
            "ligand_embedding_dim": self.ligand_embedding_dim,
            "fusion_dim": self.fusion_dim,
            "head_hidden": self.head_hidden,
            "dropout": self.dropout,
            "atom_feature_schema_hash": atom_feature_schema_hash(),
            "dataset_version": DATASET_VERSION,
        }
        geometry_schema = getattr(config, "interaction_geometry_schema", None)
        if geometry_schema:
            meta["interaction_geometry_schema"] = geometry_schema
        if self.fusion_mode != "legacy":
            meta["fusion_mode"] = self.fusion_mode
        if self.graph_pool_mode != "mean":
            meta["graph_pool_mode"] = self.graph_pool_mode
        if self.use_delta_aux:
            meta["delta_aux"] = True
        if self.use_protein:
            meta["protein_embedding"] = embedding_model_metadata(
                pe_manifest, self.protein_embedding_dim
            )
        else:
            meta["protein_embedding"] = None
        if self.use_ligand:
            meta["ligand_embedding"] = embedding_model_metadata(
                le_manifest, self.ligand_embedding_dim
            )
        else:
            meta["ligand_embedding"] = None
        # 结构字段（加载时严格校验）；CSV 路径/种子/affinity 属运行级元数据，
        # 由训练脚本写入 extra_meta，预测时允许不同的数据文件与无标签输入。
        for key in ("protein_column", "compound_column", "uni_prot_column"):
            if hasattr(config, key):
                val = getattr(config, key)
                if isinstance(val, (list, tuple)):
                    val = list(val)
                meta[key] = val
        return meta

    def forward(
        self,
        graph_tensors,
        protein_embedding: Optional[torch.Tensor] = None,
        ligand_embedding: Optional[torch.Tensor] = None,
        want_delta: bool = False,
    ) -> torch.Tensor:
        """统一前向入口：prediction = model(graph_tensors, protein_embedding, ligand_embedding)。

        `want_delta=True` 时额外返回辅助头的 Δ 预测（相对匹配野生型的差值），
        仅用于训练期辅助监督；推理始终用主头。
        """
        fused = self._fuse(graph_tensors, protein_embedding, ligand_embedding)
        pred = self.head(fused)
        if not want_delta:
            return pred
        if self.delta_head is None:
            raise ValueError("want_delta requires the delta auxiliary head")
        return pred, self.delta_head(fused)

    def _fuse(
        self,
        graph_tensors,
        protein_embedding: Optional[torch.Tensor] = None,
        ligand_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """校验各模态并返回喂给输出头的融合表示。"""
        graph_emb = self.graph_encoder(*graph_tensors)
        if self.graph_only:
            return graph_emb
        if self.use_protein and protein_embedding is None:
            raise ValueError(
                f"modalities={self.modalities} requires protein_embedding"
            )
        if self.use_ligand and ligand_embedding is None:
            raise ValueError(
                f"modalities={self.modalities} requires ligand_embedding"
            )
        if (not self.use_protein) and protein_embedding is not None:
            raise ValueError(
                f"modalities={self.modalities} does not use protein_embedding"
            )
        if (not self.use_ligand) and ligand_embedding is not None:
            raise ValueError(
                f"modalities={self.modalities} does not use ligand_embedding"
            )
        if self.use_protein and protein_embedding.shape[-1] != self.protein_embedding_dim:
            raise ValueError(
                f"protein_embedding dim {protein_embedding.shape[-1]} != "
                f"{self.protein_embedding_dim}"
            )
        if self.use_ligand and ligand_embedding.shape[-1] != self.ligand_embedding_dim:
            raise ValueError(
                f"ligand_embedding dim {ligand_embedding.shape[-1]} != "
                f"{self.ligand_embedding_dim}"
            )
        parts = [graph_emb]
        if self.use_protein:
            parts.append(
                self.protein_projection(protein_embedding.to(dtype=graph_emb.dtype))
            )
        if self.use_ligand:
            parts.append(
                self.ligand_projection(ligand_embedding.to(dtype=graph_emb.dtype))
            )
        return self.fusion(torch.cat(parts, dim=-1))


def create_multimodal_model(
    config,
    protein_cache_dir: Optional[str] = None,
    ligand_cache_dir: Optional[str] = None,
):
    """构建 MultimodalAffinityModel，并从嵌入缓存 manifest 填充元数据。

    传入 cache_dir 时读取 manifest.json 并计算文件哈希（计划 9.3 的
    embedding manifest 哈希）。
    """
    pe_manifest = None
    le_manifest = None
    modalities = getattr(config, "modalities", "full")
    if getattr(config, "graph_only", False):
        modalities = "graph"
    if protein_cache_dir and modalities in ("graph_esm", "full"):
        with open(os.path.join(protein_cache_dir, "manifest.json"), "r", encoding="utf-8") as f:
            pe_manifest = json.load(f)
        pe_manifest["manifest_sha256"] = embedding_manifest_sha256(protein_cache_dir)
    if ligand_cache_dir and modalities in ("graph_chemberta", "full"):
        with open(os.path.join(ligand_cache_dir, "manifest.json"), "r", encoding="utf-8") as f:
            le_manifest = json.load(f)
        le_manifest["manifest_sha256"] = embedding_manifest_sha256(ligand_cache_dir)
    return MultimodalAffinityModel(config, pe_manifest, le_manifest)


def multimodal_config_meta_mismatches(model_meta: dict, expected: dict) -> list:
    """返回两套 config_meta 的差异列表；空列表表示严格一致。"""
    errors = []
    keys = sorted(set(model_meta) | set(expected))
    for key in keys:
        if model_meta.get(key) != expected.get(key):
            errors.append(
                f"{key}: checkpoint={model_meta.get(key)!r} "
                f"expected={expected.get(key)!r}"
            )
    return errors


def save_multimodal_checkpoint(
    path: str, model: MultimodalAffinityModel, optimizer=None, epoch: int = 0,
    extra_meta: Optional[dict] = None, extra_state: Optional[dict] = None
) -> dict:
    """保存统一多模态 checkpoint（含严格元数据与模型配置）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cp = {
        "model_arch": model.config_meta.get("model_arch"),
        "model_config": model.config_meta,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "extra_meta": extra_meta,
    }
    if extra_state is not None:
        cp["extra_state"] = extra_state
    torch.save(cp, path)
    return cp


def load_multimodal_checkpoint(
    path: str,
    model: MultimodalAffinityModel,
    device=None,
    expected_extra_meta: Optional[dict] = None,
    allow_embedding_cache_mismatch: bool = False,
    allow_projection_dim_mismatch: bool = False,
    allow_geometry_semantic_mismatch: bool = False,
    allow_fusion_arch_mismatch: bool = False,
    allow_graph_arch_mismatch: bool = False,
    allow_delta_aux_mismatch: bool = False,
    reinit_fusion_head: bool = False,
) -> dict:
    """严格加载：model_arch、model_config 必须与当前模型完全一致；
    extra_meta 中的键若出现在 checkpoint 中必须匹配。不使用 strict=False。

    allow_embedding_cache_mismatch=True 时（仅用于跨数据集推理），放宽
    protein/ligand 嵌入子配置中的运行级缓存参数（manifest_sha256、
    max_length、long_input_strategy、cache_dtype、tokenizer_revision、
    pooling）比较：嵌入缓存内容允许不同（如用预训练权重预测新数据），
    但模型名/模型权重 revision/维度等仍严格校验。

    allow_projection_dim_mismatch=True 时（仅用于新特征实验），额外放宽
    embedding_dim 比较，并把维度不匹配的投影层视为可重新初始化（其余参数
    仍严格加载）。
    """
    cp = torch.load(path, map_location=device or "cpu", weights_only=False)
    if cp.get("model_arch") != model.config_meta.get("model_arch"):
        raise ValueError(
            f"checkpoint model_arch {cp.get('model_arch')!r} != "
            f"{model.config_meta.get('model_arch')!r}"
        )
    model_config = cp.get("model_config", {})
    expected_config = model.config_meta
    fusion_mode_differs = (
        model_config.get("fusion_mode", "legacy")
        != expected_config.get("fusion_mode", "legacy")
    )
    should_reinit_fusion_head = bool(
        reinit_fusion_head or (allow_fusion_arch_mismatch and fusion_mode_differs)
    )
    if allow_embedding_cache_mismatch:
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        for key in ("protein_embedding", "ligand_embedding"):
            for meta in (model_config, expected_config):
                emb = meta.get(key)
                if isinstance(emb, dict):
                    for ignore in ("manifest_sha256", "max_length",
                                   "long_input_strategy", "cache_dtype",
                                   "tokenizer_revision", "pooling"):
                        emb.pop(ignore, None)
    if allow_projection_dim_mismatch:
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        for meta in (model_config, expected_config):
            meta.pop("protein_embedding_dim", None)
            meta.pop("ligand_embedding_dim", None)
        for key in ("protein_embedding", "ligand_embedding"):
            for meta in (model_config, expected_config):
                emb = meta.get(key)
                if isinstance(emb, dict):
                    emb.pop("embedding_dim", None)
    if allow_geometry_semantic_mismatch:
        checkpoint_geometry = model_config.get("interaction_geometry_schema")
        expected_geometry = expected_config.get("interaction_geometry_schema")
        if expected_geometry is None:
            raise ValueError(
                "geometry-semantic mismatch is only allowed when initializing "
                "a pose-geometry model"
            )
        if checkpoint_geometry not in (None, expected_geometry):
            raise ValueError(
                "checkpoint interaction geometry is incompatible: "
                f"checkpoint={checkpoint_geometry!r} expected={expected_geometry!r}"
            )
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        model_config.pop("interaction_geometry_schema", None)
        expected_config.pop("interaction_geometry_schema", None)
    if allow_fusion_arch_mismatch:
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        model_config.pop("fusion_mode", None)
        expected_config.pop("fusion_mode", None)
    if allow_graph_arch_mismatch:
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        for k in ("n_node_feats", "graph_pool_mode"):
            model_config.pop(k, None)
            expected_config.pop(k, None)
    if allow_delta_aux_mismatch:
        import copy
        model_config = copy.deepcopy(model_config)
        expected_config = copy.deepcopy(expected_config)
        model_config.pop("delta_aux", None)
        expected_config.pop("delta_aux", None)
    errors = multimodal_config_meta_mismatches(model_config, expected_config)
    if errors:
        raise ValueError(
            "checkpoint model_config mismatch (strict): " + "; ".join(errors[:10])
        )
    if expected_extra_meta:
        cp_extra = cp.get("extra_meta") or {}
        bad = [
            f"{k}: checkpoint={cp_extra.get(k)!r} expected={v!r}"
            for k, v in expected_extra_meta.items()
            if cp_extra.get(k) != v
        ]
        if bad:
            raise ValueError("checkpoint extra_meta mismatch: " + "; ".join(bad))
    state = model.state_dict()
    ckpt_state = cp["model_state_dict"]
    relaxed_prefixes = []
    if allow_projection_dim_mismatch:
        relaxed_prefixes.extend(["protein_projection.", "ligand_projection."])
    if should_reinit_fusion_head:
        relaxed_prefixes.extend(["fusion.", "head."])
    if allow_graph_arch_mismatch:
        relaxed_prefixes.append("graph_encoder.pool_")
    if allow_delta_aux_mismatch:
        relaxed_prefixes.append("delta_head.")

    partial_adapted = {}
    emb_key = "graph_encoder.gnn.embedding_node.weight"
    if (
        allow_graph_arch_mismatch
        and emb_key in state
        and emb_key in ckpt_state
        and tuple(ckpt_state[emb_key].shape) != tuple(state[emb_key].shape)
    ):
        ckpt_w = ckpt_state[emb_key]
        state_w = state[emb_key]
        if ckpt_w.ndim == 2 and state_w.ndim == 2 and ckpt_w.shape[0] == state_w.shape[0] and ckpt_w.shape[1] < state_w.shape[1]:
            adapted = torch.zeros_like(state_w)
            adapted[:, :ckpt_w.shape[1]] = ckpt_w.to(device=adapted.device, dtype=adapted.dtype)
            partial_adapted[emb_key] = adapted
            print(
                f"[checkpoint] partial-loaded {emb_key}: "
                f"{tuple(ckpt_w.shape)} -> {tuple(state_w.shape)}",
                flush=True,
            )

    if relaxed_prefixes or partial_adapted:
        allowed = tuple(relaxed_prefixes)
        missing = [k for k in state if k not in ckpt_state]
        unexpected = [k for k in ckpt_state if k not in state]
        shape_bad = [
            k for k in state
            if k in ckpt_state and k not in partial_adapted
            and tuple(ckpt_state[k].shape) != tuple(state[k].shape)
        ]
        relaxed = set(missing) | set(unexpected) | set(shape_bad)
        bad = [k for k in relaxed if not (allowed and k.startswith(allowed))]
        if bad:
            raise ValueError(
                "checkpoint state mismatch beyond allowed modules: "
                f"{bad[:5]}"
            )
        reinit_prefixes = tuple(
            p for p in ("fusion.", "head.") if should_reinit_fusion_head
        )
        filtered = {
            k: v for k, v in ckpt_state.items()
            if k in state and k not in shape_bad and k not in partial_adapted
            and not k.startswith(reinit_prefixes)
        }
        filtered.update(partial_adapted)
        reinit_keys = relaxed | {k for k in state if k.startswith(reinit_prefixes)}
        if reinit_keys:
            print(f"[checkpoint] re-initializing {len(reinit_keys)} params: "
                  f"{sorted({k.split('.')[0] for k in reinit_keys})}", flush=True)
        model.load_state_dict(filtered, strict=False)
    else:
        model.load_state_dict(ckpt_state)  # strict=True
    return cp
