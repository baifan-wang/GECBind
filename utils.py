import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import math
import os
import shutil

import numpy as np
import scipy.stats
import torch
import torch.nn as nn
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr

# 常量定义
naa = 23  # 氨基酸类型数量
n_atom_types = 14  # 原子类型数量
n_bond_types = 8  # 键类型数量(0表示无键)

def save_model(checkpoint_folder, encoder, decoder, optimizer, epoch, iteration):
    """保存模型和优化器状态
    Args:
        checkpoint_folder: 保存目录
        model: 要保存的模型
        optimizer: 优化器
        epoch: 当前epoch
        iteration: 当前迭代次数
    """
    os.makedirs(checkpoint_folder, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_folder, 'checkpoint.pth')
    backup_file = os.path.join(checkpoint_folder, f"checkpoint-{epoch}.pth")
    torch.save({
        'epoch': epoch,
        'iteration': iteration,
        'encoder_state_dict': encoder.state_dict(),
        'decoder_state_dict': decoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_file)
    shutil.copyfile(checkpoint_file, backup_file)

def on_load_checkpoint(checkpoint,dicts):
    ###adape from https://zhuanlan.zhihu.com/p/649072568
    keys_list = list(checkpoint[dicts].keys())
    for key in keys_list:
        if 'orig_mod.' in key:
            deal_key = key.replace('_orig_mod.', '')
            checkpoint[dicts][deal_key] = checkpoint[dicts][key]
            del checkpoint[dicts][key]

def load_model(checkpoint_folder, encoder, decoder, optimizer=None):
    """加载模型和优化器状态
    Args:
        checkpoint_folder: 检查点目录
        model: 要加载状态的模型
        optimizer: 要加载状态的优化器(可选)
    Returns:
        tuple: (epoch, iteration)
    """
    checkpoint = torch.load(os.path.join(checkpoint_folder, 'checkpoint.pth'))
    on_load_checkpoint(checkpoint,'encoder_state_dict')
    on_load_checkpoint(checkpoint,'decoder_state_dict')
    on_load_checkpoint(checkpoint,'optimizer_state_dict')
    print('delete torch.compile prefix')
    try:
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
    except:
        print('encoder load fail!')
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    if optimizer is not None:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except:
            print('optimizer load fail!')
    start_epoch = 0
    iteration = 0
    try:
        start_epoch = checkpoint['epoch']
    except:
        print('start_epoch load fail!')
    iteration = checkpoint['iteration']
    return start_epoch, iteration

def loss_function(y_true, y_pred):
    squared_error = (y_pred - y_true) ** 2
    loss = torch.mean(squared_error)
    return loss

def pearson_corr(y_true, y_pred):
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    if y_true.size == 0 or y_pred.size == 0:
        return np.nan
    
    if np.var(y_true) == 0 or np.var(y_pred) == 0:
        return np.nan
    
    try:
        r = pearsonr(y_true.flatten(), y_pred.flatten())
        return r[0]
    except Exception as e:
        print(f"Error calculating Pearson correlation: {e}")
        return np.nan

# ==================== 预测功能 ====================
# 在文件开头的导入部分添加


# 添加统计计算函数
def calculate_concordance_index_fast(y_true, y_pred):
    """快速计算一致性指数(C-index)，使用向量化操作"""
    n = len(y_true)
    if n < 2:
        return np.nan
    
    # 转换为numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 创建一个掩码，排除y_true相等的对
    # 使用广播创建所有对的比较矩阵
    true_diff = y_true[:, np.newaxis] - y_true[np.newaxis, :]
    
    # 获取上三角矩阵（避免重复计数）
    i, j = np.triu_indices(n, k=1)
    true_diff_triu = true_diff[i, j]
    
    # 只考虑y_true不相等的情况
    mask = true_diff_triu != 0
    
    if np.sum(mask) == 0:
        return np.nan  # 所有y_true都相等
    
    # 获取对应的预测值差异
    pred_diff = y_pred[:, np.newaxis] - y_pred[np.newaxis, :]
    pred_diff_triu = pred_diff[i, j][mask]
    true_diff_triu = true_diff_triu[mask]
    
    # 计算一致的对数
    # 当(y_true[i] < y_true[j] 且 y_pred[i] < y_pred[j]) 或
    #   (y_true[i] > y_true[j] 且 y_pred[i] > y_pred[j])
    concordant = np.sum((true_diff_triu * pred_diff_triu) > 0)
    
    return concordant / len(true_diff_triu)

def calculate_concordance_index_fast2(y_true, y_pred):
    """另一种快速计算C-index的方法，内存效率更高"""
    n = len(y_true)
    if n < 2:
        return np.nan
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    concordant = 0
    total = 0
    
    # 使用argsort排序，减少比较次数
    sorted_indices = np.argsort(y_true)
    y_true_sorted = y_true[sorted_indices]
    y_pred_sorted = y_pred[sorted_indices]
    
    # 对于每个i，只与后面的j比较（因为已排序）
    for i in range(n-1):
        # 找到与y_true[i]不同的第一个位置
        diff_mask = y_true_sorted[i+1:] != y_true_sorted[i]
        if np.any(diff_mask):
            # 获取所有不同的对
            j_indices = np.where(diff_mask)[0] + i + 1
            
            # 批量计算一致性
            true_diffs = y_true_sorted[i] - y_true_sorted[j_indices]
            pred_diffs = y_pred_sorted[i] - y_pred_sorted[j_indices]
            
            # 当两个差异的符号相同时，表示一致
            concordant += np.sum(true_diffs * pred_diffs > 0)
            total += len(j_indices)
    
    if total == 0:
        return np.nan
    
    return concordant / total

def calculate_concordance_index_fast3(y_true, y_pred):
    """使用配对矩阵和向量化操作的C-index计算，平衡内存和速度"""
    n = len(y_true)
    if n < 2:
        return np.nan
    
    # 对小数据集使用完全向量化，对大数据集使用分批处理
    if n <= 10000:  # 10000个样本，内存消耗约800MB
        return calculate_concordance_index_fast(y_true, y_pred)
    else:
        return calculate_concordance_index_fast2(y_true, y_pred)

def calculate_concordance_index_batch(y_true, y_pred, batch_size=5000):
    """分批处理大数据集的C-index计算，内存效率最高"""
    n = len(y_true)
    if n < 2:
        return np.nan
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    concordant = 0
    total = 0
    
    # 分批处理
    for i in range(0, n, batch_size):
        end_i = min(i + batch_size, n)
        
        # 创建当前批次与其他所有数据的比较
        # 使用广播，但每次只处理一批
        true_diff_batch = y_true[i:end_i, np.newaxis] - y_true[np.newaxis, :]
        pred_diff_batch = y_pred[i:end_i, np.newaxis] - y_pred[np.newaxis, :]
        
        # 只考虑i之后的对（避免重复计数）
        mask = np.zeros_like(true_diff_batch, dtype=bool)
        for batch_idx, global_idx in enumerate(range(i, end_i)):
            mask[batch_idx, global_idx+1:] = True  # 只与后面的比较
        
        # 只考虑y_true不同的情况
        true_diff_masked = true_diff_batch[mask]
        pred_diff_masked = pred_diff_batch[mask]
        
        valid_mask = true_diff_masked != 0
        
        if np.any(valid_mask):
            true_diff_valid = true_diff_masked[valid_mask]
            pred_diff_valid = pred_diff_masked[valid_mask]
            
            concordant += np.sum(true_diff_valid * pred_diff_valid > 0)
            total += len(true_diff_valid)
    
    if total == 0:
        return np.nan
    
    return concordant / total

# 更新calculate_statistics函数中使用快速版本
def calculate_statistics(y_true, y_pred):
    """计算各种回归评估指标"""
    metrics = {}
    
    # 确保是numpy数组
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 移除NaN值
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0 or len(y_pred) == 0:
        print("Warning: No valid data points for statistics calculation")
        return {k: np.nan for k in ['rmse', 'mae', 'mape', 'pearson_r', 'spearman_r', 'r2']}
    
    # RMSE (Root Mean Square Error)
    metrics['rmse'] = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # MAE (Mean Absolute Error)
    metrics['mae'] = np.mean(np.abs(y_true - y_pred))
    
    # MAPE (Mean Absolute Percentage Error)
    non_zero_mask = y_true != 0
    if np.any(non_zero_mask):
        metrics['mape'] = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
    else:
        metrics['mape'] = np.nan
    
    # Pearson R
    if len(y_true) >= 2:
        try:
            pearson_corr, pearson_p = pearsonr(y_true, y_pred)
            metrics['pearson_r'] = pearson_corr
            metrics['pearson_p'] = pearson_p
        except:
            metrics['pearson_r'] = np.nan
            metrics['pearson_p'] = np.nan
    else:
        metrics['pearson_r'] = np.nan
        metrics['pearson_p'] = np.nan
    
    # Spearman R
    if len(y_true) >= 2:
        try:
            spearman_corr, spearman_p = spearmanr(y_true, y_pred)
            metrics['spearman_r'] = spearman_corr
            metrics['spearman_p'] = spearman_p
        except:
            metrics['spearman_r'] = np.nan
            metrics['spearman_p'] = np.nan
    else:
        metrics['spearman_r'] = np.nan
        metrics['spearman_p'] = np.nan
    
    # R² (Coefficient of Determination)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot != 0:
        metrics['r2'] = 1 - (ss_res / ss_tot)
    else:
        metrics['r2'] = np.nan
    
    return metrics

def print_statistics_table(metrics):
    """以表格形式打印统计指标"""
    print("\n" + "="*60)
    print("PREDICTION STATISTICS")
    print("="*60)
    
    # 定义要显示的指标及其描述
    stat_descriptions = {
        'rmse': ('RMSE', 'Root Mean Square Error'),
        'mae': ('MAE', 'Mean Absolute Error'),
        'mape': ('MAPE (%)', 'Mean Absolute Percentage Error'),
        'pearson_r': ('Pearson R', 'Pearson Correlation Coefficient'),
        'pearson_p': ('Pearson P-value', 'Pearson Correlation P-value'),
        'spearman_r': ('Spearman R', 'Spearman Rank Correlation'),
        'spearman_p': ('Spearman P-value', 'Spearman Correlation P-value'),
        'r2': ('R²', 'Coefficient of Determination'),
    }
    
    # 计算最大长度用于对齐
    max_name_len = max(len(name) for name, _ in stat_descriptions.values())
    max_desc_len = max(len(desc) for _, desc in stat_descriptions.values())
    
    # 打印表头
    header_format = f"{{:<{max_name_len+2}}} {{:<{max_desc_len+2}}} {{:>10}}"
    print(header_format.format("Metric", "Description", "Value"))
    print("-" * (max_name_len + max_desc_len + 16))
    
    # 打印每个指标
    for key, (name, desc) in stat_descriptions.items():
        if key in metrics:
            value = metrics[key]
            if np.isnan(value):
                value_str = "N/A"
            elif key in ['mape']:
                value_str = f"{value:.2f}"
            elif key in ['pearson_p', 'spearman_p']:
                value_str = f"{value:.3e}"
            elif key in ['pearson_r', 'spearman_r', 'r2']:
                value_str = f"{value:.4f}"
            else:
                value_str = f"{value:.4f}"
            
            print(header_format.format(name, desc, value_str))
    
    print("="*60)

def plot_prediction_scatter(y_true, y_pred, save_path=None):
    """绘制预测值与真实值的散点图"""
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 8))
        
        # 散点图
        plt.scatter(y_true, y_pred, alpha=0.6, s=20, edgecolors='w', linewidth=0.5)
        
        # 添加对角线（完美预测线）
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
        
        # 添加回归线
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_true, y_pred)
        x_line = np.array([min_val, max_val])
        y_line = intercept + slope * x_line
        plt.plot(x_line, y_line, 'g-', lw=2, label=f'Regression line (R={r_value:.3f})')
        
        plt.xlabel('True Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.title('Prediction vs True Values', fontsize=14, fontweight='bold')
        
        # 添加统计信息到图例
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        
        stats_text = f'RMSE: {rmse:.3f}\nMAE: {mae:.3f}\nR: {r_value:.3f}'
        plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Scatter plot saved to: {save_path}")
        
        plt.tight_layout()
        plt.close()

    except ImportError:
        print("Matplotlib not installed. Skipping scatter plot generation.")
    except Exception as e:
        print(f"Error generating scatter plot: {e}")

def plot_residuals(y_true, y_pred, save_path=None):
    """绘制残差图"""
    try:
        import matplotlib.pyplot as plt
        
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 残差vs预测值
        axes[0].scatter(y_pred, residuals, alpha=0.6, s=20, edgecolors='w', linewidth=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Values', fontsize=12)
        axes[0].set_ylabel('Residuals (True - Predicted)', fontsize=12)
        axes[0].set_title('Residuals vs Predicted Values', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # 残差直方图
        axes[1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Residuals', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # 添加正态分布曲线
        from scipy.stats import norm
        mu, std = norm.fit(residuals)
        xmin, xmax = axes[1].get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        axes[1].plot(x, p * len(residuals) * (xmax - xmin) / 50, 'r-', linewidth=2)
        
        # 添加统计信息
        stats_text = f'Mean: {np.mean(residuals):.3f}\nStd: {np.std(residuals):.3f}\nSkew: {scipy.stats.skew(residuals):.3f}'
        axes[1].text(0.95, 0.95, stats_text, transform=axes[1].transAxes,
                    fontsize=10, verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Residual plot saved to: {save_path}")
        
        plt.close()

    except ImportError:
        print("Matplotlib not installed. Skipping residual plot generation.")
    except Exception as e:
        print(f"Error generating residual plot: {e}")




class ProteinGraph:
    """表示蛋白质的图结构"""
    naa = 23  # 氨基酸类型数量

    def __init__(self):
        """初始化蛋白质图"""
        self.nodes = []  # 存储节点(氨基酸)信息
        self.edges = []  # 存储边(连接)信息

    def add_node(self, node_id, node_type, in_pocket, x, y, z):
        """添加蛋白质节点(氨基酸)
        Args:
            node_id: 节点唯一标识
            node_type: 氨基酸类型
            in_pocket: 是否在结合口袋中(1/0)
            x, y, z: 原子3D坐标
        """
        self.nodes.append({
            'id': int(node_id),
            'type': int(node_type),
            'in_pocket': int(in_pocket),
            'x': float(x),
            'y': float(y),
            'z': float(z),
        })

    def add_edge(self, node1_id, node2_id, is_bond, distance):
        """添加蛋白质边(连接)
        Args:
            node1_id, node2_id: 连接的节点ID
            is_bond: 是否为化学键(1/0)
            distance: 原子间距离
        """
        self.edges.append({
            'node1_id': int(node1_id),
            'node2_id': int(node2_id),
            'is_bond': int(is_bond),
            'distance': float(distance),
        })

def parse_protein_graph(graph_content):
    """从文本内容解析蛋白质图结构
    Args:
        graph_content: 包含图数据的文本
    Returns:
        ProteinGraph对象
    """
    graph = ProteinGraph()
    current_section = None  # 当前解析的部分(NODES或EDGES)
    for line in graph_content.splitlines():
    #for line in graph_content:
        line = line.strip()

        if line == "NODES":
            current_section = "NODES"
        elif line == "EDGES":
            current_section = "EDGES"
        elif current_section == "NODES":
            parts = line.split()
            graph.add_node(*parts)
        elif current_section == "EDGES":
            parts = line.split()
            graph.add_edge(*parts)

    return graph

class ProteinTensorConverter:
    """将蛋白质图转换为PyTorch张量的转换器"""
    def __init__(self, max_distance=10, n_distance_bins=10, pocket_only=True):
        """
        Args:
            max_distance: 最大考虑的距离(Å)
            n_distance_bins: 距离分箱数量
            pocket_only: 是否只处理口袋区域
        """
        self.max_distance = max_distance
        self.n_distance_bins = n_distance_bins
        self.pocket_only = pocket_only
        self.n_node_feats = naa  # 节点特征维度(氨基酸类型)
        self.n_edge_feats = 1 + n_distance_bins  # 边特征维度

    def __call__(self, receptor_file_content):
        """执行转换
        Args:
            receptor_file_content: 蛋白质图文本内容
        Returns:
            tuple: (节点特征, 边索引, 边特征, 图大小信息)
        """
        graph = parse_protein_graph(receptor_file_content)

        # 过滤节点(如果只处理口袋区域)
        if self.pocket_only:
            filtered_nodes = [node for node in graph.nodes if node['in_pocket'] == 1]
        else:
            filtered_nodes = graph.nodes

        # 创建节点ID到索引的映射
        node_mapping = {node['id']: idx for idx, node in enumerate(filtered_nodes)}

        # 初始化节点特征矩阵(氨基酸类型one-hot编码)
        h = torch.zeros(len(filtered_nodes), naa, dtype=torch.float32)
        for i, node in enumerate(filtered_nodes):
            node['id'] = node_mapping[node['id']]
            h[i, node['type']] = 1.0

        # 映射边索引并过滤无效边
        filtered_edges = [{'node1_id': node_mapping[edge['node1_id']], 
                         'node2_id': node_mapping[edge['node2_id']], 
                         'is_bond': edge['is_bond'], 
                         'distance': edge['distance']} 
                        for edge in graph.edges if edge['node1_id'] in node_mapping and edge['node2_id'] in node_mapping]
        
        # 获取现有边对
        pairs = {(d['node1_id'], d['node1_id']) for d in filtered_edges}
        
        # 添加空间邻近边(基于距离)
        n = len(filtered_nodes)
        for n1 in range(n):
            for n2 in range(n1+1,n):
                node1, node2 = filtered_nodes[n1], filtered_nodes[n2]
                i, j = node1['id'], node2['id']
                if (i,j) not in pairs and (j,i) not in pairs:
                    dx = node1['x'] - node2['x']
                    dy = node1['y'] - node2['y']
                    dz = node1['z'] - node2['z']
                    d2 = dx*dx+dy*dy+dz*dz
                    if d2 > 0 and d2 < self.max_distance*self.max_distance:
                        d = d2**0.5
                        filtered_edges.append({
                            'node1_id': node1['id'],
                            'node2_id': node2['id'],
                            'is_bond': 0,  # 0表示空间邻近边
                            'distance': float(d),
                        })
        
        # 创建边索引张量
        edge_index = torch.tensor([[edge['node1_id'], edge['node2_id']] for edge in filtered_edges], dtype=torch.long)

        # 创建边特征张量
        edge_attr = torch.zeros(len(filtered_edges), 1 + self.n_distance_bins, dtype=torch.float32)
        for i, edge in enumerate(filtered_edges):
            edge_attr[i, 0] = edge['is_bond']  # 第一个特征表示是否为化学键
            # 距离分箱
            bin_width = self.max_distance / self.n_distance_bins
            bin_index = int(math.floor(edge['distance'] / bin_width))
            if bin_index >= self.n_distance_bins:
                bin_index = self.n_distance_bins - 1  # 超过最大距离的放入最后一个bin
            edge_attr[i, bin_index + 1] = 1.0  # 设置距离特征

        return h, edge_index, edge_attr, torch.tensor([len(h), len(edge_attr)], dtype=torch.int32)

class AtomTypeIndexer:
    """原子类型索引器，将原子序数映射为类型索引"""
    atom_type_mapping = {
        1: 1,   # Hydrogen
        6: 2,   # Carbon
        7: 3,   # Nitrogen
        8: 4,   # Oxygen
        9: 5,   # Fluorine
        15: 6,  # Phosphorus
        16: 7,  # Sulfur
        17: 8,  # Chlorine
        35: 9,  # Bromine
        53: 10   # Iodine
    }

    natoms = len(atom_type_mapping)+1  # 原子类型总数(包括未知类型)

    def get(self, atomic_num):
        """获取原子类型索引
        Args:
            atomic_num: 原子序数
        Returns:
            对应的类型索引，未知原子返回0
        """
        return self.atom_type_mapping.get(atomic_num, 0)

class BondTypeIndexer:
    """化学键类型索引器"""
    bond_type_mapping = {
        Chem.BondType.SINGLE: 1,  # 单键
        Chem.BondType.DOUBLE: 2,  # 双键
        Chem.BondType.TRIPLE: 3,  # 三键
        Chem.BondType.AROMATIC: 4,  # 芳香键
    }

    nbonds = len(bond_type_mapping)+1  # 键类型总数(包括无键)

    def get(self, bond_type):
        """获取键类型索引
        Args:
            bond_type: RDKit键类型
        Returns:
            对应的类型索引，未知键类型返回0
        """
        return self.bond_type_mapping.get(bond_type, 0)


class LigandTensorConverter:
    """将配体SMILES转换为PyTorch张量的转换器"""
    def __init__(self):
        self.n_node_feats = 1  # 节点特征维度(原子序数)
        self.n_edge_feats = BondTypeIndexer.nbonds  # 边特征维度(键类型)

    def __call__(self, smiles):
        """执行转换
        Args:
            smiles: 配体的SMILES字符串
        Returns:
            tuple: (节点特征, 边索引, 边特征, 图大小信息)
        Raises:
            RuntimeError: 如果SMILES无效
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise RuntimeError("smiles is empty or wrong: " + smiles)
 
        mol = Chem.AddHs(mol)  # 添加氢原子

        # 初始化节点特征矩阵(原子序数)
        h = torch.zeros(mol.GetNumAtoms(), 1, dtype=torch.float32)
        for atom in mol.GetAtoms():
            atom_type = atom.GetAtomicNum()
            h[atom.GetIdx(), 0] = atom_type

        # 创建边索引张量
        edge_index = torch.tensor([[bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()] for bond in mol.GetBonds()], dtype=torch.long)

        # 创建边特征张量(键类型one-hot编码)
        bondIndexer = BondTypeIndexer()
        edge_attr = torch.zeros(mol.GetNumBonds(), bondIndexer.nbonds, dtype=torch.float32)
        for i, bond in enumerate(mol.GetBonds()):
            bond_type = bond.GetBondType()
            ibond = bondIndexer.get(bond_type)
            edge_attr[i, ibond] = 1.0

        return h, edge_index, edge_attr, torch.tensor([len(h), len(edge_attr)], dtype=torch.int32)

def split_source_target(node_features, edge_index):
    """分离边的源节点和目标节点特征
    Args:
        node_features: (batch_size, num_nodes, num_features)节点特征
        edge_index: (batch_size, num_edges, 2)边索引
    Returns:
        tuple: (源节点特征, 目标节点特征) 形状均为(batch_size, num_edges, num_features)
    """
    b, n, f = node_features.size()  # 批量大小, 节点数, 特征数
    b, m, _ = edge_index.size()  # 批量大小, 边数

    # 展平节点特征便于索引
    flat_node_features = node_features.view(b * n, f)

    # 提取源和目标节点索引
    source_indices = edge_index[:, :, 0]
    target_indices = edge_index[:, :, 1]

    # 调整索引以匹配展平后的节点特征
    flat_source_indices = source_indices + torch.arange(0, b * n, n).view(-1, 1).to(source_indices.device)
    flat_target_indices = target_indices + torch.arange(0, b * n, n).view(-1, 1).to(target_indices.device)

    # 获取源和目标节点特征
    source_node_features = flat_node_features[flat_source_indices.view(-1)]
    target_node_features = flat_node_features[flat_target_indices.view(-1)]

    # 恢复原始形状
    source_node_features = source_node_features.view(b, m, f)
    target_node_features = target_node_features.view(b, m, f)

    return source_node_features, target_node_features

def unsorted_segment_sum(data, segment_ids, node_mask, edge_mask, normalization_factor, aggregation_method: str):
    """实现分段聚合操作(类似TensorFlow的unsorted_segment_sum)
    Args:
        data: (batch_size, num_edges, num_features)要聚合的数据
        segment_ids: (batch_size, num_edges)分段ID
        node_mask: (batch_size, num_nodes, 1)节点掩码
        edge_mask: (batch_size, num_edges, 1)边掩码
        normalization_factor: 归一化因子
        aggregation_method: 'sum'或'mean'聚合方法
    Returns:
        聚合后的张量(batch_size, num_nodes, num_features)
    """
    num_segments=torch.sum(node_mask.squeeze(-1),dim=1)  # 每张图的节点数
    b,m = segment_ids.shape
    expanded_num_segments = num_segments.unsqueeze(1).expand(b, m)
    # 更新segment_ids，将掩码边指向虚拟节点
    updated_segment_ids = torch.where(edge_mask.squeeze(-1)==1, segment_ids, expanded_num_segments)

    b, n, f = data.size(0), node_mask.size(1)+1, data.size(2)  # 批量大小, 节点数+1, 特征数
    indices = updated_segment_ids.unsqueeze(2).expand(-1, -1, f).to(torch.int64)
    output = torch.zeros((b, n, f), device=data.device)########################################
    output.scatter_add_(1, indices, data)  # 分段求和###################################################
    
    if aggregation_method == 'sum':
        output = output / normalization_factor  # 归一化

    if aggregation_method == 'mean':
        norm = torch.zeros((b, n, f), device=data.device)
        norm.scatter_add_(1, indices, data.new_ones(data.shape))
        norm[norm == 0] = 1  # 避免除以0
        output = output / norm  # 分段平均

    return output[:,:n-1,:] * node_mask  # 去除虚拟节点并应用掩码

class GCL(nn.Module):
    """图卷积层(Graph Convolutional Layer)实现消息传递"""
    def __init__(self, node_nf, edge_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                act_fn=nn.SiLU(), attention=False):
        """
        Args:
            node_nf: 输入节点特征维度
            edge_nf: 输入边特征维度
            output_nf: 输出节点特征维度
            hidden_nf: 隐藏层维度
            normalization_factor: 归一化因子
            aggregation_method: 'sum'或'mean'聚合方法
            act_fn: 激活函数(默认为SiLU)
            attention: 是否使用注意力机制
        """
        super(GCL, self).__init__()
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention

        # 边特征更新MLP
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_nf*2+edge_nf, hidden_nf),  # 输入: 源节点+目标节点+边特征
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        # 节点特征更新MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(node_nf+hidden_nf, hidden_nf),  # 输入: 当前节点+聚合边特征
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        # 可选的注意力机制
        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

    def edge_model(self, h, edge_index, edge_attr, edge_mask):
        """边特征更新
        Args:
            h: 节点特征(batch_size, num_nodes, node_nf)
            edge_index: 边索引(batch_size, num_edges, 2)
            edge_attr: 边特征(batch_size, num_edges, edge_nf)
            edge_mask: 边掩码(batch_size, num_edges, 1)
        Returns:
            更新后的边特征(batch_size, num_edges, hidden_nf)
        """
        src, tgt = split_source_target(h, edge_index)  # 分离源和目标节点特征
        out = torch.cat([src, tgt, edge_attr], dim=2)  # 拼接特征
        mij = self.edge_mlp(out)  # 边特征更新

        if self.attention:
            att_val = self.att_mlp(mij)  # 计算注意力权重
            out = mij * att_val  # 应用注意力
        else:
            out = mij

        return (edge_attr + out) * edge_mask  # 残差连接并应用掩码

    def node_model(self, x, edge_index, edge_attr, node_mask, edge_mask):
        """节点特征更新
        Args:
            x: 节点特征(batch_size, num_nodes, node_nf)
            edge_index: 边索引(batch_size, num_edges, 2)
            edge_attr: 边特征(batch_size, num_edges, edge_nf)
            node_mask: 节点掩码(batch_size, num_nodes, 1)
            edge_mask: 边掩码(batch_size, num_edges, 1)
        Returns:
            更新后的节点特征(batch_size, num_nodes, output_nf)
        """
        # 聚合邻居信息
        agg = unsorted_segment_sum(edge_attr, edge_index[:,:,0],
                                 node_mask=node_mask,
                                 edge_mask=edge_mask,
                                 normalization_factor=self.normalization_factor,
                                 aggregation_method=self.aggregation_method)
        agg = torch.cat([x, agg], dim=-1)  # 拼接当前节点特征
        out = (x + self.node_mlp(agg)) * node_mask  # 残差连接并应用掩码
        return out
 
    def forward(self, h, edge_index, edge_attr, node_mask, edge_mask):
        """前向传播
        Args:
            h: 节点特征
            edge_index: 边索引
            edge_attr: 边特征
            node_mask: 节点掩码
            edge_mask: 边掩码
        Returns:
            tuple: (更新后的节点特征, 更新后的边特征)
        """
        edge_feat = self.edge_model(h, edge_index, edge_attr, edge_mask)  # 更新边特征
        h = self.node_model(h, edge_index, edge_feat, node_mask, edge_mask)  # 更新节点特征
        return h, edge_feat

class GNN(nn.Module):
    """图神经网络模型"""
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='mean',
                 act_fn=nn.SiLU(), n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None, out_edge_nf=None):
        """
        Args:
            in_node_nf: 输入节点特征维度
            in_edge_nf: 输入边特征维度
            hidden_nf: 隐藏层维度
            aggregation_method: 'sum'或'mean'聚合方法
            act_fn: 激活函数
            n_layers: GCL层数
            attention: 是否使用注意力机制
            normalization_factor: 归一化因子
            out_node_nf: 输出节点特征维度(默认同hidden_nf)
            out_edge_nf: 输出边特征维度(默认同hidden_nf)
        """
        super(GNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers

        # 输入嵌入层
        self.embedding_node = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_edge = nn.Linear(in_edge_nf, self.hidden_nf)
        
        # 输出层
        self.embedding_out_node = nn.Linear(self.hidden_nf, out_node_nf or self.hidden_nf)
        self.embedding_out_edge = nn.Linear(self.hidden_nf, out_edge_nf or self.hidden_nf)

        # 添加GCL层
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(
                self.hidden_nf, self.hidden_nf, self.hidden_nf, self.hidden_nf,
                normalization_factor=normalization_factor,
                aggregation_method=aggregation_method,
                act_fn=act_fn,
                attention=attention))

    def forward(self, h, edges, edge_attr, node_mask, edge_mask):
        """前向传播
        Args:
            h: 节点特征
            edges: 边索引
            edge_attr: 边特征
            node_mask: 节点掩码
            edge_mask: 边掩码
        Returns:
            tuple: (更新后的节点特征, 更新后的边特征)
        """
        # 输入嵌入
        h = self.embedding_node(h)
        edge_attr = self.embedding_edge(edge_attr)
        
        # 通过所有GCL层
        for i in range(0, self.n_layers):
            h, edge_attr = self._modules["gcl_%d" % i](h, edges, edge_attr, node_mask, edge_mask)

        # 输出层
        h = self.embedding_out_node(h) * node_mask  # 节点输出并应用掩码
        edge_attr = self.embedding_out_edge(edge_attr) * edge_mask  # 边输出并应用掩码

        return h, edge_attr
