# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 18:23:49 2026

@author: cheng
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
GAOT-3D+Hop完整实验框架 （代码简称GAOT-3D架构）
================================================================================
说明：
（1）数据量1000-10000个点进行测试
（2）该版本融合多种复杂情况，一万个点样本数据集运行时间约60分钟左右，时间较长，不是死机！！
（3）提供模型简化版本GAOT-3D-framework，可运行真实数据集，并且加入各种消融实验

================================================================================
"""

# 修复OpenMP库冲突问题
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
import math
import time

# 尝试导入PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
    print("PyTorch已加载，版本:", torch.__version__)
except ImportError:
    HAS_TORCH = False
    raise SystemExit(
        "PyTorch is required for this comparison. Install the project dependencies "
        "and run the script from that environment."
    )

# Matplotlib设置
import matplotlib
matplotlib.use('Agg')
# 设置中文字体
# 防止弹窗
matplotlib.rcParams['axes.unicode_minus'] = False


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['DejaVu Sans' ]       # 中文字体
plt.rcParams['axes.unicode_minus'] = False    

# 路径配置
OUTPUT_DIR = './figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# 配置类定义
# ============================================================================

@dataclass
class AttentionConfig:
    """注意力模块配置"""
    hidden_size: int = 64  # 与lifting_channels保持一致
    num_heads: int = 4
    num_kv_heads: int = 4
    atten_dropout: float = 0.1
    local_k: int = 32
    knn_chunk_size: int = 1024


@dataclass
class FFNConfig:
    """前馈网络配置"""
    hidden_size: int = 128
    dropout: float = 0.1


@dataclass
class TransformerConfig:
    """Transformer配置"""
    hidden_size: int = 64  # 与lifting_channels保持一致
    num_layers: int = 4
    norm_eps: float = 1e-6
    attn_config: AttentionConfig = field(default_factory=AttentionConfig)
    ffn_config: FFNConfig = field(default_factory=FFNConfig)


@dataclass
class MAGNOConfig:
    """MAGNO配置"""
    lifting_channels: int = 64  # 与hidden_size保持一致
    projection_channels: int = 64
    gno_radius: float = 0.1
    use_geometric_embedding: bool = True


@dataclass
class SLPINNConfig:
    """奇异层PINN配置"""
    epsilon: float = 0.05
    boundary_layer_width: float = 0.1
    use_boundary_corrector: bool = True
    physics_weight: float = 0.1      # ← 新增: 物理损失权重
    boundary_weight: float = 0.05


# ============================================================================
# 代理数据生成器
# ============================================================================

class ProxyDataGenerator:
    """
    代理数据生成器
    
    当无真实CFD数据时，自动生成符合物理规律的模拟数据
    """
    
    @staticmethod
    def generate_car_surface(n_points: int = 10000) -> np.ndarray:
        """生成汽车表面点云"""
        np.random.seed(42)
        
        coords_list = []
        
        # 车身主体 - 占50%
        n_body = n_points // 2
        x = np.random.uniform(-2, 2, n_body)
        y = np.random.uniform(-0.8, 0.8, n_body)
        z = np.random.uniform(0, 0.6, n_body)
        
        # 车顶弧度
        roof_mask = (x > -0.5) & (x < 1.5)
        z[roof_mask] += 0.3 * np.sin(np.pi * (x[roof_mask] + 0.5) / 2)
        
        coords_list.append(np.stack([x, y, z], axis=1))
        
        # 车轮区域 - 占30%
        n_wheels = n_points * 3 // 10
        points_per_wheel = max(1, n_wheels // 4)
        for wx, wy in [(-1.2, -0.7), (-1.2, 0.7), (1.2, -0.7), (1.2, 0.7)]:
            theta = np.random.uniform(0, 2*np.pi, points_per_wheel)
            r = np.random.uniform(0.2, 0.35, points_per_wheel)
            x = wx + r * np.cos(theta) * 0.5
            y = np.full(points_per_wheel, wy + np.sign(wy) * 0.1)
            z = r * np.sin(theta) * 0.5
            coords_list.append(np.stack([x, y, z], axis=1))
        
        # 后视镜 - 占10%
        n_mirror = n_points // 10
        points_per_mirror = max(1, n_mirror // 2)
        for wy in [-0.9, 0.9]:
            x = np.random.uniform(-0.3, 0, points_per_mirror)
            y = np.full(points_per_mirror, wy) + np.random.uniform(-0.05, 0.05, points_per_mirror)
            z = np.random.uniform(0.5, 0.7, points_per_mirror)
            coords_list.append(np.stack([x, y, z], axis=1))
        
        # 补充剩余点数
        current_count = sum(len(c) for c in coords_list)
        if current_count < n_points:
            extra = n_points - current_count
            x = np.random.uniform(-2, 2, extra)
            y = np.random.uniform(-0.8, 0.8, extra)
            z = np.random.uniform(0, 0.8, extra)
            coords_list.append(np.stack([x, y, z], axis=1))
        
        coords = np.concatenate(coords_list, axis=0)
        
        # 归一化到[-1, 1]
        coords = (coords - coords.mean(axis=0)) / (coords.max() - coords.min() + 1e-8) * 2
        
        return coords[:n_points]
    
    def generate_pressure_field(coords: np.ndarray) -> np.ndarray:
       """
       生成具有物理空间结构的压力场

       注意: coords 已被 generate_car_surface 归一化到 [-1, 1]
       原代码用硬 mask (x < -1.5) 在归一化坐标下永远不会命中，
       导致压力场退化为一条直线，所有模型得分一样。
       修复: 用高斯核替代硬 mask，确保所有物理区域都能被激活。
       """
       np.random.seed(123)
       x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

       # ----------------------------------------------------------------
       # (1) 全局线性趋势
       #     物理意义: 来流方向的基础压力梯度
       #     难度: 所有模型都能学到 (基线)
       # ----------------------------------------------------------------
       global_trend = -3.0 * x

       # ----------------------------------------------------------------
       # (2) 车头滞止点 (高斯核替代 x < -1.5 硬 mask)
       #     物理意义: 气流正面撞击 → 动能转压力能 → 局部高压
       #     难度: 局部模型 (GNO) 能学到
       # ----------------------------------------------------------------
       stagnation = 6.0 * np.exp(-((x + 0.6)**2 + y**2) / 0.08)

       # ----------------------------------------------------------------
       # (3) 车顶加速降压区 (高斯核替代 z > 0.5 硬 mask)
       #     物理意义: 流线在车顶加密 → 速度升高 → 压力降低 (伯努利)
       #     难度: 需要同时感知 x 和 z，有一定挑战
       # ----------------------------------------------------------------
       roof_suction = -5.0 * np.exp(-((x - 0.1)**2) / 0.3) \
                           * np.exp(-((z - 0.15)**2) / 0.02)

       # ----------------------------------------------------------------
       # (4) 尾流分离区 (高斯核替代 x > 1.5 硬 mask)
       #     物理意义: 气流在车尾分离 → 回流区 → 压力恢复
       #     关键: 这个区域的位置和强度取决于前方滞止点的压力分布
       #           → 需要跨坐标的全局长程依赖 → Transformer 的主场!
       # ----------------------------------------------------------------
       wake_recovery = 4.0 * np.exp(-((x - 0.85)**2) / 0.1) \
                            * np.exp(-(y**2) / 0.2) \
                            * np.exp(-((z - 0.05)**2) / 0.05)

       # ----------------------------------------------------------------
       # (5) 后视镜局部扰动
       #     物理意义: 几何突起 → 小尺度压力波动
       # ----------------------------------------------------------------
       mirror_l = 1.5 * np.exp(-((x + 0.2)**2) / 0.01) \
                       * np.exp(-((y + 0.4)**2) / 0.01)
       mirror_r = 1.5 * np.exp(-((x + 0.2)**2) / 0.01) \
                       * np.exp(-((y - 0.4)**2) / 0.01)

       # ----------------------------------------------------------------
       # (6) 湍流脉动噪声 (所有模型都学不到 → MSE 理论下限)
       # ----------------------------------------------------------------
       noise = 0.5 * np.random.randn(len(coords)).astype(np.float32)

       # ----------------------------------------------------------------
       # 组合
       # ----------------------------------------------------------------
       pressure = (global_trend + stagnation + roof_suction
                   + wake_recovery + mirror_l + mirror_r + noise)

       return pressure.astype(np.float32)
    
    @staticmethod
    def generate_wss_field(coords: np.ndarray) -> np.ndarray:
        """生成壁面剪切应力"""
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        
        # 基础WSS
        wss_x = 0.1 * np.ones(len(coords))
        
        # 车顶加速区
        roof_mask = (z > 0.5) & (x > -0.5) & (x < 1.5)
        wss_x[roof_mask] += 0.3
        
        # 尾部分离区
        rear_mask = x > 1.5
        wss_x[rear_mask] -= 0.2
        
        # 添加噪声
        wss_x += np.random.normal(0, 0.05, len(wss_x))
        
        return wss_x


# ============================================================================
# PyTorch模型定义
# ============================================================================

if HAS_TORCH:
    
    class ConditionedNorm(nn.Module):
        """条件归一化层"""
        def __init__(self, hidden_size: int, cond_size: int = 4):
            super().__init__()
            self.norm = nn.LayerNorm(hidden_size)
            self.cond_proj = nn.Linear(cond_size, hidden_size * 2)
            
        def forward(self, x, condition=None):
            x = self.norm(x)
            if condition is not None:
                cond = self.cond_proj(torch.ones(x.shape[0], 4, device=x.device))
                scale, shift = cond.chunk(2, dim=-1)
                x = x * (1 + scale) + shift
            return x
    
    class MultiHeadAttention(nn.Module):
        """多头注意力"""
        def __init__(self, config: AttentionConfig):
            super().__init__()
            self.hidden_size = config.hidden_size
            self.num_heads = config.num_heads
            self.head_dim = config.hidden_size // config.num_heads
            
            self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
            self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
            self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
            self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
            
        def forward(self, x, condition=None, relative_positions=None):
            batch_size, seq_len, _ = x.shape
            
            q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = F.softmax(attn, dim=-1)
            
            out = torch.matmul(attn, v)
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
            
            return self.out_proj(out)
    
    class FFN(nn.Module):
        """前馈网络"""
        def __init__(self, config: FFNConfig, input_size: int):
            super().__init__()
            self.fc1 = nn.Linear(input_size, config.hidden_size)
            self.fc2 = nn.Linear(config.hidden_size, input_size)
            self.dropout = nn.Dropout(config.dropout)
            
        def forward(self, x, condition=None):
            x = F.gelu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x
    
    class TransformerBlock(nn.Module):
        """Transformer块"""
        def __init__(self, config: TransformerConfig, is_encoder: bool = True):
            super().__init__()
            self.attention = MultiHeadAttention(config.attn_config)
            self.ffn = FFN(config.ffn_config, config.hidden_size)
            self.norm1 = nn.LayerNorm(config.hidden_size)
            self.norm2 = nn.LayerNorm(config.hidden_size)
            
        def forward(self, x, condition=None, relative_positions=None, skip=None):
            # 注意力
            x_norm = self.norm1(x)
            attn_out = self.attention(x_norm, condition, relative_positions)
            x = x + attn_out
            
            # FFN
            x_norm = self.norm2(x)
            ffn_out = self.ffn(x_norm, condition)
            x = x + ffn_out
            
            if skip is not None:
                x = x + skip
                
            return x
    
    class Transformer(nn.Module):
        """Transformer处理器"""
        def __init__(self, config: TransformerConfig):
            super().__init__()
            self.layers = nn.ModuleList([
                TransformerBlock(config) for _ in range(config.num_layers)
            ])
            
        def forward(self, x, condition=None, relative_positions=None):
            for layer in self.layers:
                x = layer(x, condition, relative_positions)
            return x

    class UShapedTransformer(nn.Module):
        """Symmetric processor with projected long-range skip connections."""
        def __init__(self, config: TransformerConfig):
            super().__init__()
            if config.num_layers < 1:
                raise ValueError("UShapedTransformer requires num_layers >= 1")
            hidden_size = config.hidden_size
            self.encoder_layers = nn.ModuleList([
                TransformerBlock(config) for _ in range(config.num_layers)
            ])
            self.middle_layer = TransformerBlock(config)
            self.decoder_layers = nn.ModuleList([
                TransformerBlock(config) for _ in range(config.num_layers)
            ])
            self.skip_projections = nn.ModuleList([
                nn.Linear(2 * hidden_size, hidden_size)
                for _ in range(config.num_layers)
            ])

        def forward(self, x, condition=None, relative_positions=None):
            # x: [B, N, H], B=batch, N=node/token count, H=hidden size.
            skips = []
            for layer in self.encoder_layers:
                x = layer(x, condition, relative_positions)
                skips.append(x)
            x = self.middle_layer(x, condition, relative_positions)
            for layer, projection, skip in zip(
                    self.decoder_layers, self.skip_projections, reversed(skips)):
                x = projection(torch.cat([x, skip], dim=-1))  # [B,N,2H] -> [B,N,H]
                x = layer(x, condition, relative_positions)
            return x
    
    class GeometricEmbedding(nn.Module):
        """几何嵌入"""
        def __init__(self, input_dim: int, output_dim: int):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.GELU(),
                nn.Linear(output_dim, output_dim)
            )
            
        def forward(self, coords):
            # 计算局部几何特征
            center = coords.mean(dim=0, keepdim=True)
            local_coords = coords - center
            features = torch.cat([
                local_coords,
                torch.norm(local_coords, dim=-1, keepdim=True)
            ], dim=-1)
            return self.mlp(features)
    
    # ============================================================================ #
    #  GAOT-3D 核心组件（修复版）
# ============================================================================ #

    class MAGNOEncoder(nn.Module):
        """MAGNO 几何编码器"""
        def __init__(self, config, input_channels):
            super().__init__()
            self.lifting = nn.Linear(input_channels + 3, config.lifting_channels)
            self.geo_embed = GeometricEmbedding(4, config.lifting_channels) \
                if config.use_geometric_embedding else None
    
        def forward(self, coords, features=None):
            # 永远拼接为 input_channels+3 维
            if features is not None:
                x = torch.cat([coords, features], dim=-1)
            else:
                x = torch.cat([coords, coords], dim=-1)
            lifted = self.lifting(x)
            if self.geo_embed is not None:
                lifted = lifted + self.geo_embed(coords)
            return lifted


    class MAGNODecoder(nn.Module):
        """MAGNO 解码器"""
        def __init__(self, config, output_channels):
            super().__init__()
            self.projection = nn.Linear(config.lifting_channels, output_channels)
    
        def forward(self, latent_repr, coords):
            return self.projection(latent_repr)
    
    
    class BoundaryLayerCorrector(nn.Module):
        """边界层校正器"""
        def __init__(self, config):
            super().__init__()
            self.epsilon = config.epsilon
            # ★★★ 关键修改：加一个可学习的微小缩放因子，初始化为接近0 ★★★
            self.alpha = nn.Parameter(torch.tensor(0.01))
            self.mlp = nn.Sequential(
                nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
            )
    
        def forward(self, coords, distance_to_boundary):
            correction = self.mlp(
                torch.cat([coords, distance_to_boundary.unsqueeze(-1)], dim=-1)
            )
            weighted = correction * torch.exp(
                -distance_to_boundary.unsqueeze(-1) / self.epsilon
            )
            # ★★★ 关键修改：用 alpha 把修正值压缩到极小范围 ★★★
            return (self.alpha * weighted).squeeze(-1)    # (N,)
    
    
    class GAOT3D(nn.Module):
     """GAOT-3D 主模型"""
     def __init__(self, input_channels=3, output_channels=1,
                  magno_config=None, transformer_config=None,
                  sl_pinn_config=None, latent_tokens=(8, 8, 4),
                  use_sl_pinn=True, processor_type="sequential"):
         super().__init__()
         self.magno_config   = magno_config   or MAGNOConfig()
         self.transformer_config = transformer_config or TransformerConfig()
         self.sl_pinn_config = sl_pinn_config or SLPINNConfig()
         self.use_sl_pinn    = use_sl_pinn
         self.processor_type = processor_type

         self.encoder    = MAGNOEncoder(self.magno_config, input_channels)
         if processor_type == "sequential":
             self.transformer = Transformer(self.transformer_config)
         elif processor_type == "u_shaped":
             self.transformer = UShapedTransformer(self.transformer_config)
         else:
             raise ValueError("processor_type must be 'sequential' or 'u_shaped'")
         self.decoder    = MAGNODecoder(self.magno_config, output_channels)

         if use_sl_pinn:
             self.boundary_corrector = BoundaryLayerCorrector(self.sl_pinn_config)

     def forward(self, coords, features=None):
         # 1) 编码
         latent_repr = self.encoder(coords, features)          # (N, 64)

         # 2) Transformer (需要 3D 输入)
         if latent_repr.dim() == 2:
             latent_repr = latent_repr.unsqueeze(0)            # (1, N, 64)
         processed = self.transformer(latent_repr)             # (1, N, 64)
         if processed.shape[0] == 1:
             processed = processed.squeeze(0)                  # (N, 64)

         # 3) 解码
         output = self.decoder(processed, coords)              # (N, 1)

         # ==============================================================
         # 4) 边界层校正 (修复版：基于局部几何突变，而非到原点距离)
         # ==============================================================
         if self.use_sl_pinn and hasattr(self, 'boundary_corrector'):
             with torch.no_grad():
                 # a. 计算 KNN 距离
                 dist_matrix = torch.cdist(coords, coords)
                 _, knn_idx = torch.topk(dist_matrix, 9, dim=-1, largest=False)
                 knn_idx = knn_idx[:, 1:]

                 # b. 计算局部几何密度
                 knn_dists = torch.gather(dist_matrix, dim=1, index=knn_idx)
                 local_density = knn_dists.mean(dim=-1)

                 # c. 归一化到 [0, 1]
                 min_d = local_density.min()
                 max_d = local_density.max()
                 pseudo_dist = (local_density - min_d) / (max_d - min_d + 1e-8)

             # d. 送入 SLPINN
             correction = self.boundary_corrector(coords, pseudo_dist)
             output = output + correction.unsqueeze(-1)

         return output

    
    class Trainer:
        """训练器"""
        def __init__(self, model: GAOT3D, lr: float = 1e-3, weight_decay: float = 1e-5):
            self.model = model
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            self.criterion = nn.MSELoss()
            
        def train_step(self, coords: torch.Tensor, features: torch.Tensor, target: torch.Tensor):
            self.model.train()
            self.optimizer.zero_grad()
            
               # ① 数据损失（和之前完全一样）
            pred = self.model(coords, features)
            data_loss = self.criterion(pred.squeeze(-1), target)
    
            # ② 物理损失（零额外计算图！）
            physics_loss = torch.tensor(0.0, device=coords.device)
            if self.model.use_sl_pinn and hasattr(self.model, 'boundary_corrector'):
                # —— 梯度光滑性（仅一阶，用 .detach() 截断计算图） ——
                coords_grad = coords.detach().requires_grad_(True)
                pred_for_grad = self.model(coords_grad, features)
                grad_x = torch.autograd.grad(
                    pred_for_grad.sum(), coords_grad, create_graph=False
                )[0]
                smooth_loss = torch.mean(grad_x ** 2)      # 无 create_graph，无额外图
    
                # —— 边界层加权损失 ——
                dist = torch.norm(coords, dim=-1)           # 用原始 coords，不参与梯度
                weight = torch.exp(-dist / self.model.sl_pinn_config.epsilon)
                weighted_loss = torch.mean(
                    (pred.squeeze(-1).detach() - target) ** 2 * weight
                )
    
                physics_loss = 0.1 * smooth_loss + 0.05 * weighted_loss
    
            # ③ 合并，只对 data_loss 反向传播
            loss = data_loss + physics_loss.detach()         # ← .detach() !!
            loss.backward()
            self.optimizer.step()
            return {'loss': loss.item(), 'data_loss': data_loss.item(),
                    'physics_loss': physics_loss.item()}
        
        def validate(self, coords: torch.Tensor, features: torch.Tensor, target: torch.Tensor):
            self.model.eval()
            with torch.no_grad():
                pred = self.model(coords, features)
                loss = self.criterion(pred.squeeze(), target)
            return {'loss': loss.item(), 'prediction': pred}


# ============================================================================
# 工具函数
# ============================================================================

def compute_metrics(prediction: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """计算评估指标"""
    prediction = np.asarray(prediction, dtype=np.float64).flatten()
    target = np.asarray(target, dtype=np.float64).flatten()
    mse = float(np.mean((prediction - target) ** 2))
    mae = float(np.mean(np.abs(prediction - target)))
    rmse = float(np.sqrt(mse))
    rel_l2 = float(rmse / (np.sqrt(np.mean(target ** 2)) + 1e-8))
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'Rel_L2': rel_l2
    }


# ============================================================================
# 可视化类
# ============================================================================

class Visualizer:
    """可视化工具"""
    
    def __init__(self, output_dir: str = OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_training_curves(self, losses: List[float], save_path: str = None):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'b-', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss Curve', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'training_curves.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  训练曲线已保存: {save_path}")
    
    def plot_3d_comparison(self, coords: np.ndarray, true: np.ndarray, pred: np.ndarray, 
                          save_path: str = None):
        """绘制3D对比图"""
        fig = plt.figure(figsize=(15, 5))
        
        # 真实值
        ax1 = fig.add_subplot(131, projection='3d')
        sc1 = ax1.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=true, cmap='jet', s=1)
        ax1.set_title('Ground Truth')
        plt.colorbar(sc1, ax=ax1, shrink=0.6)
        
        # 预测值
        ax2 = fig.add_subplot(132, projection='3d')
        sc2 = ax2.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=pred, cmap='jet', s=1)
        ax2.set_title('Prediction')
        plt.colorbar(sc2, ax=ax2, shrink=0.6)
        
        # 误差
        ax3 = fig.add_subplot(133, projection='3d')
        error = pred - true
        sc3 = ax3.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=error, cmap='RdBu', s=1)
        ax3.set_title('Error')
        plt.colorbar(sc3, ax=ax3, shrink=0.6)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, '3d_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  3D对比图已保存: {save_path}")
    
    def plot_error_analysis(self, true: np.ndarray, pred: np.ndarray, save_path: str = None):
        """绘制误差分析"""
        error = pred - true
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 误差直方图
        axes[0].hist(error, bins=50, alpha=0.7, color='coral', edgecolor='black')
        axes[0].set_xlabel('Error')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Error Distribution')
        axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
        
        # 散点图
        axes[1].scatter(true, pred, alpha=0.5, s=1)
        axes[1].plot([true.min(), true.max()], [true.min(), true.max()], 'r--', linewidth=2)
        axes[1].set_xlabel('True')
        axes[1].set_ylabel('Predicted')
        axes[1].set_title('Prediction vs Ground Truth')
        
        # 误差随真实值变化
        axes[2].scatter(true, error, alpha=0.5, s=1)
        axes[2].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[2].set_xlabel('True Value')
        axes[2].set_ylabel('Error')
        axes[2].set_title('Error vs True Value')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'error_analysis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  误差分析已保存: {save_path}")
        
        
        
# ============================================================================ #
# 对比实验与消融实验 (添加到文件末尾)
# ============================================================================ #

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from scipy.interpolate import Rbf
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ============================================================================ #
# 基线模型定义 & 通用训练函数
# ============================================================================ #

# ============================================================================ #
# 基线模型定义 (KNN 显存优化版)
# ============================================================================ #

class DeepONet(nn.Module):
    """DeepONet: 分支网络(坐标) + 主干网络(全局上下文)"""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU()
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, coords, features=None):
        b = self.branch(coords)
        global_ctx = coords.mean(dim=0, keepdim=True).expand_as(coords)
        t = self.trunk(global_ctx)
        return self.fc(torch.cat([b, t], dim=-1))


class GNO(nn.Module):
    """GNO: KNN图神经算子 (显存 O(N*K) 而非 O(N*N))"""
    def __init__(self, hidden_dim=64, k_neighbors=16):
        super().__init__()
        self.k = k_neighbors
        self.node_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, coords, features=None):
        h = self.node_encoder(coords)                        # (N, D)

        # ---- KNN 截断 ----
        dist = torch.cdist(coords, coords)                   # (N, N)
        _, knn_idx = torch.topk(dist, self.k + 1, dim=-1, largest=False)  # (N, k+1)
        knn_idx = knn_idx[:, 1:]                             # 去掉自身 → (N, k)

        # 取 K 个邻居的特征
        neighbor_h = h[knn_idx]                              # (N, k, D)

        # 取 K 个邻居的距离
        neighbor_dist = torch.gather(
            dist.unsqueeze(-1).expand(-1, -1, self.k),
            dim=1, index=knn_idx.unsqueeze(-1)               # (N, k, 1)
        )

        # 边特征 → 加权聚合
        edge_w = self.edge_mlp(neighbor_dist)                # (N, k, D)
        agg = (F.softmax(edge_w, dim=1) * neighbor_h).sum(dim=1)  # (N, D)

        return self.out_mlp(torch.cat([h, agg], dim=-1))     # (N, 1)


class GINO(nn.Module):
    """GINO: GNO + 积分变换注意力 (修复版)"""
    def __init__(self, hidden_dim=64, k_neighbors=16):
        super().__init__()
        self.k = k_neighbors
        self.node_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 【修复1】去掉固定的1个query，改为投影层，让每个点生成自己的query
        # self.query = nn.Parameter(...)  <- 删掉这行
        self.q_proj = nn.Linear(hidden_dim * 2, hidden_dim) 
        
        self.k_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # 【修复2】融合层改宽一点，因为要消化 局部(h) + 全局(global) 两种特征
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, coords, features=None):
        h = self.node_encoder(coords)                        # (N, D)

        # ---- KNN 截断 (同 GNO) ----
        dist = torch.cdist(coords, coords)
        _, knn_idx = torch.topk(dist, self.k + 1, dim=-1, largest=False)
        knn_idx = knn_idx[:, 1:]

        neighbor_h = h[knn_idx]                              # (N, k, D)
        neighbor_dist = torch.gather(
            dist.unsqueeze(-1).expand(-1, -1, self.k),
            dim=1, index=knn_idx.unsqueeze(-1)
        )
        edge_w = self.edge_mlp(neighbor_dist)
        agg = (F.softmax(edge_w, dim=1) * neighbor_h).sum(dim=1)  # (N, D)

        # 拼接局部特征
        gno_feat = torch.cat([h, agg], dim=-1)              # (N, 2D)

        # ---- 积分注意力 (修复后) ----
        Q = self.q_proj(gno_feat)                            # (N, D) 每个点自己的query
        K = self.k_proj(gno_feat)                            # (N, D)
        V = self.v_proj(gno_feat)                            # (N, D)
        
        # QK^T 计算: (N, D) x (D, N) -> (N, N)
        attn = torch.matmul(Q, K.T) / math.sqrt(Q.shape[-1])  
        
        # 【修复3】对列做 softmax，表示每个点对全局所有点的注意力分布
        attn = F.softmax(attn, dim=-1)                       # (N, N)
        
        # 加权求和：每个点得到一个专属的“全局视野特征”
        global_feat = torch.matmul(attn, V)                  # (N, D)

        # 真正的残差融合：局部几何 h + 专属全局上下文 global_feat
        combined = torch.cat([h, global_feat], dim=-1)       # (N, 2D)
        
        return self.fc(combined)                             # (N, 1)


class RIGNOBaseline(nn.Module):
    """3D relative-geometry message-passing baseline inspired by RIGNO."""
    def __init__(self, hidden_dim=64, k_neighbors=16, num_layers=2):
        super().__init__()
        self.k = k_neighbors
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.message_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim + 4, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            ) for _ in range(num_layers)
        ])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            ) for _ in range(num_layers)
        ])
        self.output = nn.Linear(hidden_dim, 1)
        self._neighbor_cache = {}

    def _neighbors(self, coords):
        key = (coords.data_ptr(), coords.shape[0], str(coords.device))
        if key not in self._neighbor_cache:
            from scipy.spatial import cKDTree
            points = coords.detach().cpu().numpy()
            k = min(self.k, max(1, coords.shape[0] - 1))
            _, indices = cKDTree(points).query(points, k=k + 1, workers=-1)
            indices = torch.as_tensor(indices[:, 1:], dtype=torch.long, device=coords.device)
            with torch.no_grad():
                distances = torch.norm(coords[indices] - coords.unsqueeze(1), dim=-1)
            self._neighbor_cache[key] = (indices, distances.detach())
        return self._neighbor_cache[key]

    def forward(self, coords, features=None):
        h = self.encoder(coords)
        indices, distances = self._neighbors(coords)
        relative = coords[indices] - coords.unsqueeze(1)
        for message_mlp, update_mlp in zip(self.message_mlps, self.update_mlps):
            center = h.unsqueeze(1).expand(-1, indices.shape[1], -1)
            neighbor = h[indices]
            message = message_mlp(torch.cat([
                center, neighbor, relative, distances.unsqueeze(-1)
            ], dim=-1))
            h = h + update_mlp(torch.cat([h, message.mean(dim=1)], dim=-1))
        return self.output(h)


class GeoFNOBaseline(nn.Module):
    """3D geometry-conditioned Fourier-feature baseline inspired by Geo-FNO."""
    def __init__(self, hidden_dim=64, num_modes=12):
        super().__init__()
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(num_modes, dtype=torch.float32)
        )
        input_dim = 3 + 6 * num_modes
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, coords, features=None):
        angles = math.pi * coords.unsqueeze(-1) * self.frequencies
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.network(torch.cat([coords, fourier.flatten(start_dim=1)], dim=-1))




def train_baseline(model_class, train_coords, train_pressure, epochs=30, **kwargs):
    """通用基线模型训练函数"""
    model = model_class(**kwargs)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    t_c = torch.tensor(train_coords, dtype=torch.float32)
    t_p = torch.tensor(train_pressure, dtype=torch.float32)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(t_c).squeeze(), t_p)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(t_c).squeeze()
                rmse = torch.sqrt(criterion(pred, t_p)).item()
            print(f"    Epoch {epoch+1:3d}/{epochs} | Loss: {loss.item():.4f} | RMSE: {rmse:.4f}")

    return model

def train_gaot3d_wo_transformer(train_coords, train_pressure):
    """移除Transformer的GAOT-3D"""
    # 直接创建一个num_layers=0的TransformerConfig对象
    transformer_config = TransformerConfig(num_layers=0)
    # 直接传递transformer_config，而不是使用**config
    model = GAOT3D(transformer_config=transformer_config, use_sl_pinn=True)
    trainer = Trainer(model)
    trainer.train_step(torch.tensor(train_coords), torch.tensor(train_coords), torch.tensor(train_pressure))
    return model


def train_gaot3d_wo_slpinn(train_coords, train_pressure):
    """移除SLPINN的GAOT-3D"""
    model = GAOT3D(use_sl_pinn=False)
    trainer = Trainer(model)
    trainer.train_step(torch.tensor(train_coords), torch.tensor(train_coords), torch.tensor(train_pressure))
    return model

def compute_metrics(prediction, target):
    """计算评估指标"""
    mse = mean_squared_error(target, prediction)
    mae = mean_absolute_error(target, prediction)
    rmse = np.sqrt(mse)
    rel_l2 = rmse / (np.sqrt(np.mean(target**2)) + 1e-8)
    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'Rel_L2': rel_l2}

def visualize_comparison(results, test_coords, test_pressure):
    """可视化对比结果 (防撑爆版)"""
    algorithms = list(results.keys())
    gaot_algos = [a for a in algorithms if 'GAOT' in a]
    baseline_algos = [a for a in algorithms if 'GAOT' not in a]

    # ================================================================== #
    #  图1: 误差分布直方图 (左=GAOT消融, 右=基线对比)
    # ================================================================== #
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for algo in gaot_algos:
        error = results[algo]['prediction'] - test_pressure
        axes[0].hist(error, bins=80, alpha=0.6, label=algo, density=True)
    axes[0].set_title('Ablation Study (GAOT-3D)', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10); axes[0].set_xlabel('Error'); axes[0].set_ylabel('Density')

    for algo in baseline_algos:
        error = results[algo]['prediction'] - test_pressure
        axes[1].hist(error, bins=80, alpha=0.6, label=algo, density=True)
    reference_name = 'GAOT-3D+Hop' if 'GAOT-3D+Hop' in results else gaot_algos[0]
    gaot_err = results[reference_name]['prediction'] - test_pressure
    axes[1].hist(gaot_err, bins=80, alpha=0.3, label=f'{reference_name} (Ref)',
                 color='black', density=True, histtype='step', linewidth=2)
    axes[1].set_title('Baselines vs GAOT-3D', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10); axes[1].set_xlabel('Error'); axes[1].set_ylabel('Density')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'error_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(" ✓ error_distribution.png 已保存")

    # ================================================================== #
    #  图2: 指标柱状图 (对数坐标)
    # ================================================================== #
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    metric_names = ['MSE', 'MAE', 'Rel_L2']
    colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))

    for i, metric in enumerate(metric_names):
        vals = [results[a][metric] for a in algorithms]
        bars = axes[i].bar(algorithms, vals, color=colors, alpha=0.85,
                           edgecolor='black', linewidth=0.5)
        axes[i].set_title(f'{metric}', fontsize=15, fontweight='bold')
        axes[i].set_ylabel(metric, fontsize=13)
        axes[i].tick_params(axis='x', rotation=25)
        for bar, val in zip(bars, vals):
            label = f'{val:.2e}' if val > 100 else f'{val:.4f}'
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        label, ha='center', va='bottom', fontsize=8, rotation=15)
        if metric in ['MSE', 'Rel_L2']:
            axes[i].set_yscale('log')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_bar_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(" ✓ metrics_bar_chart.png 已保存")

    # ================================================================== #
    #  图3: 预测值 vs 真实值 (左=全部, 右=仅GAOT)
    # ================================================================== #
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for algo in algorithms:
        axes[0].scatter(test_pressure, results[algo]['prediction'],
                       alpha=0.2, label=algo, s=2)
    axes[0].plot([test_pressure.min(), test_pressure.max()],
                [test_pressure.min(), test_pressure.max()], 'k--', lw=2, label='Perfect')
    axes[0].set_title('All Models', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=8)
    axes[0].set_xlabel('True Pressure'); axes[0].set_ylabel('Predicted Pressure')

    for algo in gaot_algos:
        axes[1].scatter(test_pressure, results[algo]['prediction'],
                       alpha=0.3, label=algo, s=5)
    axes[1].plot([test_pressure.min(), test_pressure.max()],
                [test_pressure.min(), test_pressure.max()], 'k--', lw=2, label='Perfect')
    axes[1].set_title('GAOT-3D Ablation', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].set_xlabel('True Pressure'); axes[1].set_ylabel('Predicted Pressure')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'prediction_vs_truth.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(" ✓ prediction_vs_truth.png 已保存")


# ============================================================================ #
# 主程序修改 (在main()函数中添加对比实验)
# ============================================================================ #

def main():
    import os
    import torch
    from sklearn.model_selection import train_test_split

# 定义保存路径
    train_path = "data/car/train"
    test_path = "data/car/test"
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    
    print("=" * 70)
    print("  GAOT-3D vs DeepONet / GNO / GINO  完整对比实验")
    print("=" * 70)

    if not HAS_TORCH:
        print("错误: 需要 PyTorch 环境"); return

    # ===================== [1] 数据准备 =====================

    print("\n[1] 生成代理数据...")
    n_points = int(os.environ.get("GAOT_N_POINTS", "10000"))
    coords = ProxyDataGenerator.generate_car_surface(n_points=n_points)
    pressure = ProxyDataGenerator.generate_pressure_field(coords)
    train_c, test_c, train_p, test_p = train_test_split(
        coords, pressure, test_size=0.2, random_state=42)
    print(f"  训练集: {len(train_c)} 点  |  测试集: {len(test_c)} 点")
    print(f"  压力范围: [{pressure.min():.2f}, {pressure.max():.2f}]")
    # ================= 新增：保存数据 =================
    print("\n[2] 保存数据集到本地...")

# 转换为 Tensor（如果它们原本是 numpy array 的话）
    train_c_tensor = torch.tensor(train_c, dtype=torch.float32) if not isinstance(train_c, torch.Tensor) else train_c.float()
    train_p_tensor = torch.tensor(train_p, dtype=torch.float32) if not isinstance(train_p, torch.Tensor) else train_p.float()
    test_c_tensor = torch.tensor(test_c, dtype=torch.float32) if not isinstance(test_c, torch.Tensor) else test_c.float()
    test_p_tensor = torch.tensor(test_p, dtype=torch.float32) if not isinstance(test_p, torch.Tensor) else test_p.float()

# 保存训练集和测试集（每类一个文件，简单明了）
    torch.save({"coords": train_c_tensor, "pressure": train_p_tensor}, os.path.join(train_path, "train_data.pt"))
    torch.save({"coords": test_c_tensor, "pressure": test_p_tensor}, os.path.join(test_path, "test_data.pt"))

    print(f"  ✓ 训练集已保存至: {train_path}/train_data.pt")
    print(f"  ✓ 测试集已保存至: {test_path}/test_data.pt")

    # ===================== [2] 训练所有模型 =====================
    results = {}
    EPOCHS = int(os.environ.get("GAOT_EPOCHS", "500"))

    # --- GAOT-3D 系列 ---
    # 3D-only proxy-data architecture comparison. Original GAOT-3D keeps the
    # sequential 3D processor; Hop variants use the new symmetric processor.
    gaot_configs = {
        "Original GAOT-3D": {
            "magno_config": MAGNOConfig(use_geometric_embedding=True),
            "transformer_config": TransformerConfig(num_layers=4),
            "processor_type": "sequential",
            "use_sl_pinn": False,
        },
        "GAOT-3D+Hop": {
            "magno_config": MAGNOConfig(use_geometric_embedding=True),
            "transformer_config": TransformerConfig(num_layers=2),
            "processor_type": "u_shaped",
            "use_sl_pinn": False,
        },
        "GAOT-3D+Hop+SLPINN": {
            "magno_config": MAGNOConfig(use_geometric_embedding=True),
            "transformer_config": TransformerConfig(num_layers=2),
            "processor_type": "u_shaped",
            "use_sl_pinn": True,
        },
        "GAOT-3D w/o Transformer": {
            "transformer_config": TransformerConfig(num_layers=0),
            "processor_type": "sequential",
            "use_sl_pinn": False,
        },
    }
 # ★★★ 提前创建 weights 文件夹 ★★★
    import os
    weights_dir = "weights"
    os.makedirs(weights_dir, exist_ok=True)
    print("\n[3] 训练 GAOT-3D 系列...")
    for name, cfg in gaot_configs.items():
        print(f"  ▸ {name}")
        torch.manual_seed(42)
        model = GAOT3D(**cfg)
        parameter_count = sum(p.numel() for p in model.parameters())
        trainer = Trainer(model, lr=1e-3)
        t_c = torch.tensor(train_c, dtype=torch.float32)
        t_p = torch.tensor(train_p, dtype=torch.float32)
        for ep in range(EPOCHS):
            loss_dict = trainer.train_step(t_c, None, t_p)
            # ===== 评估（3 处都要改成这样） =====
        model.eval()
        with torch.no_grad():
            pred = model(
                torch.tensor(test_c, dtype=torch.float32),
                torch.tensor(test_c, dtype=torch.float32)
                )
            pred_np = pred.detach().cpu().numpy().flatten()   # ← 用 flatten
            results[name] = {
                "prediction": pred_np,
                "Parameters": parameter_count,
                **compute_metrics(pred_np, test_p)
           }
# ============================================================
        # 📦 ★★★ 加在这里：每个模型训练完立刻保存权重 ★★★
        # ============================================================
        # 把模型名字里的空格和特殊字符替换掉，作为文件名
        safe_name = name.replace(" ", "_").replace("+", "plus").replace("/", "_")
        save_path = os.path.join(weights_dir, f"{safe_name}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"    💾 权重已保存至: {save_path}")

    # --- 深度学习基线 ---
    baselines = {
     "DeepONet": (DeepONet, {"hidden_dim": 64}),
     "GNO":      (GNO,      {"hidden_dim": 64, "k_neighbors": 16}),
     "GINO":     (GINO,     {"hidden_dim": 64, "k_neighbors": 16}),
     "RIGNO":    (RIGNOBaseline,
                   {"hidden_dim": 64, "k_neighbors": 16, "num_layers": 2}),
     "Geo-FNO":  (GeoFNOBaseline, {"hidden_dim": 64, "num_modes": 12}),
 }


    print("\n[4] 训练深度学习基线...")
    for name, (cls, kwargs) in baselines.items():
        print(f"  ▸ {name}")
        torch.manual_seed(42)
        model = train_baseline(cls, train_c, train_p, epochs=EPOCHS, **kwargs)
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(test_c, dtype=torch.float32),
                        torch.tensor(test_c, dtype=torch.float32))
            pred_np = pred.squeeze(-1).detach().cpu().numpy()
            results[name] = {
                "prediction": pred_np,
                "Parameters": sum(p.numel() for p in model.parameters()),
                **compute_metrics(pred_np, test_p),
            }
# ============================================================
        # 📦 ★★★ 加在这里：保存基线模型权重 ★★★
        # ============================================================
        save_path = os.path.join(weights_dir, f"{name}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"    💾 权重已保存至: {save_path}")            

    # ===================== [3] 可视化 =====================
    print("\n[5] 生成可视化图表...")
    visualize_comparison(results, test_c, test_p)

    # ===================== [4] 结果分析 =====================
    print("\n" + "=" * 70)
    print("  实验结果 (按 Rel_L2 升序排列)")
    print("=" * 70)
    sorted_res = sorted(results.items(), key=lambda x: x[1]['Rel_L2'])
    print(f"  {'Model':<30} {'Parameters':>12} {'MSE':>12} {'MAE':>10} {'Rel_L2':>10}")
    print("  " + "-" * 80)
    for name, m in sorted_res:
        print(f"  {name:<30} {m.get('Parameters', 0):>12,d} {m['MSE']:>12.4f} {m['MAE']:>10.4f} {m['Rel_L2']:>10.4f}")

    print("\n" + "=" * 70)
    print("  实验结论分析")
    print("=" * 70)

    best_name, best_m = sorted_res[0]
    second_name, second_m = sorted_res[1]

    print(f"\n  ① 最优模型: {best_name}  (Rel_L2 = {best_m['Rel_L2']:.4f})")
    if second_m['Rel_L2'] > 0:
        improvement = (1 - best_m['Rel_L2'] / second_m['Rel_L2']) * 100
        print(f" ② 相比次优模型 ({second_name}), 误差降低了 {improvement:.1f}%")

    # 消融分析
    original_3d_rel = results["Original GAOT-3D"]["Rel_L2"]
    full_rel = results["GAOT-3D+Hop"]["Rel_L2"]
    notrans_rel = results["GAOT-3D w/o Transformer"]["Rel_L2"]
    slp_rel = results["GAOT-3D+Hop+SLPINN"]["Rel_L2"]
    print(f"\n  ③ 消融实验:")
    print(f"     - Original GAOT-3D    : Rel_L2 = {original_3d_rel:.4f}")
    print(f"     - GAOT-3D+Hop         : Rel_L2 = {full_rel:.4f}")
    print(f"     - 移除 Transformer      : Rel_L2 = {notrans_rel:.4f}  (恶化 {((notrans_rel/full_rel)-1)*100:.1f}%)")
    print(f"     - Hop + SLPINN        : Rel_L2 = {slp_rel:.4f}  (change {((slp_rel/full_rel)-1)*100:.1f}%)")

    # 基线对比分析
    print(f"\n  ④ 与深度学习基线对比:")
    for name in ["DeepONet", "GNO", "GINO", "RIGNO", "Geo-FNO"]:
        if name in results:
            r = results[name]["Rel_L2"]
            ratio = r / full_rel
            print(f"     - {name:<12}: Rel_L2 = {r:.4f}  (是GAOT-3D的 {ratio:.2f} 倍)")

    
    print("=" * 70)
    


if __name__ == '__main__':
    main()

