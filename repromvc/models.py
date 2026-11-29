"""编码器、解码器、共享聚类头与概率融合。

第一版只写 MLP。接口保持不变, 后续把 encoder 换成 Transformer 时
不碰损失函数和训练循环。

TODO(用户实现):
  1. MLPEncoder: 每视图一个, 输出统一 latent_dim。
  2. MLPDecoder: 从 latent 重建回原视图维度。
  3. ClusterHead: 共享头, 输出 softmax 概率 [B, n_clusters]。
  4. fuse_probs: 先做均匀平均; 可学习权重留到 ablation。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int, hidden_dims: tuple):
        super().__init__()
        dims = [in_dim, *hidden_dims, latent_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # 最后一层不加激活, 隐变量保持线性
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPDecoder(nn.Module):
    '''保持和编码器对称'''
    def __init__(self, latent_dim: int, out_dim: int, hidden_dims: tuple):
        super().__init__()
        dims = [latent_dim, *hidden_dims, out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:       # 重建目标是原始实数，不是概率
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z):
            return self.net(z)


class ClusterHead(nn.Module):
    def __init__(self, latent_dim: int, n_clusters: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, n_clusters)

    def forward(self, z):
        """返回 [B, n_clusters] 的 softmax 概率。"""
        return F.softmax(self.fc(z), dim=-1)   # (B, K)


def fuse_probs(probs):
    """probs: list of [B, K] -> 均匀平均 [B, K]。"""
    return torch.stack(probs, dim=0).mean(dim=0)
