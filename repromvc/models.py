"""编码器、解码器、共享聚类头与概率融合。

第一版只写 MLP。接口保持不变, 后续把 encoder 换成 Transformer 时
不碰损失函数和训练循环。

TODO(用户实现):
  1. MLPEncoder: 每视图一个, 输出统一 latent_dim。
  2. MLPDecoder: 从 latent 重建回原视图维度。
  3. ClusterHead: 共享头, 输出 softmax 概率 [B, n_clusters]。
  4. fuse_probs: 先做均匀平均; 可学习权重留到 ablation。
"""

import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int, hidden_dims: tuple):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim: int, out_dim: int, hidden_dims: tuple):
        super().__init__()
        raise NotImplementedError

    def forward(self, z):
        raise NotImplementedError


class ClusterHead(nn.Module):
    def __init__(self, latent_dim: int, n_clusters: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, z):
        """返回 [B, n_clusters] 的 softmax 概率。"""
        raise NotImplementedError


def fuse_probs(probs):
    """probs: list of [B, K] -> 均匀平均 [B, K]。"""
    raise NotImplementedError
