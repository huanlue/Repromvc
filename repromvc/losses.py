"""损失函数。所有返回的 loss 必须是标量 Tensor 且 requires_grad=True。

TODO(用户实现):
  1. recon_loss: 逐视图 MSE, 按特征维度归一化后再求和。
  2. consistency_loss: 各视图概率与融合概率之间的 KL / 交叉熵。
  3. entropy_reg: 对融合概率的熵做正则(避免塌缩到平凡解)。
  4. balance_reg(可选): 软平衡, 不要硬性要求簇等大。
"""
import torch
import torch.nn.functional as F


def recon_loss(x, x_hat, eps=1e-8):
    """x, x_hat: list[n_views] of [B, d_v]。
        返回 (total, per_view): total 用于反向传播, per_view 用于记录/绘图。"""
    per_view = [F.mse_loss(x[v], x_hat[v]) for v in range(len(x))]  # 不同视图维度不一致,需要对逐元素平均. sum((x-x̂)²) / N, N 是 batch_size × d_v，也就是这个 batch 里该视图的全部元素个数
    total = sum(per_view)
    return total, per_view


def consistency_loss(probs, fused, eps=1e-8):
    """KL(p_v || fused), 各视图求和。"""
    total = 0.0
    for p in probs:
        total = total + (p * (torch.log(p + eps) - torch.log(fused + eps))).sum(-1).mean()
    return total


def dec_target(fused):
    """由融合概率构造锐化目标分布 q。"""
    f = fused.sum(dim=0)                     # (K,) 每个簇的总概率(频率)
    num = fused ** 2 / (f + 1e-8)            # 平方放大置信度 + 频率归一化
    q = num / num.sum(dim=1, keepdim=True)   # 行归一化, 仍是概率
    return q


def dec_loss(fused):
    q = dec_target(fused).detach()           # q 作为固定目标, 不参与这条路径的梯度
    return (q * (torch.log(q + 1e-8) - torch.log(fused + 1e-8))).sum(-1).mean()

def sharpen_loss(fused, eps=1e-8):
    """样本级熵。最小化它 = 让每个样本的分配更确定。"""
    return -(fused * torch.log(fused + eps)).sum(-1).mean()


def balance_loss(fused, eps=1e-8):
    """KL(簇边际 || 均匀), 软平衡, 不硬性要求等大。"""
    c = fused.mean(dim=0)                     # (K,) 每个簇的平均占比
    uniform = torch.full_like(c, 1.0 / c.shape[0])
    return (c * (torch.log(c + eps) - torch.log(uniform + eps))).sum()

def cross_view_contrastive(probs, temperature=1.0):
    """probs: list[n_views] of (B, K)。同一样本跨视图为正对, 不同样本为负对。"""
    v, n, k = len(probs), probs[0].shape[0], probs[0].shape[1]
    device = probs[0].device

    feats = torch.cat(probs, dim=0)                # (v*n, K)
    feats = F.normalize(feats, dim=1)              # cosine 相似度
    sim = feats @ feats.T / temperature            # (v*n, v*n)

    pos_mask = torch.eye(n, device=device).repeat(v, v)     # 同一样本跨视图
    pos_mask = pos_mask * (torch.ones_like(pos_mask)
                           - torch.eye(v * n, device=device))  # 去掉自己对自己

    logits_mask = torch.ones_like(sim) - torch.eye(v * n, device=device)
    log_prob = sim - torch.log((torch.exp(sim) * logits_mask).sum(1, keepdim=True) + 1e-12)
    mean_log_pos = -(pos_mask * log_prob).sum(1) / (pos_mask.sum(1) + 1e-12)
    return mean_log_pos.mean()


def total_loss(recon, contrast, bal, dec, w_contrast, w_bal, w_dec, scale):
    """只负责加权组合, 不做记录。scale 是 warm-up 系数, 0~1。"""
    return recon + scale * (w_contrast * contrast + w_bal * bal + w_dec * dec)