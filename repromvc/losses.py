"""损失函数。所有返回的 loss 必须是标量 Tensor 且 requires_grad=True。

TODO(用户实现):
  1. recon_loss: 逐视图 MSE, 按特征维度归一化后再求和。
  2. consistency_loss: 各视图概率与融合概率之间的 KL / 交叉熵。
  3. entropy_reg: 对融合概率的熵做正则(避免塌缩到平凡解)。
  4. balance_reg(可选): 软平衡, 不要硬性要求簇等大。
"""


def recon_loss(x, x_hat, eps=1e-8):
    raise NotImplementedError


def consistency_loss(probs, fused):
    raise NotImplementedError


def entropy_reg(fused):
    raise NotImplementedError


def total_loss(recon, consistency, ent, weights, warmup=1.0):
    """按 warmup 系数加权组合。warmup 在 trainer 里推进。"""
    raise NotImplementedError
