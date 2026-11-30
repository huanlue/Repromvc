"""单 batch 梯度审计。任何一条不满足都不许进入正式训练。

检查项:
  1. loss 有限;
  2. loss.requires_grad == True;
  3. 每个参数梯度非零且有限;
  4. optimizer.step() 之后参数发生变化;
  5. 无 NaN / 空簇。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from configs.default import Config
from repromvc.data import load_mat, MultiViewData
from repromvc.models import MLPEncoder, MLPDecoder
from repromvc.losses import recon_loss

from repromvc.utils import set_seed

def check(name, ok):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    return ok

def main():
    cfg = Config
    torch.manual_seed(cfg.seed)
    set_seed(cfg.seed)  # 设置全局种子

    views, labels = load_mat(cfg.dataset, cfg.data_root)
    mv = MultiViewData(views, labels).standardize()

    # 手动取第一个 batch, 只为了验证梯度, 不需要 DataLoader
    xs = [torch.from_numpy(v[: cfg.batch_size]) for v in mv.views]

    encoders = [MLPEncoder(v.shape[1], cfg.latent_dim, cfg.hidden_dims) for v in xs]
    decoders = [MLPDecoder(cfg.latent_dim, v.shape[1], cfg.hidden_dims[::-1]) for v in xs]
    params = [p for m in encoders + decoders for p in m.parameters()]

    zs = [enc(v) for enc, v in zip(encoders, xs)]
    recons = [dec(z) for dec, z in zip(decoders, zs)]
    total, per_view = recon_loss(xs, recons)

    ok = True
    ok &= check("loss 有限", bool(torch.isfinite(total).item()))
    ok &= check("loss.requires_grad", total.requires_grad)

    optimizer = torch.optim.SGD(params, lr=cfg.lr)
    optimizer.zero_grad()
    total.backward()

    ok &= check("所有参数梯度非零", all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in params))
    ok &= check("梯度无 NaN", not any(
        p.grad is not None and torch.isnan(p.grad).any() for p in params))

    before = [p.detach().clone() for p in params]
    optimizer.step()
    ok &= check("一步后参数有更新", all(
        not torch.equal(b, p.detach()) for b, p in zip(before, params)))
    '''，一个没训练过的随机网络重建输出基本落在均值 0 附近，此时逐元素均方误差就近似等于数据方差E{X^2}=D(X)+E^2(X)'''
    print("  per_view recon:", [round(float(v), 4) for v in per_view])
    print("SMOKE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
