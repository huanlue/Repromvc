"""训练循环: warm-up、损失记录、梯度审计钩子。"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from repromvc.models import MLPEncoder, MLPDecoder, ClusterHead, fuse_probs
from repromvc.losses import recon_loss, balance_loss, cross_view_contrastive, dec_loss, total_loss


class Trainer:
    def __init__(self, config):
         self.cfg = config
         self.encoders = None
         self.decoders = None
         self.head = None

    def pretrain(self, mv):
        cfg = self.cfg
        xs, y = mv.to_tensors()
        loader = DataLoader(TensorDataset(*xs, y), batch_size=cfg.batch_size,
                            shuffle=True, drop_last=False)

        self.encoders = [MLPEncoder(d, cfg.latent_dim, cfg.hidden_dims) for d in mv.dims]
        self.decoders = [MLPDecoder(cfg.latent_dim, d, cfg.hidden_dims[::-1]) for d in mv.dims]
        params = [p for m in self.encoders + self.decoders for p in m.parameters()]
        opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

        for epoch in range(1, cfg.pretrain_epochs + 1):
            acc, n_batches = 0.0, 0
            for batch in loader:
                xb = list(batch[:-1])
                zs = [enc(v) for enc, v in zip(self.encoders, xb)]
                recs = [dec(z) for dec, z in zip(self.decoders, zs)]
                loss, _ = recon_loss(xb, recs)
                opt.zero_grad()
                loss.backward()
                opt.step()
                acc += loss.item()
                n_batches += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"pretrain {epoch:3d} recon={acc / n_batches:.4f}")

    def finetune(self, mv):
        cfg = self.cfg
        xs, y = mv.to_tensors()
        loader = DataLoader(TensorDataset(*xs, y), batch_size=cfg.batch_size,
                            shuffle=True, drop_last=False)

        for dec in self.decoders:  # 解冻, 让重建拉住编码器
            for p in dec.parameters():
                p.requires_grad = True

        self.head = ClusterHead(cfg.latent_dim, mv.n_clusters)
        opt = torch.optim.Adam([
            {"params": [p for e in self.encoders for p in e.parameters()], "lr": cfg.lr_cluster},
            {"params": [p for d in self.decoders for p in d.parameters()], "lr": cfg.lr_cluster},
            {"params": self.head.parameters(), "lr": cfg.lr},
        ], weight_decay=cfg.weight_decay)

        for epoch in range(1, cfg.finetunr_epochs + 1):
            acc, n_batches = {"recon": 0.0, "dec": 0.0, "bal": 0.0, "contrast": 0.0}, 0
            for batch in loader:
                xb = list(batch[:-1])
                zs = [enc(v) for enc, v in zip(self.encoders, xb)]
                recs = [dec(z) for dec, z in zip(self.decoders, zs)]
                probs = [self.head(z) for z in zs]
                fused = fuse_probs(probs)

                recon, _ = recon_loss(xb, recs)
                dec = dec_loss(fused)
                bal = balance_loss(fused)
                contrast = cross_view_contrastive(probs)  # 在概率上做跨视图对比
                loss = (cfg.w_dec * dec + cfg.w_bal * bal +
                        cfg.w_recon_finetune * recon + cfg.w_contrast * contrast)# 重建权重给小值

                opt.zero_grad()
                loss.backward()
                opt.step()
                acc["recon"] += recon.item()
                acc["dec"] += dec.item()
                acc["bal"] += bal.item()
                acc["contrast"] += contrast.item()
                n_batches += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"finetune {epoch:3d} " +
                      " ".join(f"{k}={v / n_batches:.4f}" for k, v in acc.items()))

    # def train(self, mv, pretrain_epochs=30):
    #     cfg = self.cfg
    #     xs, y = mv.to_tensors()
    #     ds = TensorDataset(*xs, y)
    #     loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    #
    #     encoders = [MLPEncoder(d, cfg.latent_dim, cfg.hidden_dims) for d in mv.dims]
    #     decoders = [MLPDecoder(cfg.latent_dim, d, cfg.hidden_dims[::-1]) for d in mv.dims]
    #     self.head = ClusterHead(cfg.latent_dim, cfg.n_clusters)
    #     self.encoders, self.decoders = encoders, decoders
    #
    #     params = [p for m in encoders + decoders + [self.head] for p in m.parameters()]
    #     opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    #
    #     history = []  # 每个 epoch 存一条
    #     for epoch in range(1, cfg.epochs + 1):
    #         if epoch <= pretrain_epochs:
    #             scale = 0.0  # 先纯重建, 让 encoder 把好特征学出来
    #         else:
    #             scale = min(1.0, (epoch - pretrain_epochs) / cfg.warmup_epochs)
    #         acc = {"recon": 0.0, "contrast": 0.0, "bal": 0.0, "dec": 0.0}
    #         n_batches = 0
    #         for batch in loader:
    #             xb = list(batch[:-1])
    #             zs = [enc(v) for enc, v in zip(encoders, xb)]
    #             recs = [dec(z) for dec, z in zip(decoders, zs)]
    #             probs = [self.head(z) for z in zs]
    #             fused = fuse_probs(probs)
    #
    #             recon, _ = recon_loss(xb, recs)
    #             contrast = cross_view_contrastive(probs)
    #             bal = balance_loss(fused)
    #             dec = dec_loss(fused)
    #             loss = total_loss(recon, contrast, bal, dec,
    #                               cfg.w_contrast, cfg.w_bal, cfg.w_dec, scale)
    #             opt.zero_grad()
    #             loss.backward()
    #             opt.step()
    #
    #             acc["recon"] += recon.item()
    #             acc["contrast"] += contrast.item()
    #             acc["bal"] += bal.item()
    #             acc["dec"] += dec.item()
    #             n_batches += 1
    #
    #         row = {k: v / n_batches for k, v in acc.items()}
    #         history.append((epoch, row))
    #         if epoch == 1 or epoch % 5 == 0:
    #             print(f"epoch {epoch:3d} " +
    #                   " ".join(f"{k}={v:.4f}" for k, v in row.items()))
    #     return history

    @torch.no_grad()
    def extract_latents(self, mv):
        '''提取隐变量 (检查用)'''
        for e in self.encoders:
            e.eval()
        xs = mv.to_tensors()[0]  # 不带标签, 只取视图
        return [enc(x) for enc, x in zip(self.encoders, xs)]

    def predict(self, mv):
        '''直接用训练好的融合概率做 argmax 预测'''
        for e in self.encoders:
            e.eval()
        self.head.eval()
        xs = mv.to_tensors()[0]
        zs = [enc(x) for enc, x in zip(self.encoders, xs)]
        probs = [self.head(z) for z in zs]
        return fuse_probs(probs).argmax(dim=-1).numpy()