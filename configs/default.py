"""默认配置。先跑通，不要一上来调太多旋钮。"""


class Config:
    # 数据集
    dataset: str = "BDGP"          # 链路调试先用 MSRC, 正式结果用 BDGP
    data_root: str = "E:/VS_code_source/Clustering_Research/data"

    # MLP网络
    latent_dim: int = 64           # 各视图统一到的隐变量维度
    hidden_dims: tuple = (256, 128)

    # 训练
    batch_size: int = 4096
    epochs: int = 100
    lr: float = 5e-3          # 聚类头和训练用
    lr_cluster: float = 3e-4  # 微调编码器用, 比 lr 小一个量级
    weight_decay: float = 1e-4
    seed: int = 42
    warmup_epochs = 30
    pretrain_epochs: int = 100
    finetunr_epochs: int = 150
    w_recon_finetune: float = 0.5   # IDEC 拉住编码器


    # 损失权重(warm-up: 从 0 线性/阶梯升到目标值)
    w_recon: float = 1.0
    w_contrast: float = 0.1  # 对比学习
    w_bal: float = 0.1  # 软平衡
    w_dec: float = 1.0  # 主聚类信号
    # 输出
    out_dir: str = "../results"
