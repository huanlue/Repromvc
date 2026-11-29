"""默认配置。先跑通，不要一上来调太多旋钮。"""


class Config:
    # 数据集
    dataset: str = "MSRC"          # 链路调试先用 MSRC, 正式结果用 BDGP
    data_root: str = "E:/VS_code_source/Clustering_Research/data"
    n_views: int = 4

    # 网络
    latent_dim: int = 64           # 各视图统一到的隐变量维度
    hidden_dims: tuple = (256, 128)

    # 聚类
    n_clusters: int = 7            # 由数据标签决定, 调试时手动填

    # 训练
    batch_size: int = 256
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42

    # 损失权重(warm-up: 从 0 线性/阶梯升到目标值)
    w_recon: float = 1.0
    w_consistency: float = 0.1
    w_entropy: float = 0.01
    warmup_epochs: int = 20

    # 输出
    out_dir: str = "../results"
