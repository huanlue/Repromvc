"""训练入口。用法示例: python scripts/run_train.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from configs.default import Config
from repromvc.data import load_mat, MultiViewData
from repromvc.trainer import Trainer
import numpy as np

from sklearn.cluster import KMeans
from repromvc.metrics import evaluate

from repromvc.utils import set_seed

def main():
    # TODO: 读 config -> 加载数据 -> 构建模型 -> Trainer.train -> 评估
    cfg = Config
    set_seed(cfg.seed)
    views, labels = load_mat(cfg.dataset, cfg.data_root)
    mv = MultiViewData(views, labels).standardize().shuffle(cfg.seed)

    trainer = Trainer(cfg)
    # trainer.train(mv)
    trainer.pretrain(mv)
    trainer.finetune(mv)

    zs = trainer.extract_latents(mv)
    z_cat = np.concatenate([z.numpy() for z in zs], axis=1)  # (n, latent*n_views)

    # our's method
    pred_repro = trainer.predict(mv)
    # 用k-means 预测
    pred_kmeans = KMeans(n_clusters=mv.n_clusters, n_init=10,
                         random_state=cfg.seed).fit_predict(z_cat)
    print('ReProMVC:', evaluate(pred_repro, mv.labels))
    print('K-means :', evaluate(pred_kmeans, mv.labels))


if __name__ == "__main__":
    main()
