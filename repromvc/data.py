"""数据加载、逐视图标准化与 torch Dataset。

TODO(用户实现):
  1. 读入多视图数据(参考 BONE/utils/MVDataset.py 的读取方式, 但独立重写)。
  2. 统一样本顺序, 返回 [n_samples, d_v] 的列表和标签 y。
  3. 逐视图 StandardScaler / MinMaxScaler(标签不参与)。
  4. 封装成 torch.utils.data.TensorDataset。
"""

import numpy as np
import scipy.io as sio
import torch
from sklearn.preprocessing import StandardScaler


# 元信息: 只写你第一批要用到的两个, 其余按需补
DATASET_INFO = {
    "MSRC": {"n_views": 4, "dims": (24, 512, 256, 254)},
    "BDGP": {"n_views": 2, "dims": (1750, 79)},
}


class MultiViewData:
    def __init__(self, views, labels):
        self.views = views                # list[np.ndarray], 每个 (n, d_v)
        self.labels = labels              # (n,), 0-based
        self.n = len(labels)
        self.n_views = len(views)
        self.dims = [v.shape[1] for v in views]
        self.n_clusters = int(np.unique(labels).size)

    def shuffle(self, seed=42):
        idx = np.random.default_rng(seed).permutation(self.n)
        self.views = [v[idx] for v in self.views]
        self.labels = self.labels[idx]
        return self

    def standardize(self):
        self.scalers = []
        for v in range(self.n_views):
            sc = StandardScaler()
            # fit_transform 输出 (n, d); 保留 scaler 是给"新样本/测试"用的
            self.views[v] = sc.fit_transform(self.views[v]).astype(np.float32)
            self.scalers.append(sc)
        return self

    def to_tensors(self):
        xs = [torch.from_numpy(v) for v in self.views]
        y = torch.from_numpy(self.labels)
        return xs, y


def load_mat(dataset, data_root):
    """读 .mat, 统一成 list[(n, d_v)] 和 0-based 标签 (n,)。"""
    mat = sio.loadmat(f"{data_root}/{dataset}.mat")

    # reshape(-1) 把 (1,n) 或 (n,1) 都压平; return_inverse 把标签
    # 映射成连续 0..K-1, 避免某些数据集标签不是从 0 开始导致指标对不上
    y_raw = np.asarray(mat["Y"]).reshape(-1)
    labels = np.unique(y_raw, return_inverse=True)[1].astype(np.int64)

    views = []
    for v in range(DATASET_INFO[dataset]["n_views"]):
        x = np.asarray(mat[f"X{v+1}"], dtype=np.float32)
        if x.ndim > 2:                     # 少数视图是 (d, h, w) 或 (n, h, w)
            x = x.reshape(x.shape[0], -1)
        d_expected = DATASET_INFO[dataset]["dims"][v]
        if x.shape == (d_expected, len(labels)):   # (d, n) -> (n, d)
            x = x.T
        views.append(x.reshape(len(labels), -1).astype(np.float32))
    return views, labels