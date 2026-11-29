"""数据加载、逐视图标准化与 torch Dataset。

TODO(用户实现):
  1. 读入多视图数据(参考 BONE/utils/MVDataset.py 的读取方式, 但独立重写)。
  2. 统一样本顺序, 返回 [n_samples, d_v] 的列表和标签 y。
  3. 逐视图 StandardScaler / MinMaxScaler(标签不参与)。
  4. 封装成 torch.utils.data.TensorDataset。
"""


def load_views(dataset: str, data_root: str):
    """返回 (views: list[np.ndarray], y: np.ndarray, n_clusters: int)。"""
    raise NotImplementedError


def standardize_views(views, fit=True, scalers=None):
    """逐视图标准化。fit=True 时返回新的 scaler 列表。"""
    raise NotImplementedError
