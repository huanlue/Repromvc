"""聚类评估指标。标签只在这里和确定簇数时使用。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score


def accuracy(pred, y):
    """ACC: 用匈牙利算法找预测簇和真实标签的最优一对一匹配。"""
    K = len(np.unique(y))
    C = np.zeros((K, K))  # C[k, t] = 预测为 k 且真实为 t 的样本数
    for p, t in zip(pred, y):
        C[p, t] += 1
    row_ind, col_ind = linear_sum_assignment(-C)
    return float(C[row_ind, col_ind].sum() / len(y))


def nmi(pred, y):
    return float(normalized_mutual_info_score(y, pred))


def purity(pred, y):
    """Purity: 每个簇里出现最多的那个真实标签, 数量之和除以总样本数。"""
    total = 0
    for k in np.unique(pred):
        mask = pred == k
        total += int(np.bincount(y[mask]).max())
    return total / len(y)


def evaluate(pred, y):
    """返回 dict(acc=..., nmi=..., purity=...)。"""
    return {"acc": accuracy(pred, y), "nmi": nmi(pred, y), "purity": purity(pred, y)}
