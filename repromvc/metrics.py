"""聚类评估指标。标签只在这里和确定簇数时使用。"""


def accuracy(pred, y):
    raise NotImplementedError


def nmi(pred, y):
    raise NotImplementedError


def purity(pred, y):
    raise NotImplementedError


def evaluate(pred, y):
    """返回 dict(acc=..., nmi=..., purity=...)。"""
    raise NotImplementedError
