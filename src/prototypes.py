import numpy as np

# s: (类别数, 每类参考图数, 特征维数)，q: (查询数, 特征维数)
def nearest(q, centers, weights=1):
    return (((q[:, None] - centers) ** 2) * weights).sum(2).argmin(1)


def one_nn(s, q):
    index = nearest(q, s.reshape(-1, s.shape[-1]))
    return index // s.shape[1]


def mean_proto(s, q):
    return nearest(q, s.mean(1))


def median_proto(s, q):
    return nearest(q, np.median(s, 1))


# 模块 A：按组内残差重算中心
def adaptive_center(s, temp=1):
    residual = ((s - s.mean(1)[:, None]) ** 2).sum(2)
    w = np.exp(-residual / (temp * residual.mean(1, keepdims=True) + 1e-10))
    return (w[:, :, None] * s).sum(1) / w.sum(1)[:, None]


# 模块 B：按类间和类内方差比调整特征权重
def fisher_weights(s):
    within = s.var(1).mean(0)
    between = s.mean(1).var(0)
    b = between / (within + 0.1 * within.mean() + 1e-10)
    return 0.5 + 0.5 * b / b.mean() if b.mean() > 0 else np.ones_like(b)


def weighted_proto(s, q, temp=1):
    return nearest(q, adaptive_center(s, temp))


def fisher_proto(s, q):
    return nearest(q, s.mean(1), fisher_weights(s))


def combined(s, q):
    return nearest(q, adaptive_center(s), fisher_weights(s))
