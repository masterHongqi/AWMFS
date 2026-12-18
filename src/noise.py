import numpy as np


def make_support(tasks, mode, h, K=5):
    """返回 [任务, 指定类别 G/D/V, 样本位置]。h 是每类替换数。"""
    if not 0 <= h <= K <= 10 or K == 0:
        raise ValueError("需要 0 <= h <= K <= 10 且 K > 0")
    indices = tasks["ids"][:, :, :K].copy()
    if mode == "clean" and h == 0:
        return indices
    if mode == "cotton" and h <= 4:
        indices[:, :, :h] = tasks["cotton"][:, :, :h]
    elif mode in ("soil", "reverse"):
        # 正向时三组接收 V、G、D，反向时接收 D、V、G
        step = 1 if mode == "soil" else -1
        indices[:, :, :h] = np.roll(indices[:, :, :h], step, axis=1)
    else:
        raise ValueError("请检查误标模式和替换数，棉田每组最多四条")
    return indices
