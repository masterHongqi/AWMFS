import zipfile
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRUTH = np.repeat(np.arange(3), 15)
CONDITIONS = [("clean", 0), ("soil", 1), ("soil", 2), ("cotton", 1), ("cotton", 2)]


def load():
    with zipfile.ZipFile(ROOT / "data/landsat.zip") as z:
        train, test = [np.loadtxt(z.open("sat." + n)) for n in ("trn", "tst")]
    records = np.vstack([train, test])
    return records[:, :36] / 255, records[:, -1].astype(int), len(train)


def sample_tasks(y, n_train):
    """先抽十条支持，再取前K条。每个任务的45条查询对所有设置固定。"""
    rng = np.random.default_rng(42)

    def sample(label, size, training=True):
        mask = (np.arange(len(y)) < n_train) == training
        pool = np.flatnonzero(mask & (y == label))
        return np.array([rng.choice(pool, size, replace=False) for _ in range(600)])

    ids = np.stack([sample(k, 10) for k in [3, 4, 7]], 1)
    query = np.stack([sample(k, 15, False) for k in [3, 4, 7]], 1).reshape(600, 45)
    cotton = sample(2, 12).reshape(600, 3, 4)
    return dict(ids=ids, query=query, cotton=cotton)
