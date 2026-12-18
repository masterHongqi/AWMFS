import numpy as np
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from .prototypes import nearest

ys = np.repeat(np.arange(3), 5)


def knn(s, q):
    idx = ((q[:, None] - s) ** 2).sum(2).argsort(axis=1, kind="stable")[:, :3]
    votes = np.eye(3)[ys[idx]].sum(1)
    return np.where(votes.max(1) == 1, ys[idx[:, 0]], votes.argmax(1))


def geometric(s, q):
    c = s.mean(1)
    for _ in range(30):
        w = 1 / np.maximum(np.linalg.norm(s - c[:, None], axis=2), 1e-8)
        c = (w[:, :, None] * s).sum(1) / w.sum(1)[:, None]
    return nearest(q, c)


def extra_scores(s, q, truth):
    flat = s.reshape(15, 36)
    preds = [knn(flat, q), geometric(s, q)]
    for clf in (
        SVC(C=1, gamma="scale"),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    ):
        preds.append(clf.fit(flat, ys).predict(q))

    return (np.array(preds) == truth).mean(1) * 100
