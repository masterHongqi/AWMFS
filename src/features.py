import numpy as np
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.decomposition import PCA


def representations(x, y, n_train):
    base = np.flatnonzero((np.arange(len(x)) < n_train) & np.isin(y, [1, 2, 5]))
    pca = PCA(4, svd_solver="full").fit(x[base])
    nca = NeighborhoodComponentsAnalysis(
        n_components=4, init="pca", max_iter=30, random_state=42
    ).fit(x[base], y[base])
    return dict(center=x[:, 16:20], local=x, pca=pca.transform(x), nca=nca.transform(x))
