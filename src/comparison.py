"""Evaluate the seven baselines and AB on the same support and query sets."""
import numpy as np
from .data import RESULTS, CONDITIONS, TRUTH as truth
from .noise import make_support
from .prototypes import mean_proto
from .baselines import extra_scores


def run_comparison(x, a):
    allrows = []
    for mode, h in CONDITIONS:
        j = make_support(a, mode, h)
        v = a[f"local_{mode}_5_{h}"][:, :6]
        extra = []
        for i, (s, q) in enumerate(zip(x[j], x[a["query"]])):
            assert np.isclose((mean_proto(s, q) == truth).mean() * 100, v[i, 1])
            extra.append(extra_scores(s, q, truth))
        allrows.append(np.column_stack([v, extra]))
    b = np.array(allrows)
    np.savez_compressed(RESULTS / "comparison.npz", comparison=b)
