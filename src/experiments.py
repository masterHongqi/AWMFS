import numpy as np
from .data import RESULTS, CONDITIONS, TRUTH as truth
from .noise import make_support
from .prototypes import (
    one_nn,
    mean_proto,
    median_proto,
    weighted_proto,
    fisher_proto,
    combined,
)


def run_main(features, tasks):
    ids, query = tasks["ids"], tasks["query"]
    rows = []

    def evaluate(rep, mode, h, K=5):
        z = features[rep]
        j = make_support(tasks, mode, h, K)
        s = z[j]
        q = z[query]
        mu = s.mean(2)
        r = ((s - mu[:, :, None]) ** 2).sum(-1)
        w = np.exp(-r / (r.mean(2, keepdims=True) + 1e-10))
        w /= w.sum(2, keepdims=True)
        weighted = (s * w[:, :, :, None]).sum(2)
        ref = z[ids[:, :, :K]].mean(2)
        shift = [np.linalg.norm(c - ref, axis=-1).mean(1) * 255 for c in (mu, weighted)]
        scores = np.array(
            [
                [
                    (fn(a, b) == truth).mean() * 100
                    for fn in (
                        one_nn,
                        mean_proto,
                        median_proto,
                        weighted_proto,
                        fisher_proto,
                        combined,
                    )
                ]
                for a, b in zip(s, q)
            ]
        )
        delta = scores[:, 3] - scores[:, 1]
        vals = np.column_stack([scores, *shift, w[:, :, :h].sum(2).mean(1) * 100])
        rows.append((rep, mode, K, h, vals))
        print(
            rep,
            mode,
            K,
            h,
            *vals.mean(0).round(2),
            round(1.96 * delta.std(ddof=1) / np.sqrt(600), 2)
        )

    for rep in features:
        for mode, h in CONDITIONS:
            evaluate(rep, mode, h)
    evaluate("local", "clean", 0, 10)
    for mode in ["soil", "cotton"]:
        for h in (2, 4):
            evaluate("local", mode, h, 10)
    names = ["%s_%s_%d_%d" % r[:4] for r in rows]
    np.savez_compressed(
        RESULTS / "scores.npz",
        ids=ids,
        query=query,
        cotton=tasks["cotton"],
        **dict(zip(names, [r[-1] for r in rows]))
    )
    with open(RESULTS / "summary.csv", "w") as f:
        print(
            "setting,NN,mean,median,weighted,Fisher,both,shift_mean,shift_weighted,error_mass,delta,half95",
            file=f,
        )
        for name, (*_, v) in zip(names, rows):
            d = v[:, 3] - v[:, 1]
            print(
                name,
                *v.mean(0),
                d.mean(),
                1.96 * d.std(ddof=1) / np.sqrt(600),
                sep=",",
                file=f
            )
