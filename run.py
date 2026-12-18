"""Run the five Landsat experiments from the original train/test split."""
import numpy as np
from threadpoolctl import threadpool_limits
from src.data import load, sample_tasks, RESULTS
from src.features import representations
from src.experiments import run_main
from src.comparison import run_comparison
from src.paper import run_paper


def main():
    RESULTS.mkdir(exist_ok=True)
    x, y, n = load()
    print("Sampling 600 tasks and fitting the base-class projections...")
    run_main(representations(x, y, n), sample_tasks(y, n))
    print("Fitting the comparison classifiers...")
    with np.load(RESULTS / "scores.npz") as scores:
        run_comparison(x, scores)
    run_paper()
    print("Done. See paper/ for the five experiments.")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
