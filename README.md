# An Adaptive Weighting Model for Few-Shot Remote Sensing Classification

Xin Zhao · Southeast University · cnzhaox@163.com

If two of the five samples labeled as damp grey soil are wrong, how much does it matter whether they came from another soil class or a cotton field? This project uses Landsat observations to study that question. It compares eight classifiers on the same 600 tasks.

![Figure 1. The support set feeds both weighting modules. The query follows a separate path to the nearest prototype decision.](data/framework.png)

*Figure 1 from the paper.* Each row on the left is a group of five samples with the same assigned label. The red box marks the substituted samples so the reader can see them. The classifier never receives that information.

## Run the experiments

Use Python 3.11. From the directory containing `run.py`, run

```sh
python -m pip install -r requirements.txt
python run.py
```

The data are included. The experiments run on a CPU. No dataset download, pretrained model or previous run is needed. Running the command again replaces the generated files with the same names.

## Result Reproduction

The five experiment summaries in `paper/` report mean query accuracy (%) over 600 tasks. The table below links each paper result to its numerical data.

| Paper | Experiment | File in `paper/`|
|---|---|---|
| Table 5, Fig. 2 | Eight classifiers | `01_classifiers.csv`|
| Table 6, Fig. 3 | Contributions of A and B | `02_ablation.csv`|
| Table 7 | Four feature representations | `03_projection.csv`|
| Fig. 4 | Five vs. ten support samples per class | `04_budget.csv`|
| Fig. 5 | Forward vs. reverse mislabeling | `05_direction.csv`, `05_confusion.csv`|

Figure 3 uses `02_ablation_paired.csv`. Each difference is the accuracy of the focus method minus that of the control on the same task. The 95% intervals use the mean difference plus or minus 1.96 times its standard error, in percentage points.

For Figure 5, each row of a confusion matrix is a true class. Its percentages sum to 100 before rounding. The individual predictions are in `05_predictions.npz`, where 0, 1 and 2 mean G, D and V. The other numbered NPZ files contain per-task accuracies. The `results/` directory holds intermediate scores and sampled record indices.

## Data source

A. Srinivasan. [Statlog (Landsat Satellite)](https://doi.org/10.24432/C55887). UCI Machine Learning Repository. The original archive is included as `data/landsat.zip` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
