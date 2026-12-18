import csv
import numpy as np
from .data import ROOT, CONDITIONS, TRUTH, RESULTS, load
from .noise import make_support
from .prototypes import combined

OUT = ROOT / "paper"
CASES = ["Clean", "Soil20", "Soil40", "Cotton20", "Cotton40"]


def write_table(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)


def report(name, cases, methods, focus):
    """每项包含 条件×任务 的百分制得分。差值固定为重点配置减对照。"""
    write_table(name, [["method", *cases]] + [
        [key, *v.mean(axis=1).round(2)] for key, v in methods.items()
    ])
    np.savez_compressed(OUT / (name + ".npz"), **methods)
    rows = [["case", "focus", "control", "delta_pp", "lower95", "upper95", "wins", "ties", "losses"]]
    for key, v in methods.items():
        if key == focus:
            continue
        for case, diff in zip(cases, methods[focus] - v):
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            avg = diff.mean()
            rows.append([case, focus, key, *np.round([avg, avg-half, avg+half], 4),
                         sum(diff>0), sum(diff==0), sum(diff<0)])
    write_table(name + "_paired", rows)

def gather(data, rep, col=5, shots=5):
    return np.stack([data[f"{rep}_{mode}_{shots}_{h*shots//5}"][:,col]
                     for mode,h in CONDITIONS])


def exp01_classifiers(b):
    # 比较七种基准分类器和 AB，均使用原始36维。
    columns = {"1-NN":0,"3-NN":6,"RBF-SVM":8,"Shrinkage LDA":9,
               "Mean":1,"Median":2,"GeoMedian":7,"AB":5}
    report("01_classifiers", CASES, {k:b[:,:,i] for k,i in columns.items()}, "AB")


def exp02_ablation(b):
    report("02_ablation", CASES, {k:b[:,:,i] for k,i in
           [("Base",1),("A",3),("B",4),("AB",5)]}, "AB")


def exp03_projection(data):
    # 中心四波段仅是选列对照，PCA 和 NCA 都从36维投影到4维。
    report("03_projection", CASES, {name:gather(data,rep) for name,rep in
           [("Raw36","local"),("PCA4","pca"),("NCA4","nca"),("Center4","center")]}, "Raw36")


def exp04_budget(data):
    report("04_budget", CASES, {f"K{k}":gather(data,"local",shots=k) for k in (5,10)}, "K10")


def exp05_direction(data):
    # 补做 AB 反向错标，保存每个任务的原始预测和按真实类别归一化的混淆矩阵。
    x,_,_=load()
    preds={}
    cases=[]
    rows=[["case","true","predict_G","predict_D","predict_V"]]
    for mode in ("soil","reverse"):
        for h in [1,2]:
            key=f"{mode}{20*h}"
            cases.append(key)
            support=x[make_support(data,mode,h)]
            pred=np.stack([combined(s,q) for s,q in zip(support,x[data["query"]])])
            preds[key]=pred
            cm=np.bincount((3*TRUTH+pred).ravel(),minlength=9).reshape(3,3)
            for label,row in zip("GDV",cm):
                rows.append([key,label,*(100*row/row.sum()).round(3)])
            if mode=="soil":
                np.testing.assert_allclose((pred==TRUTH).mean(1)*100,data[f"local_soil_5_{h}"][:,5])
    np.savez_compressed(OUT/"05_predictions.npz",**preds)
    write_table("05_confusion",rows)
    scores=np.stack([(preds[k]==TRUTH).mean(1)*100 for k in cases])
    report("05_direction",["Soil20","Soil40"],{"Forward":scores[:2],"Reverse":scores[2:]},"Reverse")


def run_paper():
    OUT.mkdir(exist_ok=True)
    with np.load(RESULTS/"scores.npz") as data, np.load(RESULTS/"comparison.npz") as comp:
        b=comp["comparison"]
        np.testing.assert_array_equal(b[:,:,5],gather(data,"local"))
        exp01_classifiers(b)
        exp02_ablation(b)
        exp03_projection(data)
        exp04_budget(data)
        exp05_direction(data)
