import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev


root = Path(__file__).resolve().parent
results = root / "results"


def read_csv(name):
    with (results / name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def close(x, y):
    assert isclose(float(x), float(y), abs_tol=1e-7), (x, y)


def ratio(x, y):
    return x / y if y else 0


cfg = json.loads((root/"config.json").read_text(encoding="utf8"))
metrics = json.loads((results/"metrics.json").read_text(encoding="utf8"))
checks = json.loads((results/"checks.json").read_text(encoding="utf8"))
assert cfg["seed"] == checks["seed"] == 114514
assert len(metrics) == 12
for name, data in metrics.items():
    mat = data["confusion"]
    totals = list(map(sum, mat))
    assert totals == data["support"] and sum(totals) == data["n"]
    close(sum(row[i] for i,row in enumerate(mat))/data["n"], data["accuracy"])
    for i,row in enumerate(mat):
        predicted = sum(r[i] for r in mat)
        close(ratio(row[i], predicted), data["precision"][i])
        close(ratio(row[i], totals[i]), data["recall"][i])
        close(ratio(2*row[i], totals[i]+predicted), data["f1"][i])
    close(mean(data["f1"]), data["macro_f1"])

runs = read_csv("runs.csv")
assert len(runs) == len({r["name"] for r in runs}) == 327
by_id = {(r["model"],int(r["budget"]),r["arm"],int(r["repeat"])): r for r in runs}
curves = {(r["model"],int(r["budget"])): r for r in read_csv("curves.csv")}
pairs = read_csv("paired.csv")
intervals = {(r["metric"],r["model"],int(r["budget"])): r for r in read_csv("intervals.csv")}
assert len(pairs) == 40
for r in pairs:
    b,k = int(r["budget"]),int(r["repeat"])
    assert len({by_id[m,b,"A",k]["sample_id"] for m in "MTSF"}) == 1
    for metric in ["macro","rank","both","acc","clean"]:
        for arm in "WP":
            items = [by_id["F",b,arm+s,k] for s in ("1","2")]
            assert all(float(x["questions"]) == (b if arm == "W" else b//2) for x in items)
            close(mean(float(x[metric]) for x in items), r[arm+"_"+metric])
        close(float(r["W_"+metric])-float(r["P_"+metric]),r["delta_"+metric])
for b in [104,1048,10474,31422]:
    subset = [r for r in pairs if int(r["budget"])==b]
    assert {int(r["repeat"]) for r in subset}==set(range(10))
    for metric in ["macro","rank"]:
        delta = mean(float(r["delta_"+metric]) for r in subset)
        ci = intervals[metric,"W-P",b]
        close(delta,ci["estimate"])
        for arm in "WP":
            close(mean(float(r[arm+"_"+metric]) for r in subset),curves[arm,b][metric])
        for m in "MTSF":
            x = [float(by_id[m,b,"A",k][metric]) for k in range(10)]
            close(mean(x),curves[m,b][metric])
            close(stdev(x),curves[m,b][metric+"_sd"])
            close(float(curves[m,104743][metric])-mean(x),intervals[metric,m+"_gap",b]["estimate"])
    print(b,"W",round(float(curves["W",b]["macro"]),5),"P",round(float(curves["P",b]["macro"]),5))
for m,name in [("M","qnli_majority"),("T","qnli_tf2"),("F","qnli_adapt")]:
    close(curves[m,104743]["macro"],metrics[name]["macro_f1"])
assert sum(x["n"] for x in metrics.values())==29471
print("Verified 12 baselines, 327 evaluations and 40 paired comparisons.")
