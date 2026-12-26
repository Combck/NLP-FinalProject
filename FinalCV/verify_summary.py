import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev


folder=Path(__file__).resolve().parent/"summary"


def table(name):
    with (folder/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def compare(value,reference):
    assert isclose(float(value),float(reference),abs_tol=1e-10),(value,reference)


def divide(a,b):
    return a/b if b else 0.


def interviews():
    matrices=json.loads((folder/"confusion.json").read_text())
    scores={r["model"]:r for r in table("test_metrics")}
    for name,row in scores.items():
        matrix=matrices[name]
        counts=list(map(sum,matrix))
        columns=list(map(sum,zip(*matrix)))
        assert counts==[79,206,23]
        for i in range(3):
            hit=matrix[i][i]
            compare(row[f"p{i}"],divide(hit,columns[i]))
            compare(row[f"r{i}"],hit/counts[i])
            compare(row[f"f{i}"],2*hit/(counts[i]+columns[i]))
        for key,field in [("p","mp"),("r","mr"),("f","macro")]:
            compare(row[field],mean(float(row[key+str(i)]) for i in range(3)))
        compare(row["hit"],matrix[2][2])
        compare(row["miss"],23-matrix[2][2])
        compare(row["false_alarm"],columns[2]-matrix[2][2])
        for field,denom,rate in [("strict",11,"strict_rate"),("groups",37,"group_rate"),
                                 ("pairs",56,"pair_rate"),("false_split",97,"false_rate")]:
            compare(row[rate],int(row[field])/denom)
        compare(row["acc"],sum(matrix[i][i] for i in range(3))/308)
    for row in table("test_intervals"):
        metric=row["metric"]
        if metric in ("macro","acc","f2","margin10"):
            column="macro" if metric=="margin10" else metric
            scale=1.1 if metric=="margin10" else 1
            compare(row["delta"],float(scores[row["left"]][column])-scale*float(scores[row["right"]][column]))
    print("访谈模型",len(scores),"组。全文窗口 Macro-F1",scores["FT_W2"]["macro"])


def validation():
    scores=table("cv_scores")
    epochs=table("cv_history")
    assert len(scores)==19 and len(epochs)==570
    selected={}
    for row in scores:
        key=row["key"]
        history=[r for r in epochs if r["key"]==key]
        assert len(history)==30
        seq=[]
        for e in range(1,11):
            vals={int(r["fold"]):float(r["macro"]) for r in history if int(r["epoch"])==e}
            assert set(vals)=={0,1,2}
            seq.append((mean(vals.values()),-stdev(vals.values()),-e))
            if e>=7 and max(x[0] for x in seq[-3:])<=max(x[0] for x in seq[:-3]):
                break
        selected[key]=max(seq)
        a,b,c=selected[key]
        compare(row["mean"],a)
        compare(row["sd"],-b)
        compare(row["epoch"],-c)
        compare(row["stop"],len(seq))
        for r in history:
            if int(r["epoch"])==-c:
                compare(row["fold"+r["fold"]],r["macro"])
    winner=max(selected,key=selected.get)
    assert winner=="G"
    print("三折验证",winner,"第",-selected[winner][2],"轮",selected[winner][0])


def transfer():
    records=defaultdict(list)
    for r in table("target_runs"):
        records[r["name"],int(r["budget"])].append(r)
        assert int(r["n"])==5463
        compare(r["macro"],(float(r["f0"])+float(r["f1"]))/2)
    scores={}
    for r in table("target_means"):
        name=r["name"]
        budget=int(r["budget"])
        rows=records[name,budget]
        if name in ("qe","base","half"):
            repeats=[-1] if budget in (0,104743) else list(range(10))
            assert sorted(int(t["repeat"]) for t in rows)==repeats
        for key in ["macro","acc","rank","clean","both"]:
            compare(r[key],mean(float(t[key]) for t in rows))
        if len(rows)>1:
            compare(r["sd"],stdev(float(t["macro"]) for t in rows))
        scores[name,budget]=float(r["macro"])
    for r in table("target_intervals"):
        compare(r["delta"],scores[r["left"],int(r["n"])]-scores[r["right"],int(r["k"])])
    for n in [0,1000,10474,31422,104743]:
        print(n,[(a,round(scores[a,n]*100,3)) for a in (["qe"] if n==0 else ["qe","half","base"])])


if __name__=="__main__":
    interviews()
    validation()
    transfer()
