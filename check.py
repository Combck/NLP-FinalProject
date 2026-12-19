import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from corpus import adapt, cfg, load_qe, load_qnli


def read(folder, file):
    return json.loads((folder/file).read_text(encoding="utf8"))


def verify(folder):
    data = pd.read_csv(folder/"predictions.csv")
    metrics = read(folder,"metrics.json")
    assert read(folder,"training.json")["config"] == read(folder,"baselines.json")["config"] == cfg
    assert set(data.model) == set(metrics) and len(metrics) == 12
    strategies = pd.read_csv(folder/"strategies.csv")
    assert np.allclose(strategies[cfg["fine"]].sum(axis=1), 1)
    assert strategies.prediction.equals(strategies[cfg["fine"]].idxmax(axis=1))
    for key, df in data.groupby("model"):
        src, labels = (qe,cfg["labels"]) if key.startswith("qe_") else (qnli,cfg["target"])
        assert np.array_equal(df.row_id, src.row_id)
        assert np.array_equal(df.gold, np.take(labels, src.label))
        p = df[["p_"+label for label in labels]].to_numpy()
        assert np.allclose(p.sum(axis=1), 1) and p.min() >= 0
        if key == "qe_hierarchy":
            idx = strategies.prediction.map(cfg["fine"].index)
            prediction = np.take(labels, np.take(cfg["parent"],idx))
            assert np.allclose(p,strategies[cfg["fine"]].to_numpy() @ np.eye(3)[cfg["parent"]])
        else:
            prediction = np.take(labels,p.argmax(axis=1))
        assert np.array_equal(prediction,df.prediction)
        cm = confusion_matrix(df.gold,df.prediction,labels=labels)
        report = classification_report(df.gold,df.prediction,labels=labels,zero_division=0,output_dict=True)
        m = metrics[key]
        assert np.array_equal(cm,m["confusion"])
        assert np.isclose(np.trace(cm)/len(df),m["accuracy"])
        for col,field in zip(["precision","recall","f1-score"],["macro_p","macro_r","macro_f1"]):
            assert np.isclose(report["macro avg"][col],m[field])
            assert np.allclose([report[k][col] for k in labels],m["f1" if col=="f1-score" else col])
    print(folder, "verified",len(data), "rows", len(metrics), "models")
    return data


qe = adapt(load_qe()["test"], "qe")
qnli = adapt(load_qnli()["validation"], "qnli")
folders = [Path(path) for path in sys.argv[1:]]
a, b = [verify(folder) for folder in folders]
assert a[["model","row_id","gold"]].equals(b[["model","row_id","gold"]])
prob = [col for col in a.columns if col.startswith("p_")]
result = dict(rows=len(a), models=a.model.nunique(), changed=int((a.prediction!=b.prediction).sum()),
              max_probability_difference=float(np.nanmax(abs(a[prob]-b[prob]))),
              hashes={str(d):{name:hashlib.sha256((d/name).read_bytes()).hexdigest()
                             for name in ["metrics.json","predictions.csv","strategies.csv"]} for d in folders})
print(result)
summary = pd.concat([pd.read_csv(d/"metrics.csv") for d in folders]).groupby("model")
summary[["accuracy","macro_p","macro_r","macro_f1"]].agg(["mean","std"]).to_csv(folders[0]/"repeated.csv")
(folders[0]/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
assert result["changed"] == 0 and result["max_probability_difference"] < 1e-5
