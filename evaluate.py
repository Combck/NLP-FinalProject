import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from corpus import adapt, cfg, load_qe, load_qnli


def scores(y, pred, labels):
    ids = np.arange(len(labels))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=ids, zero_division=0)
    cm = confusion_matrix(y, pred, labels=ids)
    assert cm.sum() == len(y)
    return dict(n=len(y), accuracy=accuracy_score(y, pred), macro_p=p.mean(), macro_r=r.mean(),
                macro_f1=f.mean(), classes=labels, confusion=cm.tolist(), precision=p.tolist(),
                recall=r.tolist(), f1=f.tolist(), support=n.tolist())


def summarize(name, prob, frame, labels):
    assert prob.shape == (len(frame), len(labels))
    assert np.allclose(prob.sum(axis=1), 1) and (prob >= 0).all()
    y = frame.label.to_numpy()
    pred = prob.argmax(axis=1)
    if name == "qe_hierarchy":
        pred = np.asarray(cfg["parent"])[base["fine"].argmax(axis=1)]
    m = scores(y, pred, labels)
    metrics[name] = m
    print(f"{name:16} {m['accuracy']:.4f} {m['macro_p']:.4f} {m['macro_r']:.4f} {m['macro_f1']:.4f}")
    task = name.split("_")[0]
    part = "test" if task == "qe" else "validation"
    df = frame[["row_id"]].copy()
    df["task"], df["split"], df["model"] = task, part, name
    df["gold"], df["prediction"] = np.take(labels, y), np.take(labels, pred)
    for i, label in enumerate(labels):
        df["p_"+label] = prob[:, i]
    if task == "qe":
        for group, mask in masks.items():
            s = scores(y[mask], pred[mask], labels)
            subsets.append([name,group,s["n"],s["accuracy"],s["macro_f1"],*s["support"]])
    rows.append(df)


out = Path(sys.argv[1])
base = np.load(out/"baseline_probs.npz")
roberta = np.load(out/"roberta.npz")
qe = load_qe()
tr, te = [adapt(qe[s], "qe") for s in ("train", "test")]
val = adapt(load_qnli()["validation"], "qnli")
seen = te.group.isin(tr.group)
long = roberta["test_len"] > cfg["max_length"]
mixed = te.groupby("text_b").label.transform("nunique").gt(1)
masks = {"seen_url":seen, "new_url":~seen, "over512":long, "within512":~long,
         "answer<=100":te.words_b<=100, "answer>100":te.words_b>100,
         "same_answer_multiple_labels":mixed, "other_answers":~mixed}
who = te.group.map(tr.drop_duplicates("group").set_index("group").president)
for person in who.dropna().unique():
    masks[person] = who.eq(person)
rows, subsets, metrics = [], [], {}
print("model            acc    P      R      F1")
for key in base.files:
    if key.startswith("qe_"):
        summarize(key, base[key], te, cfg["labels"])
    if key.startswith("qnli_"):
        summarize(key, base[key], val, cfg["target"])
summarize("qe_roberta", roberta["prob"], te, cfg["labels"])
# 只用训练集频数调整决策，抑制多数类对预测的影响。
weighted = roberta["prob"] / np.sqrt(np.bincount(tr.label))
summarize("qe_adjusted", weighted / weighted.sum(axis=1, keepdims=True), te, cfg["labels"])
all_pred = pd.concat(rows, ignore_index=True)
assert not all_pred.duplicated(["model", "row_id"]).any()
all_pred.to_csv(out/"predictions.csv", index=False)
pd.DataFrame(base["fine"], columns=cfg["fine"]).assign(
    prediction=np.take(cfg["fine"],base["fine"].argmax(axis=1))).to_csv(out/"strategies.csv",index_label="row_id")
pd.DataFrame(subsets, columns=["model","group","n","accuracy","macro_f1",*cfg["labels"]]).to_csv(
    out/"subsets.csv", index=False)
(out/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
pd.DataFrame(metrics).T[["n","accuracy","macro_p","macro_r","macro_f1"]].to_csv(out/"metrics.csv",index_label="model")
cases = te[["row_id","text_a","text_b","clarity_label","annotator1","annotator2","annotator3","words_b"]].copy()
cases["tokens"] = roberta["test_len"]
cases["seen_url"] = seen
for item in rows:
    if item.task.iloc[0] == "qe":
        cases[item.model.iloc[0]] = item.prediction
cases.to_csv(out/"cases.csv", index=False, encoding="utf-8-sig")
