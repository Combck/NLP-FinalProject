import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from corpus import adapt, cfg, load_qnli
from sampling import subsets, digest


def features(frame, split):
    with np.load(cache/f"qnli_{split}.npz") as data:
        ids = pd.util.hash_pandas_object(frame[["row_id","text_a","text_b"]]).values
        assert np.array_equal(ids, data["fingerprint"])
        assert json.loads(str(data["config"])) == cfg
        x = data["x"]
        assert x.shape == (len(frame),1153)
        return x


def fit(model, a, b):
    clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=cfg["max_iter"],
                             solver="lbfgs",random_state=cfg["seed"]).fit(a, y)
    assert np.array_equal(clf.classes_,[0,1]) and clf.n_iter_[0] < cfg["max_iter"]
    # sklearn 二分类系数指向编号 1，取反后表示含答案方向。
    slope = float(-clf.coef_[0,0]) if model == "S" else None
    save(model, clf.predict_proba(b)[:,0], int(clf.n_iter_[0]), slope, float(-clf.intercept_[0]))


def save(model, prob, iterations=0, slope=None, intercept=None):
    assert prob.shape == (len(val),) and np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
    name = f"{model}_{k}_{budget}_{arm}"
    np.savez(dest/(name+".npz"), score=prob, ids=ids)
    row = dict(name=name, model=model, repeat=k, budget=budget, arm=arm, questions=nq, negative=int(y.sum()),
               sample_id=digest(ids), iterations=iterations, slope=slope, intercept=intercept,
               seconds=round(perf_counter()-begin,4))
    (dest/(name+".json")).write_text(json.dumps(row),encoding="utf8")
    print(name, nq, row["negative"], row["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part",choices=["tf","dense"])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--worker",type=int,default=0)
    args=parser.parse_args()
    assert 0 <= args.worker < args.workers
    np.random.seed(cfg["seed"])
    cache=Path(".work/features")
    dest=Path(".work/fits")
    dest.mkdir(exist_ok=True,parents=True)
    ds=load_qnli()
    train,val=(adapt(ds[s],"qnli") for s in ("train","validation"))
    if args.part=="tf":
        a_text,b_text=(f.text_a+" [SEP] "+f.text_b for f in (train,val))
    else:
        x,z=features(train,"train"),features(val,"validation")
        scores=np.load(cache/"scores.npz")
        a_score,b_score=scores["train"][:,None],scores["validation"][:,None]
    with threadpool_limits(limits=6):
        for k,budget,arm,ids in subsets(train.text_a):
            if max(0,k)%args.workers!=args.worker:
                continue
            y=train.label.values[ids]
            nq=train.text_a.iloc[ids].nunique()
            assert np.array_equal(np.unique(y),[0,1])
            begin=perf_counter()
            if args.part=="tf":
                if arm!="A":
                    continue
                save("M",np.full(len(val),float(y.sum()*2<=budget)))
                vec=TfidfVectorizer(ngram_range=(1,2),min_df=cfg["min_df"],
                                    max_features=cfg["max_features"],sublinear_tf=True)
                fit("T",vec.fit_transform(a_text.iloc[ids]),vec.transform(b_text))
                continue
            if arm=="A":
                fit("S",a_score[ids],b_score)
                if k==-1:
                    for model,sl in [("Q",slice(0,384)),("V",slice(384,768))]:
                        begin=perf_counter()
                        fit(model,x[:,sl],z[:,sl])
            begin=perf_counter()
            fit("F",x[ids],z)
    print("completed",args.part,args.worker)
