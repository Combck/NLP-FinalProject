import json
import platform
import random
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from corpus import adapt, cached, cfg, load_qe, load_qnli


def lr(x, y):
    clf = LogisticRegression(C=cfg["C"], solver="lbfgs", max_iter=cfg["max_iter"],
                             random_state=cfg["seed"], class_weight=cfg["class_weight"])
    clf.fit(x, y)
    assert max(clf.n_iter_) < cfg["max_iter"]
    return clf


def log(key, start, **kwargs):
    info[key] = dict(seconds=round(perf_counter()-start, 3), **kwargs)
    print(key, info[key])
    (out/"baselines.json").write_text(json.dumps(info, indent=2), encoding="utf8")


def describe(task, split, part, data):
    df = part.to_pandas()
    for col in df:
        missing = df[col].isna()
        if pd.api.types.is_string_dtype(df[col].dtype):
            missing |= df[col].str.strip().eq("").fillna(False)
        schema.append([task, split, col, str(part.features[col]), int(missing.sum()), missing.mean()])
    cols = ["text_a", "text_b"]
    data.groupby("group").size().to_csv(out/f"{task}_{split}_groups.csv", header=["n"])
    for c in ("words_a", "words_b"):
        for label, sub in [("all", data), *data.groupby("label")]:
            lengths.append([task, split, label, c, *sub[c].describe().tolist()])
    info[task+"_"+split] = dict(n=len(df), labels=data.label.value_counts().sort_index().tolist(),
        repeated=int(data.duplicated(cols).sum()), groups=data.group.nunique(),
        conflicts=int((data.groupby(cols).label.nunique()>1).sum()),
        missing_main=int(data[cols+["label"]].isna().any(axis=1).sum()))
    print(task, split, info[task+"_"+split])


def tfidf(task, train, test, n):
    start = perf_counter()
    def join(frame):
        return frame.text_a + " [SEP] " + frame.text_b
    vec = TfidfVectorizer(ngram_range=(1, n), min_df=cfg["min_df"],
                          max_features=cfg["max_features"], sublinear_tf=True)
    x = vec.fit_transform(join(train))
    clf = lr(x, train.label)
    name = f"{task}_tf{n}"
    preds[name] = clf.predict_proba(vec.transform(join(test)))
    terms = vec.get_feature_names_out()
    for k, weights in enumerate(clf.coef_):
        for j in np.argsort(-weights)[:20]:
            features.append([name, int(clf.classes_[k if len(clf.classes_)>2 else 1]), terms[j], weights[j]])
    log(name, start, width=x.shape[1], iterations=int(clf.n_iter_[0]))


def pair_features(frame):
    # 相同句子只编码一次，恢复行序之后再组合问题和回答。
    codes, texts = pd.factorize(pd.concat([frame.text_a, frame.text_b], ignore_index=True))
    vectors = encoder.encode(texts.tolist(), batch_size=cfg["encode_batch"],
                             normalize_embeddings=True, show_progress_bar=False)
    a, b = np.split(vectors[codes], 2)
    return np.column_stack((a, b, abs(a-b), np.einsum("ij,ij->i", a, b)))


def run():
    global encoder
    qe, qnli = load_qe(), load_qnli()
    for task, ds, split in [("qe", qe, "test"), ("qnli", qnli, "validation")]:
        train, test = (adapt(ds[s], task) for s in ("train", split))
        describe(task, "train", ds["train"], train)
        describe(task, split, ds[split], test)
        cols = ["text_a", "text_b"]
        info[task+"_overlap"] = dict(groups=len(set(test.group) & set(train.group)),
            test_rows=int(test.group.isin(train.group).sum()),
            pairs=len(test.merge(train[cols].drop_duplicates(), on=cols)),
            repeated_answers=len(set(test.text_b) & set(train.text_b)))
        if task == "qe":
            train.president.value_counts().to_csv(out/"presidents.csv")
            pd.crosstab(train.evasion_label, train.clarity_label).to_csv(out/"taxonomy.csv")
            assert train.evasion_label.map(dict(zip(cfg["fine"], cfg["parent"]))).equals(train.label)
        majority = int(train.label.mode()[0])
        preds[task+"_majority"] = np.eye(train.label.nunique())[np.full(len(test), majority)]
        for n in [1, 2]:
            tfidf(task, train, test, n)
        start = perf_counter()
        if task == "qe":
            encoder = SentenceTransformer(cached("minilm"), device="cpu", local_files_only=True)
            encoder.max_seq_length = cfg["minilm_max"]
        x, z = pair_features(train), pair_features(test)
        cache = Path(".work") / "features"
        cache.mkdir(exist_ok=True, parents=True)
        for frame, matrix, name in [(train, x, "train"), (test, z, split)]:
            fingerprint = pd.util.hash_pandas_object(frame[["row_id","text_a","text_b"]]).values
            np.savez(cache/f"{task}_{name}.npz", x=matrix, fingerprint=fingerprint,
                     config=json.dumps(cfg, sort_keys=True))
        log(task+"_encoding", start, width=x.shape[1])
        start = perf_counter()
        if task == "qe":
            source = lr(x, train.label)
            preds["qe_minilm"] = source.predict_proba(z)
            log("qe_minilm", start, iterations=int(source.n_iter_[0]))
            start = perf_counter()
            fine = lr(x, train.evasion_label.map(cfg["fine"].index))
            p = fine.predict_proba(z)
            preds["fine"] = p
            # 论文的两步决策取最大概率策略对应的父类，另存三类概率之和。
            preds["qe_hierarchy"] = p @ np.eye(3)[cfg["parent"]]
            log("qe_hierarchy", start, iterations=int(fine.n_iter_[0]))
        else:
            p = source.predict_proba(z)
            np.savez(cache/"scores.npz", train=source.predict_proba(x)[:,0], validation=p[:,0])
            preds["qnli_direct"] = np.column_stack((p[:, 0], p[:, 1]+p[:, 2]))
            log("qnli_direct", start)
            start = perf_counter()
            target = lr(x, train.label)
            preds["qnli_adapt"] = target.predict_proba(z)
            log("qnli_adapt", start, iterations=int(target.n_iter_[0]))
        np.savez(out/"baseline_probs.npz", **preds)
        pd.DataFrame(schema, columns=["task","split","column","type","missing","rate"]).to_csv(
            out/"schema.csv", index=False)
        pd.DataFrame(lengths, columns=["task","split","label","field","n","mean","std",
                                      "min","q1","median","q3","max"]).to_csv(out/"lengths.csv", index=False)
        pd.DataFrame(features, columns=["model","label","term","coef"]).to_csv(out/"terms.csv", index=False)
        del x, z


out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
torch.use_deterministic_algorithms(True)
info = dict(date=datetime.now().astimezone().isoformat(), config=cfg, platform=platform.platform(),
            python=platform.python_version(), paths={k:cached(k) for k in ("qe","qnli","minilm","roberta")},
            packages={k:version(k) for k in ["numpy","scipy","pandas","scikit-learn","torch","transformers",
                "datasets","huggingface-hub","sentence-transformers","pyarrow","seaborn","matplotlib"]})
preds, schema, lengths, features = {}, [], [], []
with threadpool_limits(limits=6):
    torch.set_num_threads(6)
    run()
