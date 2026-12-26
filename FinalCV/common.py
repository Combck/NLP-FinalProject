import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent
cfg = json.loads((root.parent/"config.json").read_text(encoding="utf-8"))
seed = cfg["seed"]
assert seed == 114514
labels = cfg["labels"]
work = root/".work"
out = root/"results"
models = ["L3","L9","E3","E9"]


def cache(key):
    name,rev = cfg[key]
    kind = "dataset" if key in ("qe","qnli") else "model"
    return Path(snapshot_download(name,revision=rev,repo_type=kind,local_files_only=True))


def load(part,supervision=True):
    qe = part.startswith("qe_")
    split = part.split("_",1)[1]
    folder = cache("qe" if qe else "qnli") / ("data" if qe else "qnli")
    text = "interview_answer" if qe else "sentence"
    cols = ["question",text]
    if supervision:
        if qe:
            cols += ["url","clarity_label","evasion_label"]
            if split=="test":
                cols += ["annotator1","annotator2","annotator3"]
        else:
            cols.append("label")
    df = pd.read_parquet(next(folder.glob(split+"-*.parquet")), columns=cols)
    assert len(df)==dict(qe_train=3448,qe_test=308,qnli_train=104743,qnli_validation=5463)[part]
    df["text_a"] = df.question.str.strip()
    df["text_b"] = df[text].str.strip()
    df["row_id"] = np.arange(len(df))
    if qe and supervision:
        df["label"] = df.clarity_label.map(labels.index)
        if split=="train":
            df["strategy"] = df.evasion_label.map(cfg["fine"].index)
            assert np.array_equal(np.take(cfg["parent"],df.strategy.values),df.label)
        else:
            assert not df.evasion_label.fillna("").str.strip().ne("").any()
    assert df.text_a.ne("").all() and df.text_b.ne("").all()
    return df
