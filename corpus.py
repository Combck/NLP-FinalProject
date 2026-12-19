import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download


cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf8"))


def cached(key):
    name, rev = cfg[key]
    kind = "dataset" if key in ("qe", "qnli") else "model"
    return snapshot_download(name, repo_type=kind, revision=rev, local_files_only=True)


def load_qe():
    files = {s: str(Path(cached("qe"), "data", s + "-*.parquet")) for s in ("train","test")}
    return load_dataset("parquet", data_files=files)


def load_qnli():
    files = {s: str(Path(cached("qnli"), "qnli", s + "-*.parquet"))
             for s in ("train", "validation", "test")}
    ds = load_dataset("parquet", data_files=files)
    assert ds["train"].features["label"].names == cfg["target"]
    assert set(ds["test"]["label"]) == {-1}
    return ds


def adapt(part, task):
    df = part.to_pandas()
    df["row_id"] = np.arange(len(df))
    df["text_a"] = df["question"].str.strip()
    if task == "qe":
        df["text_b"] = df["interview_answer"].str.strip()
        df["label"] = df["clarity_label"].map(cfg["labels"].index)
        df["group"] = df["url"]
    else:
        df["text_b"] = df["sentence"].str.strip()
        df["group"] = df["text_a"]
    assert df[["text_a", "text_b", "label", "group"]].notna().all().all()
    assert df.text_a.ne("").all() and df.text_b.ne("").all()
    df["words_a"] = df.text_a.str.split().str.len()
    df["words_b"] = df.text_b.str.split().str.len()
    return df
