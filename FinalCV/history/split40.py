import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import cfg, load, seed, work

data = load("qe_train")
assert data.url.notna().all() and len(data)==3448
assert not Path("results/split.csv").exists()
# 网址和完全相同的回答都不能跨训练与验证集合。
parent = list(range(len(data)))


def find(i):
    while i!=parent[i]:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for col in ["url","text_b"]:
    for ids in data.groupby(col,sort=False).indices.values():
        for i in ids[1:]:
            parent[find(i)] = find(ids[0])
groups = np.array([find(i) for i in range(len(data))])
splitter = StratifiedGroupKFold(n_splits=6,shuffle=True,random_state=seed)
counts = np.bincount(data.strategy)


def balance(split):
    hist = np.bincount(data.strategy.iloc[split[1]],minlength=9)
    return np.abs(hist/counts-1/6).mean()+abs(len(split[1])/len(data)-1/6)


training,dev = min(splitter.split(groups,data.strategy,groups),key=balance)
for field in ["url","text_b"]:
    assert not set(data[field].iloc[training])&set(data[field].iloc[dev])
data["partition"]="train"
data.loc[dev,"partition"]="dev"
data[["row_id","partition"]].to_csv("results/split.csv",index=False)
for section,ids in [("train",training),("dev",dev)]:
    rows = data.iloc[ids]
    print(section,len(ids),rows.url.nunique(),"classes",np.bincount(rows.label),"strategies",np.bincount(rows.strategy))
    assert rows.strategy.nunique()==9
mat = np.load(work/"qe_train.npz")
assert mat["L"].shape==mat["E"].shape and len(mat["length"])==len(data)
rng = np.random.default_rng(seed)
batches = []
for epoch in range(40):
    order = rng.permutation(training)
    blocks = []
    for i in range(0,len(order),160):
        a = order[i:i+160]
        a = a[np.argsort(mat["length"][a],kind="stable")]
        blocks.extend(a[j:j+16] for j in range(0,len(a),16))
    rng.shuffle(blocks)
    assert np.array_equal(np.sort(np.concatenate(blocks)),training)
    batches.append([b.tolist() for b in blocks])
payload = json.dumps(batches,separators=(",",":")).encode()
Path(".work/order.json").write_bytes(payload)
info = dict(seed=seed,backbone=cfg["roberta"],steps=len(batches[0]),epochs=40,
            train=len(training),dev=len(dev),class_count=np.bincount(data.label.iloc[training]).tolist(),
            order=hashlib.sha256(payload).hexdigest(),split=hashlib.sha256(Path("results/split.csv").read_bytes()).hexdigest())
Path("results/protocol.json").write_text(json.dumps(info,indent=2))
print(info)
