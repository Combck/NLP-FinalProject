import sys
from itertools import product

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from common import load
from huggingface_hub import snapshot_download
from plan import OUT, FOLDS, PRIOR, CACHE, WORK, CK, QUEUE, SEED, SIZES, source, info, checksum, read, write
from settings import MODELS
from prepare import split
from train import signature


def store(path,rows,ref,offsets=None):
    lengths=np.asarray([len(x) for x in rows],dtype=np.int32)
    assert 3<=lengths.min() and lengths.max()<=512
    x=np.full((len(rows),lengths.max()),1,dtype=np.int32)
    for i,row in enumerate(rows):
        x[i,:len(row)]=row
    data=dict(x=x,length=lengths,ref=ref)
    d=dict(rows=len(rows),mean=float(lengths.mean()),max_length=int(lengths.max()))
    if offsets is not None:
        indices=np.array(offsets,dtype=np.int32)
        data["offsets"]=indices
        d.update(examples=len(ref),max_windows=int(np.diff(indices).max()),
                 multi=int((np.diff(indices)>1).sum()),mean_windows=len(rows)/len(ref))
    np.savez(path,**data)
    d.update(sha256=checksum(path))
    write(OUT/(path.stem+".json"),d)
    print(path.name,d,flush=True)


def windows(tk,part):
    info(source(0,part))
    frame=load(part,supervision=False)
    qs=tk(frame.text_a.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    ans=tk(frame.text_b.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    for w in [1,2]:
        rows=[]
        offsets=[0]
        ref=[]
        for q,a in zip(qs,ans):
            # W1 只在开头保留问题，W2 每个窗口均带有问题。
            joined=q+[2,2]+a if w==1 else a
            prefix=[0] if w==1 else [0]+q+[2,2]
            width=511-len(prefix)
            assert width>=256
            start=0
            while True:
                row=prefix+joined[start:start+width]+[2]
                rows.append(row)
                if start+width>=len(joined):
                    break
                start+=256
            assert rows[offsets[-1]]==([0]+q+[2,2]+a)[:511]+[2]
            ref.append(sum(len(x) for x in rows[offsets[-1]:]))
            offsets.append(len(rows))
        store(source(w,part),rows,np.asarray(ref),offsets)


def prefixes(tk,part):
    df=load(part,supervision=False)
    q=df.text_a.tolist()
    a=df.text_b.tolist()
    spans=tk(a,add_special_tokens=False,return_offsets_mapping=True,verbose=False)["offset_mapping"]
    raw=tk(q,add_special_tokens=False,verbose=False)["input_ids"]
    ref=np.array([len(f)+min(80,len(r))+4 for f,r in zip(raw,spans)])
    if part.startswith("qe"):
        # 各方法依据相同的短文本长度分批。
        np.savez(WORK/f"B3_S_{part}.npz",ref=ref)
        limit=240
    else:
        limit=80
    text=[s[:o[min(limit,len(o))-1][1]] for s,o in zip(a,spans)]
    ids=tk(q,text,verbose=False)["input_ids"]
    if part.startswith("qe"):
        # 沿用架构比较阶段的验证顺序，第二个分词器只参与长度计算。
        name,rev=MODELS["B4"]
        directory=snapshot_download(name,revision=rev,local_files_only=True)
        tokenizer=AutoTokenizer.from_pretrained(directory,use_fast=False,local_files_only=True)
        lengths=tokenizer(q,text,verbose=False)["input_ids"]
        ref=np.maximum(list(map(len,ids)),list(map(len,lengths)))
        assert ref.max()<=512
    store(source(0,part),ids,ref)


def samples():
    checks={}
    for k,child in enumerate(np.random.SeedSequence(SEED).spawn(10)):
        rng=np.random.default_rng(child.spawn(3)[0])
        order=rng.permutation(SIZES[-1])
        for n in SIZES[:-1]:
            key=f"{k}_{n}"
            np.save(WORK/(key+".npy"),order[:n])
            checks[key]=signature(order[:n])
    key=f"-1_{SIZES[-1]}"
    ids=np.arange(SIZES[-1])
    np.save(WORK/(key+".npy"),ids)
    checks[key]=signature(ids)
    assert checks==read(CACHE.parent/"summary/checks.json")["samples"]
    write(PRIOR/"samples.json",checks)


def train_inputs():
    assert checksum(FOLDS)==read(PRIOR/"split.json")["sha"]
    assert checksum(CACHE/"B3/model.safetensors")==read(PRIOR/"B3_origin.json")["weights_sha256"]
    df=load("qe_train")
    fold=pd.read_csv(FOLDS)
    assert np.array_equal(df.label,fold.label) and np.array_equal(df.strategy,fold.strategy)
    assert fold.groupby(df.text_b).fold.nunique().max()==fold.groupby(df.url).fold.nunique().max()==1
    pairs=[]
    for _,g in df.groupby("text_b",sort=False):
        p=g.index[g.label==2]
        q=g.index[g.label!=2]
        pairs.extend(product(p,q))
    assert len(pairs)==160
    pairs=np.array(pairs,dtype=np.int64)
    assert (fold.fold.to_numpy()[pairs[:,0]]==fold.fold.to_numpy()[pairs[:,1]]).all()
    np.save(WORK/"pairs.npy",pairs)
    assert checksum(FOLDS)==read(CACHE.parent/"summary/checks.json")["split"]
    write(OUT/"pairs.json",dict(n=len(pairs),folds=np.bincount(fold.fold.to_numpy()[pairs[:,0]]).tolist(),
                                sha256=checksum(WORK/"pairs.npy")))


if __name__=="__main__":
    for folder in [CACHE,WORK,CK,QUEUE,PRIOR,OUT]:
        folder.mkdir(parents=True,exist_ok=True)
    name,revision=MODELS["B3"]
    path=snapshot_download(name,revision=revision,local_files_only=True)
    model=CACHE/"B3"
    if not model.exists():
        model.symlink_to(path,target_is_directory=True)
    sha=checksum(model/"model.safetensors")
    assert sha==read(CACHE.parent/"summary/checks.json")["weights"]
    write(PRIOR/"B3_origin.json",dict(repo=name,revision=revision,weights_sha256=sha))
    tk=AutoTokenizer.from_pretrained(CACHE/"B3",local_files_only=True,use_fast=True)
    assert (tk.bos_token_id,tk.pad_token_id,tk.eos_token_id)==(0,1,2)
    if sys.argv[1]=="train":
        split()
        samples()
        train_inputs()
        prefixes(tk,"qe_train")
        windows(tk,"qe_train")
        prefixes(tk,"qnli_train")
        prefixes(tk,"qnli_validation")
        write(OUT/"prepared.json",dict(folds=checksum(FOLDS),pairs=160))
    else:
        assert sys.argv[1]=="test" and (OUT/"selection.json").is_file()
        prefixes(tk,"qe_test")
        windows(tk,"qe_test")
        write(OUT/"test_ready.json",dict(selection=checksum(OUT/"selection.json")))
