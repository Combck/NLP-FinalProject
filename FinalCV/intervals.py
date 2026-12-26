import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import softmax

from common import load, work
from plan import WORK, OUT, ROOT, SEED, SIZES, TRANSFER, read, qname, repeats


def intervals(rows,subject):
    result=pd.DataFrame(rows)
    result.to_csv(OUT/(subject+"_intervals.csv"),index=False)
    print(result.round(5).to_string(index=False))


def interviews(history):
    raw=load("qe_test")
    y=raw.label.to_numpy()
    groups=pd.factorize(raw.url,sort=True)[0]
    assert len(y)==308 and len(set(groups))==56
    models={}
    for item in read(OUT/"selection.json")["models"]:
        key=item["key"]
        models["FT_"+key]=np.load(WORK/f"test_{key}.npy")[:,:3].argmax(1)
    if history:
        models["qe_roberta"]=np.load(ROOT.parent/"results/roberta.npz")["prob"].argmax(1)
        models["L9"]=np.load(work/"L9_qe_test.npz")["logits"].argmax(1)
        models["Q40_MN"]=np.load(work/"MN/test.npz")["selected"][:,:3].argmax(1)
        models["B3"]=np.load(ROOT/"work/test_B3.npy")[:,:3].argmax(1)
    draws=np.random.default_rng(SEED).multinomial(56,np.full(56,1/56),size=5000)
    weight=np.vstack([np.ones(56),draws])
    voted=(raw[["annotator1","annotator2","annotator3"]].to_numpy()=="Declining to answer").sum(1)>=2
    pairs=np.array([ij for _,g in raw.groupby("text_b") for ij in combinations(g.index,2)])
    i,j=pairs.T
    different=y[i]!=y[j]
    mixed=[g.index for _,g in raw.groupby("text_b") if g.label.nunique()>1]
    assert (voted.sum(),len(mixed),different.sum(),(~different).sum())==(11,37,56,97)
    samples={}
    for name,p in models.items():
        assert p.shape==y.shape
        cm=np.bincount(9*groups+3*y+p,minlength=56*9).reshape(56,9)
        matrix=(weight@cm).reshape(-1,3,3)
        count=matrix.sum(1)+matrix.sum(2)
        f=np.divide(2*matrix.diagonal(axis1=1,axis2=2),count,out=np.zeros_like(count),where=count>0)
        samples[name]=f.mean(1)
        print(name,"Macro-F1",f[0].mean(),"Accuracy",(p==y).mean(),"F1",f[0])
        print("strict, groups, pairs, false_split",sum(p[voted]==2),sum(np.all(p[g]==y[g]) for g in mixed),
              sum(different&(p[i]==y[i])&(p[j]==y[j])),sum((~different)&(p[i]!=p[j])))
        print(matrix[0].astype(int))
    results=[]
    for a,b in combinations(samples,2):
        gap=samples[a]-samples[b]
        low,high=np.quantile(gap[1:],[.025,.975])
        results.append(dict(left=a,right=b,delta=gap[0],low=low,high=high))
    intervals(results,"test")


def transfer():
    data=load("qnli_validation")
    labels=data.label.to_numpy()
    group,questions=pd.factorize(data.text_a)
    assert len(questions)==4100
    pairs=data[data.groupby("text_a").label.transform("size")==2]
    i,j=pairs.pivot(index="text_a",columns="label",values="row_id").to_numpy().T
    assert len(i)==1361
    flags=[]
    rows=[]
    for arm,n in [("qe",0)]+[(arm,n) for arm in TRANSFER for n in SIZES]:
        for k in (repeats(n) if n else [-1]):
            tag=qname(arm,n,k)+"_e2" if n else "direct"
            prob=softmax(np.load(WORK/(tag+".npy"))[:,:3].astype(float),axis=1)[:,0]
            hit=(prob<.5)==labels
            flags.append(hit)
            tp=np.sum(hit&(labels==0))
            tn=np.sum(hit&(labels==1))
            err=np.sum(~hit)
            rows.append(dict(name=arm,budget=n,repeat=k,macro=tp/(2*tp+err)+tn/(2*tn+err),acc=hit.mean(),
                             both=(hit[i]&hit[j]).mean(),rank=(.5+.5*np.sign(prob[i]-prob[j])).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"target_runs.csv",index=False)
    means=df.groupby(["name","budget"])[["macro","acc","both","rank"]].mean()
    means["sd"]=df.groupby(["name","budget"]).macro.std()
    means.to_csv(OUT/"target_means.csv")
    print(means.round(5))
    ok=np.asarray(flags)

    def counts(mask):
        return np.stack([np.bincount(group,weights=row) for row in mask]).T.copy()

    tp,tn,err=map(counts,[ok&(labels==0),ok&(labels==1),~ok])
    rng=np.random.default_rng(SEED)
    f=[]
    weights=[]
    for _ in range(50):
        weights.append(rng.multinomial(10,[.1]*10,size=100)/10)
        draw=rng.multinomial(4100,[1/4100]*4100,size=100)
        a,b,c=draw@tp,draw@tn,draw@err
        f.append(a/(2*a+c)+b/(2*b+c))
    f,w=np.vstack(f),np.vstack(weights)
    groups=df.groupby(["name","budget"]).indices
    results=[]
    for left in means.index:
        for right in means.index:
            if left==right or (left[1]!=right[1] and not (left[0]==right[0] and left[1]>right[1])):
                continue
            a,b=groups[left],groups[right]
            low,high=np.quantile(((f[:,a]-f[:,b])*w).sum(1),[.025,.975])
            results.append(dict(left=left[0],n=left[1],right=right[0],k=right[1],
                                delta=means.loc[left,"macro"]-means.loc[right,"macro"],low=low,high=high))
    intervals(results,"target")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["qe","qnli"])
    parser.add_argument("--history",action="store_true")
    args=parser.parse_args()
    if args.task=="qe":
        interviews(args.history)
    else:
        transfer()
