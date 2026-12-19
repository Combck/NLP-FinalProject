import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from corpus import adapt, cfg, load_qnli
from sampling import budgets, digest, repeats, subsets


out=Path("results")
fits=Path(".work/fits")
ds=load_qnli()
train,val=[adapt(ds[s],"qnli") for s in ("train","validation")]
y=val.label.values
full=len(train)
grid=budgets+[full]
q,unique=pd.factorize(val.text_a)
keep=~(val.text_a.isin(train.text_a)|val.text_b.isin(train.text_b)).values
assert len(unique)==4100 and len(y)==5463 and keep.sum()==5452
assert len(val.merge(train,on=["text_a","text_b"]))==0
paired=val[val.groupby("text_a").label.transform("size")==2]
pairs=paired.pivot(index="text_a",columns="label",values="row_id").to_numpy()
positive,negative=pairs.T
assert pairs.shape==(1361,2) and keep[pairs].all(1).sum()==1357
base=np.load(out/"baseline_probs.npz")
rows,scores,keys=[],[],{}


def add(row,prob):
    assert np.isfinite(prob).all() and prob.shape==(5463,)
    prediction=(prob<.5).astype(int)
    p,r,f,n=precision_recall_fscore_support(y,prediction,labels=[0,1],zero_division=0)
    match=prediction==y
    diff=prob[positive]-prob[negative]
    row.update(acc=match.mean(),macro=f.mean(),p0=p[0],r0=r[0],f0=f[0],p1=p[1],r1=r[1],f1=f[1],
               rank=(np.sign(diff)+1).mean()/2,both=match[pairs].all(1).mean(),
               clean=f1_score(y[keep],prediction[keep],average="macro"))
    assert np.isclose(row["macro"],f1_score(y,prediction,average="macro"))
    keys[row["model"],row["budget"],row["arm"],row["repeat"]]=len(rows)
    scores.append(prob)
    rows.append(row)


add(dict(name="D",model="D",budget=0,arm="D",repeat=-1),base["qnli_direct"][:,0])
for k,b,arm,ids in subsets(train.text_a):
    models=["F"] if arm!="A" else ["M","T","S","F"]
    if k<0:
        models+=["Q","V"]
    for model in models:
        stem=f"{model}_{k}_{b}_{arm}"
        row=json.loads((fits/(stem+".json")).read_text())
        data=np.load(fits/(stem+".npz"))
        assert np.array_equal(ids,data["ids"]) and row["sample_id"]==digest(ids)
        assert row["negative"]==int(train.label.iloc[ids].sum())
        assert row["questions"]==train.text_a.iloc[ids].nunique()
        add(row,data["score"])
assert len(rows)==327
raw=pd.DataFrame(rows)
raw.to_csv(out/"runs.csv",index=False)
scores=np.stack(scores)
pred=scores<.5
correct=pred==y
for m,ref in [("F","qnli_adapt"),("T","qnli_tf2"),("M","qnli_majority")]:
    i=keys[m,full,"A",-1]
    assert np.array_equal(pred[i],base[ref].argmax(axis=1))
    assert np.max(abs(scores[i]-base[ref][:,0]))<1e-5
assert raw[raw.model=="Q"]["rank"].item()==.5
assert (raw[raw.model=="T"].groupby("budget").size().values==[10,10,10,10,1]).all()


def indices(m,b,arm="A"):
    if b==full:
        return np.full(repeats,keys[m,b,arm,-1])
    return np.array([keys[m,b,arm,k] for k in range(repeats)])


metrics=["acc","macro","p0","r0","f0","p1","r1","f1","rank","both","clean"]
summary=[]
per_repeat=[]
for b in grid:
    for m in ["M","T","S","F"]+(["W","P"] if b<full else ["Q","V"]):
        if m in ["W","P"]:
            a,d=[indices("F",b,m+s) for s in ("1","2")]
            arr=(raw.iloc[a][metrics].values+raw.iloc[d][metrics].values)/2
        else:
            arr=raw.iloc[indices(m,b)][metrics].values
        info=dict(model=m,budget=b,n=1 if b==full else repeats)
        for col,v in zip(metrics,arr.T):
            info[col]=v.mean()
            info[col+"_sd"]=np.std(v,ddof=1) if b!=full else None
        summary.append(info)
    if b<full:
        for k in range(repeats):
            row=dict(budget=b,repeat=k)
            for m in ["W","P"]:
                ix=[indices("F",b,m+s)[k] for s in ("1","2")]
                for col in metrics:
                    row[m+"_"+col]=raw.iloc[ix][col].mean()
            for col in metrics:
                row["delta_"+col]=row["W_"+col]-row["P_"+col]
            per_repeat.append(row)
curves=pd.DataFrame(summary)
curves.to_csv(out/"curves.csv",index=False)
per_repeat=pd.DataFrame(per_repeat)
per_repeat.to_csv(out/"paired.csv",index=False)
print(curves[["model","budget","acc","macro","macro_sd","rank","both","clean"]].round(5).to_string(index=False))


# 按问题汇总真阳性、真阴性和错误数。二分类 Macro-F1 可直接由三项计算。
def counts(mask):
    return np.stack([np.bincount(q,weights=x,minlength=len(unique)) for x in mask]).T.copy()


def boot_values():
    tp,tn,err=[counts(x) for x in (correct&(y==0),correct&(y==1),~correct)]
    diff=scores[:,positive]-scores[:,negative]
    rank=((np.sign(diff)+1)/2).T.copy()
    assert np.allclose(raw["rank"],rank.mean(axis=0))
    assert np.allclose(raw.macro,tp.sum(0)/(2*tp.sum(0)+err.sum(0))+tn.sum(0)/(2*tn.sum(0)+err.sum(0)))
    rng=np.random.default_rng(cfg["seed"])
    all_f,all_rank,all_seed=[],[],[]
    for _ in range(50):
        seed=rng.multinomial(repeats,np.full(repeats,1/repeats),size=100)/repeats
        w=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=100)
        u=rng.multinomial(len(pairs),np.full(len(pairs),1/len(pairs)),size=100)
        x,z,e=w@tp,w@tn,w@err
        all_f.append(x/(2*x+e)+z/(2*z+e))
        all_rank.append(u@rank/len(pairs))
        all_seed.append(seed)
    return np.vstack(all_seed),np.vstack(all_f),np.vstack(all_rank)


with threadpool_limits(limits=4):
    weights,macro,ranking=boot_values()
intervals=[]
for key,array in [("macro",macro),("rank",ranking)]:
    def estimate(m,b,arm="A"):
        ix=indices(m,b,arm)
        return (array[:,ix]*weights).sum(1),raw.iloc[ix][key].mean()

    def interval(m,b,vals,observed):
        lo,hi=np.quantile(vals,[.025,.975])
        intervals.append(dict(metric=key,model=m,budget=b,estimate=observed,lower=lo,upper=hi))

    for b in grid:
        for m in ["F","T","S","M"]:
            v,point=estimate(m,b)
            interval(m,b,v,point)
            top,best=estimate(m,full)
            interval(m+"_gap",b,top-v,best-point)
        if b==full:
            continue
        means={}
        for m in ["W","P"]:
            a,u=estimate("F",b,m+"1")
            d,v=estimate("F",b,m+"2")
            means[m]=((a+d)/2,(u+v)/2)
            interval(m,b,*means[m])
        delta=means["W"][1]-means["P"][1]
        assert np.isclose(delta,per_repeat.loc[per_repeat.budget==b,"delta_"+key].mean())
        interval("W-P",b,means["W"][0]-means["P"][0],delta)
ci=pd.DataFrame(intervals)
ci.to_csv(out/"intervals.csv",index=False)
print(ci[ci.model.isin(["W-P","F_gap"])].round(6).to_string(index=False))


f=indices("F",full)[0]
s=indices("S",full)[0]
both=correct[:,pairs].all(axis=2)
good=scores[0,positive]>scores[0,negative]
for idx in [0,f]:
    first=pred[idx,positive]
    second=pred[idx,negative]
    assert both[idx].sum()==np.count_nonzero((~first)&second)
    assert np.all(~both[idx] | (scores[idx,positive]>scores[idx,negative]))
assert accuracy_score(y,pred[f])==raw.iloc[f].acc
stats=dict(seed=cfg["seed"],fits=286,bootstrap=5000,paired=len(pairs),validation=len(y),
           unique_questions=len(unique),clean=int(keep.sum()),eligible_questions=52298,
           direct_higher=int(good.sum()),direct_both=int(both[0].sum()),adapt_both=int(both[f].sum()),
           S_fixed=int((both[s]&good&~both[0]).sum()),S_lost=int((both[0]&~both[s]).sum()),
           corrected=int((~correct[0]&correct[f]).sum()),lost=int((correct[0]&~correct[f]).sum()),
           S_increasing=int((raw[raw.model=="S"].slope>0).sum()))
(out/"checks.json").write_text(json.dumps(stats,indent=2))
print(stats)
pd.DataFrame([dict(model=rows[i]["model"],group=name,n=int(mask.sum()),acc=correct[i,mask].mean(),
                   macro=f1_score(y[mask],pred[i,mask],average="macro")) for i in [0,s,f]
              for name,mask in [("clean",keep),("all",np.ones(len(y),bool)),
                                ("single",val.groupby("text_a").label.transform("size").values==1),
                                ("paired",np.isin(val.index,pairs))]]).to_csv(out/"groups.csv",index=False)
case=val[["row_id","label","text_a","text_b"]].copy()
for m in ["W","P"]:
    ix=np.r_[indices("F",10474,m+"1"),indices("F",10474,m+"2")]
    case[m]=correct[ix].sum(axis=0)
case["delta"]=case.W-case.P
case["total"]=case.W+case.P
chosen=[]
for col,ascending,n in [("delta",False,2),("delta",True,2),("total",True,1)]:
    chosen+=case.drop(index=chosen).sort_values([col,"row_id"],ascending=[ascending,True]).head(n).index.tolist()
case.loc[chosen].to_csv(out/"example_selection.csv",index=False)
np.savez_compressed(out/"efficiency_predictions.npz",p_entailment=scores,gold=y,
                    names=raw.name.to_numpy(dtype=str),validation_index=val.row_id.values)
print("verified",len(rows),len(y))
