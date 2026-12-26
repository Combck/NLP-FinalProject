import argparse
import os
import subprocess
import sys
from statistics import mean, stdev

from plan import (OUT, QUEUE, SIZES, SEED, STRATEGIES, VARIANTS, TRANSFER,
                  config, component, folds_for, qname, repeats, completed, read, write)


def rank(row):
    return row["mean"],-row["sd"],-row["epoch"]


def choose(key,spec):
    history=[read(folds_for(key,k)/"epochs.json") for k in range(3)]
    assert all(len(f)==10 for f in history)
    scores=[]
    for e in range(10):
        rows=[f[e]["validation"] for f in history]
        values=[r["macro"] for r in rows]
        scores.append(dict(key=key,spec=spec,epoch=e+1,mean=mean(values),sd=stdev(values),folds=values,
                           acc=mean(r["accuracy"] for r in rows),nonreply=mean(r["per_class"][2][2] for r in rows)))
        if e>=6 and max(x["mean"] for x in scores[-3:])<=max(x["mean"] for x in scores[:-3]):
            break
    return dict(**max(scores,key=rank),stop=len(scores))


def run(tag,kind,spec,**kwargs):
    micro=16 if kind in ("target","direct") else 6 if spec["window"] else 8
    request=dict(kind=kind,seed=SEED,spec=spec,micro=micro,gc=False,**kwargs)
    path=QUEUE/(tag+".json")
    if path.exists():
        assert read(path)==request
    else:
        write(path,request)
    if not completed(tag):
        subprocess.run([sys.executable,"-u","fit.py",tag],check=True)
    return read(OUT/tag/"done.json")


def compare(items):
    for k in range(3):
        for key,spec in items.items():
            run(f"{key}_f{k}","cv",spec,fold=k,epochs=10)
    return {key:choose(key,spec) for key,spec in items.items()}


def select():
    first=compare({x:config(x) for x in STRATEGIES})
    opt=max(first.values(),key=rank)
    second=compare({x:component(opt["key"],x) for x in VARIANTS})
    win=max([second[x] for x in ["W1","W2","W3"]],key=rank)
    pair=max([second[x] for x in ["P10","P25","P50"]],key=rank)
    loss=max([second[x] for x in ["CE","JS"]],key=rank)
    combo=dict(win["spec"],beta=pair["spec"]["beta"])
    third=compare(dict(X=combo,XCE=dict(combo,weighted=False)))
    models=[opt,win,pair,loss,max(third.values(),key=rank)]
    for name,rows in zip(["optim","components","combined"],[first,second,third]):
        write(OUT/(name+".json"),rows)
    return dict(winner=max(models,key=rank),models=models)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["cv","fixed","qe","direct","target"])
    parser.add_argument("--arm",choices=TRANSFER,nargs="+",default=TRANSFER)
    parser.add_argument("--budget",type=int,choices=SIZES,nargs="+",default=SIZES)
    parser.add_argument("--repeat",type=int,choices=range(10),nargs="+",default=list(range(10)))
    args=parser.parse_args()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))==1
    assert (OUT/"prepared.json").is_file()
    path=OUT/"selection.json"
    if args.stage in ("fixed","cv"):
        if args.stage=="fixed":
            primary=dict(key="G",epoch=9,spec=config("G"))
            window=dict(key="W2",epoch=10,spec=config("G",window=2))
            choice=dict(winner=primary,models=[primary,window])
        else:
            choice=select()
        if path.exists():
            assert read(path)==choice
        else:
            write(path,choice)
        print(choice)
        return
    choice=read(path)
    winner=choice["winner"]
    key=winner["key"]
    spec=winner["spec"]
    if args.stage=="qe":
        if not (OUT/"test_ready.json").exists():
            subprocess.run([sys.executable,"inputs_ft.py","test"],check=True)
        for row in choice["models"]:
            name=row["key"]
            run("full_"+name,"full",row["spec"],model=name,fold=-1,epochs=row["epoch"])
            print(name,run("test_"+name,"test",row["spec"],model=name)["scores"])
    elif args.stage=="direct":
        print(run("direct","direct",spec,model=key,arm="qe")["scores"])
    else:
        for n in args.budget:
            for k in repeats(n):
                if k!=-1 and k not in args.repeat:
                    continue
                for arm in args.arm:
                    result=run(qname(arm,n,k),"target",spec,model=key,arm=arm,n=n,k=k,epochs=2)
                    print(arm,n,k,result["selected"]["validation"])


if __name__=="__main__":
    main()
