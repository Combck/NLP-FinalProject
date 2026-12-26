import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from sklearn.metrics import precision_recall_fscore_support
from settings import OUT, WORK, LOG, SEED, CK, WEIGHTS, RATES, QUEUE, read, write, checksum
from network import Classifier, load_final, order, pack, reseed
from common import load, cfg

def metrics(y,p,n=3):
    pr,re,f,_=precision_recall_fscore_support(y,p,labels=list(range(n)),zero_division=0)
    return dict(accuracy=float((p==y).mean()),macro=float(f.mean()),precision=float(pr.mean()),recall=float(re.mean()),
                per_class=np.column_stack([pr,re,f]).tolist())


def atomic_save(tensors,dest):
    part=dest.with_suffix(".incomplete")
    save_file(tensors,str(part))
    part.replace(dest)


def signature(x):
    return hashlib.sha256(np.array(x,dtype="<i8").tobytes()).hexdigest()


def evaluate(net,data,ids,y,bs=16,binary=False):
    net.eval()
    idx=ids[np.argsort(data["length"][ids],kind="stable")]
    out=np.empty((len(y),12),dtype=np.float32)
    torch.cuda.synchronize()
    t=perf_counter()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for i in range(0,len(idx),bs):
            ix=idx[i:i+bs]
            z,s=net(pack(data,ix))
            out[ix]=torch.cat((z,s),dim=1).float().cpu().numpy()
    torch.cuda.synchronize()
    secs=perf_counter()-t
    out=out[ids]
    assert np.isfinite(out).all()
    if binary:
        pred=(torch.from_numpy(out[:,:3]).double().softmax(1)[:,0].numpy()<.5).astype(int)
    else:
        pred=out[:,:3].argmax(1)
    return out,metrics(y[ids],pred,2 if binary else 3),secs


def execute(tag,trial,folder,ck):
    start=perf_counter()
    reseed()
    torch.cuda.reset_peak_memory_stats()
    b,mode=trial["b"],trial["kind"]
    q=mode=="qnli"
    cv=mode=="cv"
    micro=trial["micro"]
    net=load_final(b) if mode in ["test","direct","qnli"] else Classifier(b)
    init=hashlib.sha256(net.clarity.out_proj.weight.detach().numpy().tobytes()).hexdigest()
    net=net.cuda()
    if trial["gc"]:
        net.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    info=net.parameters_info()
    print(datetime.now().isoformat(),tag,trial,info,"gpu",os.environ["CUDA_VISIBLE_DEVICES"],"init",init,flush=True)
    if mode in ("test","direct"):
        part="qe_test" if mode=="test" else "qnli_validation"
        data=dict(np.load(WORK/f"{b}_{part}.npz"))
        y=load(part).label.to_numpy()
        if mode=="test":
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                net.eval()
                for _ in range(3):
                    net(pack(data,np.arange(16)))
        timing=[]
        for _ in range(3 if mode=="test" else 1):
            outputs,met,secs=evaluate(net,data,np.arange(len(y)),y,micro,mode=="direct")
            if timing:
                assert np.array_equal(previous,outputs)
            previous=outputs
            timing.append(secs)
        np.save(WORK/(tag+".npy"),outputs)
        return dict(scores=met,times=timing,throughput=len(y)/float(np.median(timing)),
                    seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    part="qnli_train" if q else "qe_train"
    mat=dict(np.load(WORK/f"{b}_{part}.npz"))
    raw=load(part)
    gold=raw.label.to_numpy()
    y=torch.tensor(gold,dtype=torch.long,device="cuda")
    if q:
        n,k=trial["n"],trial["k"]
        sample=f"{k}_{n}"
        ids=np.load(WORK.parent/"FineTune/work"/(sample+".npy"))
        assert len(np.unique(ids))==len(ids)==n
        assert signature(ids)==read(OUT/"samples.json")[sample]
        valid=dict(np.load(WORK/f"{b}_qnli_validation.npz"))
        yval=load("qnli_validation").label.to_numpy()
        dev=np.arange(len(yval))
    else:
        fine=torch.tensor(raw.strategy.to_numpy(),dtype=torch.long,device="cuda")
        folds=pd.read_csv(OUT/"folds.csv")
        assert np.array_equal(folds.label,gold) and np.array_equal(folds.strategy,raw.strategy)
        ids=np.flatnonzero(folds.fold!=trial["fold"])
        dev=np.flatnonzero(folds.fold==trial["fold"])
        valid,yval=mat,gold
    lam=WEIGHTS[trial["a"]] if not q else 0.
    if not lam:
        net.strategy.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    lr=RATES[trial["lr"]]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    weight=torch.tensor(1/np.sqrt(np.bincount(gold[ids])),dtype=torch.float32,device="cuda")
    weight=weight/weight[y[ids]].mean()
    rng=np.random.default_rng(SEED)
    batches=[order(ids,mat["ref"],rng) for _ in range(trial["epochs"])]
    batch_sha=signature(np.concatenate([x for epoch in batches for x in epoch]))
    assert trial["seed"]==SEED
    config=dict(**trial,lr_value=lr,aux=lam,optimizer="AdamW",batch=16,precision="bf16",clip=1.,
        decay=.01,weight=weight.tolist(),train=len(ids),sample_id=signature(ids),dev=len(dev),batch_sha=batch_sha,init=init,
        split=read(OUT/"split.json")["sha"],model=read(OUT/(b+"_origin.json")),parameters=info,
        trainable=sum(p.numel() for p in params),input_sha=read(OUT/f"{b}_{part}.json")["sha"],
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),source=cfg["qnli" if q else "qe"])
    write(folder/"config.json",config)
    # 每轮在服务器内存文件系统原子替换断点，保存优化器和随机数状态。持久队列按磁盘中的完成记录恢复。
    live=Path("/dev/shm")/("FinalCV-"+str(os.getuid())+"-"+hashlib.sha256(str(WORK).encode()).hexdigest()[:12])
    live.mkdir(mode=0o700,exist_ok=True)
    assert live.owner()==Path.home().owner() and live.stat().st_mode&0o077==0
    marker=live/(tag+".pt")
    scratch=live/(tag+".part")
    history=[]
    best=None
    updates=0
    if marker.exists():
        state=torch.load(marker,map_location="cpu",weights_only=True)
        assert state["batch"]==batch_sha and state["tag"]==tag
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda"])
        history,best,updates=state["history"],state["best"],state["updates"]
        print("resumed",len(history),updates)
        del state
    else:
        torch.manual_seed(SEED)
    print("ready",len(ids),len(dev),batch_sha,updates,datetime.now().isoformat())
    for epoch in range(len(history),trial["epochs"]):
        begin=perf_counter()
        net.train()
        totals=torch.zeros(4,device="cuda")
        for step,idx in enumerate(batches[epoch],1):
            opt.zero_grad(set_to_none=True)
            for j in range(0,len(idx),micro):
                sub=idx[j:j+micro]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z,s=net(pack(mat,sub))
                    if q:
                        z=torch.stack([z[:,0].float(),z[:,1:].float().logsumexp(1)],dim=1)
                    primary=F.cross_entropy(z,y[sub],weight=weight,reduction="sum")
                    side=F.cross_entropy(s,fine[sub],reduction="sum") if lam else primary.new_zeros(())
                    loss=(primary+lam*side)/len(idx)
                loss.backward()
                totals+=torch.stack([primary.detach(),side.detach(),z.detach().argmax(1).eq(y[sub]).sum(),
                                     primary.detach()+lam*side.detach()])
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            updates+=1
            if step==1 or step%100==0:
                print("update",datetime.now().isoformat(),epoch+1,step,updates,
                      "norm",norm.item(),"loss",loss.item(),"peak",torch.cuda.max_memory_allocated()//2**20)
            if step==1 or step%25==0 or step==len(batches[epoch]):
                write(folder/"progress.json",dict(epoch=epoch+1,step=step,steps=len(batches[epoch]),
                      updates=updates,loss=loss.item(),time=datetime.now().isoformat(),
                      peak=torch.cuda.max_memory_allocated()//2**20))
        main,aux,acc,loss=(totals/len(ids)).tolist()
        train_secs=perf_counter()-begin
        row=dict(epoch=epoch+1,steps=len(batches[epoch]),updates=updates,loss=loss,clarity=main,auxiliary=aux,
                 train_acc=acc,train_secs=train_secs,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if cv or (q and epoch+1==trial["epochs"]):
            logits,stats,secs=evaluate(net,valid,dev,yval,micro,q)
            row.update(validation=stats,eval_secs=secs)
            np.save(WORK/f"{tag}_e{epoch+1}.npy",logits)
            if not history or not cv or stats["macro"]>max(it["validation"]["macro"] for it in history):
                best={key:t.detach().cpu() for key,t in net.state_dict().items()}
        history.append(row)
        write(folder/"epochs.json",history)
        print("epoch",datetime.now().isoformat(),row)
        if epoch+1<trial["epochs"]:
            assert shutil.disk_usage(live).free>8*2**30
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(),history=history,best=best,updates=updates,batch=batch_sha,tag=tag),scratch)
            scratch.replace(marker)
    if cv:
        win=max(history,key=lambda r:r["validation"]["macro"])
        dest=ck/"best.safetensors"
        atomic_save(best,dest)
    else:
        win=history[-1]
        dest=ck/"final.safetensors"
        atomic_save(net.state_dict(),dest)
    sha=checksum(dest)
    marker.unlink(missing_ok=True)
    return dict(epochs=len(history),updates=updates,selected=win,checkpoint=str(dest),sha256=sha,
                seconds=perf_counter()-start,train_seconds=sum(r["train_secs"] for r in history),
                peak_mib=max(r["peak_mib"] for r in history),init=init,order=batch_sha)


if __name__=="__main__":
    tag=sys.argv[1]
    cfg_job=read(QUEUE/(tag+".json"))
    folder=OUT/tag
    ck=CK/tag
    folder.mkdir(exist_ok=True)
    ck.mkdir(exist_ok=True)
    assert not (folder/"done.json").exists()
    write(folder/"request.json",cfg_job)
    result=execute(tag,cfg_job,folder,ck)
    print("done",datetime.now().isoformat(),result)
    write(folder/"done.json",result)
