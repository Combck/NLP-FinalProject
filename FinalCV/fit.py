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
from safetensors.torch import load_file
from common import load, cfg
from network import order, reseed
from train import atomic_save, metrics, signature
from reader import Reader, clip, pieces, ranking, consistency
from plan import SEED, BASE, OUT, PRIOR, FOLDS, CK, WORK, QUEUE, read, write, checksum, source, info, completed


@torch.inference_mode()
def evaluate(net,data,ids,y,cap,binary):
    net.eval()
    idx=ids[np.argsort(data.get("ref",data["length"])[ids],kind="stable")]
    arr=np.empty((len(y),12),np.float32)
    torch.cuda.synchronize()
    start=perf_counter()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for ix in pieces(data,idx,cap):
            z,s=net(data,ix,cap)
            arr[ix]=torch.cat([z,s],1).cpu().numpy()
    torch.cuda.synchronize()
    duration=perf_counter()-start
    logits=arr[ids]
    assert np.isfinite(logits).all()
    if binary:
        pred=(torch.from_numpy(logits[:,:3]).double().softmax(1)[:,0].numpy()<.5).astype(int)
    else:
        pred=logits[:,:3].argmax(1)
    return logits,metrics(y[ids],pred,2 if binary else 3),duration


def split(frame,req,mat):
    if req["kind"]=="target":
        ref="{}_{}".format(req["k"],req["n"])
        ids=np.load(WORK/(ref+".npy"))
        assert len(np.unique(ids))==len(ids)==req["n"]
        assert signature(ids)==read(PRIOR/"samples.json")[ref]
        val=source(0,"qnli_validation")
        info(val)
        yval=load("qnli_validation").label.to_numpy()
        return ids,np.arange(len(yval)),dict(np.load(val)),yval,mat["ref"],np.empty((0,2),dtype=int)
    table=pd.read_csv(FOLDS)
    assert np.array_equal(frame.label,table.label) and np.array_equal(frame.strategy,table.strategy)
    ids=np.flatnonzero(table.fold!=req["fold"])
    dev=np.flatnonzero(table.fold==req["fold"])
    assert len(dev)>0 if req["kind"]=="cv" else len(ids)==3448
    pairs=np.load(WORK/"pairs.npy")
    pairs=pairs[np.isin(pairs[:,0],ids)]
    assert np.isin(pairs,ids).all() and (frame.label.to_numpy()[pairs[:,0]]==2).all()
    assert (frame.label.to_numpy()[pairs[:,1]]!=2).all()
    lens=np.load(WORK/"B3_S_qe_train.npz")["ref"]
    return ids,dev,mat,frame.label.to_numpy(),lens,pairs


def run(tag):
    t=perf_counter()
    reseed()
    torch.cuda.reset_peak_memory_stats()
    req=read(QUEUE/(tag+".json"))
    kind,cap,spec=req["kind"],req["micro"],req["spec"]
    cv=kind=="cv"
    target=kind=="target"
    binary=target or kind=="direct"
    transfer=req.get("arm")
    assert req["seed"]==SEED and cfg["parent"]==[0,1,1,1,1,1,2,2,2]
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    ck=CK/tag
    ck.mkdir(exist_ok=True)
    part=dict(cv="qe_train",full="qe_train",target="qnli_train",test="qe_test",direct="qnli_validation")[kind]
    path=source(spec["window"],part)
    desc=info(path)
    mat=dict(np.load(path))
    net=Reader(spec["window"] if transfer!="base" else 0)
    origin=None
    if kind in ("test","target","direct"):
        locked=read(OUT/"selection.json")
        if binary:
            assert req["model"]==locked["winner"]["key"]
        if transfer!="base":
            parent=OUT/("full_"+req["model"])
            assert spec==read(parent/"config.json")["spec"]
            loaded=read(parent/"done.json")
            origin=loaded["sha256"]
            assert checksum(Path(loaded["checkpoint"]))==origin
            net.load_state_dict(load_file(loaded["checkpoint"]))
    groups=net.configure(spec["method"],transfer) if kind in ("cv","full","target") else []
    if req["gc"]:
        net.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    net.cuda()
    params=[p for group in groups for p in group["params"]]
    total_params=sum(p.numel() for p in net.parameters())
    init=hashlib.sha256(net.clarity.out_proj.weight.detach().cpu().numpy().tobytes()).hexdigest()
    common=dict(**req,init=init,trainable=sum(p.numel() for p in params),parameters=total_params,
                optimizer="AdamW",decay=.01,batch=16,dtype="BF16",lr=[g["peak"] for g in groups],
                clip="per_tensor_0.1" if spec["method"]=="G" and not binary else "global_1",
                split=checksum(FOLDS),data=desc,aux=0. if binary else 1.,gpu=torch.cuda.get_device_name(),
                uuid=os.environ["CUDA_VISIBLE_DEVICES"],torch=str(torch.__version__),pretrained=read(PRIOR/"B3_origin.json"),
                parent_sha=origin,dataset=cfg["qnli" if binary else "qe"])
    print("start",datetime.now().isoformat(),req,common["trainable"],common["uuid"])
    frame=load(part)
    gold=frame.label.to_numpy()
    if kind in ("test","direct"):
        write(folder/"config.json",common)
        evaluate(net,mat,np.arange(min(len(gold),cap*3)),gold,cap,binary)
        times=[]
        for i in range(1 if binary else 3):
            z,score,sec=evaluate(net,mat,np.arange(len(gold)),gold,cap,binary)
            if i:
                assert np.array_equal(z,last)
            last=z
            times.append(sec)
        np.save(WORK/(tag+".npy"),z)
        return dict(scores=score,seconds=perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    times=times,throughput=len(gold)/float(np.median(times)))

    ids,dev,valid,yval,lens,pairs=split(frame,req,mat)
    y=torch.tensor(gold,dtype=torch.long,device="cuda")
    if not target:
        fine=torch.tensor(frame.strategy.to_numpy(),dtype=torch.long,device="cuda")
    weight=torch.tensor(1/np.sqrt(np.bincount(gold[ids])),dtype=torch.float32,device="cuda")
    weight=weight/weight[y[ids]].mean()
    if not target and not spec["weighted"]:
        weight.fill_(1)
    rng=np.random.default_rng(SEED)
    batches=[order(ids,lens,rng) for _ in range(req["epochs"])]
    batch_sha=signature(np.concatenate([x for row in batches for x in row]))
    if cv:
        reference=read(BASE.parent/"summary"/"checks.json")["folds"][req["fold"]]
        assert reference["batch_sha"]==batch_sha and reference["init"]==init
        if spec["weighted"]:
            assert np.allclose(weight.tolist(),reference["weight"])
    steps=len(batches[0])
    total=(2 if target else 10)*steps
    warmup=max(1,round(.1*total))
    beta=0. if target else spec["beta"]
    js=0. if target else spec["js"]
    common.update(train=len(ids),dev=len(dev),sample_id=signature(ids),batch_sha=batch_sha,weight=weight.tolist(),
                  pair_count=len(pairs) if beta else 0,margin=1.,schedule="constant" if target else "warmup_linear",
                  schedule_steps=total,warmup=0 if target else warmup,trainable_layers=[
                    n for n,p in net.named_parameters() if p.requires_grad])
    write(folder/"config.json",common)
    assert len(params)==len(common["trainable_layers"]) and all(p.is_cuda for p in params)
    optimizer=torch.optim.AdamW(groups,lr=1e-5,weight_decay=.01,fused=True)
    live=Path("/dev/shm")/("NLP-Tune-"+str(os.getuid())+"-"+hashlib.sha256(str(BASE).encode()).hexdigest()[:10])
    live.mkdir(exist_ok=True,mode=0o700)
    assert live.owner()==Path.home().owner() and not live.stat().st_mode&0o077
    marker=live/(tag+".pt")
    partial=live/(tag+".part")
    history=[]
    updates=offset=0
    previous=0.
    sums=torch.zeros(6,device="cuda")
    torch.manual_seed(SEED)
    if marker.exists():
        state=torch.load(marker,map_location="cpu",weights_only=True)
        assert state["batch"]==batch_sha and state["spec"]==spec and state["source"]==origin
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda"])
        history,updates,offset=state["history"],state["updates"],state["offset"]
        sums=state["sums"].cuda()
        previous=state["previous"]
        print("resume",len(history),offset,updates)
        del state

    def resume_point(step,seconds):
        assert shutil.disk_usage(live).free>7*2**30
        torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(),history=history,updates=updates,sums=sums,offset=step,
                   previous=seconds,batch=batch_sha,spec=spec,source=origin),partial)
        partial.replace(marker)

    print("ready",len(ids),len(dev),steps,updates)
    for e in range(len(history),req["epochs"]):
        net.train()
        begin=perf_counter()
        extras={}
        if beta:
            assert len(pairs)<=steps
            slots=np.linspace(1,steps,len(pairs),dtype=int)
            extras=dict(zip(slots,np.random.default_rng(SEED+e).permutation(pairs)))
            assert len(extras)==len(pairs)
        for j,idx in enumerate(batches[e][offset:],offset+1):
            scale=1. if target else min((updates+1)/warmup,(total-updates)/(total-warmup))
            for group in optimizer.param_groups:
                group["lr"]=group["peak"]*scale
            optimizer.zero_grad(set_to_none=True)
            step_loss=torch.zeros((),device="cuda")
            for sub in pieces(mat,idx,cap):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z,s=net(mat,sub,cap)
                    if target:
                        z=torch.stack([z[:,0],z[:,1:].logsumexp(1)],1)
                    primary=F.cross_entropy(z,y[sub],weight=weight,reduction="sum")
                    aux=primary.new_zeros(()) if target else F.cross_entropy(s,fine[sub],reduction="sum")
                    align=consistency(z,s) if js else primary.new_zeros(())
                    loss=(primary+aux+js*align)/len(idx)
                loss.backward()
                step_loss+=loss.detach()
                sums[:4]+=torch.stack([primary.detach(),aux.detach(),align.detach(),z.detach().argmax(1).eq(y[sub]).sum()])
            if j in extras:
                # 额外一对只计算排序约束，保持原批量、交叉熵样本顺序和随机失活序列。
                with torch.random.fork_rng(devices=[0]):
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        pair=ranking(net,mat,extras[j],cap)
                        extra=beta*pair*steps/len(pairs)
                    extra.backward()
                step_loss+=extra.detach()
                sums[4]+=pair.detach()
            sums[5]+=step_loss
            norm=clip(params,common["clip"]=="per_tensor_0.1")
            if updates==0:
                check=net.clarity.out_proj.weight.detach().clone()
            optimizer.step()
            updates+=1
            if updates==1:
                change=(net.clarity.out_proj.weight.detach()-check).abs().max().item()
                assert change>0
                write(folder/"update.json",dict(loss=step_loss.item(),max_change=change,norm=norm.item(),at=datetime.now().isoformat()))
                print("first_update",change)
            if j==1 or j%25==0 or j==steps:
                record=dict(epoch=e+1,step=j,steps=steps,updates=updates,loss=step_loss.item(),norm=norm.item(),
                            lr=scale*1e-5,time=datetime.now().isoformat(),peak=torch.cuda.max_memory_allocated()//2**20)
                write(folder/"progress.json",record)
                print("update",record)
            if target and j%600==0 and j+100<steps:
                previous+=perf_counter()-begin
                resume_point(j,previous)
                begin=perf_counter()
        main,aux,align,acc,pair,loss=sums.tolist()
        row=dict(epoch=e+1,steps=steps,updates=updates,lr=scale*1e-5,loss=loss/steps,clarity=main/len(ids),
                 auxiliary=aux/len(ids),js=align/len(ids),pair=pair/max(1,len(pairs)),train_acc=acc/len(ids),
                 train_secs=previous+perf_counter()-begin,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if cv or target:
            logits,score,secs=evaluate(net,valid,dev,yval,cap,target)
            np.save(WORK/f"{tag}_e{e+1}.npy",logits)
            row.update(validation=score,eval_secs=secs)
            if cv and (not history or score["macro"]>max(x["validation"]["macro"] for x in history)):
                atomic_save({n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad},ck/"best.safetensors")
        history.append(row)
        write(folder/"epochs.json",history)
        print("epoch",datetime.now().isoformat(),row)
        sums.zero_()
        previous=0.
        offset=0
        if e+1<req["epochs"]:
            resume_point(0,0.)
    assert updates==req["epochs"]*steps
    if cv:
        chosen=max(history,key=lambda x:x["validation"]["macro"])
        dest=ck/"best.safetensors"
    else:
        chosen=history[-1]
        if not target and spec["method"]=="F6":
            net.encoder=net.encoder.merge_and_unload(safe_merge=True)
        dest=ck/"final.safetensors"
        atomic_save(net.state_dict(),dest)
    sha=checksum(dest)
    marker.unlink(missing_ok=True)
    return dict(epochs=len(history),updates=updates,selected=chosen,checkpoint=str(dest),sha256=sha,
                train_seconds=sum(r["train_secs"] for r in history),seconds=perf_counter()-t,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    tag=sys.argv[1]
    assert not completed(tag)
    result=run(tag)
    write(OUT/tag/"done.json",result)
    print("done",datetime.now().isoformat(),tag,result["seconds"])
