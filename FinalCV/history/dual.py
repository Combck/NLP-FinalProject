import fcntl
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification

from common import cfg, load, seed, cache, work

groups = ("L9","M","N","MN","L3","E3","E9")
tag = sys.argv[1]
assert tag in groups
# 同一组只允许一个训练进程；排队的同名任务可以等待已启动的进程结束。
claim = Path(f".work/{tag}.lock").open("a")
fcntl.flock(claim,fcntl.LOCK_EX)
if Path(f".work/{tag}/test.npz").exists():
    existing = json.loads(Path(f"results/{tag}.json").read_text())
    assert existing["epochs"]==40 and existing["tag"]==tag
    assert existing["order"]==hashlib.sha256(Path(".work/order.json").read_bytes()).hexdigest()
    assert existing["split"]==hashlib.sha256(Path("results/split.csv").read_bytes()).hexdigest()
    assert np.load(f".work/{tag}/test.npz")["selected"].shape==(308,15)
    print("already completed",tag,existing["updates"])
    sys.exit(0)
assert torch.cuda.device_count()==1
multi = tag in ("M","MN")
nested = tag in ("N","MN")
aux = tag not in ("L3","E3")
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.cuda.set_per_process_memory_fraction(.31)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
start = perf_counter()
device = os.environ["CUDA_VISIBLE_DEVICES"]
print(datetime.now().isoformat(),tag,seed,device,torch.cuda.get_device_name(),torch.__version__)
directory = Path(".work")/tag
directory.mkdir(exist_ok=False)
protocol = json.loads(Path("results/protocol.json").read_text())
assert hashlib.sha256(Path("results/split.csv").read_bytes()).hexdigest()==protocol["split"]
raw = Path(".work/order.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()==protocol["order"]
batches = json.loads(raw)
split = pd.read_csv("results/split.csv")
dev = split.index[split.partition.eq("dev")].to_numpy()
tr = split.index[split.partition.eq("train")].to_numpy()
df = load("qe_train")
assert np.array_equal(df.row_id,split.row_id) and len(batches)==40
y = torch.as_tensor(df.label.to_numpy(),device="cuda",dtype=torch.long)
fine = torch.as_tensor(df.strategy.to_numpy(),device="cuda",dtype=torch.long)
w = torch.as_tensor(1/np.sqrt(np.bincount(df.label.iloc[tr])),device="cuda",dtype=torch.float32)
w = w/w[y[tr]].mean()
print("order",protocol["order"],"weights",w.tolist())
base = AutoModelForSequenceClassification.from_pretrained(cache("roberta"),num_labels=3,
        use_safetensors=True,attn_implementation="sdpa",local_files_only=True)
side = nn.Linear(base.config.hidden_size,9)
adjust = nn.Linear(12,3)
nn.init.zeros_(adjust.weight)
nn.init.zeros_(adjust.bias)
net = nn.ModuleDict({"base":base,"side":side,"adjust":adjust}).cuda()
if not nested:
    adjust.requires_grad_(False)
if not aux:
    side.requires_grad_(False)
init = hashlib.sha256(b"".join(z.detach().cpu().numpy().tobytes()
           for z in [*base.classifier.parameters(),*side.parameters()])).hexdigest()
print("init",init)
params = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params,lr=1e-5,weight_decay=.01,fused=True)
classes = [np.flatnonzero(np.array(cfg["parent"])==k).tolist() for k in range(3)]


def read_inputs(part):
    mat = dict(np.load(work/(part+".npz")))
    for key in ["L","E"]:
        mat[key] = torch.tensor(mat[key],device="cuda",dtype=torch.long)
    return mat


def forward(mat,indices):
    width = (int(mat["length"][indices].max())+7)//8*8
    ids = torch.as_tensor(indices,dtype=torch.long,device="cuda")
    x = mat["E" if tag.startswith("E") else "L"][ids,:width]
    if multi:
        extra = np.flatnonzero(mat["offset"][indices]!=16)
        selected = torch.as_tensor(extra,dtype=torch.long,device="cuda")
        if len(extra):
            x = torch.cat((x,mat["E"][ids[selected],:width]))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        states = base.roberta(input_ids=x,attention_mask=x.ne(1)).last_hidden_state[:,0]
        if multi and len(extra):
            # 只对两份输入不同的记录加入第二个片段。保持每条问答一次损失。
            first,other = states[:len(ids)],states[len(ids):]
            fused = torch.maximum(first[selected],other)
            states = torch.index_copy(first,0,selected,fused)
        direct = base.classifier(states[:,None,:]).float()
        strategy = side(states).float()
    output = direct
    if nested:
        # 九类策略按父类别求概率和，在对数域与三类预测合并。
        lp = strategy.log_softmax(-1)
        coarse = torch.stack([torch.logsumexp(lp[:,k],1) for k in classes],1)
        local = torch.cat([direct.softmax(1),lp.exp()],1)
        output = .5*(direct.log_softmax(1)+coarse)+adjust(local)
    return output,direct,strategy,ids


@torch.inference_mode()
def predict(mat,rows):
    net.eval()
    order = np.argsort(mat["length"][rows],kind="stable")
    values = np.empty((len(rows),15),dtype=np.float32)
    for i in range(0,len(rows),32):
        ix = order[i:i+32]
        output,direct,strategy,_ = forward(mat,rows[ix])
        values[ix] = torch.cat((output,direct,strategy),dim=1).cpu().numpy()
    assert np.isfinite(values).all()
    return values


train = read_inputs("qe_train")
gold = df.label.iloc[dev].to_numpy()
history = []
best = -1
for epoch,blocks in enumerate(batches,1):
    assert len(blocks)==protocol["steps"] and np.array_equal(np.sort(np.concatenate(blocks)),tr)
    net.train()
    totals = torch.zeros(3,device="cuda")
    for j,indices in enumerate(blocks,1):
        opt.zero_grad(set_to_none=True)
        output,direct,strategy,ids = forward(train,np.asarray(indices))
        label = y[ids]
        primary = F.cross_entropy(output,label,weight=w,reduction="none").mean()
        if nested:
            primary = .5*primary+.5*F.cross_entropy(direct,label,weight=w,reduction="none").mean()
        extra = F.cross_entropy(strategy,fine[ids]) if aux else primary.new_zeros(())
        loss = primary+.5*extra
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        totals += torch.stack((loss.detach()*len(ids),extra.detach()*len(ids),output.detach().argmax(1).eq(label).sum()))
        if epoch==1 and j in (1,20,100):
            print("updated",tag,j,round(loss.item(),6),round(perf_counter()-start,2))
    values = predict(train,dev)
    p = values[:,:3].argmax(1)
    f = f1_score(gold,p,labels=[0,1,2],average=None,zero_division=0)
    loss,extra,acc = (totals/len(tr)).tolist()
    row = dict(epoch=epoch,updates=len(blocks),loss=loss,aux_loss=extra,train_acc=acc,
               dev_acc=(p==gold).mean(),dev_macro=f.mean(),dev_reply=f[0],dev_amb=f[1],dev_non=f[2],
               peak_mib=torch.cuda.max_memory_allocated()//2**20,elapsed=perf_counter()-start)
    history.append(row)
    np.savez_compressed(directory/f"dev-{epoch}.npz",rows=dev,values=values)
    if row["dev_macro"]>best:
        best = row["dev_macro"]
        chosen = epoch
        save_file(net.state_dict(),directory/"new.safetensors")
        (directory/"new.safetensors").replace(directory/"best.safetensors")
    pd.DataFrame(history).to_csv(directory/"history.csv",index=False)
    (directory/"history.csv").replace(Path("results")/(tag+".csv"))
    print(tag,epoch,"loss",round(loss,4),"train",round(acc,4),"dev",round(f.mean(),5),"best",chosen,
          "MiB",row["peak_mib"],"s",round(row["elapsed"],1))

# 选轮过程完成后才载入测试输入；不在测试集上比较 40 个检查点。
info = dict(tag=tag,seed=seed,device=device,init=init,order=protocol["order"],split=protocol["split"],
            chosen=chosen,best=best,epochs=epoch,updates=epoch*len(blocks),torch=torch.__version__)
Path(f"results/{tag}.json").write_text(json.dumps(info,indent=2))
test = read_inputs("qe_test")
test_rows = np.arange(len(test["length"]))
save_file(net.state_dict(),directory/"last.safetensors")
last = predict(test,test_rows)
net.load_state_dict(load_file(directory/"best.safetensors"))
selected = predict(test,test_rows)
check = predict(train,dev)
assert np.array_equal(check,np.load(directory/f"dev-{chosen}.npz")["values"])
np.savez_compressed(directory/"test.npz",row_id=test_rows,selected=selected,last=last)
print("completed",tag,datetime.now().isoformat(),info)
