import hashlib
import json
import random
import sys
from time import perf_counter
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForSequenceClassification

from common import cfg, load, work, cache, seed, models, out

torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.set_num_threads(4)
start = perf_counter()
print(datetime.now().isoformat(),seed,torch.__version__,torch.cuda.get_device_name(),cache("roberta"))
df = load("qe_train")
y = torch.tensor(df.label.to_numpy(),dtype=torch.long,device="cuda")
fine = torch.tensor(df.strategy.to_numpy(),dtype=torch.long,device="cuda")
assert np.array_equal(np.bincount(df.label),[1052,2040,356])
weight = torch.tensor(1/np.sqrt(np.bincount(df.label)),device="cuda",dtype=torch.float32)
weight = weight / weight[y].mean()
train = dict(np.load(work/"qe_train.npz"))
test = dict(np.load(work/"qe_test.npz"))
bs = 16
batches = []
rng = np.random.default_rng(seed)
for epoch in range(5):
    order = rng.permutation(len(df))
    blocks = []
    for i in range(0,len(df),bs*10):
        arr = order[i:i+bs*10]
        arr = arr[np.argsort(train["length"][arr],kind="stable")]
        blocks.extend(arr[j:j+bs] for j in range(0,len(arr),bs))
    rng.shuffle(blocks)
    assert np.array_equal(np.sort(np.concatenate(blocks)),np.arange(len(df)))
    batches.append(blocks)
batch_hash = hashlib.sha256(b"".join(b.astype("<i8").tobytes() for blocks in batches for b in blocks)).hexdigest()


def batch(mat,ix):
    width = int(mat["length"][ix].max()+7)//8*8
    return torch.as_tensor(mat[mode][ix,:width],dtype=torch.long,device="cuda")


def forward(net,head,x):
    h = net.roberta(input_ids=x,attention_mask=x.ne(net.config.pad_token_id)).last_hidden_state
    return net.classifier(h),head(h[:,0])


@torch.inference_mode()
def predict(net,head,part,tag):
    matrix = test if part=="qe_test" else dict(np.load(work/(part+".npz")))
    n = len(matrix["length"])
    outputs = np.empty((n,3),dtype=np.float32)
    strategy = np.empty((n,9),dtype=np.float32)
    ids = np.argsort(matrix["length"],kind="stable")
    for j in range(0,n,80):
        ix = ids[j:j+80]
        x = batch(matrix,ix)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,s = forward(net,head,x)
        outputs[ix] = z.float().cpu().numpy()
        strategy[ix] = s.float().cpu().numpy()
    assert np.isfinite(outputs).all()
    items = dict(logits=outputs,row_id=np.arange(n))
    if tag.endswith("9"):
        assert np.isfinite(strategy).all()
        items["strategy"] = strategy
    np.savez_compressed(work/(tag+"_"+part+".npz"),**items)
    print(tag,part,len(outputs),"seconds since start",round(perf_counter()-start,2))


def run(tag):
    t = perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = AutoModelForSequenceClassification.from_pretrained(cache("roberta"),num_labels=3,
          use_safetensors=True,attn_implementation="sdpa",local_files_only=True).cuda()
    assert net.config.pad_token_id==1
    side = torch.nn.Linear(net.config.hidden_size,9).cuda()
    params = list(net.parameters())+list(side.parameters())
    init_hash = hashlib.sha256(net.classifier.out_proj.weight.detach().cpu().numpy().tobytes()).hexdigest()
    opt = torch.optim.AdamW(params,lr=1e-5,weight_decay=.01,fused=True)
    print(tag,init_hash,batch_hash,weight.tolist())
    history = []
    net.train()
    for e,blocks in enumerate(batches):
        totals = torch.zeros(3,device="cuda")
        for j,ix in enumerate(blocks,1):
            opt.zero_grad(set_to_none=True)
            x = batch(train,ix)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z,s = forward(net,side,x)
                main = F.cross_entropy(z,y[ix],weight=weight,reduction="none").mean()
                extra = F.cross_entropy(s,fine[ix]) if tag.endswith("9") else z.new_zeros(())
                loss = main + .5*extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            totals += torch.stack([main.detach()*len(ix),extra.detach()*len(ix),z.detach().argmax(1).eq(y[ix]).sum()])
            if j==1 or j%80==0:
                print(tag,e+1,j,round(loss.item(),5),round(perf_counter()-t,2),"s",torch.cuda.max_memory_allocated()//2**20,"MiB")
        loss,aux,acc = (totals/len(df)).tolist()
        row = dict(epoch=e+1,steps=len(blocks),classification=loss,auxiliary=aux,train_acc=acc,elapsed=perf_counter()-t)
        print(tag,row)
        history.append(row)
    net.eval()
    side.eval()
    predict(net,side,"qe_test",tag)
    if tag=="E9":
        net.save_pretrained(work/"E9",safe_serialization=True)
        save_file(side.state_dict(),work/"E9"/"strategy.safetensors")
    info = dict(name=tag,seed=seed,init_hash=init_hash,batch_hash=batch_hash,epochs=history,
                weights=weight.tolist(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,batch=bs,
                base=cfg["roberta"],lr=1e-5,aux_weight=.5 if tag.endswith("9") else 0.,
                training_and_evaluation_seconds=perf_counter()-t)
    (out/(tag+".json")).write_text(json.dumps(info,indent=2))
    if tag=="E9":
        for part in ["qnli_train","qnli_validation"]:
            predict(net,side,part,tag)
    print("finished",tag,round(perf_counter()-t,2),"s")


for name in sys.argv[1:]:
    assert name in models
    mode = name[0]
    run(name)
print("completed")
