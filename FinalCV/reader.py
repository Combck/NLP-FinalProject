import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model

from network import Classifier, pack


def pieces(data,ids,capacity):
    if "offsets" not in data:
        for j in range(0,len(ids),capacity):
            yield ids[j:j+capacity]
        return
    offsets=data["offsets"]
    start=count=0
    for j,i in enumerate(ids):
        n=offsets[i+1]-offsets[i]
        if count and count+n>capacity:
            yield ids[start:j]
            count=0
            start=j
        count+=n
    if count:
        yield ids[start:]


class Reader(Classifier):
    def __init__(self,win):
        super().__init__("B3")
        self.win=win
        if win==3:
            self.attention=nn.Linear(self.hidden,1,bias=False)
            nn.init.zeros_(self.attention.weight)

    def encode(self,x):
        return self.encoder(input_ids=x,attention_mask=x.ne(self.pad)).last_hidden_state[:,0].contiguous()

    def forward(self,data,idx,capacity):
        if "offsets" in data:
            off=data["offsets"]
            sizes=(off[idx+1]-off[idx]).tolist()
            ix=np.concatenate([np.arange(off[i],off[i+1]) for i in idx])
            x=pack(data,ix)
            if len(ix)>capacity and self.training:
                h=torch.cat([checkpoint(self.encode,z,use_reentrant=False) for z in x.split(capacity)])
            else:
                h=torch.cat([self.encode(z) for z in x.split(capacity)])
            blocks=h.split(sizes)
            if self.win==3:
                weights=self.attention(h).float().split(sizes)
                h=torch.stack([(u*a.softmax(0)).sum(0) for u,a in zip(blocks,weights)])
            else:
                h=torch.stack([u.amax(0) for u in blocks])
        else:
            h=self.encode(pack(data,idx))
        return self.clarity(h[:,None]).float(),self.strategy(h).float()

    def configure(self,method,transfer):
        if transfer:
            self.strategy.requires_grad_(False)
            if self.win==3:
                self.attention.requires_grad_(False)
            method="F2" if transfer=="half" else "F0"
        n={"F1":6,"F2":12,"F3":18,"F4":24}.get(method,0)
        if n:
            self.encoder.embeddings.requires_grad_(False)
            self.encoder.encoder.layer[:n].requires_grad_(False)
        if method=="F6":
            opt=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",target_modules=["query","value"])
            self.encoder=get_peft_model(self.encoder,opt)
            assert sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)==24*2*2*1024*16
        groups={}
        for name,p in self.named_parameters():
            if not p.requires_grad:
                continue
            lr=1e-5
            if method in ("F5","F5H") and name.startswith("encoder."):
                layer=int(name.split(".")[3])+1 if name.startswith("encoder.encoder.layer.") else 0
                lr*=.9**(24-layer)
            if method=="F5H" and not name.startswith("encoder."):
                lr=5e-5
            if method=="F6":
                lr=1e-4 if name.startswith("encoder.") else 5e-5
            groups.setdefault(lr,[]).append(p)
        return [dict(params=ps,lr=lr,peak=lr) for lr,ps in groups.items()]


def consistency(z,s):
    p=z.log_softmax(1)
    q=torch.stack([s[:,0],s[:,1:6].logsumexp(1),s[:,6:].logsumexp(1)],1).log_softmax(1)
    m=torch.logaddexp(p,q)-np.log(2.)
    return .5*((p.exp()*(p-m)).sum()+(q.exp()*(q-m)).sum())


def ranking(net,data,ij,capacity):
    z,_=net(data,ij,capacity)
    margin=z[:,2]-z[:,:2].logsumexp(1)
    return F.relu(1.-margin[0]+margin[1])


def clip(params,component):
    if not component:
        return torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    gradients=[p.grad for p in params if p.grad is not None]
    lengths=torch.stack(torch._foreach_norm(gradients,2))
    assert torch.isfinite(lengths).all()
    factors=(.1/(lengths+1e-6)).clamp(max=1.)
    torch._foreach_mul_(gradients,list(factors.unbind()))
    return torch.linalg.vector_norm(lengths)
