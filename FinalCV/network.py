import random

import numpy as np
import torch
from torch import nn
from transformers import AutoModel
from transformers.models.roberta.modeling_roberta import RobertaClassificationHead
from safetensors.torch import load_file

from settings import WORK, OUT, CK, SEED, read


def reseed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


class Classifier(nn.Module):
    def __init__(self,b):
        super().__init__()
        extra={"add_pooling_layer":False,"attn_implementation":"sdpa"} if b in ("B1","B3") else {}
        self.encoder,loading=AutoModel.from_pretrained(WORK/b,use_safetensors=True,local_files_only=True,
                                                        output_loading_info=True,**extra)
        assert not loading["missing_keys"] and not loading["mismatched_keys"],loading
        c=self.encoder.config
        c.classifier_dropout=.1
        c.num_labels=3
        self.pad=c.pad_token_id
        self.hidden=c.hidden_size
        self.unused=loading["unexpected_keys"]
        torch.manual_seed(SEED)
        self.clarity=RobertaClassificationHead(c)
        self.clarity.apply(self.encoder._init_weights)
        self.strategy=nn.Linear(c.hidden_size,9)

    def forward(self,x):
        h=self.encoder(input_ids=x,attention_mask=x.ne(self.pad)).last_hidden_state
        return self.clarity(h),self.strategy(h[:,0])

    def parameters_info(self):
        return {name:sum(p.numel() for p in obj.parameters()) for name,obj in
                [("encoder",self.encoder),("clarity",self.clarity),("strategy",self.strategy),("total",self)]}


def load_final(b):
    net=Classifier(b)
    net.load_state_dict(load_file(CK/("full_"+b)/"final.safetensors"))
    return net


def pack(matrix,indices,device="cuda"):
    width=(int(matrix["length"][indices].max())+7)//8*8
    return torch.as_tensor(matrix["x"][indices,:width],device=device,dtype=torch.long)


def order(ids,lengths,rng,batch=16):
    order=rng.permutation(ids)
    blocks=[]
    for i in range(0,len(order),batch*10):
        part=order[i:i+batch*10]
        part=part[np.argsort(lengths[part],kind="stable")]
        blocks.extend(part[j:j+batch] for j in range(0,len(part),batch))
    rng.shuffle(blocks)
    assert np.array_equal(np.sort(np.concatenate(blocks)),np.sort(ids))
    return blocks


if __name__=="__main__":
    import sys
    from settings import write
    b=sys.argv[1]
    reseed()
    model=Classifier(b)
    c=model.encoder.config
    print("unexpected_pretraining_keys",model.unused)
    assert all(p.requires_grad for p in model.parameters())
    assert c.hidden_size==read(OUT/(b+"_origin.json"))["hidden"]
    sample=dict(np.load(WORK/(b+"_qe_train.npz")))
    assert sample["x"].max()<c.vocab_size
    print(model.parameters_info())
    write(OUT/(b+"_ready.json"),dict(**model.parameters_info(),hidden=c.hidden_size,layers=c.num_hidden_layers,
                                     vocab=c.vocab_size,pad=c.pad_token_id,head=type(model.clarity).__name__,unused=model.unused))
