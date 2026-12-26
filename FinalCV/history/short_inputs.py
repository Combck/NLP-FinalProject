import hashlib
import numpy as np
from transformers import AutoTokenizer

from common import load
from settings import CK, OUT, QUEUE, SEED, WORK, write


def short(part,tk):
    df=load(part,supervision=False)
    q=df.text_a.tolist()
    a=df.text_b.tolist()
    raw=tk(a,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    stop=[r[min(79,len(r)-1)][1] for r in raw["offset_mapping"]]
    head=[s[:i] for s,i in zip(a,stop)]
    ids=tk(q,head,verbose=False)["input_ids"]
    lengths=np.array(list(map(len,ids)))
    mat=np.full((len(ids),lengths.max()),tk.pad_token_id,dtype=np.int32)
    for i,row in enumerate(ids):
        mat[i,:len(row)]=row
    ref=np.array([len(x)+min(len(y),80)+4 for x,y in zip(
        tk(q,add_special_tokens=False,verbose=False)["input_ids"],raw["input_ids"])])
    sig=hashlib.sha256()
    for x,y in zip(q,head):
        sig.update((x+"\0"+y+"\0").encode())
    np.savez(WORK/f"B3_{part}.npz",x=mat,length=lengths,ref=ref,stop=stop)
    write(OUT/f"B3_{part}.json",dict(sha=sig.hexdigest()))


if __name__=="__main__":
    tk=AutoTokenizer.from_pretrained(WORK/"B3",local_files_only=True,use_fast=True)
    for folder in [CK,QUEUE]:
        folder.mkdir(exist_ok=True)
    for part in ["qe_train","qe_test"]:
        short(part,tk)
    shared=dict(b="B3",seed=SEED,micro=16,gc=False)
    write(QUEUE/"full_B3.json",dict(kind="full",a=4,lr="base",fold=-1,epochs=10,**shared))
    write(QUEUE/"test_B3.json",dict(kind="test",**shared))
