import hashlib

import numpy as np
from safetensors.torch import save_file
from sklearn.metrics import precision_recall_fscore_support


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
