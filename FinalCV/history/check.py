import numpy as np
from common import load, work
from settings import WORK
from train import metrics


y=load("qe_test").label.to_numpy()
predictions={
    "L9":np.load(work/"L9_qe_test.npz")["logits"],
    "MN":np.load(work/"MN/test.npz")["selected"][:,:3],
    "B3":np.load(WORK/"test_B3.npy")[:,:3]
}
for name,logits in predictions.items():
    print(name,metrics(y,logits.argmax(1)))
