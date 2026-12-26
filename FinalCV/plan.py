from settings import ROOT, WORK as CACHE, OUT as PRIOR, SEED, SIZES, checksum, read, write, repeats

BASE=ROOT/"FineTune"
FOLDS=PRIOR/"folds.csv"
WORK=BASE/"work"
LOG=BASE/"logs"
OUT=BASE/"results"
CK=BASE/"checkpoints"
QUEUE=BASE/"queue"
FIG=BASE/"figures"
STRATEGIES=["F0","F1","F2","F3","F4","F5","F5H","F6","G"]
VARIANTS=["W1","W2","W3","P10","P25","P50","CE","JS"]
TRANSFER=["qe","half","base"]


def config(method="F0",window=0,beta=0.,weighted=True,js=0.):
    return dict(method=method,window=window,beta=beta,weighted=weighted,js=js)


def component(method,key):
    if key.startswith("W"):
        return config(method,window=int(key[-1]))
    if key.startswith("P"):
        return config(method,beta=int(key[1:])/100)
    if key=="CE":
        return config(method,weighted=False)
    assert key=="JS"
    return config(method,js=.25)


def folds_for(key,fold):
    return OUT/f"{key}_f{fold}"


def source(window,part):
    if part.startswith("qnli"):
        return WORK/f"B3_{part}.npz"
    if not window:
        return WORK/f"B3_L_{part}.npz"
    return WORK/f"W{min(window,2)}_{part}.npz"


def info(path):
    item=read(OUT/(path.stem+".json"))
    assert checksum(path)==item["sha256"]
    return item


def completed(tag):
    return (OUT/tag/"done.json").exists()


def qname(arm,n,k):
    return f"QNLI_{arm}_{n}_{k}"
