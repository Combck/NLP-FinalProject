import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "FinalCV"
WORK = ROOT/"work"
OUT = ROOT/"results"
LOG = ROOT/"logs"
CK = ROOT/"checkpoints"
QUEUE = ROOT/"queue"
SEED = 114514
MODELS = {
    "B1": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    "B2": ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"),
    "B3": ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59"),
    "B4": ("microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f")
}
WEIGHTS = [0., .1, .25, .5, 1.]
RATES = {"base":1e-5, "low":5e-6, "high":2e-5}
SIZES = (1000,10474,31422,104743)
ORDER = ("B4","B3","B2","B1")


def location(b):
    name,sha = MODELS[b]
    return ROOT/"cache"/("models--"+name.replace("/","--"))/"snapshots"/sha


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(8<<20),b""):
            h.update(buf)
    return h.hexdigest()


def completed(name):
    return (OUT/name/"done.json").exists()


def cvname(b,a,lr,fold):
    return f"{b}_A{a}_{lr}_F{fold}"


def tname(n,k):
    return f"QNLI_{n}_{k}"


def repeats(n):
    return [-1] if n==SIZES[-1] else list(range(10))
