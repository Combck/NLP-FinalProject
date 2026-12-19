import json
from pathlib import Path

out=Path("results")


def read(name):
    return json.loads((out/name).read_text(encoding="utf8"))


cpu=read("baselines.json")
gpu=read("training.json")
verify=read("verification.json")
assert gpu["config"]==cpu["config"]
assert verify["changed"]==0
result=dict(seed=cpu["config"]["seed"],packages=cpu["packages"],python=cpu["python"],
            gpu=gpu["gpu"],torch_gpu=gpu["torch"],epochs=gpu["history"],
            training_seconds=gpu["seconds"],
            timings={k:v for k,v in cpu.items() if isinstance(v,dict) and "seconds" in v},
            reproduction={k:v for k,v in verify.items() if k!="hashes"})
(out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
