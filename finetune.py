import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from corpus import adapt, cached, cfg, load_qe


def batches(tokens, order):
    for i in range(0, len(order), cfg["batch"]):
        idx = order[i:i+cfg["batch"]]
        width = (max(len(tokens[j]) for j in idx) + 7) // 8 * 8
        ids = np.full((len(idx), width), pad, dtype=np.int64)
        for k, j in enumerate(idx):
            ids[k, :len(tokens[j])] = tokens[j]
        x = torch.as_tensor(ids, device="cuda")
        yield idx, x, x.ne(pad).long()


def encode(frame):
    a, b = frame.text_a.tolist(), frame.text_b.tolist()
    lengths = [len(t) for t in tokenizer(a, b, verbose=False)["input_ids"]]
    tokens = tokenizer(a, b, truncation="only_second", max_length=cfg["max_length"])["input_ids"]
    return tokens, np.array(lengths)


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
start = perf_counter()
seed = cfg["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(4)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
ds = load_qe()
train, test = (adapt(ds[s], "qe") for s in ("train", "test"))
base = cached("roberta")
tokenizer = AutoTokenizer.from_pretrained(base)
pad = tokenizer.pad_token_id
train_ids, train_len = encode(train)
test_ids, test_len = encode(test)
model = AutoModelForSequenceClassification.from_pretrained(
    base, num_labels=3, use_safetensors=True, attn_implementation="sdpa").cuda()
optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True)
labels = torch.as_tensor(train.label.to_numpy(copy=True), device="cuda")
history = []
print(datetime.now(), torch.__version__, torch.cuda.get_device_name(), base)
print("tokens > 512", (train_len > 512).sum(), (test_len > 512).sum())
effective = cfg["batch"] * cfg["accumulate"]
order = np.argsort(train_len.clip(max=cfg["max_length"]), kind="stable")
model.train()
for epoch in range(cfg["epochs"]):
    t = perf_counter()
    total = torch.zeros((), device="cuda")
    # 长度接近的问答放入同一批次，每轮打乱分组及组内顺序。
    blocks = [order[i:i+effective*4] for i in range(0, len(order), effective*4)]
    random.shuffle(blocks)
    updates = 0
    for block in blocks:
        block = np.random.permutation(block)
        for i in range(0, len(block), effective):
            group = block[i:i+effective]
            optim.zero_grad(set_to_none=True)
            for idx, ids, mask in batches(train_ids, group):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels[idx]).loss
                (loss * (len(idx) / len(group))).backward()
                total += loss.detach() * len(idx)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            updates += 1
            if updates % 50 == 0:
                print(epoch + 1, updates, round(perf_counter() - t, 1), "s",
                      round(torch.cuda.max_memory_allocated()/2**20), "MiB")
    record = dict(epoch=epoch+1, updates=updates, loss=total.item()/len(train),
                  seconds=perf_counter()-t)
    history.append(record)
    print(record)

model.eval()
probs = np.empty((len(test), 3))
with torch.inference_mode():
    for idx, ids, mask in batches(test_ids, np.argsort(test_len)):
        logits = model(input_ids=ids, attention_mask=mask).logits
        probs[idx] = torch.softmax(logits, dim=1).cpu().numpy()
np.savez(out/"roberta.npz", prob=probs, train_len=train_len, test_len=test_len)
log = dict(history=history, seconds=perf_counter()-start, gpu=torch.cuda.get_device_name(),
           torch=torch.__version__, model=base, config=cfg)
(out/"training.json").write_text(json.dumps(log, indent=2), encoding="utf8")
print("Finished", log["seconds"])
