import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from common import cache, load, work, seed

torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
rt = AutoTokenizer.from_pretrained(cache("roberta"),local_files_only=True)
mt = AutoTokenizer.from_pretrained(cache("minilm"),local_files_only=True)
encoder = AutoModel.from_pretrained(cache("minilm"),use_safetensors=True,local_files_only=True).eval().cuda()
print(torch.cuda.get_device_name(),cache("minilm"),cache("roberta"))


@torch.inference_mode()
def embed(strings):
    vectors = []
    for start in range(0,len(strings),128):
        z = mt(strings[start:start+128],truncation=True,padding=True,max_length=256,return_tensors="pt").to("cuda")
        h = encoder(**z).last_hidden_state
        mask = z.attention_mask.unsqueeze(2)
        pooled = (h*mask).sum(1)/mask.sum(1)
        vectors.append(torch.nn.functional.normalize(pooled,dim=1).cpu().numpy())
    return np.vstack(vectors)


def prepare(part):
    t = perf_counter()
    df = load(part,supervision=False)
    q,a = [rt(seq.tolist(),add_special_tokens=False,verbose=False)["input_ids"] for seq in (df.text_a,df.text_b)]
    focus = np.full(len(df),16,dtype=int)
    rows,starts,strings = [],[],[]
    for i,ans in enumerate(a):
        if len(ans)<=80:
            continue
        offsets = list(range(16,len(ans)-63,24))
        if offsets[-1]!=len(ans)-64:
            offsets.append(len(ans)-64)
        for j in offsets:
            rows.append(i)
            starts.append(j)
            strings.append(rt.decode(ans[j:j+64],clean_up_tokenization_spaces=False).strip())
    ids,rev = np.unique(rows,return_inverse=True)
    refs = embed(df.text_a.iloc[ids].tolist())
    vec = embed(strings)
    similarities = np.einsum("ij,ij->i",refs[rev],vec)
    assert np.isfinite(similarities).all()
    candidates = pd.DataFrame(dict(row_id=rows,offset=starts,cosine=similarities))
    best = candidates.loc[candidates.groupby("row_id").cosine.idxmax()]
    focus[best.row_id.values] = best.offset
    candidates.to_csv(work/(part+"_windows.csv"),index=False)
    lengths = np.array([len(x)+min(len(y),80)+4 for x,y in zip(q,a)])
    assert max(lengths)<=512
    packed = dict(length=lengths,offset=focus,answer_length=np.array(list(map(len,a))))
    for mode in ["E","L"] if part.startswith("qe_") else ["E"]:
        data = np.full((len(df),max(lengths)),rt.pad_token_id,dtype=np.int32)
        for i,(qq,aa) in enumerate(zip(q,a)):
            j = focus[i] if mode=="E" else 16
            # 使用同一套输入格式，保留开头的应答词，窗口只改变后面至多 64 个 token。
            ids = rt.build_inputs_with_special_tokens(qq,aa[:16]+aa[j:j+64])
            assert len(ids)==lengths[i]
            data[i,:len(ids)] = ids
        packed[mode] = data
    if "L" in packed:
        assert np.array_equal(packed["E"][focus==16],packed["L"][focus==16])
    np.savez_compressed(work/(part+".npz"),**packed)
    print(part,len(df),"long",len(best),"changed",int((focus!=16).sum()),"max",max(lengths),
          "seconds",round(perf_counter()-t,3))


for name in sys.argv[1:]:
    prepare(name)
print("completed")
