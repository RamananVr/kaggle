# Offline inference: Qwen3-8B (Kaggle Models) + LoRA adapter trained on Azure (private dataset), with A/B-swap TTA.
# The 7B model in fp16 (~15 GB) does not fit one T4, so it is split across both T4s.
import os, glob, json, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
# Kaggle ships torchao 0.10, which peft rejects with an ImportError; we don't use torchao, so report it as absent.
import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
_iu.is_torchao_available = _lt.is_torchao_available = lambda: False

t0 = time.time()
ALL = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs]
print("inputs:", sorted({os.path.dirname(p) for p in ALL if p.endswith("config.json")}), flush=True)
BASE = os.path.dirname([p for p in ALL if p.endswith("/config.json") and "qwen-3" in p.lower() and "adapter" not in p][0])
ADAPTER = os.path.dirname([p for p in ALL if p.endswith("/adapter_config.json")][0])
D = os.path.dirname([p for p in ALL if p.endswith("/test.csv")][0])
info = json.load(open(f"{ADAPTER}/info.json")); MAX_LEN, P_MAX = info["max_len"], info["p_max"]
print("base", BASE, "adapter", ADAPTER, "val", info["val_logloss"], flush=True)

test = pd.read_csv(f"{D}/test.csv")
def join(s):
    try: return "\n".join(x if x else "" for x in json.loads(s))
    except Exception: return str(s)
for c in ("prompt", "response_a", "response_b"): test[c] = test[c].map(join)

tok = AutoTokenizer.from_pretrained(ADAPTER)
def enc(texts): return tok(list(texts), add_special_tokens=False)["input_ids"]
P, A, B = enc(test.prompt), enc(test.response_a), enc(test.response_b)
hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
def build(p, a, b):
    p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
    return hp + p + ha + a[:room] + hb + b[:room]
n = len(test)
seqs = [build(P[i], A[i], B[i]) for i in range(n)] + [build(P[i], B[i], A[i]) for i in range(n)]

model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, dtype=torch.float16, device_map="auto")
model.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

order = np.argsort([len(s) for s in seqs]); out = np.zeros((len(seqs), 3), np.float32); BS = 4
dev = next(model.parameters()).device
with torch.no_grad():
    for k in range(0, len(order), BS):
        ids = order[k:k+BS]; L = max(len(seqs[i]) for i in ids)
        x = torch.full((len(ids), L), tok.pad_token_id); m = torch.zeros_like(x)
        for j, i in enumerate(ids): x[j, :len(seqs[i])] = torch.tensor(seqs[i]); m[j, :len(seqs[i])] = 1
        out[ids] = torch.softmax(model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float(), -1).cpu().numpy()
        if k % 2000 == 0: print(k, f"{(time.time()-t0)/60:.1f}m", flush=True)

out = np.nan_to_num(out, nan=1/3)   # guard against fp16 overflow
out = out / out.sum(1, keepdims=True)
o, s_ = out[:n], out[n:]          # second half has A/B swapped
pa, pb, pt = (o[:, 0] + s_[:, 1]) / 2, (o[:, 1] + s_[:, 0]) / 2, (o[:, 2] + s_[:, 2]) / 2
pd.DataFrame({"id": test.id, "winner_model_a": pa, "winner_model_b": pb, "winner_tie": pt}).to_csv(
    "/kaggle/working/submission.csv", index=False)
print(pd.read_csv("/kaggle/working/submission.csv").head(), f"\ntotal {(time.time()-t0)/60:.1f}m")
