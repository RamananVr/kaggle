# Offline ensemble: Qwen3-8B + Llama-3.1-8B-Instruct, each with a LoRA adapter trained on Azure.
# One pass per model (no A/B-swap TTA) to stay inside Kaggle's 9h limit; probabilities averaged.
import os, json, time, gc
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt   # Kaggle's torchao 0.10 breaks peft; unused here
_iu.is_torchao_available = _lt.is_torchao_available = lambda: False

t0 = time.time()
ALL = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs]
print("inputs:", sorted({os.path.dirname(p) for p in ALL if p.endswith("config.json")}), flush=True)
def dir_of(pred): return os.path.dirname([p for p in ALL if pred(p)][0])
D = dir_of(lambda p: p.endswith("/test.csv"))
MODELS = [  # (name, base dir, adapter dir, weight)
    ("qwen3", dir_of(lambda p: p.endswith("/config.json") and "qwen-3" in p.lower()),
              dir_of(lambda p: p.endswith("/adapter_config.json") and "qwen3" in p.lower()), 0.55),
    ("llama", dir_of(lambda p: p.endswith("/config.json") and "llama31-8b-instruct" in p.lower()),
              dir_of(lambda p: p.endswith("/adapter_config.json") and "llama" in p.lower()), 0.45),
]
for m in MODELS: print(m, flush=True)

test = pd.read_csv(f"{D}/test.csv")
def join(s):
    try: return "\n".join(x if x else "" for x in json.loads(s))
    except Exception: return str(s)
for c in ("prompt", "response_a", "response_b"): test[c] = test[c].map(join)

def predict(base, adapter):
    info = json.load(open(f"{adapter}/info.json")); MAX_LEN, P_MAX = info["max_len"], info["p_max"]
    tok = AutoTokenizer.from_pretrained(adapter)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    enc = lambda t: tok(list(t), add_special_tokens=False)["input_ids"]
    P, A, B = enc(test.prompt), enc(test.response_a), enc(test.response_b)
    hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
    def build(p, a, b):
        p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
        return hp + p + ha + a[:room] + hb + b[:room]
    seqs = [build(P[i], A[i], B[i]) for i in range(len(test))]
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=3, dtype=torch.float16, device_map="auto")
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    dev = next(model.parameters()).device
    order = np.argsort([len(s) for s in seqs]); out = np.zeros((len(seqs), 3), np.float32); BS = 4
    with torch.no_grad():
        for k in range(0, len(order), BS):
            ids = order[k:k+BS]; L = max(len(seqs[i]) for i in ids)
            x = torch.full((len(ids), L), tok.pad_token_id); m = torch.zeros_like(x)
            for j, i in enumerate(ids): x[j, :len(seqs[i])] = torch.tensor(seqs[i]); m[j, :len(seqs[i])] = 1
            out[ids] = torch.softmax(model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float(), -1).cpu().numpy()
    del model; gc.collect(); torch.cuda.empty_cache()
    out = np.nan_to_num(out, nan=1/3); return out / out.sum(1, keepdims=True)

final = 0
for name, base, adapter, w in MODELS:
    final = final + w * predict(base, adapter); print(name, "done", f"{(time.time()-t0)/60:.1f}m", flush=True)
pd.DataFrame({"id": test.id, "winner_model_a": final[:, 0], "winner_model_b": final[:, 1], "winner_tie": final[:, 2]}).to_csv(
    "/kaggle/working/submission.csv", index=False)
print(pd.read_csv("/kaggle/working/submission.csv").head(), f"\ntotal {(time.time()-t0)/60:.1f}m")
