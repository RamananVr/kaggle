# Offline inference for llm-classification-finetuning using the merged model from lmsys-qwen-lora-train.
import os, glob, json, threading
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MAX_LEN, P_MAX, BS = 1024, 256, 8
MDIR = os.path.dirname([p for p in glob.glob("/kaggle/input/**/model/config.json", recursive=True)][0])
D = os.path.dirname(glob.glob("/kaggle/input/**/test.csv", recursive=True)[0])
print("model", MDIR, "data", D)
test = pd.read_csv(f"{D}/test.csv")
def join(s):
    try: return "\n".join(x if x else "" for x in json.loads(s))
    except Exception: return str(s)
for c in ("prompt", "response_a", "response_b"): test[c] = test[c].map(join)

tok = AutoTokenizer.from_pretrained(MDIR)
def enc(texts): return tok(list(texts), add_special_tokens=False)["input_ids"]
P, A, B = enc(test.prompt), enc(test.response_a), enc(test.response_b)
hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
def build(p, a, b):
    p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
    return hp + p + ha + a[:room] + hb + b[:room]

# two passes: original and A/B swapped (test-time augmentation)
seqs = [build(P[i], A[i], B[i]) for i in range(len(test))] + [build(P[i], B[i], A[i]) for i in range(len(test))]
order = np.argsort([len(s) for s in seqs])            # length-sorted batches = less padding
out = np.zeros((len(seqs), 3), dtype=np.float32)

def worker(dev, chunk):
    model = AutoModelForSequenceClassification.from_pretrained(MDIR, torch_dtype=torch.float16).to(dev).eval()
    model.config.pad_token_id = tok.pad_token_id
    with torch.no_grad():
        for k in range(0, len(chunk), BS):
            ids = chunk[k:k+BS]; L = max(len(seqs[i]) for i in ids)
            x = torch.full((len(ids), L), tok.pad_token_id); m = torch.zeros_like(x)
            for j, i in enumerate(ids): x[j, :len(seqs[i])] = torch.tensor(seqs[i]); m[j, :len(seqs[i])] = 1
            logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float()
            out[ids] = torch.softmax(logits, -1).cpu().numpy()

ngpu = max(torch.cuda.device_count(), 1)
chunks = [order[g::ngpu] for g in range(ngpu)]
ts = [threading.Thread(target=worker, args=(f"cuda:{g}", chunks[g])) for g in range(ngpu)]
[t.start() for t in ts]; [t.join() for t in ts]

n = len(test); o, s = out[:n], out[n:]
pa = (o[:, 0] + s[:, 1]) / 2; pb = (o[:, 1] + s[:, 0]) / 2; pt = (o[:, 2] + s[:, 2]) / 2
pd.DataFrame({"id": test.id, "winner_model_a": pa, "winner_model_b": pb, "winner_tie": pt}).to_csv(
    "/kaggle/working/submission.csv", index=False)
print(pd.read_csv("/kaggle/working/submission.csv").head())
