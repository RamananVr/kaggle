# Inference with the public Gemma-2 9B 4-bit QLoRA classifier (pattern from the top public notebooks).
# Base: emiz6413/gemma-2 (4-bit). Adapter: ggjhkjgd/thgtrg78 checkpoint-5748. Offline, 2x T4, with A/B-swap TTA.
import subprocess, sys, glob, os, time
W = os.path.dirname([os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs if f.startswith("bitsandbytes-") and f.endswith(".whl")][0])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "peft", "accelerate", "-U", "--no-index", "--find-links", W], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", glob.glob(f"{W}/bitsandbytes-*.whl")[0]], check=True)

from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from transformers import Gemma2ForSequenceClassification, GemmaTokenizerFast
from transformers.data.data_collator import pad_without_fast_tokenizer_warning
from peft import PeftModel

assert torch.cuda.device_count() == 2, "needs 2x T4"
ALL = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs]
print("inputs:", sorted({os.path.dirname(p) for p in ALL if p.endswith("config.json")})[:30], flush=True)
def find(pred):
    hits = [p for p in ALL if pred(p)]
    assert hits, "not found"; return hits[0]
GEMMA = os.path.dirname(find(lambda p: p.endswith("/config.json") and "gemma" in p.lower() and "checkpoint" not in p and "adapter" not in p))
LORA = os.path.dirname(find(lambda p: p.endswith("checkpoint-5748/adapter_config.json")))
TEST = find(lambda p: p.endswith("/test.csv"))
MAX_LEN, BS = 2048, 8
print("gemma", GEMMA, "lora", LORA, flush=True)

test = pd.read_csv(TEST)
def process(t): return " ".join(eval(t, {"null": ""}))
for c in ("prompt", "response_a", "response_b"): test[c] = test[c].apply(process)

tok = GemmaTokenizerFast.from_pretrained(GEMMA); tok.add_eos_token = True; tok.padding_side = "right"
def tokenize(p, a, b):
    text = ["<prompt>: " + x + "\n\n<response_a>: " + y + "\n\n<response_b>: " + z for x, y, z in zip(p, a, b)]
    t = tok(text, max_length=MAX_LEN, truncation=True, padding=False)
    return t.input_ids, t.attention_mask
def frame(a, b):
    d = pd.DataFrame({"id": test.id}); d["input_ids"], d["attention_mask"] = tokenize(test.prompt, a, b)
    d["length"] = d.input_ids.apply(len); return d.sort_values("length", ascending=False)

models = []
for g in range(2):
    m = Gemma2ForSequenceClassification.from_pretrained(GEMMA, device_map=torch.device(f"cuda:{g}"), use_cache=False)
    models.append(PeftModel.from_pretrained(m, LORA).eval())

@torch.no_grad()
def infer(df, model, dev):
    out = []
    for s in range(0, len(df), BS):
        t = df.iloc[s:s+BS]
        x = pad_without_fast_tokenizer_warning(tok, {"input_ids": t.input_ids.tolist(), "attention_mask": t.attention_mask.tolist()},
                                               padding="longest", return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(**x.to(dev)).logits.float().softmax(-1).cpu().numpy())
    df = df.copy(); df[["a", "b", "t"]] = np.concatenate(out); return df

def run(d):
    with ThreadPoolExecutor(2) as ex:
        r = ex.map(infer, (d.iloc[0::2], d.iloc[1::2]), models, ("cuda:0", "cuda:1"))
    return pd.concat(list(r)).set_index("id").loc[test.id]

t0 = time.time()
p = run(frame(test.response_a, test.response_b)); print("pass1", time.time() - t0, flush=True)
q = run(frame(test.response_b, test.response_a)); print("pass2 (swapped)", time.time() - t0, flush=True)
sub = pd.DataFrame({"id": test.id.values,
                    "winner_model_a": 0.5 * p.a.values + 0.5 * q.b.values,
                    "winner_model_b": 0.5 * p.b.values + 0.5 * q.a.values,
                    "winner_tie": 0.5 * p.t.values + 0.5 * q.t.values})
sub.to_csv("/kaggle/working/submission.csv", index=False); print(sub.head())
