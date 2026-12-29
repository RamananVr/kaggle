# Offline ensemble: Qwen3-8B + our Azure LoRA adapter (public LB 0.90190) and Gemma-2 9B 4-bit + public adapter (0.91063).
# One pass per model to stay inside Kaggle's 9h limit; probabilities averaged 0.55 / 0.45.
import os, sys, json, time, gc, subprocess
ALL = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs]
whl = [p for p in ALL if os.path.basename(p).startswith("bitsandbytes-") and p.endswith(".whl")]
whl = sorted(whl)[-1]; print("installing", whl, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", whl], check=True)

import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt   # Kaggle's torchao 0.10 breaks peft; unused here
_iu.is_torchao_available = _lt.is_torchao_available = lambda: False

t0 = time.time()
def dir_of(pred):
    hits = [p for p in ALL if pred(p)]; assert hits, "input not found"; return os.path.dirname(hits[0])
D = dir_of(lambda p: p.endswith("/test.csv"))
QWEN = dir_of(lambda p: p.endswith("/config.json") and "qwen-3" in p.lower())
QWEN_AD = dir_of(lambda p: p.endswith("/adapter_config.json") and "qwen3" in p.lower())
GEMMA = dir_of(lambda p: p.endswith("/config.json") and "gemma-2-9b-it-4bit" in p.lower())
GEMMA_AD = dir_of(lambda p: p.endswith("checkpoint-5748/adapter_config.json"))
print("qwen", QWEN, QWEN_AD, "\ngemma", GEMMA, GEMMA_AD, flush=True)

test = pd.read_csv(f"{D}/test.csv")
def raw(s):
    try: return [x if x else "" for x in json.loads(s)]
    except Exception: return [str(s)]

def run(model, tok, seqs, tag, deadline=None):
    dev = next(model.parameters()).device; ti = time.time()
    order = np.argsort([len(s) for s in seqs]); out = np.zeros((len(seqs), 3), np.float32); BS = 4
    with torch.no_grad():
        for k in range(0, len(order), BS):
            ids = order[k:k+BS]; L = max(len(seqs[i]) for i in ids)
            x = torch.full((len(ids), L), tok.pad_token_id); m = torch.zeros_like(x)
            for j, i in enumerate(ids): x[j, :len(seqs[i])] = torch.tensor(seqs[i]); m[j, :len(seqs[i])] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
            out[ids] = torch.softmax(lg.float(), -1).cpu().numpy()
            if deadline and time.time() > deadline:
                out[order[k+BS:]] = np.nan; print(tag, f"hit time cap after {k+BS} of {len(seqs)} rows", flush=True); break
    print(tag, "inferred", len(seqs), f"rows in {(time.time()-ti)/60:.1f}m", flush=True)
    return out   # rows not reached (time cap) stay NaN

def check_on_gpu(model, tag, tl):
    places = set(map(str, getattr(model, "hf_device_map", {"": "cuda"}).values()))
    print(tag, f"loaded in {(time.time()-tl)/60:.1f}m on", places, flush=True)
    assert not places & {"cpu", "disk"}, "model spilled off the GPUs"

# --- Qwen3-8B (same input format as its training) ---
info = json.load(open(f"{QWEN_AD}/info.json")); MAX_LEN, P_MAX = info["max_len"], info["p_max"]
tok = AutoTokenizer.from_pretrained(QWEN_AD)
if tok.pad_token is None: tok.pad_token = tok.eos_token
enc = lambda t: tok(list(t), add_special_tokens=False)["input_ids"]
P = enc(["\n".join(raw(s)) for s in test.prompt]); A = enc(["\n".join(raw(s)) for s in test.response_a]); B = enc(["\n".join(raw(s)) for s in test.response_b])
hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
def build(p, a, b):
    p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
    return hp + p + ha + a[:room] + hb + b[:room]
tl = time.time()
model = AutoModelForSequenceClassification.from_pretrained(QWEN, num_labels=3, dtype=torch.float16, device_map="auto",
                                                           max_memory={0: "14GiB", 1: "14GiB"})
check_on_gpu(model, "qwen3", tl)
model.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(model, QWEN_AD).merge_and_unload().eval()
p_qwen = run(model, tok, [build(P[i], A[i], B[i]) for i in range(len(test))], "qwen3")
p_qwen = np.nan_to_num(p_qwen, nan=1/3); p_qwen /= p_qwen.sum(1, keepdims=True)
del model; gc.collect(); torch.cuda.empty_cache()

# --- Gemma-2 9B 4-bit (input format of the public notebook it was trained with) ---
gtok = AutoTokenizer.from_pretrained(GEMMA); gtok.add_eos_token = True; gtok.padding_side = "right"
text = ["<prompt>: " + " ".join(raw(p)) + "\n\n<response_a>: " + " ".join(raw(a)) + "\n\n<response_b>: " + " ".join(raw(b))
        for p, a, b in zip(test.prompt, test.response_a, test.response_b)]
gseqs = gtok(text, max_length=1278, truncation=True)["input_ids"]
gseqs = [q if q[-1] == gtok.eos_token_id else q + [gtok.eos_token_id] for q in gseqs]
gseqs = [q if q[0] == gtok.bos_token_id else [gtok.bos_token_id] + q for q in gseqs]   # Gemma needs BOS first (q already ends with EOS, max 1279 tokens)
print("gemma ends with eos:", all(q[-1] == gtok.eos_token_id for q in gseqs), "bos first:", gseqs[0][0] == gtok.bos_token_id, flush=True)  # transformers ignores add_eos_token
tl = time.time()
gmodel = AutoModelForSequenceClassification.from_pretrained(GEMMA, num_labels=3, device_map="auto",
                                                            max_memory={0: "14GiB", 1: "14GiB"}, use_cache=False)
check_on_gpu(gmodel, "gemma2", tl)
gmodel = PeftModel.from_pretrained(gmodel, GEMMA_AD).eval()
p_gemma = run(gmodel, gtok, gseqs, "gemma2", deadline=t0 + 8.25 * 3600)   # stay well inside Kaggle's 9h limit

print("qwen3 probs:\n", np.round(p_qwen[:5], 3), "\ngemma2 probs:\n", np.round(p_gemma[:5], 3), flush=True)
done = ~np.isnan(p_gemma).any(1)
print("gemma covered", int(done.sum()), "of", len(done), "rows; Qwen3 alone used for the rest", flush=True)
final = p_qwen.copy(); final[done] = 0.55 * p_qwen[done] + 0.45 * p_gemma[done]
pd.DataFrame({"id": test.id, "winner_model_a": final[:, 0], "winner_model_b": final[:, 1], "winner_tie": final[:, 2]}).to_csv(
    "/kaggle/working/submission.csv", index=False)
print(pd.read_csv("/kaggle/working/submission.csv").head(), f"\ntotal {(time.time()-t0)/60:.1f}m")
