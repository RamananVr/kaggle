# Fine-tune Qwen2.5-1.5B-Instruct (LoRA) as a 3-way preference classifier, then merge and save.
# Runs on Kaggle GPU (T4); base model attached from Kaggle Models (no internet needed). Output: /kaggle/working/model (merged fp16 model + tokenizer).
import subprocess, sys
import os, glob, json, time, math, random
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
MODEL = os.path.dirname([p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "1.5b" in p.lower()][0])
print("base model", MODEL)

DEBUG = True                     # True = quick smoke test
MAX_LEN, P_MAX = 1024, 256
BS, ACCUM, LR = 2, 8, 1e-4
BUDGET_S = 600 if DEBUG else 9.5 * 3600   # stop training after this many seconds
T0 = time.time(); torch.manual_seed(0); random.seed(0)

D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
df = pd.read_csv(f"{D}/train.csv")
if DEBUG: df = df.sample(600, random_state=0)
def join(s):
    try: return "\n".join(x if x else "" for x in json.loads(s))
    except Exception: return str(s)
for c in ("prompt", "response_a", "response_b"): df[c] = df[c].map(join)
df["label"] = np.select([df.winner_model_a == 1, df.winner_model_b == 1], [0, 1], 2)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"

def enc(texts): return tok(list(texts), add_special_tokens=False)["input_ids"]
P, A, B = enc(df.prompt), enc(df.response_a), enc(df.response_b)
hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
def build(p, a, b):
    p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
    return hp + p + ha + a[:room] + hb + b[:room]
y = df.label.values
idx = np.random.RandomState(0).permutation(len(df))
nval = 50 if DEBUG else 2000
va, tr = idx[:nval], idx[nval:]

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, torch_dtype=torch.float16).cuda()
model.config.pad_token_id = tok.pad_token_id
model.gradient_checkpointing_enable(); model.config.use_cache = False
model.enable_input_require_grads()
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                 target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
model = get_peft_model(model, cfg)
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()      # fp32 trainable params for GradScaler
model.print_trainable_parameters()

def collate(ids_list):
    L = max(map(len, ids_list))
    x = torch.full((len(ids_list), L), tok.pad_token_id); m = torch.zeros_like(x)
    for i, s in enumerate(ids_list): x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return x.cuda(), m.cuda()

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler()
model.train(); order = np.random.permutation(tr); step = 0; t_train = time.time(); run = 0.0
for k in range(0, len(order), BS):
    frac = (time.time() - t_train) / BUDGET_S
    if frac >= 1: print("time budget reached at sample", k); break
    lr = LR * min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(frac, 1)))
    for g in opt.param_groups: g["lr"] = lr
    batch, labels = [], []
    for i in order[k:k+BS]:
        lab = y[i]
        if random.random() < 0.5:   # swap augmentation
            batch.append(build(P[i], B[i], A[i])); lab = {0: 1, 1: 0, 2: 2}[lab]
        else: batch.append(build(P[i], A[i], B[i]))
        labels.append(lab)
    x, m = collate(batch)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=x, attention_mask=m, labels=torch.tensor(labels).cuda())
    scaler.scale(out.loss / ACCUM).backward(); run = 0.98 * run + 0.02 * out.loss.item()
    if (k // BS + 1) % ACCUM == 0:
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(); step += 1
        if step % 50 == 0: print(f"step {step} samples {k} loss {run:.4f} lr {lr:.2e} elapsed {(time.time()-T0)/60:.1f}m", flush=True)

model.eval(); probs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for k in range(0, len(va), 8):
        ids = [build(P[i], A[i], B[i]) for i in va[k:k+8]]; x, m = collate(ids)
        probs.append(torch.softmax(model(input_ids=x, attention_mask=m).logits.float(), -1).cpu())
probs = torch.cat(probs).numpy()
ll = -np.mean(np.log(np.clip(probs[np.arange(len(va)), y[va]], 1e-15, 1)))
print(f"VAL LOGLOSS {ll:.4f} on {len(va)} samples")

model = model.merge_and_unload().half()
model.save_pretrained("/kaggle/working/model", safe_serialization=True)
tok.save_pretrained("/kaggle/working/model")
print("saved; total minutes", (time.time() - T0) / 60)
