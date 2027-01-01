# LoRA fine-tune Qwen2.5-7B-Instruct as a 3-way preference classifier on one A100.
# Resumable: saves the adapter + progress every SAVE_EVERY optimizer steps (spot VMs can be evicted).
# Usage: python train_azure.py [--debug]
import os, sys, json, time, math, random
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file

DEBUG = "--debug" in sys.argv
MODEL = os.environ.get("BASE", "Qwen/Qwen2.5-7B-Instruct")
OUT = os.path.expanduser(os.environ.get("OUT", "~/run_debug" if DEBUG else "~/run"))
MAX_LEN, P_MAX = int(os.environ.get("MAX_LEN", "1280")), 256
BS, ACCUM, SAVE_EVERY = int(os.environ.get("BS", "4")), int(os.environ.get("ACCUM", "4")), 200
LR = float(os.environ.get("LR", "5e-5"))
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0)

df = pd.read_csv(os.path.expanduser("~/train.csv"))
def join(s):
    try: return "\n".join(x if x else "" for x in json.loads(s))
    except Exception: return str(s)
for c in ("prompt", "response_a", "response_b"): df[c] = df[c].map(join)
y = np.select([df.winner_model_a == 1, df.winner_model_b == 1], [0, 1], 2)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
def enc(texts): return tok(list(texts), add_special_tokens=False)["input_ids"]
P, A, B = enc(df.prompt), enc(df.response_a), enc(df.response_b)
hp, ha, hb = enc(["<prompt>: "])[0], enc(["\n\n<response_a>: "])[0], enc(["\n\n<response_b>: "])[0]
def build(p, a, b):
    p = p[:P_MAX]; room = (MAX_LEN - len(p) - len(hp) - len(ha) - len(hb)) // 2
    return hp + p + ha + a[:room] + hb + b[:room]

rs = np.random.RandomState(0); idx = rs.permutation(len(df))
va, tr = idx[:2000], idx[2000:]
if DEBUG: va, tr = va[:200], tr[:800]
swap = rs.rand(len(df)) < 0.5                     # fixed swap augmentation per row (reproducible on resume)
n_steps = len(tr) // (BS * ACCUM)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").cuda()
model.config.pad_token_id = tok.pad_token_id
torch.nn.init.zeros_(model.score.weight)          # start at uniform 1/3 predictions (loss ~1.10)
model.gradient_checkpointing_enable(); model.config.use_cache = False; model.enable_input_require_grads()
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                 target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
model = get_peft_model(model, cfg)
for p_ in model.parameters():
    if p_.requires_grad: p_.data = p_.data.float()   # fp32 LoRA weights; bf16 updates were too coarse

step = 0
state_f = f"{OUT}/state.json"
if os.path.exists(state_f):                       # resume after eviction
    step = json.load(open(state_f))["step"]
    set_peft_model_state_dict(model, load_file(f"{OUT}/ckpt/adapter_model.safetensors"))
    print("resumed at step", step, flush=True)
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)

def collate(seqs):
    L = max(map(len, seqs)); x = torch.full((len(seqs), L), tok.pad_token_id); m = torch.zeros_like(x)
    for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return x.cuda(), m.cuda()

def evaluate():
    model.eval(); probs = []
    order = sorted(va, key=lambda i: len(build(P[i], A[i], B[i])))
    with torch.no_grad():
        for k in range(0, len(order), 16):
            ids = order[k:k+16]; x, m = collate([build(P[i], A[i], B[i]) for i in ids])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x, attention_mask=m).logits
            probs.append(torch.softmax(lg.float(), -1).cpu())
    p = torch.cat(probs).numpy(); yy = y[order]
    model.train(); return -np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-15, 1)))

model.train(); t0 = time.time(); run = None
while step < n_steps:
    lr = LR * min(1.0, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / n_steps))
    for g in opt.param_groups: g["lr"] = lr
    base = step * BS * ACCUM
    for a in range(ACCUM):
        ids = tr[base + a*BS: base + (a+1)*BS]; seqs, labs = [], []
        for i in ids:
            if swap[i]: seqs.append(build(P[i], B[i], A[i])); labs.append({0: 1, 1: 0, 2: 2}[y[i]])
            else: seqs.append(build(P[i], A[i], B[i])); labs.append(y[i])
        x, m = collate(seqs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, attention_mask=m, labels=torch.tensor(labs).cuda()).loss
        (loss / ACCUM).backward(); run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(); step += 1
    if step % 10 == 0:
        el = time.time() - t0
        print(f"step {step}/{n_steps} loss {run:.4f} lr {lr:.2e} {el/60:.1f}m eta {el/ (step - (json.load(open(state_f))['step'] if False else 0) or 1) * (n_steps-step)/3600:.2f}h", flush=True)
    if step % SAVE_EVERY == 0 or step == n_steps:
        model.save_pretrained(f"{OUT}/ckpt"); json.dump({"step": step}, open(state_f, "w"))

ll = evaluate(); print(f"VAL LOGLOSS {ll:.4f} on {len(va)}", flush=True)
model.save_pretrained(f"{OUT}/final"); tok.save_pretrained(f"{OUT}/final")
json.dump({"val_logloss": float(ll), "base": MODEL, "max_len": MAX_LEN, "p_max": P_MAX}, open(f"{OUT}/final/info.json", "w"))
open(f"{OUT}/DONE", "w").write("ok")
print("done", (time.time() - t0) / 3600, "h")
