# Name That LLM Implementation Plan

> **For agentic workers:** REQUIRED: Use `development:subagent-driven-development` or `development/reference/executing-plans-guide.md` (inline) to implement this plan task-by-task, whichever the user chose at handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a prompt-grouped-CV-driven pipeline (baseline → LoRA LLM classifiers → prompt-group matching → ensemble) that classifies passages into 18 source LLMs and submits via an offline Kaggle notebook.

**Architecture:** Fixed grouped folds feed independent model runs that each emit OOF + test probability arrays (18 columns, sorted labels). `ensemble.py` blends them and `match.py` enforces one-passage-per-model within clustered prompt groups. Training runs on an Azure A100/H100 VM; inference on Kaggle T4x2, offline, adapters attached as a dataset.

**Tech Stack:** Python 3, pandas, scikit-learn, scipy (linear_sum_assignment), torch, transformers, peft, bitsandbytes (Kaggle 4-bit), kaggle CLI.

**Spec:** `docs/superpowers/plans/2026-12-26-name-that-llm-design.md`

## Global Constraints
- Optimisation target: 5-fold prompt-grouped CV accuracy; folds fixed by StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), group=prompt_id.
- Labels: `LABELS = sorted(train.model.unique())` (18); every prob array is shape (n, 18) in that order, saved as `.npy` with a row order matching the source csv.
- Training data: train.csv only. No API generation.
- Keep a change only if OOF accuracy rises ≥0.5 pt or it raises ensemble OOF accuracy.
- Submission: `submission.parquet` with columns `id, model`; Kaggle notebook offline (`enable_internet: false`), GPU T4x2, ≤9 h.
- ≤5 submissions/day; final picks = best CV with matching + best CV without matching.
- `name-that-llm/data/` is git-ignored; never commit competition data or model weights.
- Python on this machine: `/c/Users/rarame/AppData/Local/Programs/Python/Python315/python.exe` (alias `$PY` below).

## Review Focus
- Test group sizes ≠18 or clustering merging two prompts → matching must not crash and must not reduce accuracy (Task 4, material contract: sizes 1–40 handled).
- Prompt leakage across folds → inflated CV (Task 1, material contract: leakage assert).
- Label order mismatch between runs → silent ensemble garbage (Task 5, material contract: ensemble asserts identical `LABELS` json alongside each npy).
- Kaggle runtime overrun on ~4k passages × backbones × folds (Task 6: time a 3-row + synthetic 500-row run, extrapolate).
- Long passages truncated (max ~1900 chars ≈ 450 tokens) → max_len 512 must cover 99%+ (Task 3: print token length percentiles).

---

### Task 1: Grouped CV folds and scorer

**Files:**
- Create: `name-that-llm/cv.py`
- Contract test: `name-that-llm/tests/test_cv.py`

**Interfaces:**
- Produces: `LABELS: list[str]`; `load_train() -> DataFrame` (with `fold` int column, `y` int column); `score(probs: ndarray, y: ndarray) -> float` (accuracy); writes `name-that-llm/data/folds.csv` (id, prompt_id, fold).

- [ ] Step 1: Implement `cv.py` with the fixed folds, leakage assert (`prompt_id` sets disjoint per fold), and `python cv.py` printing fold sizes and per-fold class counts.
- [ ] Step 2: Run `cd name-that-llm && $PY cv.py`. Expected: 5 folds of ~540 rows, 30 prompts each, every class present ~30 times per fold; exit 0.
- [ ] Step 3: Contract test: folds deterministic across two calls and prompt-disjoint. `$PY -m pytest tests/test_cv.py -q` → PASS.
- [ ] Step 4: Commit.

### Task 2: Classical baseline + first end-to-end submission

**Files:**
- Create: `name-that-llm/baseline/baseline.py`, `name-that-llm/kernel/infer.py` (baseline-only version), `name-that-llm/kernel/kernel-metadata.json`, `name-that-llm/experiments.md`

**Interfaces:**
- Consumes: `cv.load_train, LABELS, score`.
- Produces: `data/oof/baseline.npy`, `data/oof/baseline.labels.json`; `kernel/infer.py` reads `/kaggle/input/name-that-llm/{train,test}.csv` (fallback `../data/`) and writes `submission.parquet`.

- [ ] Step 1: `baseline.py`: TfidfVectorizer(char_wb, 1–5, sublinear, min_df 2) + word(1–2) hstack → LogisticRegression(C tuned in {1,4,16}); fit per fold, save OOF; print OOF accuracy and per-class accuracy.
- [ ] Step 2: Run it. Expected: OOF accuracy printed (anticipate ~0.4–0.7); record in `experiments.md`.
- [ ] Step 3: `kernel/infer.py`: train baseline on all train, predict test, write parquet. Dry run locally on the 3-row test; assert ids match and labels ⊂ LABELS.
- [ ] Step 4: Push kernel (`kaggle kernels push -p kernel`, competition source `name-that-llm`, internet off), confirm it runs, submit once; log LB score.
- [ ] Step 5: Commit.

### Task 3: LoRA classifier training on Azure

**Files:**
- Create: `name-that-llm/train_lora.py`, `name-that-llm/azure/run.sh` (rsync data+script, launch under nohup, pull back outputs)

**Interfaces:**
- Consumes: `cv.py` (copied to VM), train.csv, test.csv.
- Produces: per run name `<run>`: `data/oof/<run>.npy` (+`.labels.json`), `data/test/<run>.npy`, `adapters/<run>/fold{k}/` and `adapters/<run>/all/`.
- CLI: `python train_lora.py --base Qwen/Qwen3-8B --run qwen3_8b_s0 --max_len 512 --lr 1e-4 --epochs 3 --r 16 --seed 0 --folds 0,1,2,3,4,all [--debug]`

- [ ] Step 1: Implement, following `llm-classification-finetuning/azure/train_azure.py` (bf16, sdpa, LoRA r16 all proj, zero-init score head, grad checkpointing, cosine LR with warmup, resumable state). Input text = passage only. Print token-length p50/p99/max.
- [ ] Step 2: `--debug` (1 fold, 200 rows, 20 steps) on the VM; expected: loss falls from ~2.89 (ln 18), files written with correct shapes.
- [ ] Step 3: Full 5-fold run for Qwen3-8B; record OOF accuracy in `experiments.md`. Sweep max_len {256,512}, epochs {2,3,4}, lr {5e-5,1e-4,2e-4} one at a time, keeping the best.
- [ ] Step 4: Commit code (not adapters).

### Task 4: Prompt-group matching

**Files:**
- Create: `name-that-llm/match.py`; contract test `name-that-llm/tests/test_match.py`

**Interfaces:**
- Produces: `cluster(texts: list[str], threshold: float) -> ndarray[int]`; `match(probs: ndarray, groups: ndarray, mode="hungarian"|"sinkhorn") -> ndarray` (adjusted probs, same shape). `python match.py --oof data/oof/<run>.npy` reports ARI vs prompt_id per fold and accuracy before/after.

- [ ] Step 1: Cluster with TF-IDF (word, stopwords removed) cosine + AgglomerativeClustering(distance_threshold) per validation fold; tune threshold on train for max ARI.
- [ ] Step 2: Hungarian on log-probs for groups ≤18 (one-hot result blended with probs); Sinkhorn column-balancing for larger groups.
- [ ] Step 3: Run on baseline OOF and best LoRA OOF. Expected: ARI and before/after accuracy printed; keep only if gain.
- [ ] Step 4: Contract test: groups of size 1, 17, 18, 40 return valid same-shape probs; perfect-prob input unchanged. PASS.
- [ ] Step 5: Commit; log results.

### Task 5: Ensemble

**Files:**
- Create: `name-that-llm/ensemble.py`; contract test `name-that-llm/tests/test_ensemble.py`

**Interfaces:**
- Consumes: `data/oof/*.npy` + `.labels.json`, `match.match`.
- Produces: `data/ensemble.json` = `{runs: [...], weights: [...], match: {mode, threshold}, oof_acc, oof_acc_matched}`.

- [ ] Step 1: Assert identical labels json per run; greedy forward selection + scipy-optimised weights on log-probs maximising OOF accuracy (tie-break log-loss); then apply matching.
- [ ] Step 2: Run; expected: ensemble acc ≥ best single run. Log.
- [ ] Step 3: Contract test: mismatched labels raises; single-run ensemble equals that run. PASS.
- [ ] Step 4: Commit.

### Task 6: Kaggle LLM inference notebook

**Files:**
- Modify: `name-that-llm/kernel/infer.py`, `kernel/kernel-metadata.json` (GPU on, dataset sources: adapters dataset + base model from Kaggle Models)
- Create: `name-that-llm/kernel/upload_adapters.sh` (`kaggle datasets version` of `adapters/` chosen runs + `ensemble.json`)

- [ ] Step 1: Load each base in 4-bit (bitsandbytes nf4) on 2 GPUs, apply `all` (or fold) adapters, length-sorted batched inference, ensemble per `ensemble.json`, cluster+match, write parquet. Keep baseline as fallback branch.
- [ ] Step 2: Dry run on Azure VM with test.csv replaced by 500 OOF rows: check accuracy ≈ OOF and time; extrapolate to 4,000 on T4x2 (must be <7 h).
- [ ] Step 3: Push kernel, submit, log LB. Commit.

### Task 7: Improvement loop (repeat until deadline 2027-01-14)

- [ ] Add backbones (e.g. Gemma-class, Llama/Mistral-class 7–14B, Qwen3-14B) and extra seeds through Task 3 CLI; re-run Task 5; resubmit via Task 6 when ensemble OOF improves ≥0.5 pt.
- [ ] Every experiment gets a row in `experiments.md`; commit after each kept change.
- [ ] Final week: choose 2 submissions (best CV matched, best CV unmatched).
