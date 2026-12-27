# Name That LLM — Solution Design

Date: 2026-12-26 · Competition: https://www.kaggle.com/competitions/name-that-llm · Deadline: 2027-01-14

## Goal
Maximise accuracy classifying ~4,000 hidden test passages (40–250 words, unseen prompts) into 18 source LLMs. Optimisation target: **5-fold prompt-grouped CV accuracy**; public LB (top ≈0.866 on 2026-12-26) is a sanity check only (5 subs/day).

## Facts & constraints
- train.csv: 2,699 rows, 150 prompts × 18 models (one passage per model per prompt; one prompt has 17). Columns id, prompt_id, text, model.
- test.csv: 3 rows locally, ~4,000 in rerun; prompts disjoint from train. Submission: `submission.parquet` with `id, model`.
- Data: train.csv only (decided). OmniRoute covers just 4/18 classes; external generation deferred unless CV shows we are data-limited.
- Compute: Azure A100/H100 for training (reuse `llm-classification-finetuning/azure/train_azure.py` pattern); Kaggle offline notebook (T4x2) for inference, adapters uploaded as a Kaggle dataset.

## Components (`name-that-llm/`)
| Unit | Purpose | Output |
|---|---|---|
| `cv.py` | Fixed 5 folds via StratifiedGroupKFold(group=prompt_id, seed 42); `score(oof)` = accuracy; leakage assert | `folds.csv` |
| `baseline/baseline.py` | char(1–5)+word(1–2) TF-IDF + logistic regression | `oof/baseline.npy`, test probs |
| `train_lora.py` | LoRA seq-cls (18 labels) on one backbone given a config (model, max_len=512, lr, epochs, seed, fold or `all`) | per-fold adapter, `oof/<run>.npy`, test probs |
| `match.py` | Cluster passages into prompt groups (TF-IDF/embedding agglomerative, distance threshold tuned on train); within each group apply Hungarian assignment on log-probs when group size ≤18, else iterative per-group rebalancing (Sinkhorn) | adjusted probs |
| `ensemble.py` | CV-tuned weighted mean of log-probs across runs, then `match.py` | final OOF score, weights json |
| `kernel/infer.py` | Offline Kaggle inference: load base (4-bit) + adapters, predict, ensemble, match, write parquet | `submission.parquet` |
| `experiments.md` | One row per experiment: config, CV acc, CV acc after matching, LB, kept? | log |

All probability arrays are ordered by the 18-label list in `cv.py` (sorted model names).

## Data flow
train.csv → `cv.py` folds → {baseline, train_lora runs} → OOF/test prob files → `ensemble.py` (weights + matching validated on OOF with true prompt_id hidden) → chosen config → `kernel/infer.py` on Kaggle.

## Matching validation
On each validation fold (~30 prompts, ~540 passages) cluster without prompt_id; report clustering purity (ARI vs prompt_id) and accuracy before/after matching. Matching is kept only if it improves OOF accuracy. Test is assumed (not known) to share the one-passage-per-model-per-prompt structure; the soft Sinkhorn variant is the fallback if test group sizes deviate.

## Improvement loop
Rule: a change is kept if OOF accuracy improves ≥0.5 pt or it adds ensemble gain. Planned order:
1. Baseline + submission pipeline end-to-end.
2. Qwen3-8B LoRA (r=16, max_len 512, 2–3 epochs); sweep lr/epochs/max_len.
3. Matching.
4. Second/third backbone (e.g. Gemma, Llama/Mistral class 7–14B), extra seeds; ensemble.
5. Final: models trained on all data (`fold=all`) when fold-models exceed the Kaggle time budget (~4k × backbones × folds at 4-bit on T4x2, 9 h limit). Pick 2 final submissions: best CV with matching, best CV without matching.

## Error handling / testing
- Assert no prompt_id shared between train/val in any fold.
- Assert submission ids == test ids and labels ⊂ 18 classes.
- Local dry run of `kernel/infer.py` logic on the 3-row test before every push; small DEBUG training run on Azure before full runs.

## Out of scope
API data generation, pseudo-labelling of test (revisit after step 4 if CV plateaus).
