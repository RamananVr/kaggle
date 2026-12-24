# LLM Classification Finetuning - TF-IDF + LightGBM baseline (runs offline in a Kaggle notebook)
import json, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
import lightgbm as lgb

import glob, os
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]) + "/"
print("data dir", D)
train, test = pd.read_csv(D + "train.csv"), pd.read_csv(D + "test.csv")

def join(s):
    try: return " ".join(x for x in json.loads(s) if x)
    except Exception: return str(s)

for df in (train, test):
    for c in ("prompt", "response_a", "response_b"):
        df[c] = df[c].map(join)

y = np.select([train.winner_model_a == 1, train.winner_model_b == 1], [0, 1], 2)

# swap augmentation: A<->B flips label 0<->1
sw = train.rename(columns={"response_a": "response_b", "response_b": "response_a"})
train = pd.concat([train, sw], ignore_index=True)
y = np.concatenate([y, np.where(y == 2, 2, 1 - y)])

def num(df):
    f = {}
    for s in ("a", "b"):
        r = df[f"response_{s}"]
        f[f"len_{s}"] = r.str.len(); f[f"words_{s}"] = r.str.split().str.len()
        f[f"nl_{s}"] = r.str.count("\n"); f[f"md_{s}"] = r.str.count(r"[#*\-]")
        f[f"refuse_{s}"] = r.str.contains("I'm sorry|I cannot|I can't|As an AI", regex=True).astype(int)
    f["len_diff"] = f["len_a"] - f["len_b"]; f["len_ratio"] = f["len_a"] / (f["len_b"] + 1)
    f["words_diff"] = f["words_a"] - f["words_b"]; f["nl_diff"] = f["nl_a"] - f["nl_b"]
    f["plen"] = df.prompt.str.len()
    return sp.csr_matrix(pd.DataFrame(f).fillna(0).values.astype(np.float32))

vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
vec.fit(pd.concat([train.response_a, train.response_b]))
def feats(df):
    A, B = vec.transform(df.response_a), vec.transform(df.response_b)
    return sp.hstack([num(df), A - B, A + B]).tocsr()

X, Xt = feats(train), feats(test)
params = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63,
              feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=50, verbose=-1)
idx = np.arange(len(y) // 2)
tr, va = train_test_split(idx, test_size=0.1, random_state=42)
n = len(y) // 2
tr, va = np.r_[tr, tr + n], np.r_[va, va + n]   # keep swapped pairs on same side
m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(X[va], y[va])],
              callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
print("val logloss", log_loss(y[va], m.predict(X[va])))
m = lgb.train(params, lgb.Dataset(X, y), int(m.best_iteration * 1.1))

p = m.predict(Xt)
pd.DataFrame({"id": test.id, "winner_model_a": p[:, 0], "winner_model_b": p[:, 1],
              "winner_tie": p[:, 2]}).to_csv("/kaggle/working/submission.csv", index=False)
print("wrote submission.csv")
