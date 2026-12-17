"""Seed-replicate agreement benchmark for heartwise/wcr_afib_5y on the MHI test set.

Reads logits from /volume/afib_seeds_fixed/eval/<name>/outputs_test.npy (test-parquet order) and writes
discrimination.csv and agreement.csv to /volume/afib_seeds_fixed/eval/.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

EVAL = Path("/volume/afib_seeds_fixed/eval")
TEST = "/media/data1/achilsowa/datasets/afib/Afib_filtered_lite_test.parquet"
NAMES = sys.argv[1:] or ["released", "seed2", "seed3", "seed4"]
B = 200
rng = np.random.default_rng(0)

df = pd.read_parquet(TEST, columns=["Patient_ID", "label_5y"])
y = df["label_5y"].to_numpy().astype(int)
pid = df["Patient_ID"].to_numpy()
upid, inv = np.unique(pid, return_inverse=True)
rows_of = pd.Series(np.arange(len(pid))).groupby(inv).apply(np.array).to_list()

scores = {}
for n in NAMES:
    # raw float32 memmap written by fairseq_cli inference (shape in outputs_test_header.pkl)
    s = np.fromfile(EVAL / n / "outputs_test.npy", dtype=np.float32).astype(np.float64)
    assert len(s) == len(y), (n, len(s), len(y))
    scores[n] = s
seeds = [n for n in NAMES if n != "released"]
if len(seeds) > 1:
    # mean of probabilities across seed copies
    scores["seed_ensemble"] = np.mean([1 / (1 + np.exp(-scores[n])) for n in seeds], axis=0)

boot = [np.concatenate([rows_of[i] for i in rng.integers(0, len(upid), len(upid))]) for _ in range(B)]


def ci(f, s):
    v = [f(y[b], s[b]) for b in boot]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


rows = []
for n, s in scores.items():
    auc, ap = roc_auc_score(y, s), average_precision_score(y, s)
    (al, ah), (pl, ph) = ci(roc_auc_score, s), ci(average_precision_score, s)
    rows.append(dict(model=n, n_ecg=len(y), n_pos=int(y.sum()), auroc=auc, auroc_lo=al, auroc_hi=ah,
                     auprc=ap, auprc_lo=pl, auprc_hi=ph))
disc = pd.DataFrame(rows)
disc.to_csv(EVAL / "discrimination.csv", index=False)


def tertile(s):
    return np.searchsorted(np.quantile(s, [1 / 3, 2 / 3]), s, side="right")


rows = []
for a, b in itertools.combinations(NAMES, 2):
    ta, tb = tertile(scores[a]), tertile(scores[b])
    rows.append(dict(a=a, b=b, spearman=spearmanr(scores[a], scores[b]).correlation,
                     kappa_tertile_linear=cohen_kappa_score(ta, tb, weights="linear"),
                     kappa_tertile_quadratic=cohen_kappa_score(ta, tb, weights="quadratic"),
                     pct_tertile_change=100 * np.mean(ta != tb)))
agr = pd.DataFrame(rows)
agr.to_csv(EVAL / "agreement.csv", index=False)
pd.set_option("display.width", 200)
print(disc.round(4).to_string(index=False))
print(agr.round(4).to_string(index=False))
