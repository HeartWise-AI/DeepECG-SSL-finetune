"""Sensitivity, specificity, PPV and NPV on the blog test split at cut-offs fixed on validation data only.

Test scores come from the single read (predictions.csv); the test ECGs are not scored again.
Usage: operating_points.py RUNS TEST_DIR
"""

import os
import sys

import numpy as np
import pandas as pd
import train
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

MODELS = ("v2.0", "mhi", "both", "smith")


def youden(y, p):
    f, t, c = roc_curve(y, p)
    return float(c[np.argmax(t - f)])


def stats(y, p, c):
    h = p >= c
    tp, fp, fn, tn = (h & (y == 1)).sum(), (h & (y == 0)).sum(), (~h & (y == 1)).sum(), (~h & (y == 0)).sum()
    r = [tp / (tp + fn), tn / (tn + fp), tp / max(tp + fp, 1), tn / max(tn + fn, 1)]
    return r, (tp, fp, fn, tn)


if __name__ == "__main__":
    runs, out = sys.argv[1:3]
    f = out + "/validation_scores.npz"
    if not os.path.exists(f):
        Sv, sv = train.smith("val")
        Mv, mv = train.mhi("val")
        cut = train.pc.visible("3x4+1")
        page = np.stack([train.pc.finish(Mv[i] * np.float32(0.00488), cut) for i in mv.index])
        z = dict(y_blog=sv.aco.to_numpy(), y_mhi=mv.ACS.to_numpy())
        for m in MODELS:
            w = [train.M + "acs_3head/best_model.pt"] if m == "v2.0" else [f"{runs}/{m}_s{s}/best.pt" for s in range(3)]
            q = [(train.predict(n, Sv), train.predict(n, page)) for n in map(train.build, w)]
            z["blog_" + m], z["mhi_" + m] = (np.mean([i[k] for i in q], 0) for k in (0, 1))
        np.savez(f, **z)
    z = np.load(f)
    d = pd.read_csv(out + "/predictions.csv")
    d = d[d.primary == 1].reset_index(drop=True)
    y, g = d.aco.to_numpy(), d.case_group.to_numpy()
    rows = [np.flatnonzero(g == k) for k in np.unique(g)]
    rng = np.random.default_rng(42)
    B = [np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))]) for _ in range(2000)]
    o = []
    for m in MODELS:
        p = d["p_" + m].to_numpy()
        cuts = {
            "MHI validation, page-cut": youden(z["y_mhi"], z["mhi_" + m]),
            "blog validation": youden(z["y_blog"], z["blog_" + m]),
        }
        if m == "v2.0":
            cuts["published (MHI validation, 10 s)"] = 0.0067
        for n, c in cuts.items():
            r, k = stats(y, p, c)
            b = np.percentile([stats(y[j], p[j], c)[0] for j in B], [2.5, 97.5], axis=0)
            e = dict(
                model=m,
                cutoff_from=n,
                cutoff=round(c, 4),
                auroc=round(roc_auc_score(y, p), 3),
                auprc=round(average_precision_score(y, p), 3),
            )
            e.update(
                {s: f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for s, v, lo, hi in zip(("sens", "spec", "ppv", "npv"), r, *b)}
            )
            o.append({**e, "tp_fp_fn_tn": "/".join(map(str, k))})
    o = pd.DataFrame(o)
    o.to_csv(out + "/operating_points.csv", index=False)
    print(o.to_string())
