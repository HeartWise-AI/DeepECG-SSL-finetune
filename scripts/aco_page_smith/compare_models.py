"""Image models against digitizer -> signal models on the same ECGs. Usage: compare_models.py COMPARE_DIR TEST_DIR {blog|mhi}

MHI validation: 4,654 ECGs, bootstrap by patient; cut-off = Youden on these same ECGs (every model used this split in training).
Blog test: 263 cases, bootstrap by case group; cut-off = Youden on the 147 blog validation ECGs.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from operating_points import stats, youden
from sklearn.metrics import average_precision_score
from test_once import boot

IMAGE = ("mix50", "clip_probe", "clip_ft20")
SIGNAL = ("v2.0", "mhi", "both", "smith")
PAIRS = [("v2.0", "mix50"), ("v2.0", "clip_ft20"), ("mhi", "mix50"), ("mhi", "clip_ft20"), ("both", "mix50")]
PAIRS += [("both", "clip_ft20"), ("both", "clip_probe"), ("smith", "clip_ft20"), ("clip_ft20", "mix50")]


def table(name, y, g, p, cut):
    rows = [np.flatnonzero(g == k) for k in np.unique(g)]
    rng = np.random.default_rng(42)
    B = [np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))]) for _ in range(1000)]
    o = []
    for m, v in p.items():
        r, k = stats(y, v, cut[m])
        b = np.percentile([stats(y[j], v[j], cut[m])[0] for j in B], [2.5, 97.5], axis=0)
        e = dict(set=name, n=len(y), aco=int(y.sum()), model=m, auroc=boot(y, g, v), cutoff=float(f"{cut[m]:.3g}"))
        e["auprc"] = round(average_precision_score(y, v), 3)
        e.update({s: f"{q:.3f} [{lo:.3f}, {hi:.3f}]" for s, q, lo, hi in zip(("sens", "spec", "ppv", "npv"), r, *b)})
        o.append({**e, "tp_fp_fn_tn": "/".join(map(str, k))})
    return o


def mhi(c):
    lab = pd.read_parquet(os.environ["CACHE"] + "/lab_val.parquet")
    ste = (
        pd.read_parquet(os.environ["CACHE"] + "/ste_val.parquet").set_index("i").ste.reindex(range(len(lab))).to_numpy()
    )
    y, g, z = lab.ACS.to_numpy(), lab.new_PatientID.to_numpy(), np.load(c + "/signal_val.npz")
    assert (z["y"] == y).all()
    p = {m: np.load(f"{c}/{m}_mhi_val.npy") for m in IMAGE if os.path.exists(f"{c}/{m}_mhi_val.npy")}
    kinds = [k for k in ("digitized", "page", "full") if "v2.0|" + k in z]
    p.update({f"{m}|{k}": z[f"{m}|{k}"] for k in kinds for m in SIGNAL})
    h = np.where(y == 1, ste == 0, ste == 1)
    cut = {m: youden(y, v) for m, v in p.items()}
    pairs = [(a if a in IMAGE else f"{a}|{kinds[0]}", b) for a, b in PAIRS]
    return [
        ("MHI validation", y, g, p, cut),
        ("MHI validation, hard cases", y[h], g[h], {m: v[h] for m, v in p.items()}, cut),
    ], pairs


def blog(c, t):
    d = pd.read_csv(t + "/predictions.csv", dtype={"image_id": str})
    d = d[d.primary == 1]
    s = pd.read_csv(os.environ["SMITH"] + "/aco_split_v1/split.csv", dtype={"image_id": str})
    i = pd.Index(s.image_id).get_indexer(d.image_id)
    assert (s.aco.to_numpy()[i] == d.aco.to_numpy()).all() and (s.split.to_numpy()[i] == "test").all()
    val, w, q, cut = (s.split == "val").to_numpy(), np.load(t + "/validation_scores.npz"), {}, {}
    for m in IMAGE:
        v = np.load(f"{c}/{m}_blog.npy")
        q[m], cut[m] = v[i], youden(s.aco.to_numpy()[val], v[val])
    for m in SIGNAL:
        q[m], cut[m] = d["p_" + m].to_numpy(), youden(w["y_blog"], w["blog_" + m])
    return [("blog test", d.aco.to_numpy(), d.case_group.to_numpy(), q, cut)], PAIRS


if __name__ == "__main__":
    c, t, what = sys.argv[1:4]
    jobs, pairs = mhi(c) if what == "mhi" else blog(c, t)
    with ProcessPoolExecutor(12) as e:
        f = [e.submit(table, n, y, g, {m: v}, cut) for n, y, g, p, cut in jobs for m, v in p.items()]
        k = [
            (n, a, b, e.submit(boot, y, g, p[a], p[b])) for n, y, g, p, _ in jobs for a, b in pairs if a in p and b in p
        ]
        o = pd.DataFrame([r for x in f for r in x.result()])
        k = pd.DataFrame([dict(set=n, a=a, b=b, diff=x.result()) for n, a, b, x in k])
    o.to_csv(f"{c}/comparison_{what}.csv", index=False)
    k.to_csv(f"{c}/paired_{what}.csv", index=False)
    print(o.to_string(), "\n", k.to_string())
