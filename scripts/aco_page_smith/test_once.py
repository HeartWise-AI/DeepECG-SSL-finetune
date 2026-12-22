"""The single read of the Smith blog test split. Refuses to run twice or before all nine runs are finished. Rules: README.md."""

import os
import sys

import numpy as np
import pandas as pd
import train
from sklearn.metrics import average_precision_score, roc_auc_score

ARMS, SEEDS, N = ("both", "mhi", "smith"), (0, 1, 2), 2000


def boot(y, g, a, b=None, seed=42):
    """AUROC of a (or a minus b) with a 95% CI from resampled case groups."""
    rows = [np.flatnonzero(g == k) for k in np.unique(g)]
    r = np.random.default_rng(seed)

    def f(j):
        v = roc_auc_score(y[j], a[j])
        return v if b is None else v - roc_auc_score(y[j], b[j])

    o = []
    while len(o) < N:
        j = np.concatenate([rows[k] for k in r.integers(len(rows), size=len(rows))])
        if 0 < y[j].sum() < len(j):
            o.append(f(j))
    return [round(float(v), 3) for v in (f(np.arange(len(y))), *np.percentile(o, [2.5, 97.5]))]


if __name__ == "__main__":
    runs, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    assert not os.path.exists(out + "/predictions.csv"), "the test split was already read"
    for a in ARMS:
        for s in SEEDS:
            assert os.path.exists(f"{runs}/{a}_s{s}/val_log.csv"), f"{a} seed {s} is not finished"
    d = pd.read_csv(train.SMITH + "/aco_split_v1/split.csv", dtype={"image_id": str})
    d = d[d.split == "test"].reset_index(drop=True)
    z = {}
    for b in ("primary", "extended"):
        z.update(np.load(f"{train.SMITH}/digitized_r4plus_2026-12-22/signals_{b}.npz"))
    X = np.stack([train.pc.from_digitizer(z[k]) for k in d.image_id])
    leads = (X != 0).sum(2)
    failed = (leads >= 50).sum(1) < 6
    Mv, mv = train.mhi("val")
    full = np.stack([Mv[i] for i in mv.index]).astype(np.float32) * 0.00488
    page = np.stack([train.pc.finish(x, train.pc.visible("3x4+1")) for x in full])
    p, h = {}, []
    for a in ("v2.0",) + ARMS:
        w = [train.M + "acs_3head/best_model.pt"] if a == "v2.0" else [f"{runs}/{a}_s{s}/best.pt" for s in SEEDS]
        q = []
        for f in w:
            net = train.build(f)
            q.append((train.predict(net, X), train.predict(net, full), train.predict(net, page)))
        p[a] = np.mean([i[0] for i in q], 0)
        p[a][failed] = 0.0
        for n, i in zip(w, q):
            d[f"{a}|{os.path.basename(os.path.dirname(n))}"] = np.where(failed, 0, i[0])
        m = [np.mean([i[k] for i in q], 0) for k in (1, 2)]
        hard = {
            "all": np.ones(len(mv), bool),
            "ACO without ST elevation vs look-alikes": np.where(mv.ACS == 1, mv.ste == 0, mv.ste == 1),
        }
        for n, k in hard.items():
            y = mv.ACS.to_numpy()[k]
            h.append(
                dict(
                    model=a,
                    mhi_val=n,
                    n=len(y),
                    aco=int(y.sum()),
                    full_10s=roc_auc_score(y, m[0][k]),
                    page=roc_auc_score(y, m[1][k]),
                )
            )
        d["p_" + a] = p[a]
    d["failed"] = failed
    d.to_csv(out + "/predictions.csv", index=False)
    pr = (d.primary == 1).to_numpy()
    sets = {"primary": pr, "primary, no label conflict": pr & (d.label_conflict == 0).to_numpy(), "all rows": pr | True}
    sets.update({"photo": pr & (d.is_photo == 1).to_numpy(), "digital": pr & (d.is_photo == 0).to_numpy()})
    r = []
    for n, k in sets.items():
        y, g = d.aco.to_numpy()[k], d.case_group.to_numpy()[k]
        for a in p:
            e = dict(set=n, n=int(k.sum()), aco=int(y.sum()), model=a, auroc=boot(y, g, p[a][k]))
            e["auprc"] = round(average_precision_score(y, p[a][k]), 3)
            e["minus_v2.0"] = boot(y, g, p[a][k], p["v2.0"][k]) if a != "v2.0" else ""
            e["seeds"] = [round(roc_auc_score(y, d.loc[k, c]), 3) for c in d.columns if c.startswith(a + "|")]
            r.append(e)
    r, h = pd.DataFrame(r), pd.DataFrame(h).round(3)
    r.to_csv(out + "/results.csv", index=False)
    h.to_csv(out + "/mhi_val.csv", index=False)
    print(r.to_string(), "\n", h.to_string())
