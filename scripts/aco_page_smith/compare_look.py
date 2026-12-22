"""Compare the look-alike runs with their control, following runs2/PLAN.md. Page input; no test split is read.

Each look-alike is scored only by runs that left its patient out. Cut-off per run: 85% sensitivity on clean validation.
Usage: compare_look.py RUNS_DIR OLD_BOTH_DIR   (env: CACHE, LOOK as in train.py; OLD_BOTH_DIR holds old_both_s*.npz)
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CACHE, LOOK = os.environ["CACHE"], os.environ["LOOK"]


def ci(f, ids, n=2000):
    """Bootstrap by patient."""
    rng, g = np.random.default_rng(0), [v for v in pd.Series(range(len(ids))).groupby(np.asarray(ids)).indices.values()]
    o = []
    for _ in range(n):
        o.append(f(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])))
    return np.nanpercentile(o, [2.5, 97.5]).round(3).tolist()


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def main(runs, old):
    d = pd.read_parquet(LOOK + "/lookalikes.parquet")
    v = pd.read_parquet(f"{CACHE}/lab_val.parquet").reset_index(drop=True)
    v["ste"] = pd.read_parquet(f"{CACHE}/ste_val.parquet").set_index("i").ste
    t = pd.read_parquet(LOOK + "/database_A_timing.parquet")
    v["keep"] = t[t.Split == "val"].reset_index(drop=True).keep
    V, H = {}, {}
    for arm in ("mhi_ctrl", "mhi_look", "both_look", "old_both"):
        val, hit, sc = [], np.full((3, len(d)), np.nan), np.full((3, len(d)), np.nan)
        for s in range(3):
            z = np.load(f"{old}/old_both_s{s}.npz" if arm == "old_both" else f"{runs}/{arm}_s{s}/scores.npz")
            w = v.loc[z["val_index"]].reset_index(drop=True)
            clean = w.keep.to_numpy()
            cut = np.quantile(z["val_page"][clean & (w.ACS == 1).to_numpy()], 0.15)
            val.append(z["val_page"])
            h = z["look_heldout"]
            hit[s, h] = z["look_page"][h] >= cut
            base = np.sort(z["val_page"])  # ranks, so runs can be pooled
            sc[s, h] = np.searchsorted(base, z["look_page"][h]) / len(base)
        V[arm], H[arm] = np.mean(val, 0), (np.nanmean(hit, 0), np.nanmean(sc, 0))
    y, pid = w.ACS.to_numpy(), w.new_PatientID.to_numpy()
    hard = clean & np.where(y == 1, w.ste == 0, w.ste == 1)
    print("== MHI validation, page, mean of 3 runs")
    for n, k in (("all", y >= 0), ("clean", clean), ("clean hard", hard)):
        i = np.flatnonzero(k)
        for a in V:
            print(f"{n:10s} {a:9s} {auc(y[i], V[a][i]):.3f} {ci(lambda b: auc(y[i][b], V[a][i][b]), pid[i], 500)}")
        for a, b in (("mhi_look", "mhi_ctrl"), ("both_look", "old_both")):
            f = lambda q: auc(y[i][q], V[a][i][q]) - auc(y[i][q], V[b][i][q])  # noqa: E731
            print(f"{n:10s} {a} - {b}: {f(np.arange(len(i))):+.3f} {ci(f, pid[i], 500)}")
    print("== look-alikes never seen by the scoring run: false alarms without occlusion, AUROC where both exist")
    mim, urg, no = d.grp.isin(["myocarditis", "pericarditis", "takotsubo"]), d.Urgency == "Urgent", d.ACS == 0
    sets = {"PRIMARY myo+peri+tako": mim, "urgent LBBB+paced": ~mim & urg, "other LBBB+paced": ~mim & ~urg}
    sets.update({g: d.grp == g for g in ("myocarditis", "pericarditis", "takotsubo")})
    sets.update({f"urgent {g}": (d.grp == g) & urg for g in ("lbbb", "paced")})
    for pair in (("mhi_look", "mhi_ctrl"), ("both_look", "old_both")):
        fresh = ~d.in_A if "old_both" in pair else d.ACS >= 0
        for n, k in sets.items():
            i = np.flatnonzero(k & no & fresh)
            a, b = (H[p][0][i] for p in pair)
            r = f"{n:22s} n={len(i):4d} {pair[0]} {a.mean():.3f} {pair[1]} {b.mean():.3f} diff {(a - b).mean():+.3f} "
            r += str(ci(lambda q: (a - b)[q].mean(), d.mrn.to_numpy()[i]))
            j = np.flatnonzero(k & fresh)
            if d.ACS[j].sum() > 4:
                r += f" | ACO {int(d.ACS[j].sum())} AUROC " + " vs ".join(
                    f"{auc(d.ACS.to_numpy()[j], H[p][1][j]):.3f}" for p in pair
                )
                p = np.flatnonzero(k & fresh & ~no)
                r += " | found " + " vs ".join(f"{H[q][0][p].mean():.2f}" for q in pair)
            print(r)


if __name__ == "__main__":
    main(*sys.argv[1:3])
