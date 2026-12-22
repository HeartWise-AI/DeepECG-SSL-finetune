"""Local copy of MHI Database A signals, train and val only (the test split is never read). Raw ADC int16, (N,12,2500). ACO first, then shuffled. Resumable."""

import numpy as np, pandas as pd, time, os, sys
from concurrent.futures import ProcessPoolExecutor


def init(f, n):
    global X
    X = np.lib.format.open_memmap(f, "r+")


def one(a):
    i, p = a
    try:
        x = np.nan_to_num(np.asarray(np.load(p)).squeeze())
        x = x.T if x.shape == (2500, 12) else x
        X[i] = np.clip(np.round(x), -32768, 32767)
        return i, 1
    except Exception:
        return i, 2


if __name__ == "__main__":
    d = pd.read_csv("/media/data1/datasets/DeepECG/acs_v6_final_labels.csv", low_memory=False)
    d = d[d.in_database_A == 1]
    for sp in ("val", "train"):
        s = d[d.Split == sp].reset_index(drop=True)
        f = f"cache/X_{sp}.npy"
        q = f"cache/ok_{sp}.npy"
        s.drop(columns=["npy_path", "Examen"]).to_parquet(f"cache/lab_{sp}.parquet")
        if not os.path.exists(f):
            np.lib.format.open_memmap(f, "w+", np.int16, (len(s), 12, 2500)).flush()
        ok = np.load(q) if os.path.exists(q) else np.zeros(len(s), np.int8)
        r = np.random.default_rng(0).permutation(len(s))
        r = np.r_[r[s.ACS.values[r] == 1], r[s.ACS.values[r] != 1]]
        r = r[ok[r] == 0]
        t = time.time()
        with ProcessPoolExecutor(64, initializer=init, initargs=(f, 0)) as e:
            for k, (i, v) in enumerate(e.map(one, ((int(i), s.npy_path[i]) for i in r), chunksize=8)):
                ok[i] = v
                if k % 500 == 0:
                    np.save(q, ok)
                    print(sp, k, "of", len(r), round(time.time() - t), "s", flush=True)
        np.save(q, ok)
        print(sp, "read", (ok == 1).sum(), "unreadable", (ok == 2).sum(), flush=True)
    print("DONE")
