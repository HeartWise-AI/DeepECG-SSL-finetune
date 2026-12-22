"""ST elevation on MHI signals by rule (no model): J point against the baseline before the QRS, STEMI limits in 2 contiguous leads.

Limits: 0.2 mV in V2-V3, 0.1 mV elsewhere. Uses stream/st_measure.py of Open-ECG-Digitizer (path in OED_DIR).
Usage: OED_DIR=... ste_flag.py CACHE_DIR
"""

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

CACHE = sys.argv[1] if len(sys.argv) > 1 else ""
sys.argv = sys.argv[:1]  # st_measure reads argv at import
sys.path.insert(0, os.path.join(os.environ["OED_DIR"], "stream"))
import st_measure as sm  # noqa: E402

CONTIG = [("II", "III"), ("II", "aVF"), ("III", "aVF"), ("I", "aVL"), ("V5", "V6"), ("I", "V6"), ("aVL", "V5")]
CONTIG += [(f"V{i}", f"V{i + 1}") for i in range(1, 6)]


def init(f):
    global X
    X = np.load(f, mmap_mode="r")


def one(i):
    try:
        r = sm.measure(X[i].astype(np.float32) * 0.00488)
    except Exception:
        r = None
    if r is None:
        return i, -1, np.nan
    st = {k: r.get(f"STJ_{k}", 0.0) for k in sm.L}
    up = {k: st[k] >= (0.2 if k in ("V2", "V3") else 0.1) for k in sm.L}
    return i, int(any(up[a] and up[b] for a, b in CONTIG)), max(st.values())


if __name__ == "__main__":
    for sp in os.environ.get("SPLITS", "val,train").split(","):
        ok = np.load(f"{CACHE}/ok_{sp}.npy")
        with Pool(16, init, (f"{CACHE}/X_{sp}.npy",)) as p:
            r = pd.DataFrame(p.map(one, np.flatnonzero(ok == 1), chunksize=32), columns=["i", "ste", "st_max"])
        r.to_parquet(f"{CACHE}/ste_{sp}.parquet")
        y = pd.read_parquet(f"{CACHE}/lab_{sp}.parquet").ACS.to_numpy()[r.i]
        print(sp, "rows", len(r), "not measured", int((r.ste < 0).sum()))
        print(pd.crosstab(y, r.ste))
