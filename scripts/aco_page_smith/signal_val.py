"""Signal-model scores on MHI validation: true 10 s, true signal cut to a 3x4 page, and digitized pages if DIGITIZED is given.

Usage: signal_val.py RUNS OUT.npz [DIGITIZED.npy or .npz, keys = row number]
"""

import sys

import numpy as np
import train

if __name__ == "__main__":
    runs, out = sys.argv[1:3]
    X, d = train.mhi("val")
    assert len(d) == len(X)
    k = {"full": np.asarray(X, np.float32) * np.float32(0.00488)}
    cut = train.pc.visible("3x4+1")
    k["page"] = np.stack([train.pc.finish(x, cut) for x in k["full"]])
    z = dict(y=d.ACS.to_numpy())
    if len(sys.argv) > 3:
        q = np.load(sys.argv[3], mmap_mode="r")  # .npy (row = row number) or .npz
        rows = range(len(d)) if isinstance(q, np.ndarray) else [str(i) for i in range(len(d))]
        k["digitized"] = np.stack([train.pc.from_digitizer(q[i]) for i in rows])
        z["failed"] = ((k["digitized"] != 0).sum(2) >= 50).sum(1) < 6
    for m in ("v2.0", "mhi", "both", "smith"):
        w = [train.M + "acs_3head/best_model.pt"] if m == "v2.0" else [f"{runs}/{m}_s{s}/best.pt" for s in range(3)]
        nets = [train.build(f) for f in w]
        for n, x in k.items():
            z[f"{m}|{n}"] = np.mean([train.predict(net, x) for net in nets], 0)
    if "failed" in z:
        for m in ("v2.0", "mhi", "both", "smith"):
            z[f"{m}|digitized"][z["failed"]] = 0
    np.savez(out, **z)
    print("DONE", {n: x.shape for n, x in k.items()}, "failed", int(z.get("failed", np.zeros(1)).sum()))
