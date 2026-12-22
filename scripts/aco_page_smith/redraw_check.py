"""Does DeepECG-CLIP fail on the blog because of the page's look or because of the tracing?

Blog train and validation ECGs (never seen by the image models; the test split is not used) are digitized, redrawn with
the MHI plotter and scored again. MHI validation signals cut to a page and redrawn the same way are the control.
Usage: redraw_check.py {draw|score} OUT_DIR   (env: CACHE, SMITH, IMAGE_CACHE, PNG_REPO)
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_cut as pc  # noqa: E402

REPO = os.environ.get("PNG_REPO", "/volume/DeepECG-PNG")


def draw(a):
    sys.path.insert(0, REPO + "/scripts/explainability/morphing")
    from render import render_signal

    x, f = a
    render_signal(x).save(f)


def sets():
    s, c = os.environ["SMITH"], os.environ["CACHE"]
    d = pd.read_csv(s + "/aco_split_v1/split.csv", dtype={"image_id": str})
    d["row"] = np.arange(len(d))
    d = d[d.split.isin(["train", "val"]) & (d.label_conflict == 0) & d.layout.astype(str).str.startswith("3x4")]
    z = {}
    for b in ("primary", "extended"):
        z.update(np.load(f"{s}/digitized_r4plus_2026-12-22/signals_{b}.npz"))
    d["x"] = [pc.from_digitizer(z[k]) for k in d.image_id]
    m = pd.read_parquet(c + "/lab_val.parquet").reset_index(drop=True)
    r = np.random.default_rng(0)
    i = np.sort(np.r_[np.flatnonzero(m.ACS == 1), r.choice(np.flatnonzero(m.ACS == 0), 700, False)])
    X, v = np.load(c + "/X_val.npy", mmap_mode="r"), pc.visible("3x4+1")
    e = pd.DataFrame(dict(image_id=[f"mhi{k}" for k in i], aco=m.ACS.to_numpy()[i], row=i))
    e["case_group"], e["x"] = m.new_PatientID.to_numpy()[i], [
        pc.finish(X[k].astype(np.float32) * 0.00488, v) for k in i
    ]
    return d.reset_index(drop=True), e


if __name__ == "__main__":
    what, out = sys.argv[1:3]
    os.makedirs(out + "/png", exist_ok=True)
    blog, mhi = sets()
    if what == "draw":
        jobs = [(x, f"{out}/png/{k}.png") for t in (blog, mhi) for x, k in zip(t.x, t.image_id)]
        jobs = [j for j in jobs if not os.path.exists(j[1])]
        with ProcessPoolExecutor(20) as p:
            list(p.map(draw, jobs, chunksize=8))
        print("drawn", len(jobs))
    else:
        from score_images import score
        from test_once import boot

        for name in ("clip_ft20", "mix50"):
            for t, d in (("blog", blog), ("mhi", mhi)):
                new = score(name, [f"{out}/png/{k}.png" for k in d.image_id], False)
                old = np.load(f"{out}/../compare/{name}_{t}.npy") if t == "blog" else None
                y, g = d.aco.to_numpy(), d.case_group.to_numpy()
                print(name, t, len(d), int(y.sum()), "redrawn", boot(y, g, new), flush=True)
                if old is not None:
                    o = old[d.row.to_numpy()]
                    print("   original", boot(y, g, o), "redrawn - original", boot(y, g, new, o), flush=True)
                np.save(f"{out}/{name}_{t}_redrawn.npy", new)
