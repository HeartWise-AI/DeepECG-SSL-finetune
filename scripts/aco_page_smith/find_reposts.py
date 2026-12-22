import cv2, numpy as np, pandas as pd
from multiprocessing import Pool

cv2.setNumThreads(1)
B = "/media/data1/datasets/DeepACO/smith_ecg_blog/aco_validation_v1/"


def h(f):
    g = cv2.imread("/volume/str_pipeline/smith_aco/cache/img/" + f.split("/")[-1], 0)
    g = cv2.resize(g, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 6)
    return (g / np.maximum(np.linalg.norm(g), 1e-6)).ravel()


d = pd.read_csv(B + "labels.csv", dtype={"image_id": str})
with Pool(10) as p:
    X = np.stack(p.map(h, d.file, chunksize=16))
S = X @ X.T
i, j = np.triu_indices(len(d), 1)
v = S[i, j]
k = d.post_id.values[i] != d.post_id.values[j]
for t in (0.7, 0.8, 0.85, 0.9, 0.95):
    print("cross-post pairs above", t, int((v[k] > t).sum()))
q = np.flatnonzero(k & (v > 0.7))
pd.DataFrame(
    dict(a=d.image_id.values[i[q]], b=d.image_id.values[j[q]], sim=v[q], la=d.aco.values[i[q]], lb=d.aco.values[j[q]])
).sort_values("sim", ascending=False).to_csv("/volume/str_pipeline/smith_aco/dup_pairs.csv", index=False)
