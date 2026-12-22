"""Smith ECG blog train/val/test split, by case. Posts sharing an ECG image (similarity > 0.85) stay together. 50/10/40, stratified by label and photo. Seed fixed; made before any training."""

import pandas as pd, numpy as np, hashlib, os

B = "/media/data1/datasets/DeepACO/smith_ecg_blog/"
O = B + "aco_split_v1/"
os.makedirs(O, exist_ok=True)
assert not os.path.exists(O + "split.csv")
d = pd.read_csv(B + "aco_validation_v1/labels.csv", dtype={"image_id": str})
q = pd.read_csv("dup_pairs.csv", dtype={"a": str, "b": str})
post = d.set_index("image_id").post_id
par = {p: p for p in d.post_id.unique()}


def f(x):
    while par[x] != x:
        x = par[x]
    return x


for a, b in q[q.sim > 0.85][["a", "b"]].values:
    par[f(post[a])] = f(post[b])
d["case_group"] = d.post_id.map(f)
y = d.set_index("image_id").aco
c = q[(q.sim > 0.9) & (q.la != q.lb)]
bad = set(c.a) | set(c.b)
d["label_conflict"] = d.image_id.isin(bad).astype(int)
g = (
    d.sort_values("primary", ascending=False)
    .groupby("case_group")
    .agg(aco=("aco", "max"), photo=("is_photo", "first"), n=("post_id", "nunique"))
    .reset_index()
)
r = np.random.default_rng(20261222)
g["split"] = ""
for _, s in g.groupby(["aco", "photo"]):
    i = r.permutation(s.index.values)
    a, b = round(0.5 * len(i)), round(0.6 * len(i))
    g.loc[i[:a], "split"] = "train"
    g.loc[i[a:b], "split"] = "val"
    g.loc[i[b:], "split"] = "test"
d["split_v1"] = d.case_group.map(g.set_index("case_group").split)
assert d.groupby("case_group").split_v1.nunique().max() == 1 and d.groupby("post_id").split_v1.nunique().max() == 1
o = d[
    ["image_id", "post_id", "case_group", "aco", "primary", "layout", "is_photo", "label_conflict", "split_v1"]
].rename(columns={"split_v1": "split"})
o.to_csv(O + "split.tmp", index=False)
os.rename(O + "split.tmp", O + "split.csv")
print("posts", d.post_id.nunique(), "groups", len(g), "largest group", g.n.max(), "conflict ECGs", len(bad))
print(o[o.primary == 1].groupby("split").aco.agg(["size", "sum"]))
print(o.groupby("split").aco.agg(["size", "sum"]))
print(o[o.primary == 1].groupby("split").is_photo.sum().to_dict())
print(hashlib.sha256(open(O + "split.csv", "rb").read()).hexdigest())
