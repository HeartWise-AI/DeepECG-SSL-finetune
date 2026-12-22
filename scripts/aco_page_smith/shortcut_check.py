import sys

sys.path.insert(0, "/volume/wt/ssl-aco-smith/scripts/aco_page_smith")
import page_cut as pc, numpy as np, pandas as pd, cv2
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

C = S = "/volume/str_pipeline/smith_aco/"
B = C + "cache/blog/"
d = pd.read_csv(B + "aco_split_v1/split.csv", dtype={"image_id": str})
z = {}
for b in ("primary", "extended"):
    z.update(np.load(B + f"digitized_r4plus_2026-12-22/signals_{b}.npz"))
st = pd.read_csv(
    "/media/data1/datasets/DeepACO/smith_ecg_blog/digitized_r4plus_2026-12-22/status.csv", dtype={"key": str}
).set_index("key")
l = pd.read_csv(
    "/media/data1/datasets/DeepACO/smith_ecg_blog/aco_validation_v1/labels.csv",
    dtype={"image_id": str},
    usecols=["image_id", "post_date"],
).set_index("image_id")
F = []
for k in d.image_id:
    s = z[k]
    f = np.isfinite(s)
    im = cv2.imread(C + f"cache/img/{k}.png")
    h, w = im.shape[:2]
    F.append(
        [
            *f.mean(1),
            *[f[:, i * 625 : (i + 1) * 625].mean() for i in range(8)],
            h,
            w,
            w / h,
            im.mean(),
            im.std(),
            *im.mean((0, 1)),
            st.layout_matching_cost[k] if np.isfinite(st.layout_matching_cost[k]) else 9,
            st.route[k] == "fallback",
            d.set_index("image_id").is_photo[k],
            int(str(l.post_date[k])[:4]),
        ]
    )
F = np.nan_to_num(np.array(F, float))
tr = (d.split == "train").values
te = ((d.split == "test") & (d.primary == 1)).values
y = d.aco.values
for n, c in (
    ("missing-signal pattern only", slice(0, 20)),
    ("image size, colour, layout fit, photo", slice(20, 31)),
    ("post year only", slice(31, 32)),
    ("all of these", slice(0, 32)),
):
    a = (
        make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        .fit(F[tr][:, c], y[tr])
        .predict_proba(F[te][:, c])[:, 1]
    )
    r = (
        RandomForestClassifier(500, min_samples_leaf=5, random_state=0, n_jobs=8)
        .fit(F[tr][:, c], y[tr])
        .predict_proba(F[te][:, c])[:, 1]
    )
    print(f"{n}: logistic {roc_auc_score(y[te],a):.2f}, forest {roc_auc_score(y[te],r):.2f}")
p = pd.read_csv(C + "test_v1/predictions.csv", dtype={"image_id": str})
p = p[p.primary == 1]
for m in ("v2.0", "both", "mhi", "smith"):
    f, t, _ = roc_curve(p.aco, p["p_" + m], drop_intermediate=False)
    print(m, "sensitivity at 80% specificity", round(t[f <= 0.2].max(), 2), " at 90%", round(t[f <= 0.1].max(), 2))
