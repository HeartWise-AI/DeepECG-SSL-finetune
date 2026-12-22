import sys

sys.path.insert(0, "/volume/wt/ssl-aco-smith/scripts/aco_page_smith")
import numpy as np, pandas as pd, cv2, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = "/volume/str_pipeline/smith_aco/"
p = pd.read_csv(C + "test_v1/predictions.csv", dtype={"image_id": str})
z = np.load(C + "cache/blog/digitized_r4plus_2026-12-22/signals_primary.npz")
l = pd.read_csv(
    "/media/data1/datasets/DeepACO/smith_ecg_blog/aco_validation_v1/labels.csv", dtype={"image_id": str}
).set_index("image_id")
p = p[(p.primary == 1) & (p.layout.isin(["3x4", "3x4+rhythm"]))].copy()
neg = p[p.aco == 0]
for m in ("v2.0", "both"):
    p["r_" + m] = [(neg["p_" + m] < v).mean() for v in p["p_" + m]]  # share of no-ACO test ECGs scored lower
hi = lambda m: p["r_" + m] >= 0.8
g = {
    "Occlusion: missed before, caught now": (p.aco == 1) & ~hi("v2.0") & hi("both"),
    "No occlusion: false alarm before, fixed now": (p.aco == 0) & hi("v2.0") & ~hi("both"),
    "Occlusion: still missed": (p.aco == 1) & ~hi("v2.0") & ~hi("both"),
    "No occlusion: new false alarm": (p.aco == 0) & ~hi("v2.0") & hi("both"),
}
print({k: int(v.sum()) for k, v in g.items()})
pick = [(k, p[v].sample(1, random_state=3).iloc[0]) for k, v in g.items()]
L = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
for n, (t, r) in enumerate(pick):
    k = r.image_id
    fig, a = plt.subplots(1, 2, figsize=(17, 5.2), facecolor="white")
    I = cv2.imread(C + f"cache/img/{k}.png")[..., ::-1]
    a[0].imshow(I[int(0.03 * len(I)) :] if n == 0 else I)
    a[0].axis("off")
    a[0].set_title("Image from the blog", fontsize=12)
    s = z[k]
    for i in range(12):
        c, q = i // 3, i % 3
        x = np.arange(5000) / 500
        v = s[i].copy()
        w = (x >= c * 2.5) & (x < (c + 1) * 2.5)
        v = np.where(w, v - np.nanmedian(np.where(w, v, np.nan)) if np.isfinite(v[w]).any() else np.nan, np.nan)
        a[1].plot(x, v - q * 2.2, "k", lw=0.8)
        a[1].text(c * 2.5 + 0.05, -q * 2.2 + 0.85, L[i], fontsize=9, color="#b0003a")
    a[1].set_xticks(np.arange(0, 10.1, 0.2), minor=True)
    a[1].set_yticks(np.arange(-5.5, 1.6, 0.5), minor=True)
    a[1].grid(which="minor", color="#f3c9cf", lw=0.5)
    a[1].set_xlim(0, 10)
    a[1].set_ylim(-5.6, 1.5)
    a[1].set_xticks([])
    a[1].set_yticks([])
    a[1].set_title("What the digitizer read (signal given to the model)", fontsize=12)
    fig.suptitle(
        f'{t}\nScore rank among no-occlusion ECGs: before {100*r["r_v2.0"]:.0f}%, now {100*r.r_both:.0f}%  (80% or more = flagged)',
        fontsize=14,
        y=1.03,
    )
    fig.text(
        0.01,
        -0.03,
        f"Dr. Smith's ECG Blog, CC BY-NC 4.0: {l.post_url[k]}   Blog label, not reviewed by a cardiologist.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(C + f"examples/example_{n+1}.png", dpi=110, bbox_inches="tight")
    print(n + 1, t, k, l.final_diagnosis[k])
