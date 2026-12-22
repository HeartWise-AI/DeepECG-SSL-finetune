"""Fine-tune DeepECG-CLIP (20% fine-tuned, zo59vdxk epoch 30) for ACO on hard cases, pages drawn on the GPU.

Arms: real = MHI training ECGs, hard cases oversampled; gen = the same, 30% of every group replaced by generated
beats (both labels, so being generated says nothing about the label); blog = real + blog training images.
The blog test split is never loaded here. Selection: mean of MHI validation and blog validation AUROC, original images.
Usage: image_train.py {check|real|gen|blog} SEED OUT_DIR   (env: CACHE, SMITH, IMAGE_CACHE, PNG_REPO, GEN)
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_images import W, load  # noqa: E402

sys.path.insert(0, os.environ.get("PNG_REPO", "/volume/DeepECG-PNG") + "/scripts/explainability/beatmodel")
from diff_render import render  # noqa: E402
from utils.registry import ModelRegistry  # noqa: E402

C, SM, D = os.environ["CACHE"], os.environ["SMITH"], "cuda"
BS, STEPS, EVERY, LR = 32, int(os.environ.get("STEPS", 2000)), int(os.environ.get("EVERY", 250)), 1e-5
SHARE = (0.25, 0.20, 0.25, 0.30)  # ACO without ST elevation, other ACO, look-alike with ST elevation, other no-ACO


def read(f):
    im = ImageOps.exif_transpose(Image.open(f))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return np.asarray(im.convert("L").resize((896, 448), Image.BILINEAR))


def images(files):
    with ProcessPoolExecutor(12) as p:
        return np.stack(list(p.map(read, files, chunksize=16)))


def norm(g):  # (B, H, W) in 0-1 -> model input
    m, s = (
        torch.tensor(v, device=g.device)[None, :, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    )
    return (g[:, None] - m) / s


def page(x, rng=None):
    """Signals in mV -> grey pages. With rng: random line width and grid."""
    lw, grid = (1.0, True) if rng is None else (rng.uniform(0.6, 1.8), rng.random() < 0.85)
    im = render(x, lw=lw, grid=bool(grid))
    return im[:, 0] * 0.299 + im[:, 1] * 0.587 + im[:, 2] * 0.114


def distort(g, rng):
    n = len(g)
    r = lambda a: torch.from_numpy(rng.uniform(-a, a, n).astype(np.float32)).to(g.device)  # noqa: E731
    t = torch.zeros(n, 2, 3, device=g.device)
    t[:, 0, 0], t[:, 1, 1], t[:, 0, 1], t[:, 1, 0] = 1 + r(0.08), 1 + r(0.08), r(0.03), r(0.03)
    t[:, 0, 2], t[:, 1, 2] = r(0.04), r(0.04)
    g = F.grid_sample(
        g[:, None], F.affine_grid(t, (n, 1, 448, 896), align_corners=False), padding_mode="border", align_corners=False
    )[:, 0]
    g = (g - 1) * (1 + r(0.35))[:, None, None] + 1 - r(0.1).abs()[:, None, None]
    return (g + torch.randn_like(g) * rng.uniform(0, 0.04)).clamp(0, 1)


def strip(b, rng):
    """One generated beat (12, 250), R peak at sample 70 -> 10 s ECG: random rate, small beat-to-beat changes."""
    rr, out, w = int(rng.integers(150, 260)), np.zeros((12, 3100), np.float32), np.zeros(3100, np.float32)
    win = np.interp(np.arange(250), [0, 15, 170, 249], [0.02, 1, 1, 0.02]).astype(np.float32)
    for s in range(int(rng.integers(5, 5 + rr)), 2800, rr):  # the page is samples 260-2760
        a = s + int(rng.integers(-3, 4))
        out[:, a : a + 250] += b * rng.uniform(0.95, 1.05) * win
        w[a : a + 250] += win
    out, w = out[:, 260:2760], w[260:2760]
    t = np.arange(2500) / 250
    wander = rng.normal(0, 0.03, (12, 1)) * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t + rng.uniform(0, 6))
    return out / np.maximum(w, 0.05) + wander + rng.normal(0, 0.006, (12, 2500))


def main(arm, seed, out):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ModelRegistry.create("dinov3_vitb16_clip", num_classes=1, pretrained=True, hf_name=W + "w/hf", dropout_rate=0.1,
                               training_mode="partial", unfreeze_top_n=4, pos_embed_rescale="off")  # fmt: skip
    net.load_state_dict(load(W + "w/ft20.pth", ["model_state_dict", "model"]), strict=True)
    net = net.to(D)

    @torch.no_grad()
    def predict(g):
        net.eval()
        o = []
        for i in range(0, len(g), 64):
            with torch.autocast(D, torch.bfloat16):
                o.append(
                    net(norm(torch.from_numpy(g[i : i + 64]).to(D).float() / 255)).float().reshape(-1).cpu().numpy()
                )
        return np.concatenate(o)

    m = pd.read_parquet(C + "/lab_val.parquet").reset_index(drop=True)
    ste = pd.read_parquet(C + "/ste_val.parquet").set_index("i").ste.reindex(range(len(m))).to_numpy()
    y = m.ACS.to_numpy()
    hard = np.where(y == 1, ste == 0, ste == 1)
    k = np.flatnonzero((y == 1) | hard | (np.random.default_rng(0).random(len(m)) < 0.25))
    # weights undo the enrichment, so the AUROC is that of the whole validation split up to sampling noise
    wt = np.where((y == 1) | hard, 1.0, 4.0)[k]
    b = pd.read_csv(SM + "/aco_split_v1/split.csv", dtype={"image_id": str})
    b = b[b.label_conflict == 0]
    bv, bt = b[b.split == "val"], b[b.split == "train"].reset_index(drop=True)
    Vm, Vb = images([f"{W}val/{i}.png" for i in k]), images([f"{C}/img/{i}.png" for i in bv.image_id])

    def evaluate(step):
        p, q = predict(Vm), predict(Vb)
        a = dict(step=step, mhi=roc_auc_score(y[k], p, sample_weight=wt), hard=roc_auc_score(y[k][hard[k]], p[hard[k]]))
        a["blog"] = roc_auc_score(bv.aco, q)
        a["score"] = (a["mhi"] + a["blog"]) / 2
        print(json.dumps({c: round(float(v), 4) for c, v in a.items()}), flush=True)
        return a, p, q

    base, p0, _ = evaluate(0)
    if arm == "check":  # the GPU pages must give the same answers as the real ones
        X = np.load(C + "/X_val.npy", mmap_mode="r")
        for lw in (0.6, 1.0, 1.4):
            g = [render(torch.from_numpy(X[i].astype(np.float32) * 0.00488)[None].to(D), lw=lw) for i in k]
            g = torch.cat([v[:, 0] * 0.299 + v[:, 1] * 0.587 + v[:, 2] * 0.114 for v in g])
            p = predict((g * 255).round().byte().cpu().numpy())
            print(
                "line",
                lw,
                "AUROC",
                round(roc_auc_score(y[k], p, sample_weight=wt), 4),
                "correlation with real pages",
                round(np.corrcoef(p, p0)[0, 1], 4),
                flush=True,
            )
            Image.fromarray((g[0] * 255).byte().cpu().numpy()).save(f"{out}/page_{lw}.png")
        Image.fromarray(Vm[0]).save(f"{out}/page_real.png")
        return
    X, t = np.load(C + "/X_train.npy", mmap_mode="r"), pd.read_parquet(C + "/lab_train.parquet").reset_index(drop=True)
    ok = np.load(C + "/ok_train.npy") == 1
    st, yt = (
        pd.read_parquet(C + "/ste_train.parquet").set_index("i").ste.reindex(range(len(t))).to_numpy(),
        t.ACS.to_numpy(),
    )
    groups = [np.flatnonzero(ok & (yt == a) & (st == s)) for a, s in ((1, 0), (1, 1), (0, 1), (0, 0))]
    G = np.load(os.environ["GEN"]) if arm == "gen" else None  # keys c0..c3, (n, 12, 250) mV
    Bt = images([f"{C}/img/{i}.png" for i in bt.image_id]) if arm == "blog" else None
    pb = 1 / bt.groupby("case_group").image_id.transform("size").to_numpy()
    par = [p for p in net.parameters() if p.requires_grad]
    print(
        arm, "groups", [len(g) for g in groups], "trainable M", round(sum(p.numel() for p in par) / 1e6, 1), flush=True
    )
    gen = {c: G[f"c{c}"] for c in range(4)} if G is not None else None
    opt = torch.optim.AdamW(par, lr=LR, weight_decay=1e-2)
    log, best, t0 = [base], -1.0, time.time()
    for step in range(1, STEPS + 1):
        net.train()
        nb, xs, ys = (BS // 4 if arm == "blog" else 0), [], []
        for c, n in enumerate(rng.multinomial(BS - nb, SHARE)):
            for i in rng.choice(groups[c], n):
                if gen is not None and rng.random() < 0.3:
                    xs.append(strip(gen[c][rng.integers(len(gen[c]))], rng))
                else:
                    xs.append(X[i].astype(np.float32) * 0.00488)
                ys.append(float(c < 2))
        g = page(torch.from_numpy(np.stack(xs).astype(np.float32)).to(D), rng)
        if nb:
            j = rng.choice(len(bt), nb, p=pb / pb.sum())
            g = torch.cat([g, torch.from_numpy(Bt[j]).to(D).float() / 255])
            ys += list(bt.aco.to_numpy()[j].astype(float))
        if rng.random() < 0.75:
            g = distort(g, rng)
        for o in opt.param_groups:
            o["lr"] = LR * min(1, step / 100) * max(0.05, 1 - step / STEPS)
        with torch.autocast(D, torch.bfloat16):
            z = net(norm(g)).reshape(-1)
        loss = F.binary_cross_entropy_with_logits(z.float(), torch.tensor(ys, device=D, dtype=torch.float32))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if step % EVERY == 0:
            a, p, q = evaluate(step)
            log.append(a)
            print(f"loss {loss.item():.3f}  {(time.time() - t0) / step:.2f} s/step", flush=True)
            if a["score"] > best:
                best = a["score"]
                np.savez(out + "/val_scores.npz", row=k, mhi=p, blog_id=bv.image_id.to_numpy(str), blog=q)
                torch.save({"model_state_dict": net.state_dict(), "arm": arm, "seed": seed, "val": a}, out + "/best.pt")
    pd.DataFrame(log).to_csv(out + "/val_log.csv", index=False)
    print("DONE", arm, seed, round(best, 4))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
