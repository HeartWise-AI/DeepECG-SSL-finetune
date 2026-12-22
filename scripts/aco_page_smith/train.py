"""Fine-tune the DeepACO signal model (v2.0, 3 heads) on printed-page signals. Arms: mhi, smith, both.

Same steps, optimiser and selection rule in every arm; the Smith test split is never loaded here.
MHI batches oversample occlusions without ST elevation and look-alikes with it.
Arms mhi_ctrl, mhi_look, both_look: SEED also picks the look-alike patients (fold SEED % 3) left out of training and
scored at the end. mhi_look and both_look add the look-alikes and keep only the last occlusion ECG within 24 h.
mhi_ctrl is the old data with the same patients left out; it and mhi_look never use the blog to choose a checkpoint.
Usage: train.py ARM SEED OUT_DIR   (env: CACHE = MHI arrays, SMITH = blog folder, LOOK = look-alike folder)
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_cut as pc  # noqa: E402

BS, LR = 96, 2e-5
STEPS, EVERY = int(os.environ.get("STEPS", 3000)), int(os.environ.get("EVERY", 250))
CACHE, SMITH = os.environ.get("CACHE", ""), os.environ.get("SMITH", "")
LOOK = os.environ.get("LOOK", "")
M = os.environ.get("MODELS", "/media/data1/models/DeepECG-SSL") + "/"
M_NAS = "/media/data1/models/DeepECG-SSL/"
VES = ["LAD", "RCA", "LCX", "Left_Main"]
SHARE = (0.20, 0.20, 0.20, 0.40)  # ACO without ST elevation, other ACO, look-alike with ST elevation, other no-ACO
# with look-alikes: the four groups above, then LBBB/paced with ACO, then look-alikes without ACO
SHARE_LOOK = (0.18, 0.17, 0.20, 0.25, 0.05, 0.15)


class ThreeHead(nn.Module):
    def __init__(self, base, d=768):
        super().__init__()
        self.base = base
        self.h_acs, self.h_acco, self.h_ves = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, 4)

    def forward(self, source):
        from fairseq_signals.models.ecg_transformer import ECGTransformerFinetuningModel

        r = ECGTransformerFinetuningModel.forward(self.base, source=source)
        x = self.base.final_dropout(r["x"])
        if r["padding_mask"] is not None and r["padding_mask"].any():
            x = x.masked_fill(r["padding_mask"].unsqueeze(-1), 0.0)
        f = x.sum(1) / (x != 0).sum(1).clamp(min=1)
        return self.h_acs(f)[:, 0], self.h_acco(f)[:, 0], self.h_ves(f)


def build(weights=M + "acs_3head/best_model.pt"):
    from fairseq_signals.utils import checkpoint_utils

    # the encoder file named in this checkpoint is gone; all weights are replaced by v2.0 below
    f = M + "wcr-v2/deepecg-ssl-v2-amp-preserved-ft77-best.pt"
    b = checkpoint_utils.load_model_and_task(f, arg_overrides={"no_pretrained_weights": True})[0]
    b = b[0] if isinstance(b, list) else b
    b.num_updates = 10**9
    b.proj = nn.Linear(768, 1)  # not used by the three heads; same shape as in v2.0
    net = ThreeHead(b)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    return net.cuda()


def smith(split):
    d = pd.read_csv(SMITH + "/aco_split_v1/split.csv", dtype={"image_id": str})
    d = d[(d.split == split) & (d.label_conflict == 0)].reset_index(drop=True)
    z = {}
    for b in ("primary", "extended"):
        z.update(np.load(f"{SMITH}/digitized_r4plus_2026-12-22/signals_{b}.npz"))
    return np.stack([pc.from_digitizer(z[k]) for k in d.image_id]), d


def mhi(split):
    X = np.load(f"{CACHE}/X_{split}.npy", mmap_mode="r")
    d = pd.read_parquet(f"{CACHE}/lab_{split}.parquet").reset_index(drop=True)
    d["ste"] = pd.read_parquet(f"{CACHE}/ste_{split}.parquet").set_index("i").ste
    return X, d[np.load(f"{CACHE}/ok_{split}.npy") == 1]


@torch.no_grad()
def predict(net, X):
    net.eval()
    o = []
    for i in range(0, len(X), 256):
        with torch.autocast("cuda", torch.float16):
            o.append(net(torch.from_numpy(X[i : i + 256]).cuda())[0].float().sigmoid().cpu().numpy())
    return np.concatenate(o)


def timing(split, lab):
    """Database A rows of the timing table, in the order of the cached signals."""
    t = pd.read_parquet(LOOK + "/database_A_timing.parquet")
    t = t[t.Split == split].reset_index(drop=True)
    assert len(t) == len(np.load(f"{CACHE}/ok_{split}.npy")) and (t.ACS[lab.index] == lab.ACS).all()
    return t.loc[lab.index]


def looks():
    d = pd.read_parquet(LOOK + "/lookalikes.parquet")
    x = np.load(LOOK + "/signals.npy").astype(np.float32) * 0.00488
    assert len(d) == len(x)
    d["kind"] = d.grp
    bbb = d.grp.isin(["lbbb", "paced"])
    d.loc[bbb, "kind"] = d.grp + np.where(d.Urgency == "Urgent", "_urgent", "_other")
    return x, d


def cuda(q):
    return torch.from_numpy(np.asarray(q, np.float32)).cuda()


def main(arm, seed, out):
    assert arm in ("mhi", "smith", "both", "mhi_ctrl", "mhi_look", "both_look")
    fold, look = seed % 3, arm.endswith("_look")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build()
    Sv, sv = smith("val")
    Mv, mv = mhi("val")
    cut = pc.visible("3x4+1")
    full = np.stack([Mv[i] for i in mv.index]).astype(np.float32) * 0.00488
    page = np.stack([pc.finish(x, cut) for x in full])
    if fold_out := "_" in arm:
        Lx, ld = looks()
        tv = timing("val", mv)
        clean = tv.keep.to_numpy()
        hard_v = clean & (np.where(mv.ACS == 1, mv.ste == 0, mv.ste == 1))
        print("clean validation", clean.sum(), "ACO", int(mv.ACS[clean].sum()), "hard", hard_v.sum(), flush=True)
    if arm != "smith":
        Mt, mt = mhi("train")
        if fold_out:
            t = timing("train", mt)
            mt = mt[(t.fold != fold) & (t.keep | (not look))]
        hard = np.where(mt.ACS == 1, mt.ste == 0, mt.ste == 1)
        groups = [mt.index[(mt.ACS == a) & (hard == h)].to_numpy() for a in (1, 0) for h in (True, False)]
        lab = mt[["ACS", "ACCO"] + VES + ["anyvessel"]].astype(np.float32).reindex(range(len(Mt))).to_numpy()
        if look:
            lt = ld[(ld.Split == "train") & (ld.fold != fold)]
            lab_look = lt[["ACS", "ACCO"] + VES + ["anyvessel"]].astype(np.float32).reindex(range(len(ld))).to_numpy()
            groups += [lt.index[lt.ACS == 1].to_numpy(), lt.index[lt.ACS == 0].to_numpy()]
            kind = lt.kind[lt.ACS == 0]
            p_look = (1 / kind.map(kind.value_counts())).to_numpy()
            p_look = p_look / p_look.sum()
            print("look-alikes", kind.value_counts().to_dict(), flush=True)
        print("MHI groups", [len(g) for g in groups], flush=True)
    if arm in ("smith", "both", "both_look"):
        St, st = smith("train")
        ps = 1 / st.groupby("case_group").image_id.transform("size").to_numpy()
        ps = ps / ps.sum()
        print("Smith training ECGs", len(st), "cases", st.case_group.nunique(), flush=True)
    n_s = {"smith": BS, "both": BS // 4, "both_look": BS // 4}.get(arm, 0)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=5e-3)
    scaler, bce = torch.amp.GradScaler("cuda"), nn.BCEWithLogitsLoss(reduction="none")

    def evaluate(step):
        a = dict(step=step, smith_val=roc_auc_score(sv.aco, predict(net, Sv)))
        a["mhi_val_page"] = roc_auc_score(mv.ACS, predict(net, page))
        a["mhi_val_full"] = roc_auc_score(mv.ACS, predict(net, full))
        a["score"] = (a["smith_val"] + a["mhi_val_page"]) / 2
        if fold_out:
            s = predict(net, page)
            a["clean_page"] = roc_auc_score(mv.ACS[clean], s[clean])
            a["clean_hard"] = roc_auc_score(mv.ACS[hard_v], s[hard_v])
            if arm.startswith("mhi"):
                a["score"] = (a["clean_page"] + a["clean_hard"]) / 2
        print(json.dumps({k: round(float(v), 4) for k, v in a.items()}), flush=True)
        return a

    log, best, t0 = [evaluate(0)], -1.0, time.time()
    for step in range(1, STEPS + 1):
        net.train()
        x, y = [], []  # y: ACO, ACCO, 4 vessels, mask ACCO, mask vessels
        if n_s < BS:
            for n, (g, k) in enumerate(zip(groups, rng.multinomial(BS - n_s, SHARE_LOOK if look else SHARE))):
                for i in rng.choice(g, k, p=p_look if n == 5 else None):
                    s = Lx[i] if n > 3 else Mt[i].astype(np.float32) * 0.00488
                    x.append(s if rng.random() < 0.25 else pc.augment(s, rng))
                    r = lab_look[i] if n > 3 else lab[i]
                    y.append([*r[:6], 1.0, float(r[0] == 1 and r[6] == 1)])
        for i in rng.choice(len(st), n_s, p=ps) if n_s else ():
            s = St[i] * rng.uniform(0.92, 1.08)
            if rng.random() < 0.3:
                s[rng.choice(12, int(rng.integers(1, 4)), replace=False)] = 0
            x.append(s)
            y.append([float(st.aco[i])] + [0.0] * 7)
        y = cuda(y)
        for g in opt.param_groups:
            g["lr"] = LR * min(1, step / 200) * max(0.05, 1 - step / STEPS)
        with torch.autocast("cuda", torch.float16):
            la, lc, lv = net(cuda(np.stack(x)))
            loss = bce(la, y[:, 0]).mean() + 0.5 * (bce(lc, y[:, 1]) * y[:, 6]).mean()
            loss = loss + 0.5 * (bce(lv, y[:, 2:6]).mean(1) * y[:, 7]).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % EVERY == 0:
            log.append(evaluate(step))
            print(f"loss {loss.item():.3f}  {(time.time() - t0) / step:.2f} s/step", flush=True)
            if log[-1]["score"] > best:
                best = log[-1]["score"]
                torch.save(
                    {"model_state_dict": net.state_dict(), "arm": arm, "seed": seed, "val": log[-1]}, out + "/best.pt"
                )
    pd.DataFrame(log).to_csv(out + "/val_log.csv", index=False)
    if fold_out:
        net.load_state_dict(torch.load(out + "/best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
        o = dict(val_page=predict(net, page), val_full=predict(net, full), val_index=mv.index.to_numpy())
        o["look_full"] = predict(net, Lx)
        o["look_page"] = predict(net, np.stack([pc.finish(x, cut) for x in Lx]))
        o["look_heldout"] = ((ld.fold == fold) | (ld.Split == "val")).to_numpy()
        np.savez(out + "/scores.npz", **o)
    print("DONE", arm, seed, round(best, 4))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
