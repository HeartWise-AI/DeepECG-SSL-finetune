"""DeepACO signal model: per-ECG predictions and test metrics on the paper's Dataset A splits.

Runs the TorchScript 3-head model (WCRv2 backbone; ACO, ACCO, vessel heads) on the
validation and test ECGs of acs_v6_final_labels.csv (in_database_A == 1), joins png_path so
the output lines up with the image-model table, and writes test metrics with
validation-Youden thresholds and a patient-level cluster bootstrap (1,000 resamples, seed 123).

Output columns aco_pred / acco_pred match `ACO paper/tables/figure3_performance.py`.

    python scripts/deepaco_signal_test_predictions.py \
        --model /media/data1/models/DeepECG-SSL/acs_3head/acs_acco_vessel_3head.ts.pt \
        --out /media/data1/models/DeepECG-SSL/acs_3head/test_predictions_2026-12-17
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

SCALE = 0.00488  # MUSE ADC -> mV
VES = ["LAD", "RCA", "LCX", "Left_Main"]
LABELS = "/media/data1/datasets/DeepECG/acs_v6_final_labels.csv"
PNG_BRIDGE = "/media/data1/datasets/DeepECG/acs_v6_split_labels_png.csv"


def load(p):
    a = np.asarray(np.load(p)).squeeze()
    if a.shape == (2500, 12):
        a = a.T
    return np.nan_to_num(a.astype(np.float32)) * SCALE


def predict(model, sub, bs=128):
    outs = []
    with ThreadPoolExecutor(24) as ex, torch.no_grad():
        for i in range(0, len(sub), bs):
            X = np.stack(list(ex.map(load, sub.npy_path[i:i + bs])))
            a, c, v = [t.float().cpu().numpy() for t in model(torch.from_numpy(X).cuda())]
            outs.append(np.concatenate([a.reshape(len(X), -1), c.reshape(len(X), -1), v.reshape(len(X), -1)], 1))
    return np.concatenate(outs)  # outputs are already probabilities


def cboot(df, y, p, f, rng, n=1000):
    g = df.groupby("new_PatientID").indices
    keys = np.array(list(g)); Y = df[y].values; P = df[p].values; r = []
    for _ in range(n):
        idx = np.concatenate([g[k] for k in rng.choice(keys, len(keys), True)])
        if 0 < Y[idx].sum() < len(idx):
            r.append(f(Y[idx], P[idx]))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return [round(f(Y, P), 3), round(lo, 3), round(hi, 3)]


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return float(th[np.argmax(tpr - fpr)])


def op(y, p, thr):
    pr = p >= thr; y = y == 1
    tp, fp = int((pr & y).sum()), int((pr & ~y).sum())
    fn, tn = int((~pr & y).sum()), int((~pr & ~y).sum())
    return dict(threshold=round(thr, 4), sensitivity=round(tp / (tp + fn), 3), specificity=round(tn / (tn + fp), 3),
                ppv=round(tp / (tp + fp), 3), npv=round(tn / (tn + fn), 3), tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="TorchScript 3-head model (.ts.pt)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(LABELS, low_memory=False)
    df = df[df.in_database_A == 1]
    bridge = pd.read_csv(PNG_BRIDGE, usecols=["npy_path", "png_path"], low_memory=False).drop_duplicates("npy_path")
    model = torch.jit.load(args.model, map_location="cuda").eval()

    preds = {}
    for split in ["val", "test"]:
        sub = df[df.Split == split].reset_index(drop=True); t0 = time.time()
        P = predict(model, sub)
        o = sub[["npy_path", "new_PatientID", "Examen", "Split", "ACS", "ACCO", "AICO"] + VES
                + ["in_database_B", "in_database_Bprime"]].rename(columns={"ACS": "ACO"})
        o["aco_pred"] = P[:, 0]; o["acco_pred"] = P[:, 1]
        for k, v in enumerate(VES):
            o[f"p_{v}"] = P[:, 2 + k]
        o = o.merge(bridge, on="npy_path", how="left")
        assert o.png_path.notna().all(), "missing png_path"
        o = o[["png_path"] + [c for c in o.columns if c != "png_path"]]
        o.to_parquet(out / f"deepaco_signal_preds_{split}.parquet", index=False)
        o.to_csv(out / f"deepaco_signal_preds_{split}.csv", index=False)
        preds[split] = o
        print(split, len(o), f"{time.time() - t0:.0f}s", flush=True)

    v, t = preds["val"], preds["test"]; rng = np.random.default_rng(123)
    R = {"model": args.model, "ci": "patient-level cluster bootstrap, 1000 resamples, seed 123",
         "threshold_source": "validation Youden"}
    R["detection"] = dict(n=len(t), events=int(t.ACO.sum()),
                          auroc=cboot(t, "ACO", "aco_pred", roc_auc_score, rng),
                          auprc=cboot(t, "ACO", "aco_pred", average_precision_score, rng),
                          **op(t.ACO.values, t.aco_pred.values, youden(v.ACO, v.aco_pred)))
    vb, tb = v[v.ACO == 1], t[t.ACO == 1]
    R["completeness"] = dict(n=len(tb), events=int(tb.ACCO.sum()),
                             auroc=cboot(tb, "ACCO", "acco_pred", roc_auc_score, rng),
                             auprc=cboot(tb, "ACCO", "acco_pred", average_precision_score, rng),
                             **op(tb.ACCO.values, tb.acco_pred.values, youden(vb.ACCO, vb.acco_pred)))
    tc = t[t.ACCO == 1]
    top = np.array(VES)[tc[[f"p_{x}" for x in VES]].values.argmax(1)]
    R["culprit_in_ACCO"] = {k: dict(n=len(tc), events=int(tc[k].sum()),
                                    auroc=cboot(tc, k, f"p_{k}", roc_auc_score, rng),
                                    top1=round(float((top[tc[k].values == 1] == k).mean()), 3)) for k in VES}
    json.dump(R, open(out / "test_metrics.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
