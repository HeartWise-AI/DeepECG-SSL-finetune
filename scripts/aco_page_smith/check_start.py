"""The rebuilt start model must reproduce the published v2.0 scores on MHI validation (10 s signals)."""

import numpy as np
import pandas as pd
import train
from sklearn.metrics import roc_auc_score

if __name__ == "__main__":
    net = train.build()
    X, d = train.mhi("val")
    p = pd.read_parquet(train.M_NAS + "acs_3head/test_predictions_2026-12-17/deepaco_signal_preds_val.parquet")
    ref = pd.read_csv("/media/data1/datasets/DeepECG/acs_v6_final_labels.csv", low_memory=False)
    ref = ref[(ref.in_database_A == 1) & (ref.Split == "val")].reset_index(drop=True)
    pub = ref.npy_path.map(p.drop_duplicates("npy_path").set_index("npy_path").aco_pred).to_numpy()[d.index]
    q = train.predict(net, np.stack([X[i] for i in d.index]).astype(np.float32) * 0.00488)
    e = np.abs(q - pub)
    print(
        "ECGs",
        len(q),
        "unmatched",
        int(np.isnan(pub).sum()),
        "largest difference",
        np.nanmax(e),
        "median",
        np.nanmedian(e),
    )
    a, b = roc_auc_score(d.ACS, q), roc_auc_score(d.ACS, pub)
    print("AUROC", round(a, 4), "published", round(b, 4))
    # single ECGs move by up to 0.03 because the local copy rounds ADC values to integers (0.0024 mV)
    assert abs(a - b) < 0.001 and np.median(e) < 1e-3
