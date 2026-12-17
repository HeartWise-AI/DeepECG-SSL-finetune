# wcr_afib_5y seed replicates (JACC: Advances JADV111826, R2.7)

These are the scripts used on 2026-12-10 to refit `heartwise/wcr_afib_5y` with new random seeds. They give a benchmark for how much predictions vary between training runs.

- **`run.sh`**: short test run used to diagnose the stall (600 updates, quick validation).
- **`train_full.sh`** and **`train_full_2ep.sh`**: full fine-tunes with the released recipe (4 or 2 epochs). They use code that includes the focal-loss fix (#11) but not the clip/warmup config defaults (#12).
- **`infer.sh`**: test-set logits, written to `outputs_test.npy` as a raw float32 memmap in test-parquet order.
- **`analyze.py`**: AUROC and AUPRC with patient-bootstrap CIs, pairwise Spearman correlation, tertile kappa (linear and quadratic), and the seed ensemble.

Paths are hard-coded for container 62875bac5686:
- code: `/volume/wt/focal-fix`
- outputs: `/volume/afib_seeds_fixed`

Weights:
- NAS: `/media/data1/models/DeepECG-SSL/wcr_afib_5y_seeds/`
- Hugging Face: `heartwise/wcr_afib_5y_seeds` (public)

The results and decisions are in `HANDOFF.md`.
