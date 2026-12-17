# Handoff: WCR v2 EchoNext-12 and incident-AF models

This handoff is for whoever picks up the DeepECG-SSL WCR v2 fine-tunes next. Its last update was
2026-11-15. The full record is
[`docs/WCRV2_MULTITASK_RETRAIN_PLAN.md`](docs/WCRV2_MULTITASK_RETRAIN_PLAN.md), which covers data
building, results, reproduction and inference. This file (last update 2026-11-16) lists what is finished, what is still open,
and the traps that cost time.

## State

All of this work is merged on `main`. No open branches or running jobs belong to it.

| PR | Merged | What |
|---|---|---|
| #6 (`d999d19`) | 2026-10-06 | Two WCR v2 fine-tunes with age/sex inputs, NaN-masked BCE, dataset builders, eval with paired baselines, standalone inference, smoke test |
| #8 (`bb39014`) | 2026-10-14 | ONNX export for the auxiliary-input models (`scripts/export_wcrv2_aux_onnx.py`); only the AF model has been exported |
| #9 (`980e705`) | 2026-10-27 | Config and checkpoint loading works on newer Python/omegaconf (3.11+, omegaconf ≥ 2.1) and still on the 3.9 venv; BCE macro-AUC logging fixed |

## Delivered models (NAS, safe)

W&B (entity `mhi_ai`): EchoNext-12 `wcrv2-echonext12/3nw75t2x`, AF v2 `wcrv2-afib/nj4rqc3b`, AF v1
`wcrv2-afib/37a7l7qf`, waveform-only control `wcrv2-echonext12/70xueqhr`. They were logged offline and
synced on 2026-11-15.

| Model | Folder under `/media/data1/models/DeepECG-SSL/` | Test AUROC | Notion card |
|---|---|---|---|
| EchoNext-12 (12 labels, age + sex) | `DeepECG_SSL_WCRv2_EchoNext12_v1/` | SHD composite 0.852 EchoNext / 0.763 MHI (v6: 0.829 / 0.726); LVEF ≤ 45 0.918 | [link](https://app.notion.com/p/3f10855e87b6810bb16ee25dc90ea3eb) |
| Incident AF 2 y + 5 y (age + sex) | `DeepECG_SSL_WCRv2_AFib_v2/` (includes ONNX) | 5 y 0.758 vs deployed WCR v1 `wcr_afib_5y` 0.744 on the same 130K MHI rows | [link](https://app.notion.com/p/3f10855e87b68115905be274af70088e) |

Each folder holds `checkpoint_best.pt`, `labels.json` (label order, age mean/std), configs, `eval/`,
`train.log`, `infer_wcrv2_aux.py` and a README. `DeepECG_SSL_WCRv2_AFib_v1` is superseded by v2.

## Open items, roughly in priority order

1. **AF model on deepECG.ai (2026-11-16).** The platform already runs this exact AF v2 ONNX as
   `deepecg_afib` (deepECG-AI #716/#718, pilot users only through the access policy). Its 0.5
   placeholder cut-off is replaced in deepECG-AI #824 (draft, Jacques reviewing) by validation
   specificity-90 % thresholds chosen by Robert: 5 y 0.1774 (test sens 0.40, spec 0.90, PPV 0.31),
   2 y 0.1247. Analysis: `eval/thresholds_2026-11-16/` in the AF NAS folder. Next: merge #824,
   redeploy model-diagnosis-api, enable the policy for the pilot cardiologists.
2. **Hugging Face.** Done for AF: private `heartwise/WCRv2_AFIB_2Y_5Y_AgeSex` (ONNX, config with
   thresholds, `inference.py`, Dockerfile; Docker build untested). EchoNext-12 has no HF mirror yet,
   and its thresholds in `eval/` are still test-set picks.
3. **EchoNext-12 operating thresholds.** Pick them on the validation set before any deployment.
4. **ONNX for EchoNext-12.** Run `scripts/export_wcrv2_aux_onnx.py` on the EchoNext-12 folder, the
   same way the AF model was exported.
5. **Low-EF model.** The 16-head multi-task run `data/runs/wcrv2_mt_v1` (1 epoch, val macro AUROC
   0.827, LVEF ≤ 40 0.947) is a starting point. It exists **only on container-local `/volume`**, so
   copy it to the NAS if you want to keep it.

## Settled, do not re-derive

- **No WCR v2 incident-AF model existed before this work.** The deployed `wcr_afib_5y.pt` uses the
  WCR v1 encoder, as its checkpoint config shows.
- **Full fine-tuning peaks within 1–2 epochs** at lr 1e-5 and then overfits. Use lr 5e-6 and
  validate every 1 000 updates; this is how AF v2 beat v1.
- **MHI echo labels come from the v1.6 `echonext_*` columns.** Other label files collapse MHI aortic
  stenosis to AUROC 0.50.
- **The AF cohort follows the EHJ 2024 definition:** sinus ECGs, no prevalent AF, and no minimum
  follow-up for negatives (660,764 MHI ECGs, 5 y prevalence 10 %). The Notion iAF5 cohort (96K) is a
  subset of it, and its rows are scored separately in the eval.
- **Age and sex add little.** EchoNext-12 vs an identically trained waveform-only model
  (`ablation_waveform_only/` in its NAS folder): MHI SHD composite 0.763 vs 0.758, +0.005 (95 % CI
  +0.003 to +0.008, patient bootstrap); no single label moves meaningfully. The AF model gains nothing
  from them (withheld at inference: Δ −0.000). Its +0.014 over WCR v1 (CI +0.009 to +0.019) comes from
  the waveform. Still pass age and sex when known; `scripts/ablate_aux_inputs.py` reproduces this.

## Traps

- **`/volume` is local NVMe and dies with the container.** That includes the datasets under `data/`
  (`wcrv2_multitask` 100 GB, `wcrv2_afib` 89 GB, `wcrv2_echonext12` 48 GB) and `data/runs/`. They can
  be rebuilt with the commands in section 6 of the plan doc. Models that matter are already on the NAS.
- **Use the Python 3.9 venv to train.** System Python 3.12 does not run fairseq-signals training with
  omegaconf 2.0.x / hydra 1.0.x. Use
  `PYTHONPATH=/volume/DeepECG-SSL-finetune /volume/venvs/fss39/bin/python -m fairseq_cli.hydra_train ...`.
  Console scripts are not installed. PR #9 makes loading and inference work on newer Python as well.
- **`default_factory` in `fairseq_signals/dataclass/configs.py`** works with omegaconf 2.0.6 only
  because `hydra_init` registers `default_factory()`. Keep that pairing if you touch either one.
- **MHI v1.6 label quirks:**
  - AF time deltas are int64 nanoseconds (divide by 8.64e13 for days).
  - `echonext_tr_max_gte_32` is never populated for MHI, so it is masked.
  - `PatientAge` covers only 18.5 % of ECGs. The builder pools DOB per patient to reach about 96 %.
- **Small-file reads from the NAS are slow** (about 30–70 files/s, shared with other users). The
  builder reads val/test from the consolidated arrays, which is about 10× faster.
- **There are no git credentials in the training container.** Pushes for #6 and #9 went through the
  GitHub API (MCP `push_files`), so local branches can look "modified" relative to `main` even when
  they match it. Compare blobs before you discard anything.

## Quick checks

```bash
cd /volume/DeepECG-SSL-finetune
# 2-minute end-to-end train + inference on synthetic data (needs a GPU and the WCR v2 encoder)
PYTHONPATH=$PWD /volume/venvs/fss39/bin/python scripts/tests/smoke_wcrv2_multitask.py --device 0
```

```python
import sys; sys.path.insert(0, "/volume/DeepECG-SSL-finetune/scripts")
from infer_wcrv2_aux import load, predict
m = load("/media/data1/models/DeepECG-SSL/DeepECG_SSL_WCRv2_AFib_v2", device="cuda:0")
probs = predict(m, ecg_mV, age_years, sex_male)   # ecg_mV: (N, 12, 2500) or (N, 2500, 12), 250 Hz; columns = m["labels"]
```

## wcr_afib_5y seed replicates (JACC: Advances JADV111826, R2.7). Done; session paused 2026-12-13

**State: finished.** No jobs are running and no branches are open.

**Why:** the reviewer (R2.7) asked for a benchmark of how much predictions vary from training randomness alone. On Dec 9, Abdulla Shahid (Broad) asked for seed copies of the released WCR v1 model `heartwise/wcr_afib_5y`.

**What was done**
- **Bug found and fixed (PR #11, merged as `c22fe00`).** `binary_focal` computed BCE on `sigmoid(logits)`.
  - Saturated logits then gave exactly zero gradient, so training stalled: gnorm 0, loss 36 = 0.25*100/ln2.
  - The released 2024 run (`achilsowa/.../outputs/2024-10-17/18-33-35`) stalled from update 25 to about 425, escaped by chance, and collapsed again from epoch 5.
  - With the released recipe, 5 of 6 retrains stalled. The BCE now uses `binary_cross_entropy_with_logits`; the loss value is unchanged when not saturated.
- **New config defaults (PR #12, merged as `e8413e6`).** The WCR v1 configs (`diagnosis`, `_acs`, `_afib`, `_bp`, `_fevg`) now use `clip_norm 1.0` and `warmup_updates 500`.
  - To reproduce the released models, override both to 0.
  - No full-epoch comparison against #11 alone has been run yet (open item).
- **Second failure mode, not fixed.** Some seeds collapse to a constant predictor (valid AUROC about 0.50) with healthy gradients: seed 2 (every epoch), seed 6 (epoch 2), seed 3 (epoch 4), and the released run (epoch 5).
  - The good copies peak at epoch 1 or 2.
  - The clip/warmup defaults in #12 are the intended remedy, but they are not yet validated over a full run.
- **Replicates kept:** seeds 3, 4 and 5. Each uses the released recipe plus #11, best checkpoint by valid loss, 4 or 2 epochs. Seeds 2 and 6 were dropped.

**Results on the MHI test set** (132,050 ECGs, 15,533 positives; patient-bootstrap 95% CI):

| Model | AUROC | AUPRC |
|---|---|---|
| Released | 0.742 (0.731-0.751) | 0.316 |
| Seed 3 | 0.745 (0.733-0.753) | 0.313 |
| Seed 4 | 0.742 (0.731-0.751) | 0.304 |
| Seed 5 | 0.743 (0.731-0.751) | 0.305 |
| Mean of seeds 3-5 | 0.753 (0.742-0.762) | 0.327 |

Pairwise agreement across the 4 models (6 pairs):
- Spearman 0.81-0.88.
- Tertile kappa: 0.63-0.70 linear, 0.73-0.79 quadratic.
- 26-32% of ECGs change tertile.

For comparison, the paper's three cross-site models have Spearman 0.52-0.65, weighted kappa 0.45-0.56, and 43-49% of patients change tertile.

**Where things are**
- **Weights:**
  - NAS: `/media/data1/models/DeepECG-SSL/wcr_afib_5y_seeds/` (with SHA256SUMS and README).
  - Hugging Face: `heartwise/wcr_afib_5y_seeds`, **public** at Robert's request (Dec 10), matching the public `wcr_afib_5y`.
- **Notion:** [Models card](https://app.notion.com/p/4350855e87b681538b86c7968c555d7e) and [handoff page](https://app.notion.com/p/4350855e87b68133b99adc3b539036d2) under DeepECG Home.
- **Scripts:** `scripts/afib_seeds/` (train, infer, analyze).
- **Run outputs and logs:** `/volume/afib_seeds_fixed/` (seed2-6, eval/, hf/) and `/volume/afib_seed_fixcheck/` (diagnostic runs) on container 62875bac5686.
- **Email:** Robert sent the replies to Abdulla (Shaan Khurshid, Alexis Nolin-Lapalme and Achille Sowa in cc) on Dec 10 and 11, in Gmail thread "JADV111826-3342-T: ECG-SSL questions". They covered:
  - the weights and results;
  - MIMIC-IV-ECG v1.0 used for pretraining;
  - the linear kappa;
  - per Robert, no mention of the seed collapses or of the same-day AF cases.

**Facts checked along the way**
- The fine-tuning cohort is in sinus rhythm on all 669,792 ECGs. No ECG is after the first AF diagnosis.
- 14,784 ECGs (2,889 in test) have their first AF diagnosis on the ECG date. All of these are positives.
- Robert decided (Dec 10) not to change the methodology or the manuscript wording for this.

**Open items for the next agent**
1. Wait for Abdulla's results on UK Biobank and BIDMC with the seeds. The paper comparison should use those, not the MHI numbers above.
2. Run a full-epoch comparison of #11 alone versus #11 plus #12 (clip/warmup), counting how many seeds collapse.
3. Disk cleanup, after Robert's OK: about 8 GB on `/volume` (98% full).
   - dropped seeds 2 and 6: `/volume/afib_seeds_fixed/seed{2,6}`;
   - diagnostic runs: `/volume/afib_seed_fixcheck`;
   - merged worktrees: `/volume/wt/focal-fix`, `/volume/wt/ft-stability`.
