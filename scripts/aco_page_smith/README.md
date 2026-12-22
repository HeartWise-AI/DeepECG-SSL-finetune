# ACO signal model: printed pages, hard cases and Dr Smith's ECG blog

Fine-tunes the DeepACO signal model v2.0 so that it works on signals read from a page (photo or scan).
Plan fixed 2026-12-22, before any training (Robert: train on part of the blog, plus MHI occlusions without ST elevation).

## Data
- MHI Database A (`acs_v6_final_labels.csv`), train and val only. The test split, which holds the 300 phone-photo ECGs, is not read by this code.
- `ste_flag.py`: ST elevation by rule. MHI val: 47% of occlusions, 5.5% of the others.
- Blog: `smith_ecg_blog/aco_split_v1/split.csv`, split by case, 372 / 65 / 263 primary ECGs. `find_reposts.py` found ECGs
  reused in several posts; those posts stay in one split. 6 ECGs with opposite labels in two posts are not used in training or selection.
- Blog signals come from the R4+ digitizer (build 4c5a81a).

## Arms (3 seeds each, 3,000 steps, same optimiser and selection rule)
| Arm | Training data |
|---|---|
| `mhi` | MHI signals cut to a printed page (25% left at 10 s); no-ST-elevation occlusions and ST-elevation look-alikes oversampled |
| `smith` | blog training ECGs only |
| `both` | 75% MHI, 25% blog in every batch |

Kept checkpoint: best mean of blog-validation AUROC and MHI-validation AUROC on page-cut signals.

## Test
- Primary: ACO AUROC on the 263 blog test ECGs, mean probability of the 3 seeds, paired difference against v2.0 on the same ECGs, 95% CI by case group (2,000 resamples). Main question: `both` against v2.0. Read once, after all arms are finished.
- No harm: MHI validation, 10 s signals, AUROC not more than 0.01 below v2.0. The kept checkpoint is chosen partly on MHI validation, so this is not an independent test.
- Conflicting-label ECGs stay in the primary test result; a second row leaves them out.
- v2.0 was already scored on all 700 blog ECGs (0.63) before this split existed. No threshold, arm or step count was chosen from per-split results.
- Blog labels are not reviewed by a cardiologist. The blog is CC BY-NC 4.0: weights trained on it are for research only.

## Results (2026-12-22, test split read once)
ACO AUROC [95% CI], 263 blog test cases, 175 with occlusion, mean of 3 seeds:

| Model | Blog test | Minus v2.0 | MHI val, 10 s | MHI val, page | MHI val hard cases, page |
|---|---|---|---|---|---|
| v2.0 (start) | 0.62 [0.55, 0.69] | | 0.887 | 0.842 | 0.62 |
| `mhi` | 0.67 [0.60, 0.73] | +0.05 [-0.02, 0.11] | 0.885 | 0.884 | 0.77 |
| **`both`** | **0.81 [0.75, 0.86]** | **+0.19 [0.12, 0.25]** | 0.886 | 0.886 | 0.80 |
| `smith` | 0.85 [0.80, 0.89] | +0.22 [0.15, 0.29] | 0.862 | 0.744 | 0.70 |

Hard cases: occlusions without ST elevation against look-alikes with it (n = 425). MHI val was also used to keep checkpoints.
Sensitivity at 80% specificity on the blog test (cut-off set on the same cases): 0.38 for v2.0, 0.71 for `both`.

Shortcut check (exploratory, `shortcut_check.py`): missing-signal pattern alone 0.50-0.52, image size, colour and layout 0.65-0.66, post year 0.50-0.60.

Limits
- The test comes from the same blog as the training data, so part of the gain may be the blog's way of choosing cases. It is not an external test any more.
- Labels are not reviewed by a cardiologist. The MHI test split was not read.
- Weights are research only (blog licence CC BY-NC 4.0) and are not in this repository.

## Against the image models (2026-12-22, `score_images.py`, `compare_models.py blog`)
Same 263 blog cases, paired by case. No image model saw the blog in training.

| Image model | Blog test AUROC |
|---|---|
| Ram's DINOv3 (mix50) | 0.57 [0.50, 0.64] |
| DeepECG-CLIP, probe (Shreya) | 0.46 [0.39, 0.54] |
| DeepECG-CLIP, 20% fine-tuned | 0.55 [0.48, 0.63] |

Signal model trained on MHI only minus mix50: +0.10 [0.02, 0.17]. On MHI validation the order reverses: DeepECG-CLIP fine-tuned 0.91, `both` 0.89 (page-cut true signal), difference -0.02 [-0.05, 0.00].
Check: the probe gives 0.483 on all 700 cases, published 0.48.

## Look-alikes added to training (2026-12-22, `build_lookalikes.py`, `compare_look.py`)
1,940 MHI ECGs from the 24 h before an angiogram: LBBB, paced, myocarditis, pericarditis, Takotsubo. Occlusion ECGs count only if they are the last one in those 24 h.
Arms `mhi_look` and `both_look`; control `mhi_ctrl` (old data, blog never used). Each look-alike is scored only by a run that never saw that patient.
Success rule, set before the runs: fewer false alarms on myocarditis, pericarditis and Takotsubo, AUROC not more than 0.01 lower. **Not met.**

| MHI validation, page | `mhi_ctrl` | `mhi_look` | Difference |
|---|---|---|---|
| False alarms, 182 look-alikes | 27.3% | 24.2% | -3.1 points [-8.4, 2.2] |
| AUROC, clean labels | 0.925 | 0.922 | -0.003 [-0.012, 0.005] |
| AUROC, hard cases, clean labels | 0.808 | 0.819 | +0.011 [-0.009, 0.031] |

The diagnoses come from a word search of reports and are not reviewed by a cardiologist.
