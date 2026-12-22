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
