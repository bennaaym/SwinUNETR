# BraTS 2024 GLI — Dataset Reference

**Full name:** RSNA-ASNR-MICCAI Brain Tumor Segmentation 2024 — Post-Treatment Glioma (GLI)  
**Local path:** `data/BraTS2024-BraTS-GLI-TrainingData/`  
**Fold JSON:** `jsons/brats2024_folds.json`  
**Exploration script:** `explore_brats2024.py`

---

## Table of Contents

1. [Dataset at a Glance](#1-dataset-at-a-glance)
2. [Clinical Context](#2-clinical-context)
3. [Folder Structure](#3-folder-structure)
4. [Longitudinal Design](#4-longitudinal-design)
5. [Volume Properties](#5-volume-properties)
6. [MRI Modalities](#6-mri-modalities)
7. [Segmentation Labels](#7-segmentation-labels)
8. [Label Distribution](#8-label-distribution)
9. [Partial Label Absence](#9-partial-label-absence)
10. [MRI Signal per Label](#10-mri-signal-per-label)
11. [Intensity Statistics](#11-intensity-statistics)
12. [Channel Mapping (Label → Model Output)](#12-channel-mapping-label--model-output)
13. [Fold Splits](#13-fold-splits)
14. [Training Command](#14-training-command)
15. [Common Pitfalls](#15-common-pitfalls)

---

## 1. Dataset at a Glance

| Property | Value |
|---|---|
| Total cases | **1,350** |
| Unique patients | **613** |
| Avg timepoints / patient | **2.20** |
| Volume shape | **182 × 218 × 182** voxels |
| Voxel spacing | **1 mm isotropic** |
| Input modalities | 4 — t1n, t1c, t2w, t2f |
| Segmentation labels | 5 — {0, 1, 2, 3, 4} |
| Format | NIfTI `.nii.gz` |
| Fold JSON | `jsons/brats2024_folds.json` (patient-level, 5-fold) |

---

## 2. Clinical Context

BraTS 2024 focuses exclusively on **post-treatment glioma** — patients who have already undergone surgery, chemotherapy, and radiation.

What makes this harder than pre-treatment data:

- The surgical resection leaves a **fluid-filled cavity** (Resection Cavity, RC) where the tumor used to be
- **Active tumor** may persist at resection margins
- **Treatment-related changes** (pseudo-progression, radiation necrosis) can look similar to tumor recurrence
- The same patient is scanned at **multiple follow-up timepoints** to track progression over time
- In **24% of cases** there is no active tumor at all — only edema and the cavity remain (complete response)

---

## 3. Folder Structure

```
BraTS2024-BraTS-GLI-TrainingData/
├── BraTS-GLI-00000-100/              ← Patient 00000, 1st post-treatment scan
│   ├── BraTS-GLI-00000-100-t1n.nii.gz
│   ├── BraTS-GLI-00000-100-t1c.nii.gz
│   ├── BraTS-GLI-00000-100-t2w.nii.gz
│   ├── BraTS-GLI-00000-100-t2f.nii.gz
│   └── BraTS-GLI-00000-100-seg.nii.gz
│
├── BraTS-GLI-00000-101/              ← Same patient, 2nd scan
│   ├── BraTS-GLI-00000-101-t1n.nii.gz
│   └── ...
│
├── BraTS-GLI-00001-100/              ← Different patient
│   └── ...
```

**Naming convention:** `BraTS-GLI-{PATIENT_ID}-{TIMEPOINT}`
- `PATIENT_ID` — 5-digit patient identifier (same across timepoints)
- `TIMEPOINT` — 3-digit suffix: `100` = 1st post-treatment, `101` = 2nd, etc.

---

## 4. Longitudinal Design

BraTS 2024 is the **first BraTS edition with longitudinal data**.

### Timepoint breakdown

| Suffix | Visit | Cases |
|---|---|---|
| `-100` | 1st post-treatment scan | 613 |
| `-101` | 2nd post-treatment scan | 484 |
| `-102` | 3rd post-treatment scan | 109 |
| `-103` | 4th follow-up | 70 |
| `-104+` | 5th or later | 74 |
| | **Total** | **1,350** |

### Why this matters for training

If fold splitting is done at the **case level**, the same patient's scans from timepoints `-100` and `-101` can end up in both training and validation sets. This causes **data leakage** and artificially inflates Dice scores.

`jsons/brats2024_folds.json` uses **patient-level splitting** — all timepoints of a patient always go to the same fold.

---

## 5. Volume Properties

| Property | Value |
|---|---|
| Shape | **182 × 218 × 182** (W × H × D) |
| Voxel spacing | 1 mm isotropic |
| Total voxels | ~7.2 million per volume |
| Training patch size used | 96 × 96 × 96 (fits comfortably) |

> Do **not** hardcode `240×240×155` — that is the BraTS 2021/2023 shape. BraTS 2024 uses a different acquisition protocol resulting in different volume dimensions.

---

## 6. MRI Modalities

Each case contains 4 co-registered, skull-stripped MRI sequences:

| File suffix | Modality | What it shows |
|---|---|---|
| `t1n` | T1 native (no contrast) | Anatomy; necrosis appears dark |
| `t1c` | T1 contrast-enhanced (Gadolinium) | **Active tumor** bright; cavity dark; key discriminator |
| `t2w` | T2 weighted | Edema and CSF appear very bright |
| `t2f` | T2 FLAIR | Edema bright; **free water (CSF, RC) suppressed** → dark |

All modalities are already:
- Co-registered to the same voxel space
- Skull-stripped
- In a standard orientation

**Intensity normalisation:** use `NormalizeIntensityd(nonzero=True, channel_wise=True)` — z-score per channel using brain voxels only. Do not use CT-style `ScaleIntensityRanged`.

---

## 7. Segmentation Labels

BraTS 2024 uses **5 label values** (0–4):

| Label | Abbreviation | Full name | Clinical meaning |
|---|---|---|---|
| `0` | BG | Background | Non-brain tissue |
| `1` | NETC | Necrotic / Non-Enhancing Tumor Core | Dead or non-perfused tumor; no Gadolinium uptake |
| `2` | SNFH | Surrounding Non-Enhancing FLAIR Hyperintensity | Peri-tumoral edema / infiltration |
| `3` | ET | Enhancing Tumor | **Active tumor** — Gadolinium crosses broken blood-brain barrier |
| `4` | RC | Resection Cavity | **Post-surgical void** — fluid-filled space left after tumor removal |

### The two most important labels

**ET (label 3)** — Enhancing Tumor
- Represents **active, viable tumor** — the primary target of treatment
- Gadolinium contrast agent crosses the disrupted blood-brain barrier → bright on T1c
- Present in ~76% of cases (absent when complete treatment response achieved)

**RC (label 4)** — Resection Cavity ← *new in BraTS 2024*
- Post-surgical fluid-filled void where the tumor was surgically removed
- Filled with cerebrospinal fluid (CSF) — **no** Gadolinium enhancement
- Present in **94% of cases** — the defining feature of post-treatment data
- Opposite T1c appearance to ET: RC is **dark**, ET is **bright**

---

## 8. Label Distribution

Statistics from a representative 50-case sample:

| Label | Region | Total Voxels | % of All Voxels | Cases Present |
|---|---|---|---|---|
| `0` | Background | 358,199,626 | 99.21% | 50 / 50 |
| `1` | NETC | 41,694 | **0.011%** | 22 / 50 (44%) |
| `2` | SNFH | 1,984,323 | 0.55% | 50 / 50 |
| `3` | ET | 361,844 | 0.10% | 38 / 50 (76%) |
| `4` | RC | 464,113 | 0.13% | 47 / 50 (94%) |

**Key observations:**

- **NETC (label 1)** is the rarest — only 0.011% of voxels, absent in 56% of cases. Tumor Core (TC) Dice scores are therefore harder to achieve.
- **RC (label 4)** is nearly universal — 94% of cases have a resection cavity.
- **ET (label 3)** is absent in 24% of cases — those patients had complete treatment response.
- **Class imbalance is severe** — foreground labels together are < 1% of all voxels.

---

## 9. Partial Label Absence

Unlike pre-treatment BraTS editions, **not all labels appear in every case**. The distribution of label combinations (from 50-case sample):

| Labels present (non-zero) | Frequency | Clinical interpretation |
|---|---|---|
| `{1, 2, 3, 4}` | ~38% | Complete picture — active tumor + resection cavity |
| `{2, 3, 4}` | ~32% | No necrotic core; ET remains after partial resection |
| `{2, 4}` | ~24% | **Complete response** — no active tumor, edema + cavity only |
| `{1, 2, 3}` | ~6% | Active tumor with no cavity (rare: non-resected or early) |

### Implication for model training

The model must correctly output **empty TC and ET channels** for the 24% complete-response cases. These are not failures — they are correct predictions of treatment success. Evaluating Dice on these cases will score 0 if the model predicts anything, which pulls down overall ET/TC metrics.

---

## 10. MRI Signal per Label

| Label | T1n | T1c (Gd) | T2w | T2f (FLAIR) |
|---|---|---|---|---|
| `1` NETC | Dark | **Dark** — no Gd uptake | Bright | Bright |
| `2` SNFH | Normal | Normal | **Very bright** | **Very bright** |
| `3` ET | Dark | **Bright** ← Gd enhancement | Bright | Bright |
| `4` RC | Dark | **Dark** ← no enhancement | **Very bright** (CSF) | **Dark** ← FLAIR suppresses free water |

### ET vs RC — Critical distinction on T1c

| | ET (label 3) | RC (label 4) |
|---|---|---|
| T1c appearance | **Hyper-intense** (bright) | **Hypo-intense** (dark) |
| Reason | Active tumor — Gadolinium crosses BBB | Post-surgical CSF — no BBB, no perfusion |
| Biological meaning | Viable tumor | Resected void |

These two labels are **signal opposites on T1c**. Any label mapping that conflates them (e.g. putting RC voxels into the ET training channel) teaches the model contradictory patterns and causes complete training failure, which is exactly what happened with the original BraTS2021 pipeline applied to BraTS2024 data.

---

## 11. Intensity Statistics

Non-zero (brain) voxels only, averaged over 50 cases:

| Modality | Mean | Std | 1st Percentile | 99th Percentile |
|---|---|---|---|---|
| `t1n` | 1995.5 | 539.5 | 453.4 | 2783.1 |
| `t1c` | 2287.5 | 662.5 | 547.7 | 4657.4 |
| `t2w` | 1091.8 | 518.9 | 196.8 | 2782.2 |
| `t2f` | 656.7 | 241.4 | 60.7 | 1141.2 |

Post-treatment MRI has **broader intensity ranges** than pre-treatment scans due to surgical changes, blood products, and treatment effects. Channel-wise z-score normalisation handles this robustly.

---

## 12. Channel Mapping (Label → Model Output)

SwinUNETR outputs 3 channels: **TC** (Tumor Core), **WT** (Whole Tumor), **ET** (Enhancing Tumor).  
The mapping from BraTS 2024 raw labels to these channels has three valid options.

### ✅ Option B — Used in this project (recommended)

```python
TC = (label == 1) | (label == 3)                              # NETC + ET
WT = (label == 1) | (label == 2) | (label == 3) | (label == 4)  # NETC + SNFH + ET + RC
ET = (label == 3)                                              # ET only
```

RC is included in WT because the resection cavity occupies the former tumor volume — it is part of the whole-tumor bed.

### Option A — RC excluded

```python
TC = (label == 1) | (label == 3)
WT = (label == 1) | (label == 2) | (label == 3)   # RC not included
ET = (label == 3)
```

Closest to BraTS 2021/2023 semantics. RC is ignored entirely.

### Option C — RC as its own channel (requires `out_channels=4`)

```python
TC = (label == 1) | (label == 3)
WT = (label == 1) | (label == 2) | (label == 3) | (label == 4)
ET = (label == 3)
RC = (label == 4)
```

Enables explicit RC prediction. Requires changing `--out_channels 4` in the training command.

### Foreground voxels per option (50-case sample)

| Channel | ❌ Legacy BraTS2021 | Option A | ✅ Option B | Option C |
|---|---|---|---|---|
| TC | 505,807 *(includes RC)* | 403,538 | 403,538 | 403,538 |
| WT | 2,490,130 *(wrong)* | 2,387,861 | 2,851,974 | 2,851,974 |
| ET | **464,113 *(RC voxels!)*** | 361,844 | 361,844 | 361,844 |
| RC | — | — | — | 464,113 |

The legacy transform placed RC into the ET channel — 464K RC voxels versus 361K actual ET voxels — causing the model to learn the wrong signal entirely.

### Implementation in `utils/data_utils.py`

```python
# Option B — active in this project
transforms.Lambdad(
    keys="label",
    func=lambda x: torch.stack(
        [
            (x == 1) | (x == 3),                         # TC
            (x == 1) | (x == 2) | (x == 3) | (x == 4),  # WT (RC included)
            x == 3,                                       # ET
        ],
        dim=0,
    ).float(),
)
```

---

## 13. Fold Splits

File: `jsons/brats2024_folds.json`  
Method: Patient-level 5-fold cross-validation (seed 12345, channel option B)

| Fold | Train cases | Validation cases |
|---|---|---|
| 0 | 1,060 | 290 |
| 1 | 1,076 | 274 |
| 2 | 1,089 | 261 |
| 3 | 1,077 | 273 |
| 4 | 1,098 | 252 |

Uneven sizes are expected — all timepoints of a patient go to the same fold, and patients have different numbers of timepoints.

Each JSON entry format:

```json
{
  "image": [
    "BraTS-GLI-00000-100/BraTS-GLI-00000-100-t1n.nii.gz",
    "BraTS-GLI-00000-100/BraTS-GLI-00000-100-t1c.nii.gz",
    "BraTS-GLI-00000-100/BraTS-GLI-00000-100-t2w.nii.gz",
    "BraTS-GLI-00000-100/BraTS-GLI-00000-100-t2f.nii.gz"
  ],
  "label":     "BraTS-GLI-00000-100/BraTS-GLI-00000-100-seg.nii.gz",
  "fold":      0,
  "patient":   "BraTS-GLI-00000",
  "timepoint": "100"
}
```

---

## 14. Training Command

```bash
python main.py \
  --dataset       brats2024 \
  --data_dir      /SwinUNETR/data/brats2024 \
  --json_list     ./jsons/brats2024_folds.json \
  --logdir        brats2024_fold0 \
  --fold          0 \
  --max_epochs    300 \
  --val_every     20 \
  --batch_size    1 \
  --sw_batch_size 4 \
  --workers       8 \
  --feature_size  48 \
  --in_channels   4 \
  --out_channels  3 \
  --use_checkpoint \
  --save_checkpoint \
  --squared_dice \
  --optim_lr      1e-4 \
  --lrschedule    warmup_cosine \
  --warmup_epochs 50
```

Or use the convenience script:

```bash
chmod +x train.sh && ./train.sh
```

---

## 15. Common Pitfalls

| Pitfall | Consequence | Fix |
|---|---|---|
| Using `ConvertToMultiChannelBasedOnBratsClassesd` | RC mapped to ET channel → all Dice frozen near 0 | Use `_brats_label_transform("brats2024")` in `data_utils.py` |
| Case-level fold splitting | Data leakage (same patient in train + val) | Use `brats2024_folds.json` (patient-level) |
| Hardcoding shape `240×240×155` | Preprocessing failure or wrong crops | Use dynamic shapes; BraTS 2024 is `182×218×182` |
| Not passing `--dataset brats2024` | Falls back to BraTS2021 label mapping | Always pass `--dataset brats2024` |
| Expecting ET in every case | Penalising correct empty-channel predictions | Accept 0 Dice on complete-response cases as correct |
| Using `ScaleIntensityRanged` | Wrong normalisation (MRI ≠ CT) | Use `NormalizeIntensityd(nonzero=True, channel_wise=True)` |

---

## References

- [BraTS 2024 Challenge](https://www.synapse.org/brats2024)
- [BraTS 2024 Paper — Kazerooni et al., 2024](https://arxiv.org/abs/2405.18368)
- [SwinUNETR Paper — Hatamizadeh et al., 2022](https://arxiv.org/abs/2201.01266)
- `explore_brats2024.py` — dataset exploration and fold generation script
- `CHANGES.md` — all code modifications made to support BraTS 2024
