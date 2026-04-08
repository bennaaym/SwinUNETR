# Dataset Analysis — BraTS 2023 & 2024 GLI

This document summarises all findings from the dataset exploration carried out before
adapting the SwinUNETR pipeline for training on BraTS2023 and BraTS2024 data.

Exploration scripts:
- `explore_brats2023.py` — BraTS 2023 (pre-treatment glioma)
- `explore_brats2024.py` — BraTS 2024 (post-treatment glioma)
- `check_labels.py`      — label verification utility

Generated artefacts:
- `jsons/brats2023_folds.json` — 5-fold training split for BraTS2023
- `jsons/brats2024_folds.json` — 5-fold patient-level training split for BraTS2024
- `explore_output/brats2023/` — sample visualisation PNGs
- `explore_output/brats2024/` — sample visualisation PNGs

---

## 1. Dataset Comparison at a Glance

| Property | BraTS 2021 (original) | BraTS 2023 GLI | BraTS 2024 GLI |
|---|---|---|---|
| **Task** | Pre-treatment glioma | Pre-treatment glioma | **Post-treatment** glioma |
| **Cases** | 1,251 | 1,251 | 1,350 (613 patients) |
| **Volume shape** | 240 × 240 × 155 | 240 × 240 × 155 | **182 × 218 × 182** |
| **Voxel spacing** | 1 mm isotropic | 1 mm isotropic | 1 mm isotropic |
| **Modalities** | flair, t1, t1ce, t2 | t2f, t1n, t1c, t2w | t2f, t1n, t1c, t2w |
| **Label 1** | NCR/NET | NCR | NETC |
| **Label 2** | Edema (ED) | Edema (ED) | SNFH (edema equivalent) |
| **Label 3** | — | **ET** ← changed | **ET** |
| **Label 4** | **ET** | — | **RC** (Resection Cavity) ← new |
| **All cases have all labels** | Yes | Yes | **No** — partial absence common |
| **Longitudinal** | No | No | **Yes** — up to 10 timepoints per patient |

> **Key change:** The Enhancing Tumor (ET) label moved from **4 → 3** starting with BraTS 2023.
> BraTS 2024 additionally introduces label **4 = RC** (Resection Cavity), a post-surgical void.

---

## 2. Why the BraTS2024 Training Run Failed

Training was run using the unmodified BraTS2021 pipeline on BraTS2024 data.
After 160 epochs the Dice was completely flat near zero while the loss kept dropping.

### Root cause — `ConvertToMultiChannelBasedOnBratsClassesd`

This MONAI transform is hardcoded for BraTS2021 label conventions:

```python
# What the transform does internally (BraTS2021 convention):
TC = (label == 1) | (label == 4)          # Tumor Core
WT = (label == 1) | (label == 2) | (label == 4)  # Whole Tumor
ET = (label == 4)                           # Enhancing Tumor
```

Applied to BraTS2024 data (where label 4 = Resection Cavity, ET = label 3):

| Channel | Expected content | Actual content produced |
|---|---|---|
| TC | NCR + ET | NCR + **RC** (wrong class) |
| WT | NCR + Edema + ET | NCR + Edema + **RC** (wrong class) |
| ET | Enhancing Tumor | **Resection Cavity** (opposite MRI signal!) |

ET and RC have **opposite** MRI signal characteristics:
- ET: **hyper-intense** on T1-contrast (Gadolinium enhances active tumor)
- RC: **hypo-intense** on T1-contrast (CSF-filled surgical void)

The actual ET voxels (label 3) were ignored entirely in all three channels.

### Why the loss dropped but Dice stayed at zero

The soft DiceLoss formula is:

```
Loss = 1 - (2 * Σ(pred * target) + smooth) / (Σ(pred²) + Σ(target²) + smooth)
```

When `target = 0` (wrong ET channel), the loss simplifies to:

```
Loss_ET ≈ 1 - smooth / (Σ(pred²) + smooth)
```

The model minimised this by driving predictions toward zero everywhere.
As sigmoid outputs approached 0, the soft Dice loss fell — but the hard Dice
(threshold 0.5) stayed at zero because no voxels exceeded the threshold.

**Evidence from the training log:**
```
Epoch   9:  Dice_TC: 0.0048487764  Dice_WT: 0.018121338  Dice_ET: 0.0048612705
Epoch  19:  Dice_TC: 0.0048487764  Dice_WT: 0.018121338  Dice_ET: 0.0048612705  ← identical
Epoch  99:  Dice_TC: 0.0048478297  Dice_WT: 0.018119730  Dice_ET: 0.0048585697
Epoch 159:  Dice_TC: 0.0048463303  Dice_WT: 0.018117981  Dice_ET: 0.004857051
```
The Dice is frozen for 150 epochs with only floating-point drift in the last two
decimal places. The model converged to predicting background everywhere within the
first 10 epochs.

---

## 3. BraTS 2023 — Detailed Findings

### Structure

```
BraTS2023-BraTS-GLI-TrainingData/
└── BraTS-GLI-XXXXX-000/           # -000 suffix = pre-treatment baseline
    ├── BraTS-GLI-XXXXX-000-t1n.nii.gz
    ├── BraTS-GLI-XXXXX-000-t1c.nii.gz
    ├── BraTS-GLI-XXXXX-000-t2w.nii.gz
    ├── BraTS-GLI-XXXXX-000-t2f.nii.gz
    └── BraTS-GLI-XXXXX-000-seg.nii.gz
```

- 1,133 cases with suffix `-000` and 118 with suffix `-001`
- All cases: shape **240 × 240 × 155**, spacing **1 mm isotropic**
- All cases have **all four labels** {0, 1, 2, 3} — no partial absence

### Label distribution (50-case sample)

| Label | Region | Voxels | % of total | Cases |
|---|---|---|---|---|
| 0 | Background | 441,703,668 | 98.95% | 50/50 |
| 1 | NCR — Necrotic Core | 524,788 | 0.12% | 45/50 |
| 2 | ED — Edema | 3,349,424 | 0.75% | 50/50 |
| 3 | ET — Enhancing Tumor | 822,120 | 0.18% | 48/50 |

### MRI signal characteristics

| Label | T1n | T1c | T2w | T2f |
|---|---|---|---|---|
| 1 NCR | dark | **dark** (no Gd uptake) | bright | bright |
| 2 ED | normal | normal | **very bright** | **very bright** |
| 3 ET | dark | **bright** (Gd enhances) | bright | bright |

### Training channel mapping

```python
# Correct for BraTS2023 — replace ConvertToMultiChannelBasedOnBratsClassesd
TC = (label == 1) | (label == 3)           # NCR + ET
WT = (label == 1) | (label == 2) | (label == 3)  # NCR + Edema + ET
ET = (label == 3)                           # ET only
```

Foreground voxels (50-case sample):

| Channel | Correct mapping | Legacy (BraTS2021) mapping |
|---|---|---|
| TC | 1,346,908 | 524,788 (NCR only, ET missing) |
| WT | 4,696,332 | 3,874,212 (ET missing) |
| ET | 822,120 | **0** (label 4 absent!) |

### Intensity statistics (50 cases, non-zero voxels)

| Modality | Mean | Std | p1 | p99 |
|---|---|---|---|---|
| t1n | 888.4 | 203.7 | 329.4 | 1322.6 |
| t1c | 2006.7 | 674.5 | 617.6 | 4496.0 |
| t2w | 708.3 | 348.7 | 183.4 | 2005.4 |
| t2f | 887.0 | 322.5 | 143.9 | 1806.0 |

`NormalizeIntensityd(nonzero=True, channel_wise=True)` is the correct normalisation.
No `ScaleIntensityRanged` is needed (MRI has no fixed Hounsfield Unit scale).

### Generated fold split

`jsons/brats2023_folds.json` — 5-fold cross-validation, seed 12345:

| Fold | Train | Val |
|---|---|---|
| 0 | 1000 | 251 |
| 1 | 1001 | 250 |
| 2 | 1001 | 250 |
| 3 | 1001 | 250 |
| 4 | 1001 | 250 |

---

## 4. BraTS 2024 — Detailed Findings

### Structure

```
BraTS2024-BraTS-GLI-TrainingData/
└── BraTS-GLI-XXXXX-1XX/           # -1XX suffix = post-treatment follow-up
    ├── BraTS-GLI-XXXXX-1XX-t1n.nii.gz
    ├── BraTS-GLI-XXXXX-1XX-t1c.nii.gz
    ├── BraTS-GLI-XXXXX-1XX-t2w.nii.gz
    ├── BraTS-GLI-XXXXX-1XX-t2f.nii.gz
    └── BraTS-GLI-XXXXX-1XX-seg.nii.gz
```

- **1,350 total cases** from **613 unique patients**
- Average **2.20 timepoints per patient**
- All cases: shape **182 × 218 × 182**, spacing **1 mm isotropic**

### Longitudinal timepoint breakdown

| Suffix | Visit | Cases |
|---|---|---|
| -100 | 1st post-treatment scan | 613 |
| -101 | 2nd post-treatment scan | 484 |
| -102 | 3rd post-treatment scan | 109 |
| -103 | 4th follow-up | 70 |
| -104 onwards | 5th+ follow-up | 74 |

> **Important:** Fold splitting must be done at **patient level** (not case level) to
> prevent data leakage. The same patient at timepoints -100 and -101 must always be
> in the same fold. `explore_brats2024.py` handles this automatically.

### Label distribution (50-case sample)

| Label | Region | Voxels | % of total | Cases |
|---|---|---|---|---|
| 0 | Background | 358,199,626 | 99.21% | 50/50 |
| 1 | NETC — Necrotic/Non-Enh. Core | 41,694 | 0.011% | 22/50 |
| 2 | SNFH — FLAIR Hyperintensity | 1,984,323 | 0.55% | 50/50 |
| 3 | ET — Enhancing Tumor | 361,844 | 0.10% | 38/50 |
| 4 | RC — Resection Cavity | 464,113 | 0.13% | 47/50 |

### MRI signal characteristics

| Label | T1n | T1c | T2w | T2f |
|---|---|---|---|---|
| 1 NETC | dark | **dark** (no Gd uptake) | bright | bright |
| 2 SNFH | normal | normal | **very bright** | **very bright** |
| 3 ET | dark | **bright** (Gd enhances) | bright | bright |
| 4 RC | dark | **dark** (fluid, no Gd) | **very bright** (CSF-like) | dark (FLAIR suppresses free water) |

> ET (bright T1c) and RC (dark T1c) have **opposite** contrast enhancement signals,
> which is why mapping RC to the ET channel is particularly harmful to training.

### Label combinations per case (partial label absence)

| Non-zero labels present | Frequency | Clinical meaning |
|---|---|---|
| {1, 2, 3, 4} | 38% | All regions — active tumor + resection |
| {2, 3, 4} | 32% | No necrotic core — resected, ET remains |
| {2, 4} | 24% | **Complete response** — no active tumor |
| {1, 2, 3} | 6% | Active tumor, no resection cavity |

24% of cases have **no active tumor** (no ET, no NETC) — only edema and the
resection cavity remain. This is a hallmark of post-treatment data and means the
model must learn to predict empty ET and TC channels correctly.

### Channel mapping options

Three options are provided, each correct in different ways. Choose one before training.

**Option A — 3 output channels, RC excluded** (closest to BraTS2021/2023 semantics):
```python
TC = (label == 1) | (label == 3)
WT = (label == 1) | (label == 2) | (label == 3)
ET = (label == 3)
```

**Option B — 3 output channels, RC included in WT** (recommended — RC is part of the tumor bed):
```python
TC = (label == 1) | (label == 3)
WT = (label == 1) | (label == 2) | (label == 3) | (label == 4)
ET = (label == 3)
```

**Option C — 4 output channels, RC as its own channel** (requires `out_channels=4`):
```python
TC = (label == 1) | (label == 3)
WT = (label == 1) | (label == 2) | (label == 3) | (label == 4)
ET = (label == 3)
RC = (label == 4)
```

Foreground voxels per option (50-case sample):

| Channel | Legacy (wrong) | Option A | Option B | Option C |
|---|---|---|---|---|
| TC | 505,807 (NCR+RC) | 403,538 | 403,538 | 403,538 |
| WT | 2,490,130 (RC used) | 2,387,861 | 2,851,974 | 2,851,974 |
| ET | **464,113 (RC!)** | 361,844 | 361,844 | 361,844 |
| RC | — | — | — | 464,113 |

### Intensity statistics (50 cases, non-zero voxels)

| Modality | Mean | Std | p1 | p99 |
|---|---|---|---|---|
| t1n | 1995.5 | 539.5 | 453.4 | 2783.1 |
| t1c | 2287.5 | 662.5 | 547.7 | 4657.4 |
| t2w | 1091.8 | 518.9 | 196.8 | 2782.2 |
| t2f | 656.7 | 241.4 | 60.7 | 1141.2 |

Post-treatment MRI has higher mean intensities and broader ranges than pre-treatment.
`NormalizeIntensityd(nonzero=True, channel_wise=True)` handles this correctly.

### Generated fold split

`jsons/brats2024_folds.json` — 5-fold, patient-level split, seed 12345:

| Fold | Train cases | Val cases |
|---|---|---|
| 0 | 1060 | 290 |
| 1 | 1076 | 274 |
| 2 | 1089 | 261 |
| 3 | 1077 | 273 |
| 4 | 1098 | 252 |

Uneven sizes are expected because patient-level splitting means all timepoints of a
patient go to the same fold, and patients have different numbers of timepoints.

---

## 5. Required Changes to the Training Pipeline

### 5.1 Replace the label conversion transform in `utils/data_utils.py`

Remove `ConvertToMultiChannelBasedOnBratsClassesd` from all three transforms
(`train_transform`, `val_transform`, `test_transform`) and replace it with a
`Lambdad` transform that uses the correct channel mapping.

**For BraTS2023 (and Option A/B of BraTS2024):**
```python
import torch
from monai import transforms

transforms.Lambdad(
    keys="label",
    func=lambda x: torch.stack([
        (x == 1) | (x == 3),                    # TC
        (x == 1) | (x == 2) | (x == 3),         # WT  (Option A)
        # (x == 1) | (x == 2) | (x == 3) | (x == 4),  # WT  (Option B — BraTS2024)
        (x == 3),                                # ET
    ], dim=0).float()
)
```

### 5.2 Update `--json_list` and `--data_dir`

```bash
# BraTS2023
python main.py \
  --data_dir  ./data/BraTS2023-BraTS-GLI-TrainingData \
  --json_list ./jsons/brats2023_folds.json \
  --fold 0 \
  --roi_x 96 --roi_y 96 --roi_z 96

# BraTS2024
python main.py \
  --data_dir  ./data/BraTS2024-BraTS-GLI-TrainingData \
  --json_list ./jsons/brats2024_folds.json \
  --fold 0 \
  --roi_x 96 --roi_y 96 --roi_z 96
```

### 5.3 BraTS2024 Option C only — change `out_channels`

If using Option C (RC as a 4th output channel), update `main.py`:

```python
# main.py
model = SwinUNETR(
    in_channels=4,
    out_channels=4,   # changed from 3
    feature_size=48,
    use_checkpoint=True,
)
```

And update `semantic_classes` in `main.py`:
```python
semantic_classes = ["Dice_Val_TC", "Dice_Val_WT", "Dice_Val_ET", "Dice_Val_RC"]
```

### 5.4 No changes needed

- `in_channels=4` — BraTS2023/2024 both have 4 modalities (t1n, t1c, t2w, t2f)
- `NormalizeIntensityd` — correct for both datasets
- `roi_x=roi_y=roi_z=96` — fits inside both 240×240×155 and 182×218×182
- Model architecture — unchanged; 62M parameters, feature_size=48

---

## 6. File Index

```
BRATS21/
├── data/
│   ├── BraTS2023-BraTS-GLI-TrainingData/   # 1,251 cases
│   └── BraTS2024-BraTS-GLI-TrainingData/   # 1,350 cases (613 patients)
├── jsons/
│   ├── brats2023_folds.json                # generated by explore_brats2023.py
│   └── brats2024_folds.json                # generated by explore_brats2024.py
├── explore_output/
│   ├── brats2023/                          # PNG visualisations
│   └── brats2024/                          # PNG visualisations
├── explore_brats2023.py                    # dataset exploration script
├── explore_brats2024.py                    # dataset exploration script
├── check_labels.py                         # label verification utility
├── utils/data_utils.py                     # ← needs label transform fix
├── main.py                                 # ← needs json_list / data_dir update
├── trainer.py
└── DATASET_ANALYSIS.md                     # this file
```
