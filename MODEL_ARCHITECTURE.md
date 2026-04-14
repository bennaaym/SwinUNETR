# SwinUNETR (BraTS) — Model Architecture & Pipeline (as implemented)

This document summarizes **the actual pipeline implemented in this repository** (training, validation, and inference), including **preprocessing/augmentation**, **label mapping**, **loss function**, and **model architecture configuration**.

Primary entrypoints:

- **Training**: `main.py` + `trainer.py`
- **Data & transforms**: `utils/data_utils.py`
- **Inference / export**: `test.py`

---

## End-to-end steps (high level)

### Training

1. **Read split** from a JSON datalist (`--json_list`) and split into train/val by `--fold`.
2. **Load NIfTI images + labels**, then **convert labels to 3-channel multi-label format** \([TC, WT, ET]\).
3. **Apply preprocessing + augmentation** (train only) and convert to tensors.
4. **Forward pass** through `monai.networks.nets.SwinUNETR`.
5. **Compute loss**: Dice loss (sigmoid + multi-label).
6. **Backprop + optimizer step** (optionally AMP).
7. Every `--val_every` epochs:
   - **Run sliding-window inference** over the validation batch.
   - **Threshold predictions** at 0.5 and compute Dice metrics for **TC / WT / ET**.
   - **Checkpoint** `model_final.pt`, and copy best model to `model.pt` when mean Dice improves.

### Inference / submission-style export (`test.py`)

1. Load cases using the loader in **test mode** (same normalization, same label-to-channel transform).
2. Run **sliding-window inference** and apply **sigmoid + threshold 0.5**.
3. Convert predicted channels back to a **single-label mask** and save as NIfTI in `./outputs/<exp_name>/`.

---

## Inputs / outputs

### Inputs

- **Input modality**: multi-modal MRI with **4 input channels** (`--in_channels=4`), consistent with BraTS (typically T1, T1Gd, T2, FLAIR).
- **Input tensor shape** (per sample): `(C=4, X, Y, Z)` after cropping.

### Outputs (network)

- **Multi-label output** with **3 channels** (`--out_channels=3`) corresponding to:
  - Channel 0: **TC** (Tumor Core)
  - Channel 1: **WT** (Whole Tumor)
  - Channel 2: **ET** (Enhancing Tumor)

Outputs are treated as **independent binary masks** (sigmoid per channel, not softmax).

---

## Label mapping (dataset-dependent)

The dataloader converts the integer label map into **3 binary channels** `[TC, WT, ET]`.

Source: `_brats_label_transform()` in `utils/data_utils.py`.

### BraTS 2021 (`--dataset brats2021`)

Uses MONAI’s built-in `ConvertToMultiChannelBasedOnBratsClassesd` (classic BraTS mapping where **ET is label 4**).

### BraTS 2023 (`--dataset brats2023`)

Creates:

- **TC** = (label 1) OR (label 3)
- **WT** = (label 1) OR (label 2) OR (label 3)
- **ET** = (label 3)

### BraTS 2024 (`--dataset brats2024`)

Implemented mapping is the same 3-channel target layout:

- **TC** = (label 1) OR (label 3)
- **WT** = (label 1) OR (label 2) OR (label 3)
- **ET** = (label 3)

Note: The script description mentions label 4 (RC, resection cavity) for BraTS 2024, but the implemented channel construction above does **not** include label 4 into WT/TC/ET channels.

---

## Preprocessing & augmentation

All transforms are MONAI dictionary transforms (operate on keys `"image"` and `"label"`).

### Training transforms (`train_transform`)

Order (as implemented in `utils/data_utils.py`):

1. **LoadImaged**: load `"image"` and `"label"` from disk.
2. **Label to multi-channel**: dataset-dependent mapping → 3-channel float mask.
3. **CropForegroundd**:
   - Crops around non-zero foreground in `"image"`.
   - Enforces `k_divisible=[roi_x, roi_y, roi_z]` (and `allow_smaller=True`).
4. **RandSpatialCropd**:
   - Crops fixed ROI size `[roi_x, roi_y, roi_z]`.
5. **RandFlipd** (prob=0.5 each):
   - Flip on spatial axis 0
   - Flip on spatial axis 1
   - Flip on spatial axis 2
6. **NormalizeIntensityd**:
   - `nonzero=True`, `channel_wise=True` (z-score/normalization per channel on non-zero voxels).
7. **RandScaleIntensityd**:
   - `factors=0.1`, `prob=1.0` (always applied).
8. **RandShiftIntensityd**:
   - `offsets=0.1`, `prob=1.0` (always applied).
9. **ToTensord**: convert `"image"` and `"label"` to tensors.

### Validation transforms (`val_transform`)

1. LoadImaged
2. Label → multi-channel
3. NormalizeIntensityd (nonzero, channel-wise)
4. ToTensord

### Test transforms (`test_transform`)

Same as validation in this repo:

1. LoadImaged
2. Label → multi-channel
3. NormalizeIntensityd (nonzero, channel-wise)
4. ToTensord

---

## Model architecture (SwinUNETR)

Model class: `monai.networks.nets.SwinUNETR`

### Instantiation during training (`main.py`)

Key parameters:

- `img_size=(roi_x, roi_y, roi_z)` (the patch/ROI size used for training and validation inference)
- `in_channels=4`
- `out_channels=3`
- `feature_size=48` (default in this repo; controls channel widths in encoder/decoder)
- `use_checkpoint` optional (gradient checkpointing inside the transformer for lower memory)

### What SwinUNETR is (conceptually)

SwinUNETR combines:

- A **Swin Transformer** encoder (hierarchical, window-based self-attention with shifted windows) producing multi-scale features.
- A **U-Net style decoder** with upsampling + skip connections that fuse encoder features into full-resolution segmentation logits.

The output is a 3-channel logit volume representing `[TC, WT, ET]` masks.

---

## Loss function

Loss used for optimization (from `main.py`):

- **Dice loss**: `monai.losses.DiceLoss`
  - `sigmoid=True` (multi-label; per-channel sigmoid)
  - `to_onehot_y=False` (ground truth already multi-channel)
  - Optional: `squared_pred=True` when `--squared_dice`
  - Optional smoothing:
    - `smooth_nr` (numerator smoothing)
    - `smooth_dr` (denominator smoothing)

There is **no cross-entropy / BCE** term in the default training loop; only Dice loss is used.

---

## Metric (reported numbers)

Metric used during validation (from `main.py` / `trainer.py`):

- **DiceMetric**:
  - `include_background=True`
  - `reduction=MEAN_BATCH`
  - reports per-channel Dice for `[TC, WT, ET]`

Post-processing before metric:

- Apply sigmoid: `Activations(sigmoid=True)`
- Threshold at 0.5: `AsDiscrete(argmax=False, logit_thresh=0.5)`

The checkpoint selection metric is the **mean** of the 3 Dice values: \((Dice_{TC} + Dice_{WT} + Dice_{ET}) / 3\).

---

## Inference details

Validation and test-time inference both use **sliding window inference**:

- Function: `monai.inferers.sliding_window_inference`
- `roi_size = [roi_x, roi_y, roi_z]`
- `overlap = --infer_overlap` (default training: 0.5; test.py default: 0.6)
- `sw_batch_size`:
  - training/validation uses `--sw_batch_size` (default 4)
  - `test.py` uses `sw_batch_size=1`

Post-processing:

- `sigmoid` → probabilities
- threshold 0.5 → binary masks

---

## Export mask format (`test.py`)

`test.py` converts channel masks back to a single-label BraTS-style mask:

- WT channel → label **2**
- TC channel → label **1**
- ET channel → label **4**

It writes a `.nii.gz` with the **original affine** taken from the input image metadata.

---

## Optimizer & LR schedule (training)

From `main.py`:

- **Optimizer**: AdamW by default (`--optim_name adamw`)
  - `lr = --optim_lr` (default \(1 \times 10^{-4}\))
  - `weight_decay = --reg_weight` (default \(1 \times 10^{-5}\))
- **LR schedule**:
  - Default: `warmup_cosine` → `LinearWarmupCosineAnnealingLR`
  - Warmup epochs: `--warmup_epochs` (default 50)

---

## Checkpointing

When `--save_checkpoint` is enabled (`trainer.py`):

- Saves `model_final.pt` at every validation event.
- Saves `model.pt` when a new best mean Dice is achieved (copies from `model_final.pt`).

Both checkpoints store:

- `epoch`
- `best_acc` (best mean Dice so far)
- `state_dict`
- (optionally) `optimizer` and `scheduler` states

