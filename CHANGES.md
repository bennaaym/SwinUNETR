# Changes Made to Support BraTS2024 Training

This document records every modification made to the original codebase and the
reasoning behind each one. The original code was designed exclusively for
BraTS2021 and failed silently when used with BraTS2023/2024 data — training
loss decreased normally but all Dice scores remained frozen near zero for the
entire run.

---

## Root Cause

The original pipeline used MONAI's built-in transform:

```python
transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label")
```

This transform is hardcoded for **BraTS2021 label conventions** where:

| Label | Region |
|---|---|
| 0 | Background |
| 1 | Necrotic Core (NCR) |
| 2 | Peritumoral Edema (ED) |
| 4 | Enhancing Tumor (ET) — **label 4, not 3** |

BraTS2023 and BraTS2024 use **label 3 for ET** (label 4 does not exist in
BraTS2023, and in BraTS2024 label 4 is the Resection Cavity). Applying the
BraTS2021 transform to BraTS2023/2024 data produced an all-zero ET channel,
causing the model to learn nothing meaningful for that class and corrupting the
WT channel in BraTS2024.

---

## File Changes

### 1. `utils/data_utils.py`

**What changed:** Replaced the hardcoded `ConvertToMultiChannelBasedOnBratsClassesd`
with a new helper function `_brats_label_transform` that returns the correct
`Lambdad` transform based on the dataset version.

**New function added (lines 93–135):**

```python
def _brats_label_transform(dataset: str) -> transforms.MapTransform:
    """
    Return the correct label-to-multichannel transform for the given BraTS dataset.

    BraTS2021 : ET = label 4  (original pipeline)
    BraTS2023 : ET = label 3  (label 4 does not exist)
    BraTS2024 : ET = label 3, RC (Resection Cavity) = label 4
                RC is included in WT (Option B — recommended for post-treatment)

    Output channels in all cases: [TC, WT, ET]
    """
    if dataset == "brats2021":
        return transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label")

    if dataset == "brats2023":
        return transforms.Lambdad(
            keys="label",
            func=lambda x: torch.stack(
                [
                    (x == 1) | (x == 3),                         # TC : NCR + ET
                    (x == 1) | (x == 2) | (x == 3),              # WT : NCR + Edema + ET
                    x == 3,                                       # ET
                ],
                dim=0,
            ).float(),
        )

    if dataset == "brats2024":
        return transforms.Lambdad(
            keys="label",
            func=lambda x: torch.stack(
                [
                    (x == 1) | (x == 3),                         # TC : NETC + ET
                    (x == 1) | (x == 2) | (x == 3) | (x == 4),  # WT : NETC + SNFH + ET + RC
                    x == 3,                                       # ET
                ],
                dim=0,
            ).float(),
        )

    raise ValueError(
        f"Unknown dataset '{dataset}'. Choose from: brats2021, brats2023, brats2024"
    )
```

**Label mapping per dataset:**

| Channel | BraTS2021 | BraTS2023 | BraTS2024 |
|---|---|---|---|
| TC (Tumor Core) | label 1 + label 4 | label 1 + label 3 | label 1 + label 3 |
| WT (Whole Tumor) | label 1 + label 2 + label 4 | label 1 + label 2 + label 3 | label 1 + label 2 + label 3 + label 4 |
| ET (Enhancing Tumor) | label 4 | label 3 | label 3 |

In BraTS2024, label 4 is the **Resection Cavity (RC)** — a post-treatment
artifact included in WT because it occupies the space of the former tumor core.

**In `get_loader`:** All three occurrences of
`transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label")` were
replaced with a single `label_transform` variable:

```python
label_transform = _brats_label_transform(getattr(args, "dataset", "brats2021"))
```

This is used in `train_transform`, `val_transform`, and `test_transform`.

---

### 2. `main.py`

**Change 1 — Added `--dataset` argument** so the correct label mapping can be
selected at runtime without modifying code:

```python
parser.add_argument(
    "--dataset",
    default="brats2023",
    type=str,
    choices=["brats2021", "brats2023", "brats2024"],
    help="BraTS dataset version — controls label-to-channel mapping. "
         "brats2021: ET=label4 (original). "
         "brats2023: ET=label3. "
         "brats2024: ET=label3, RC=label4 (RC included in WT).",
)
```

**Change 2 — Added `img_size` to `SwinUNETR` instantiation** required by
MONAI ≥ 1.0.0:

```python
# Before
model = SwinUNETR(
    in_channels=args.in_channels,
    out_channels=args.out_channels,
    feature_size=args.feature_size,
    use_checkpoint=args.use_checkpoint,
)

# After
model = SwinUNETR(
    img_size=(args.roi_x, args.roi_y, args.roi_z),
    in_channels=args.in_channels,
    out_channels=args.out_channels,
    feature_size=args.feature_size,
    use_checkpoint=args.use_checkpoint,
)
```

The default values `roi_x=96, roi_y=96, roi_z=96` are already defined in the
argument parser so no extra flags are needed.

---

### 3. `trainer.py`

**Change — Show last known Dice alongside loss in every epoch summary line.**

Before, the epoch summary only printed the training loss. Dice scores were
printed separately only during validation epochs, making it hard to track both
metrics together.

Added a `last_val_acc` tracker initialized to zeros before the training loop:

```python
last_val_acc = np.zeros(3)
```

Updated after each validation run:

```python
last_val_acc = val_acc
```

Updated epoch summary print to include Dice:

```python
# Before
print(
    "Final training  {}/{}".format(epoch, args.max_epochs - 1),
    "loss: {:.4f}".format(train_loss),
    "time {:.2f}s".format(time.time() - epoch_time),
)

# After
print(
    "Final training  {}/{}".format(epoch, args.max_epochs - 1),
    "loss: {:.4f}".format(train_loss),
    "| Dice_TC: {:.4f}  Dice_WT: {:.4f}  Dice_ET: {:.4f}".format(
        last_val_acc[0], last_val_acc[1], last_val_acc[2]
    ),
    "time {:.2f}s".format(time.time() - epoch_time),
)
```

Dice shows `0.0000` before the first validation run and holds the last computed
value on subsequent epochs until the next validation updates it.

---

### 4. `requirements.txt`

**What changed:** Replaced the pinned git commit of MONAI with the actual
working package versions confirmed on the running instance.

```diff
- git+https://github.com/Project-MONAI/MONAI.git@07de215c
- nibabel==3.1.1
- tqdm==4.59.0
- einops==0.4.1
- tensorboardX==2.1
+ monai==1.1.0
+ nibabel==5.3.3
+ tqdm==4.59.0
+ einops==0.8.2
+ tensorboardX==2.1
+ protobuf==3.20.3
+ numpy==1.26.4
+ pytorch-ignite==0.4.12
```

**Why these specific versions:**

| Package | Reason for pin |
|---|---|
| `monai==1.1.0` | Minimum version with `SwinUNETR` and without the `uint32` overflow bug in transforms |
| `protobuf==3.20.3` | `tensorboardX 2.1` fails to import with `protobuf >= 4.x` |
| `numpy==1.26.4` | PyTorch compiled against NumPy 1.x — NumPy 2.x causes `_ARRAY_API not found` |
| `pytorch-ignite==0.4.12` | Compatible with MONAI 1.1.0 distributed utilities |

---

### 5. `train.sh` (new file)

A convenience shell script wrapping the full training command. Configurable
variables at the top of the file (`DATASET`, `DATA_DIR`, `FOLD`, etc.) make it
easy to switch datasets or folds without retyping the full command.

Usage:
```bash
chmod +x train.sh
./train.sh
```

Training runs via `nohup` in the background and logs stream live via `tail -f`.

---

## New Files Added

| File | Purpose |
|---|---|
| `check_labels.py` | Scans BraTS data directories and reports unique label values and voxel counts |
| `explore_brats2023.py` | Dataset exploration for BraTS2023-GLI: structure, dimensions, labels, folds JSON |
| `explore_brats2024.py` | Dataset exploration for BraTS2024-GLI: structure, longitudinal splits, label analysis, folds JSON |
| `DATASET_ANALYSIS.md` | Comprehensive analysis of dataset differences and recommended label mappings |
| `CHANGES.md` | This file |

---

## Training Command Reference

```bash
# BraTS2024
python main.py \
  --dataset brats2024 \
  --data_dir /SwinUNETR/data/brats2024 \
  --json_list ./jsons/brats2024_folds.json \
  --logdir brats2024_fold0 \
  --fold 0 \
  --max_epochs 300 \
  --val_every 20 \
  --feature_size 48 \
  --in_channels 4 \
  --out_channels 3 \
  --use_checkpoint \
  --save_checkpoint \
  --squared_dice

# BraTS2023
python main.py \
  --dataset brats2023 \
  --data_dir /SwinUNETR/data/brats2023 \
  --json_list ./jsons/brats2023_folds.json \
  --logdir brats2023_fold0 \
  --fold 0 \
  --max_epochs 300 \
  --val_every 20 \
  --feature_size 48 \
  --in_channels 4 \
  --out_channels 3 \
  --use_checkpoint \
  --save_checkpoint \
  --squared_dice

# BraTS2021 (original — unchanged behaviour)
python main.py \
  --dataset brats2021 \
  --data_dir /dataset/brats2021 \
  --json_list ./jsons/brats21_folds.json \
  --logdir brats2021_fold0 \
  --fold 0 \
  --max_epochs 300 \
  --val_every 20 \
  --feature_size 48 \
  --in_channels 4 \
  --out_channels 3 \
  --use_checkpoint \
  --save_checkpoint \
  --squared_dice
```
