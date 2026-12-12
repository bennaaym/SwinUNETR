# C4 four-category training crops

The revised C4 run uses the same Fold-2 split, pretrained missing-T1c
specialist, 96³ ROI, preprocessing, augmentation, and losses as the original.
Its crop sampler draws ET, non-enhancing core, edema, and outside-WT centers
with probabilities 40%, 30%, 20%, and 10%. The sampler draws a voxel uniformly
within that class. It first tries the requested class, then the configured
alternate tumor classes in order, then background. If a volume has no
background, a background request tries edema, core, then ET. A fallback reason
such as `et_to_edema` identifies the missing requested category and the
selected replacement. The crop shifts inward at image edges and all spatial
transforms act jointly on images and labels. The recorded center coordinates
refer to the foreground-cropped volume and its ROI before augmentation.

The existing S1/S2 experiments continue to use their 50/30/20 legacy sampler.
For the revised config, `crop_sampling.strategy: legacy` selects that sampler
when the `probabilities` and `fallback` mappings are replaced by the legacy
`et_ratio`, `tc_non_et_ratio`, and `background_ratio` fields. Disable
`crop_sampling.enabled` and `specialist.ettc_aware_sampling` to restore random
crops. Validation and inference keep their existing full-volume preprocessing
and sliding-window protocol.

## Diagnostics

With `diagnostics.crop_sampling.enabled: true`, the main training process writes
`diagnostics/crop_sampling/crop_statistics.csv` and `epoch_summary.csv` below the
run directory. The diagnostic logger supports one training process with batch
size 1 and multiple data-loader workers. Each per-crop row therefore also
represents one batch.

- Counts are calculated on the actual augmented `[TC, WT, ET]` target.
  Non-enhancing core is `TC − ET`, edema is `WT − TC`, and background is
  `ROI volume − WT`. The four exclusive tissue counts sum to the ROI volume.
  Under the BraTS 2024 label mapping, resection cavity is outside WT.
- Occupancy is `100 × WT voxels / ROI voxels`. The number of classes counts the
  four exclusive tissues with positive voxel counts. Tissue-presence fields
  test whether their counts are positive. Multiple tumor classes means at
  least two of ET, non-enhancing core, and edema are present.
- Content groups partition all crops into empty (`WT = 0`), WT only
  (`WT > 0, TC = 0`), TC without ET (`TC > 0, ET = 0`), or ET present.
  Low-tumor is a separate flag and excludes empty crops. Its default is
  `0 < WT < 100` voxels.
- `seg_loss`, `prototype_loss`, and `supcon_loss` are the unweighted batch
  losses. A high-loss batch has `seg_loss >= 0.99`. Empty/nonempty mean loss
  fields are blank if their group has zero crops.
- A valid prototype example is a sampled feature used by the prototype
  objective. A valid tumor prototype example additionally has a non-background
  tissue label. A valid SupCon anchor has an eligible positive and a
  different-class negative. Positive and negative pair counts are ordered
  anchor–partner pairs for those valid anchors. The segmentation-only control
  uses zero counts and losses for its disabled auxiliary objectives.
- Center distributions divide the requested or actual center counts by all
  crops. Configured probabilities describe the requested draw. The fallback
  percentage counts crops with different requested and actual categories, and
  `fallback_reasons` stores a JSON object of transition counts.
- Tissue prevalence, content rates, and auxiliary batch-availability rates use
  the entire epoch as denominator. WT, TC, and ET means and medians include zero
  counts. TensorBoard logs numeric summaries under `crop_sampling/`.

The logger saves seven PNG plots under `plots/epoch_NNNN/` every
`plot_every_epochs` epochs. The first epoch and each scheduled validation
epoch save up to `max_examples_per_category` examples per available center
category, plus empty and low-tumor examples when present. Warnings use
configurable fractions for empty and low-tumor crops, scarce ET/core,
scarce valid SupCon anchors, and configured/requested versus realized center
deviations. They leave the probabilities and training loop intact.

## Training and evaluation

```bash
source .venv310/bin/activate
python main.py --config configs/c4_tumor_aware_crops_fold2.yaml
python main.py --config configs/c4_tumor_aware_crops_seg_only_fold2.yaml
```

The segmentation-only control uses the same sampler, seed, initialization,
and training and validation settings. Evaluate each arm's
`best_et_tc.pt` on Fold 2 using its own config and a separate evaluation output
directory. Compare ET Dice, TC Dice, their mean, and WT Dice before interpreting
the change as an improvement. Example for the contrastive arm:

```bash
python main.py --config configs/c4_tumor_aware_crops_fold2.yaml --eval_only \
  --checkpoint runs/c4_tumor_aware_crops/fold_2/best_et_tc.pt \
  --logdir c4_tumor_aware_crops/fold_2_eval
```

The eight-crop CPU smoke artifacts are under
`runs/c4_tumor_aware_crops_smoke/fold_2/diagnostics/crop_sampling/`.
The smoke used the pretrained specialist, real Fold-2 training crops, 128
mined positions per crop, and eight optimizer steps. This sample demonstrates
the diagnostics and is too small to estimate training-wide crop frequencies.
