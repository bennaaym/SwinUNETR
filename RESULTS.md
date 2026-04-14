# Results (BraTS 2024 – SwinUNETR)

This file summarizes the training logs under `results/`:

- `results/fold0/brats2024_fold0.log`
- `results/fold1/brats2024_fold1.log`
- `results/fold2/brats2024_fold2.log`
- `results/fold3/brats2024_fold3.log`
- `results/fold4/brats2024_fold4.log`

## What’s reported

- **Final validation Dice**: the final line `Final validation stats ... Dice_TC / Dice_WT / Dice_ET`.
- **Best Accuracy**: the `Training Finished !, Best Accuracy: ...` value reported by the training script (this appears to be the model-selection metric; often close to the mean Dice).
- **Checkpoints**: logs indicate checkpoints were written to `./runs/brats2024_foldX/` (e.g. `model.pt`, `model_final.pt`).

## Per-fold summary


| Fold | Final Dice_TC | Final Dice_WT | Final Dice_ET | Final mean Dice (TC/WT/ET) | Best Accuracy |
| ---- | ------------- | ------------- | ------------- | -------------------------- | ------------- |
| 0    | 0.6521        | 0.8596        | 0.6748        | 0.7288                     | 0.7288        |
| 1    | 0.6235        | 0.8439        | 0.6326        | 0.7000                     | 0.7048        |
| 2    | 0.6180        | 0.8398        | 0.6256        | 0.6945                     | 0.6970        |
| 3    | 0.6373        | 0.8533        | 0.6435        | 0.7114                     | 0.7115        |
| 4    | 0.6266        | 0.8274        | 0.6505        | 0.7015                     | 0.7015        |


Notes:

- **Final mean Dice** is computed as (\mathrm{DiceTC} + \mathrm{DiceWT} + \mathrm{DiceET}) / 3 using the final validation stats line in each log.
- Fold 0 and fold 4 logs explicitly show a `new best (...)` message at the end, with `model.pt` being updated to the best checkpoint.

## Cross-fold aggregate (using final validation stats)

- **Mean Dice_TC**: 0.6315 (std 0.0121)
- **Mean Dice_WT**: 0.8448 (std 0.0111)
- **Mean Dice_ET**: 0.6454 (std 0.0170)
- **Mean of final mean Dice (per fold)**: 0.7072 (std 0.0121)
- **Mean Best Accuracy**: 0.7087 (std 0.0111)

## Reproducing these numbers

If you want to re-check quickly, search each log for these markers:

- `Final validation stats`
- `Training Finished !, Best Accuracy:`
- `Saving checkpoint ./runs/brats2024_fold`

