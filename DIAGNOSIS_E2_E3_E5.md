# E2/E3/E5 diagnostic workflow

This workflow does **not** run automatically. It reads the current best E2, E3 and E5 Fold-2 checkpoints and the original epoch-279 missing-T1c specialist. The `snapshot` stage pins them in a new directory using hard links where possible; it also pins the current JSONL logs and optional latest checkpoints. This prevents a concurrently training run from changing the checkpoint under later stages. No historical run file or checkpoint is modified. If a hard link is unavailable, the checkpoint is copied.

Run from the repository root. Choose a new output directory for each snapshot. The example below is `runs/e2_e3_e5_diagnosis_snapshot1`; change it if it already exists.

```bash
.venv310/bin/python diagnose_experiments.py snapshot --output runs/e2_e3_e5_diagnosis_snapshot1
.venv310/bin/python diagnose_experiments.py collect --output runs/e2_e3_e5_diagnosis_snapshot1 --device cuda
.venv310/bin/python diagnose_experiments.py analyze --output runs/e2_e3_e5_diagnosis_snapshot1 --device cpu
.venv310/bin/python diagnose_experiments.py features --output runs/e2_e3_e5_diagnosis_snapshot1 --device cuda --feature-cases 8 --samples-per-class 64
.venv310/bin/python diagnose_experiments.py overlays --output runs/e2_e3_e5_diagnosis_snapshot1 --device cuda
.venv310/bin/python diagnose_experiments.py report --output runs/e2_e3_e5_diagnosis_snapshot1 --device cpu
```

`collect` is four full Fold-2 inference passes. It uses the repository's 96³ sliding windows, overlap 0.5, threshold 0.5, and shared `scan_metrics` definitions. It caches the per-scan results in the diagnosis directory and skips a model if that model's cache already exists. `analyze` reuses those caches without inference, computes parameter drift on CPU, and writes the consolidated table, paired-scan CSV, plots, and overlay selection. `features` runs all four models on up to eight fixed validation crops. `overlays` performs targeted inference only on the selected improvement/regression scans. `report` reads all resulting statistics and writes `DIAGNOSTIC_REPORT.md`.

The main outputs are:

- `analysis/diagnostic_comparison.csv`: ET/TC/WT Dice, TP, FP, FN, precision, recall, predicted/reference volume ratio, smallest-quartile Dice, zero overlaps and scan improvement/regression counts.
- `analysis/paired_scans.csv`: every paired scan's Dice and TP/FP/FN change.
- `analysis/optimization.png`, `analysis/parameter_drift.png`, `parameter_drift.csv`: loss/validation trajectories and encoder, decoder and segmentation-head drift at pinned best and latest checkpoints.
- `analysis/e2_sampling.json`, `analysis/e2_sampling.png`, `analysis/e2_small_region_exposure.png`: requested/actual categories, fallbacks and tumor-volume-quartile crop exposure.
- `features/feature_separation.json`, `features/fixed_feature_samples.npz`, `features/fixed_validation_pca.png`, `features/cosine_matrices.png`: same scans, crops and tissue positions for all four models' **raw encoder2** features. All PCA panels use one common basis.
- `overlays/*.png`: fixed-style ET/TC overlays of the baseline and all three experiments for selected improved/regressed scans.
- `DIAGNOSTIC_REPORT.md`: measurements, plausible mechanisms, limits and a conditional smallest-next-experiment recommendation.

A key limit: the training loop retains only best and latest checkpoints, not every validation-epoch state. The diagnosis can describe drift at those snapshots and compare them with matching validation epochs when available. It cannot establish a drift/performance correlation from a full checkpoint trajectory that does not exist. E5's feature results are supporting diagnostics; visual clustering or nearest-neighbor accuracy alone does not demonstrate segmentation improvement.
