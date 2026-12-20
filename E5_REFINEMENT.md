# E5 refinement: manual execution

Run commands from the repository root with `.venv310` active or use the interpreter below. No stage executes on import.

## Threshold calibration

The existing diagnostic snapshot pins the specialist and E5 epoch-15 best checkpoints. The original E5 best score is 0.4120401. The cache command runs one full Fold-2 inference pass per checkpoint and writes float32 sigmoid probabilities and ground truth under a new `runs/e5_threshold_calibration/cache` directory. There are no pre-existing sigmoid probability caches to reuse. Cache files are reused if the command is repeated with the same checkpoint identity. These volumes can require substantial disk space.

```bash
.venv310/bin/python calibrate_e5.py cache --model specialist --checkpoint runs/e2_e3_e5_diagnosis_snapshot1/checkpoints/specialist.pt --output runs/e5_threshold_calibration --device cuda
.venv310/bin/python calibrate_e5.py cache --model E5 --checkpoint runs/e2_e3_e5_diagnosis_snapshot1/checkpoints/E5.pt --output runs/e5_threshold_calibration --device cuda
.venv310/bin/python calibrate_e5.py sweep --output runs/e5_threshold_calibration --seed 12345 --calibration-fraction 0.5
```

The first two cache commands may run in parallel if GPU memory permits; the sweep must wait for both. The sweep reads cached probabilities only. It tests independent ET and TC thresholds from 0.30 to 0.90 in 0.05 steps, with WT at 0.50. It writes one CSV of all 676 model/subset/threshold combinations, selected thresholds, plots and a Markdown summary under `runs/e5_threshold_calibration/sweep`.

Mean ET/TC scan Dice excludes scans with empty reference regions, matching the shared evaluation. The original inference thresholds [TC, WT, ET] independently, without a hierarchy projection, so calibration preserves that behavior. The split groups scans by patient ID with a fixed seed. The held-out subset is held out from *threshold selection*, but both checkpoints were chosen on the full Fold-2 validation partition. These are not independent test results. Select a fresh output directory for a new sweep; existing sweep results are never overwritten.

## E5-LowSupCon

`configs/e5_low_supcon_fold2.yaml` differs from `configs/e5_fold2.yaml` only in experiment name, new output directory and SupCon weight 0.02 to 0.01. The training code uses the same specialist epoch-279 initialization, Dice segmentation loss, crop sampler, architecture, optimizer, 100-epoch scheduler, seed and Fold-2 split. It multiplies the raw contrastive loss by the configured weight once. The checkpoint includes the projection head, optimizer, scheduler and RNG states for resume. Training logs record total, segmentation, raw and weighted contrastive losses, valid anchors, positive pairs, learning rate, and validation Dice. `best.json` records best epoch and score.

Optional 25-epoch screen, then continue to epoch 100 with the original 100-epoch schedule:

```bash
.venv310/bin/python experiments.py train --config configs/e5_low_supcon_fold2.yaml --stop-after-epoch 25
.venv310/bin/python experiments.py train --config configs/e5_low_supcon_fold2.yaml --resume runs/e5_low_supcon_100ep_fold2/checkpoint_latest.pt
```

Alternatively, for a new uninterrupted 100-epoch run, execute only:

```bash
.venv310/bin/python experiments.py train --config configs/e5_low_supcon_fold2.yaml
```

If interrupted, resume with the `--resume` command above. Evaluate the best checkpoint after training:

```bash
.venv310/bin/python experiments.py evaluate --config configs/e5_low_supcon_fold2.yaml --checkpoint runs/e5_low_supcon_100ep_fold2/best_et_tc.pt
```

## Three-model comparison

After LowSupCon evaluation, generate segmentation results and then features:

```bash
.venv310/bin/python compare_e5_refinement.py segmentation --diagnosis runs/e2_e3_e5_diagnosis_snapshot1 --low-run runs/e5_low_supcon_100ep_fold2 --output runs/e5_refinement_comparison
.venv310/bin/python compare_e5_refinement.py features --diagnosis runs/e2_e3_e5_diagnosis_snapshot1 --low-run runs/e5_low_supcon_100ep_fold2 --output runs/e5_refinement_comparison --device cuda
```

The comparison reuses specialist and E5 per-scan results and their fixed raw `encoder2` features from the prior diagnosis. The feature stage extracts LowSupCon features on the same scans, crops and tissue positions and verifies their labels. The segmentation stage writes detailed metrics, figures and patient-cluster paired 95% bootstrap intervals. The feature stage adds cosine and nearest-neighbor measures, common-basis PCA, and a compact combined CSV. Spatial correlation may inflate nearest-neighbor accuracy; PCA clustering alone cannot prove better discrimination.

No result is implied until these commands are run. The threshold-calibration split and the three-model comparison share Fold-2 cases and should be interpreted as diagnostic validation analysis.
