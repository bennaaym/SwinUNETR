# C4 read-only diagnosis

The probe loads a saved checkpoint and runs the existing sampler, miner, and
losses on 32 seeded training crops. It writes crop-level pair counts, prototype
assignments, and feature and encoder2 gradient measurements without an
optimizer. The command uses a new output directory and supports an explicit
checkpoint path for later comparisons.

```bash
python diagnose_c4.py --run runs/c4_tumor_aware_crops/fold_2_resume \
  --output runs/c4_diagnosis_next --crops 32 --gradient-every 2
```

The first probe used the completed epoch-6 checkpoint on CPU with full
precision. Results are in `runs/c4_diagnosis_fold2/`.

- In 32 training crops, 16 contained both ET and non-enhancing core at native
  resolution. Thirteen had both after eligibility filtering, and all 13 yielded
  valid ET–core negatives. Thirty-one crops had valid SupCon anchors of some
  class.
- Background, edema, core and ET represented 70.52%, 17.86%, 2.91% and 8.70%
  of valid anchors, respectively. ET↔core accounted for 2.17% of directed valid
  negative pairs. When the counterpart was sampled, core was the most similar
  negative for 550 of 1,942 ET anchors and ET was the most similar negative for
  633 of 925 core anchors. These hardest-negative counts describe the selected
  SupCon pool after mining.
- Median Dice–SupCon gradient cosine was approximately zero at the shared
  encoder2 feature and +0.045 for encoder2 parameters across 15 defined
  comparisons. Ten parameter comparisons were positive, and the median
  weighted SupCon norm was 8% of the Dice norm at those parameters. Prototype
  gradients had median cosine +0.029 and median weighted norm 14% of Dice.
- The epoch-6 training log assigns 29,365 versus 565 core positions and 79,868
  versus 884 ET positions to their respective two prototypes. This measures
  unequal utilization. The follow-up retains the same prototype bank.
- Both PCA figures show 256 points per tissue, with identical sampled voxel
  positions across heads. The images use labeled validation crops centered on
  the WT bounding box, and the provenance file records the cases and ROIs.
  Their class frequencies are fixed for visibility. Availability and pair
  frequency should be read from the training-probe CSV instead.

The probe diagnoses core anchor imbalance and limited ET–core co-occurrence.
It gives a local gradient-alignment measurement at one checkpoint. Fold-2 Dice
at subsequent validations is the test of whether the auxiliary objectives help.

## Separate follow-up

`configs/c4_tumor_aware_crops_balanced_fold2.yaml` gives equal weight to each
tissue class with valid SupCon anchors in a crop. It also reserves half of the
hard-position budget for ET and core positions ranked by cosine similarity
against the opposite class when available. Any unused quota goes back to the
general hard miner. The changed sample pool feeds both auxiliary heads as in
the current C4 pipeline, and the prototype architecture and prototype loss
formula stay the same.

```bash
python main.py --config configs/c4_tumor_aware_crops_balanced_fold2.yaml
python main.py --config configs/c4_tumor_aware_crops_seg_only_fold2.yaml
```

The matched control keeps the four-category crop sampler, initialization,
optimizer, and 100-epoch schedule. Both configs have separate output paths.
Compare current C4, balanced C4, and the segmentation-only control on Fold-2
ET, TC, and WT Dice after validation checkpoints become available.
