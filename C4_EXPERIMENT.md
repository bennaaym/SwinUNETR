# C4 — Tumor-Aware Contrastive and Prototype Learning

## Hypothesis

C4 fine-tunes the existing missing-T1c specialist with tissue-aware feature
geometry. Multi-prototype supervision can represent heterogeneous tissue while
sampled supervised contrastive learning emphasizes confusing ET/core and
core/edema positions. The intended outcome is higher ET and TC Dice without a
material WT regression. No improvement is claimed until Fold-2 predictions are
evaluated.

## Architecture and feature point

The segmentation network remains the original three-channel SwinUNETR and
receives channels `[T1n, T2w, T2f]`; T1c is physically absent. C4 captures the
`encoder2` output (`enc1` in MONAI's forward), which is `[B, 48, 48, 48, 48]`
for the configured 96³ ROI. Spatial dimensions are read at runtime. Independent
`Conv1x1x1 -> GELU -> Conv1x1x1 -> L2` heads map it to 64-dimensional prototype
and SupCon embeddings. Calling `model(x)` remains the stock segmentation path;
only training calls `model(x, return_c4=True)`.

## Targets and objectives

Repository masks remain `[TC, WT, ET]` for the unchanged segmentation Dice
loss. Auxiliary targets are exclusive:

- 0: background
- 1: edema/non-core, `WT - TC`
- 2: non-enhancing core, `TC - ET`
- 3: enhancing tumor, `ET`

Inconsistent nesting, invalid image padding, and optionally mixed downsampled
boundary cells are ignored. Labels use nearest-neighbour resizing.

For normalized embedding `z`, prototype `p(c,k)` and temperature `tau`, the
class score is

```text
s_c(z) = logsumexp_k(z·p(c,k)/tau) - log(K)
L_proto = CE(s(z), y)
```

Thus another prototype of the correct class is never a negative. A hinge
penalty applies only when within-class prototype cosine similarity exceeds
0.2; it does not force equal occupancy. Occupancy is logged per class and
prototype.

SupCon uses only unique mined positions. For each valid anchor it averages log
probabilities over same-class positives and all different-class negatives. It
prefers the anchor's prototype subgroup when such positives exist, then falls
back to all same-class positives. Anchors without both a positive and a
negative are skipped with a differentiable zero loss when none remain.

The miner selects 50% class-balanced random positions and 50% hard positions.
Hard scores combine detached segmentation uncertainty/error and detached
different-class cosine confusion. The hard candidate pool is capped at 2,048,
so C4 never creates a full 48³-by-48³ matrix. No cross-batch memory or
validation-derived state is used.

```text
L = L_seg + wp(t)L_proto + ws(t)L_supcon + wd(t)L_diversity
w(t) = configured_weight * min(1, (epoch + 1) / warmup_epochs)
```

## Initialization

C4 uses exactly:

```text
./runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt
```

It is the Fold-2 missing-T1c checkpoint at epoch 279, with patch-embedding
weight shape `[48, 3, 2, 2, 2]` and stored ET/TC selection score
`0.4121016412973404`. Only C4 head/prototype parameters are newly initialized.

## Configuration

The complete configuration is
`configs/c4_proto_supcon_hardmining_fold2.yaml`. Important fields are:

- `training.max_epochs`: 100 epochs.
- `feature_level`, `embedding_dim`: selected encoder scale and head width.
- `prototypes.classes`, `prototypes_per_class`, `temperature`: prototype bank.
- `supcon.temperature`, `prototype_aware_positives`: SupCon geometry.
- `mining.samples_per_crop`, random/hard fractions, boundary exclusion.
- `loss.*_weight`, `auxiliary_warmup_epochs`: objective weights.
- `diagnostics.gradient_interval`, `gradient_cosine`: non-mutating shared-feature diagnostics.
- `visualization.interval`, `max_embeddings`, `fixed_seed`: reproducible exports.

All C4 behavior is absent unless `contrastive.enabled: true`. Old YAML files
construct their original model and retain their original forward calls.

## Commands

Activate the repository environment first:

```bash
source .venv310/bin/activate
```

Start C4 (only after a CUDA smoke test):

```bash
python main.py --config configs/c4_proto_supcon_hardmining_fold2.yaml
```

Resume all model, optimizer, scheduler, AMP, epoch and RNG state:

```bash
python main.py \
  --config configs/c4_proto_supcon_hardmining_fold2.yaml \
  --resume runs/c4_proto_supcon_hardmining/fold_2/checkpoint_latest.pt
```

Evaluate the best C4 checkpoint through the same Fold-2 validation pipeline:

```bash
python main.py \
  --config configs/c4_proto_supcon_hardmining_fold2.yaml \
  --eval_only \
  --checkpoint runs/c4_proto_supcon_hardmining/fold_2/best_et_tc.pt
```

The automatically exported
`runs/c4_proto_supcon_hardmining/fold_2/best_et_tc_inference.pt` contains only
stock specialist weights and can be evaluated with the original specialist
configuration. Full C4 checkpoints retain heads, prototypes, optimizer,
scheduler, scaler, epoch, effective configuration and RNG states.

Run the original specialist without C4:

```bash
python main.py --config configs/t1c_missing_3ch_specialist_fold2.yaml
```

## Logging and visualization

TensorBoard records every raw/weighted objective, effective weights, learning
rate, mined anchors, valid pairs, hard similarities, occupancy and periodic
gradient norms/cosine. CSV and PNG outputs are placed below:

```text
runs/c4_proto_supcon_hardmining/fold_2/
  metrics/{train_metrics.csv,val_metrics.csv}
  visualizations/{loss_curves,dice_curves,prototype_space,supcon_space,
                  prototype_occupancy,hard_mining,segmentation}/
```

Batch-size-one C4 training exports crops whose segmentation loss displays as
`1.0000` to `visualizations/seg_loss_1/`. The `samples.csv` index includes the
patient, timepoint, full-precision loss, and target and predicted voxel counts
for TC, WT and ET. Each PNG shows the augmented T2f crop, target, prediction and
error in three views. The tissue overlays use green for edema, blue for
non-enhancing core and red for enhancing tumor.

Embedding PCA fits a reference basis on the first fixed validation snapshot
and reuses it thereafter. Prototype cosine matrices and fixed-case prediction
panels are exported at the configured interval. On the first interval the
original specialist is reloaded from the immutable initialization checkpoint,
its prediction is cached, and later panels reuse that fixed baseline.

## Memory and failure cases

The two dense 48³ x 64 maps are the main incremental activation cost (about
54 MiB together in fp32, about 27 MiB in fp16, before gradients). SupCon is
limited to 1,024 selected samples; its 1,024² fp32 similarity matrix is about
4 MiB. The hard-candidate matrix is capped at 2,048² (about 16 MiB). Reduce
`samples_per_crop`, `embedding_dim`, or the visualization sample count if
memory is tight. Batch size one is supported.

Empty tumors yield background samples; absent tissue classes and singleton
classes are skipped safely. A crop containing only one represented class has
no valid SupCon negatives and returns differentiable zero. Prototype occupancy
can still become imbalanced, and boundary filtering can leave very few ET
positions. The initial weights and temperatures are starting points, not
validated optima.

Suggested ablations are: prototype-only, SupCon-only, random-only mining,
one versus two/four prototypes, boundary filtering off, prototype-aware
positives off, feature levels 24/48, and auxiliary weights 0.01/0.05/0.1.
