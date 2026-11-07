# Task: Implement B1 — Swin UNETR with Configurable Random Modality Dropout

## Goal

Implement **B1**, the first missing-modality robustness experiment.

B1 must keep the current **Swin UNETR architecture and baseline training pipeline unchanged**, with only one new capability:

> During training, randomly keep all four MRI modalities or drop exactly one modality according to probabilities defined in the YAML config.

The implementation must be **config-driven** so that B0 and B1 can be selected only by changing the `.yaml` file.

Do **not** implement B2 or B3 in this task.

---

## First: inspect the existing codebase

Before changing code:

1. Inspect the existing training entry point.
2. Inspect the current YAML config system.
3. Inspect dataset loading, transforms, validation, metrics, checkpointing, and logging.
4. Reuse the existing structure.
5. Make the minimum changes necessary.

Do not create a parallel training framework.

Do not duplicate existing validation or metric logic unnecessarily.

---

# Experimental definition

## MRI channel order

Use the existing dataset/channel order and verify that it is:

```text
0 = T1n
1 = T1c
2 = T2w
3 = T2f
```

Do not silently assume another order.

If the current code uses a different order, preserve the actual project order and make the config consistent with it.

---

## B1 training masks

Use these five modality-availability masks:

```text
all      = [1, 1, 1, 1]
no_t1n   = [0, 1, 1, 1]
no_t1c   = [1, 0, 1, 1]
no_t2w   = [1, 1, 0, 1]
no_t2f   = [1, 1, 1, 0]
```

Default probabilities for B1:

```text
all      = 0.50
no_t1n   = 0.125
no_t1c   = 0.125
no_t2w   = 0.125
no_t2f   = 0.125
```

Interpretation:

- 50% of training samples use all four modalities.
- The remaining 50% is split equally across the four single-modality-drop conditions.

The probabilities must come from YAML, not Python constants.

---

# Missing modality representation

A missing modality must be represented by an **exactly zero-valued channel**.

For input:

```text
[B, 4, H, W, D]
```

sample one mask per sample:

```text
[B, 4]
```

reshape to:

```text
[B, 4, 1, 1, 1]
```

then apply:

```python
masked_images = images * masks
```

Do not use:

- Gaussian noise
- sampled intensities
- mean filling
- another patient's modality
- learned missing tokens
- synthetic modalities

B1 is specifically a **zero-masked missing-modality training baseline**.

---

# Per-sample masking

The modality mask must be sampled **independently per sample**, not once per batch.

Example with batch size 2:

```text
sample 1 -> no_t1c
sample 2 -> all
```

Do not force all samples in a batch to share the same mask.

Use the project's existing random seed/reproducibility mechanism.

Do not create an uncontrolled separate random generator.

---

# Where masking happens

Apply random modality masking:

```text
load data
-> preprocessing
-> normalization
-> crop / spatial augmentation
-> intensity augmentation
-> modality masking
-> model forward
-> loss
```

The mask should be applied immediately before the forward pass so the dropped modality remains exactly zero.

Do not modify the preprocessing pipeline unless needed only to insert this masking step cleanly.

---

# B0 compatibility

The original baseline must still be runnable from config only.

B0:

```yaml
missing_modality:
  enabled: false
```

When disabled:

- no training-time masking occurs;
- the input reaches Swin UNETR unchanged;
- B0 behavior must remain the same as before this implementation.

Switching between B0 and B1 must require **no Python code edits**.

---

# Suggested YAML structure

Adapt this to the repository's existing configuration style instead of introducing an unrelated config system.

Example:

```yaml
experiment:
  name: b1_modality_dropout
  fold: 2

missing_modality:
  enabled: true
  strategy: random_single_drop

  channel_order:
    - t1n
    - t1c
    - t2w
    - t2f

  training_masks:
    - name: all
      values: [1, 1, 1, 1]
      probability: 0.50

    - name: no_t1n
      values: [0, 1, 1, 1]
      probability: 0.125

    - name: no_t1c
      values: [1, 0, 1, 1]
      probability: 0.125

    - name: no_t2w
      values: [1, 1, 0, 1]
      probability: 0.125

    - name: no_t2f
      values: [1, 1, 1, 0]
      probability: 0.125

validation:
  evaluate_modality_masks: true

  modality_masks:
    all: [1, 1, 1, 1]
    no_t1n: [0, 1, 1, 1]
    no_t1c: [1, 0, 1, 1]
    no_t2w: [1, 1, 0, 1]
    no_t2f: [1, 1, 1, 0]

checkpoint:
  selection_condition: all
  selection_metric: mean_dice
```

If the project already has equivalent sections, reuse them.

Do not overcomplicate the config.

---

# Config validation

Validate the missing-modality config once at startup.

Check that:

1. every training mask has exactly 4 entries;
2. every value is either 0 or 1;
3. every mask keeps at least one modality;
4. probabilities are present for all training masks;
5. probabilities sum to 1 within a small floating-point tolerance;
6. mask names are unique;
7. channel order contains exactly the four expected modalities.

If invalid, fail with a clear error.

Do not silently renormalize incorrect probabilities.

---

# Validation behavior

Validation must be deterministic.

Do not randomly mask validation inputs.

Evaluate the trained model independently under these five fixed conditions:

```text
all
no_t1n
no_t1c
no_t2w
no_t2f
```

For each condition, report:

```text
ET Dice
TC Dice
WT Dice
mean Dice
```

Use the existing validation/inference code and apply a fixed mask before the model forward pass.

Do not create separate duplicated validation implementations for every condition.

A simple loop over configured masks is enough.

---

# Checkpoint selection

For B1, keep checkpoint selection comparable with B0.

Select the best checkpoint using:

```text
full-modality validation mean Dice
```

That means the `all = [1,1,1,1]` validation condition remains the checkpoint-selection condition.

Do not select based on the average missing-modality score for this experiment.

---

# Fold

For this development experiment, **fold 2 is validation only**.

Use:

```text
validation fold = 2
training folds = 0, 1, 3, 4
```

Do not train on fold 2.

Do not use fold 2 samples in the training loader.

The exact same patient-level split must be preserved from the existing B0 setup.

The initial development experiment configuration should therefore use:

```text
fold = 2
```

with the meaning:

> hold out fold 2 for validation and train on all remaining folds.

Do not launch all five folds automatically.

Fold must remain configurable through YAML for later experiments.

---

# Baseline reference

The existing fold-2 full-modality B0 result is approximately:

```text
ET   = 64.92%
TC   = 64.34%
WT   = 84.52%
Mean = 71.26%
```

These values are for comparison only.

Do not hardcode them anywhere in the implementation.

---

# Logging

At startup, log the active experiment settings clearly.

Example:

```text
Experiment: b1_modality_dropout
Fold: 2
Missing modality training: enabled
Strategy: random_single_drop

Training masks:
all      [1,1,1,1] p=0.500
no_t1n   [0,1,1,1] p=0.125
no_t1c   [1,0,1,1] p=0.125
no_t2w   [1,1,0,1] p=0.125
no_t2f   [1,1,1,0] p=0.125
```

During training, track how many samples use each mask.

At the end of each epoch, log:

```text
mask name
sample count
percentage
```

Expected approximate distribution after enough samples:

```text
all      ~50%
no_t1n   ~12.5%
no_t1c   ~12.5%
no_t2w   ~12.5%
no_t2f   ~12.5%
```

---

# Metrics output

Save validation results in the project's existing structured result format if one exists.

If there is no structured format yet, use a simple JSON or CSV.

Example JSON:

```json
{
  "epoch": 200,
  "all": {
    "ET": 0.0,
    "TC": 0.0,
    "WT": 0.0,
    "mean": 0.0
  },
  "no_t1n": {
    "ET": 0.0,
    "TC": 0.0,
    "WT": 0.0,
    "mean": 0.0
  },
  "no_t1c": {
    "ET": 0.0,
    "TC": 0.0,
    "WT": 0.0,
    "mean": 0.0
  },
  "no_t2w": {
    "ET": 0.0,
    "TC": 0.0,
    "WT": 0.0,
    "mean": 0.0
  },
  "no_t2f": {
    "ET": 0.0,
    "TC": 0.0,
    "WT": 0.0,
    "mean": 0.0
  }
}
```

Do not add a heavy experiment-tracking dependency just for this task.

---

# Experiment reproducibility

The experiment output should preserve the exact configuration used.

Reuse the existing output directory logic if available.

At minimum, copy/save the resolved YAML config alongside the experiment outputs.

A reasonable structure would be:

```text
outputs/
  b1_modality_dropout/
    fold_2/
      config.yaml
      checkpoints/
      metrics/
      logs/
```

Do not restructure the whole repository if it already has an output convention.

---

# Dataset path

The local dataset directory on the remote machine is:

```text
/net/cremi/abennabi/espaces/travail/trdp/SwinUNETR/data/brats2024
```

The dataset path must remain configurable in YAML.

Do not hardcode this path in Python.

---

# Training settings

Preserve the existing B0 settings exactly unless they are already configurable.

Do not change:

- Swin UNETR architecture
- model channels
- patch size
- loss function
- optimizer
- learning rate
- weight decay
- scheduler
- augmentations
- number of epochs
- validation interval
- sliding-window inference
- checkpoint logic except for adding fixed-mask evaluation
- dataset split logic

B1 must differ from B0 only through training-time modality masking and the additional deterministic missing-modality evaluation.

---

# Code design

Keep the implementation simple.

Prefer small reusable helpers, for example:

```python
apply_random_modality_mask(images, config)
apply_fixed_modality_mask(images, mask)
```

or one small utility/class if that fits the current codebase better.

Do not create unnecessary abstractions.

The training loop should remain easy to read.

Conceptually it should stay close to:

```python
images = batch["image"].to(device)
labels = batch["label"].to(device)

if modality_dropout_enabled:
    images, mask_info = apply_random_modality_mask(images)

outputs = model(images)
loss = loss_function(outputs, labels)
```

---

# Sanity checks

Before a full run, verify:

1. input shape remains `[B, 4, H, W, D]`;
2. the expected MRI channel order is correct;
3. masks are sampled per sample;
4. a missing modality is exactly zero after masking;
5. an `all` sample remains numerically unchanged;
6. validation masks are deterministic;
7. random masking is disabled when `missing_modality.enabled = false`;
8. B0 still runs without behavioral changes;
9. training mask frequencies approximately match YAML probabilities;
10. no model architecture change was introduced.

A lightweight smoke test is enough.

Do not launch the full 300-epoch experiment automatically.

---


# Execution constraint

This task is **implementation only**.

After implementing the code and configuration:

- do not start the full training experiment;
- do not launch the 300-epoch B1 run;
- do not launch B0;
- do not launch any multi-fold experiment;
- do not run training in the background;
- do not create tmux/screen jobs;
- do not submit cluster jobs.

You may perform only lightweight static checks or a minimal non-training sanity check if needed to verify imports/config parsing.

Leave the actual experiment execution to me.

At the end, provide the exact command I should run manually for B1 fold 2.

Prefer the repository's existing command/entry point. For example, if the project uses:

```bash
python train.py --config configs/b1_modality_dropout_fold2.yaml
```

then provide that exact command.

Do not invent a new entry point if one already exists.

Also provide the corresponding B0 run command for reference if it is already supported by the repository.


# Deliverables

Implement:

1. config-driven B1 modality dropout;
2. per-sample random training masks;
3. exact zero masking;
4. deterministic fixed-mask validation;
5. ET/TC/WT/mean Dice for all five conditions;
6. mask-frequency logging;
7. config validation;
8. saving/copying the resolved experiment config;
9. a fold-2 B1 YAML config;
10. B0 compatibility through config only;
11. a clear B1 fold-2 YAML config where fold 2 is validation-only and folds 0,1,3,4 are training;
12. the exact manual run command for B1 fold 2.

Do not run the experiment yourself.

Also provide a short summary of:

```text
Files changed:
- ...

Files added:
- ...

How to run B0:
...

How to run B1 fold 2 manually:
...

Expected split:
- Training: folds 0, 1, 3, 4
- Validation only: fold 2

Checks performed:
...
```

---

# Do not implement

Do not implement:

- B2
- B3
- per-modality encoders
- simple feature fusion
- Mixture-of-Experts
- gating networks
- expert blocks
- multi-drop training
- all 15 modality combinations
- synthetic modality generation
- corruption/noise experiments

This task is B1 only.

Do not commit automatically.
