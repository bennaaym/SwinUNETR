#!/bin/bash

# ── Configuration ─────────────────────────────────────────────
DATASET="brats2024"
DATA_DIR="/SwinUNETR/data/brats2024"
JSON_LIST="./jsons/brats2024_folds.json"
FOLD=${1:-0}
MAX_EPOCHS=300
VAL_EVERY=20
LOGDIR="${DATASET}_fold${FOLD}"
LOG_FILE="${LOGDIR}.log"
# ──────────────────────────────────────────────────────────────

echo "Starting training: ${DATASET} fold ${FOLD}"
echo "Logs: ${LOG_FILE}"

nohup python main.py \
  --dataset        "$DATASET" \
  --data_dir       "$DATA_DIR" \
  --json_list      "$JSON_LIST" \
  --logdir         "$LOGDIR" \
  --fold           "$FOLD" \
  --max_epochs     "$MAX_EPOCHS" \
  --val_every      "$VAL_EVERY" \
  --batch_size     1 \
  --sw_batch_size  4 \
  --workers        8 \
  --feature_size   48 \
  --in_channels    4 \
  --out_channels   3 \
  --use_checkpoint \
  --save_checkpoint \
  --squared_dice \
  --optim_lr       1e-4 \
  --lrschedule     warmup_cosine \
  --warmup_epochs  50 \
  > "$LOG_FILE" 2>&1 &

echo "Training PID: $!"
echo "Run 'tail -f ${LOG_FILE}' to monitor"

tail -f "$LOG_FILE"