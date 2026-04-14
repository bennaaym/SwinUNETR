#!/usr/bin/env bash
# Eval-only validation (no training): single pass over the val fold, print Dice.
# Usage:
#   ./run_eval_only.sh [fold] [drop_channel]
#     fold         : CV fold 0-4 (default 0)
#     drop_channel : -1=all modalities, 0-3=zero that input channel (default: run all: -1 0 1 2 3)
#
# Examples:
#   ./run_eval_only.sh 0              # runs 6 evals: baseline + each modality dropped
#   ./run_eval_only.sh 0 -1           # baseline only
#   ./run_eval_only.sh 0 2            # drop t2w only
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FOLD="${1:-0}"
DROP_ARG="${2:-}"

# ── Edit these paths to match your machine ─────────────────
DATASET="${DATASET:-brats2024}"
DATA_DIR="${DATA_DIR:-/SwinUNETR/data/brats2024}"
JSON_LIST="${JSON_LIST:-./jsons/brats2024_folds.json}"
PRETRAINED_DIR="${PRETRAINED_DIR:-./runs/brats2024_fold${FOLD}}"
PRETRAINED_MODEL_NAME="${PRETRAINED_MODEL_NAME:-model.pt}"
# ROI / inference — match the run that produced the checkpoint
ROI_X="${ROI_X:-128}"
ROI_Y="${ROI_Y:-128}"
ROI_Z="${ROI_Z:-128}"
SW_BATCH_SIZE="${SW_BATCH_SIZE:-4}"
INFER_OVERLAP="${INFER_OVERLAP:-0.5}"
WORKERS="${WORKERS:-8}"
# ───────────────────────────────────────────────────────────

run_one() {
  local dc="$1"
  local tag
  if [[ "$dc" -lt 0 ]]; then
    tag="all_modalities"
  else
    tag="drop_ch${dc}"
  fi
  local logfile="eval_only_fold${FOLD}_${tag}.log"
  echo "=== eval_only fold=${FOLD} drop_channel=${dc} (log: ${logfile}) ==="
  # shellcheck disable=SC2086
  python main.py \
    --dataset "${DATASET}" \
    --data_dir "${DATA_DIR}" \
    --json_list "${JSON_LIST}" \
    --fold "${FOLD}" \
    --eval_only \
    --resume_ckpt \
    --pretrained_dir "${PRETRAINED_DIR}" \
    --pretrained_model_name "${PRETRAINED_MODEL_NAME}" \
    --logdir "eval_dummy" \
    --max_epochs 1 \
    --feature_size 48 \
    --in_channels 4 \
    --out_channels 3 \
    --roi_x "${ROI_X}" --roi_y "${ROI_Y}" --roi_z "${ROI_Z}" \
    --sw_batch_size "${SW_BATCH_SIZE}" \
    --infer_overlap "${INFER_OVERLAP}" \
    --workers "${WORKERS}" \
    --use_checkpoint \
    --squared_dice \
    --noamp \
    --drop_channel "${dc}" \
    2>&1 | tee "${logfile}"
}

if [[ -n "${DROP_ARG}" ]]; then
  run_one "${DROP_ARG}"
else
  for dc in -1 0 1 2 3; do
    run_one "${dc}"
  done
fi

echo "Done."
