#!/bin/bash

# ── Configuration ─────────────────────────────────────────────
S3_BUCKET="s3://swinunetr-brats-bennaaym"
S3_PREFIX="brats2024"
# ──────────────────────────────────────────────────────────────

FOLD=${1:-"all"}

sync_fold() {
    local fold=$1
    local logdir="runs/brats2024_fold${fold}"
    local logfile="brats2024_fold${fold}.log"
    local s3_dest="${S3_BUCKET}/${S3_PREFIX}/fold${fold}"

    echo "=========================================="
    echo "Syncing fold ${fold} to ${s3_dest}"
    echo "=========================================="

    # Sync checkpoint directory
    if [ -d "$logdir" ]; then
        echo "[checkpoints] syncing ${logdir}/ ..."
        aws s3 sync "$logdir/" "${s3_dest}/checkpoints/" \
            --exclude "*" \
            --include "*.pt" \
            --include "events.out.tfevents.*"
        echo "[checkpoints] done."
    else
        echo "[checkpoints] WARNING: ${logdir} not found, skipping."
    fi

    # Upload log file
    if [ -f "$logfile" ]; then
        echo "[log] uploading ${logfile} ..."
        aws s3 cp "$logfile" "${s3_dest}/${logfile}"
        echo "[log] done."
    else
        echo "[log] WARNING: ${logfile} not found, skipping."
    fi
}

if [ "$FOLD" == "all" ]; then
    for i in 0 1 2 3 4; do
        sync_fold "$i"
    done
else
    sync_fold "$FOLD"
fi

echo ""
echo "All done. Files uploaded to ${S3_BUCKET}/${S3_PREFIX}/"