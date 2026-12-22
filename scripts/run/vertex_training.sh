#!/bin/bash
# Full training of PureVertexHead on gpuserver0, in the background, with the track finder's
# settings (scripts/configs/mamba_tracking.yaml) on the live fp32 backbone.
#
#   scripts/run/vertex_training.sh             start
#   scripts/run/vertex_training.sh --resume    continue from the last checkpoint
#   further options go to train_vertex_reconstruction.py (the later one wins), e.g. --max_epochs 45
#
# Settings, each overridable from the environment:
#   CHECKPOINT_DIR  logs, checkpoints, the run's output (.out) and process id (.pid)
#   EVENTS          training events
#   BATCH           training batch size
#   VAL_EVENTS      validation events per epoch
#   SEED            random seed
set -euo pipefail

CHECKPOINT_DIR=$(realpath -m "${CHECKPOINT_DIR:-/home/bmartin/checkpoint}")   # absolute: the script changes directory
EVENTS=${EVENTS:-70000}
BATCH=${BATCH:-16}
VAL_EVENTS=${VAL_EVENTS:-2000}
SEED=${SEED:-42}

out="$CHECKPOINT_DIR/vertex_full_d$EVENTS.out"
pid="$CHECKPOINT_DIR/vertex_full_d$EVENTS.pid"

if [ -f "$pid" ] && kill -0 "$(cat "$pid")" 2>/dev/null; then
    echo "already running (process $(cat "$pid")): kill it first" >&2
    exit 1
fi
mkdir -p "$CHECKPOINT_DIR"
# a fresh start overwrites the output file, --resume appends to it
[[ " $* " == *" --resume "* ]] || : > "$out"

cd "$(dirname "$0")/../../train/downstream"
nohup python -u train_vertex_reconstruction.py \
    --run_config ../../scripts/configs/vertex_m5_gpuserver0.yaml \
    --checkpoint_dir "$CHECKPOINT_DIR" --eventnumber "$EVENTS" \
    --train_batch_size "$BATCH" --seed "$SEED" --val_events "$VAL_EVENTS" "$@" >> "$out" 2>&1 &
echo $! > "$pid"
echo "started process $(cat "$pid"); output: $out"
echo "stop: kill \$(cat $pid)"
