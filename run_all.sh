#!/bin/bash
# Trains the four runs of the README table one after another on one GPU (paper recipe: 60 epochs,
# AdamW 1e-4, batch 8). Each run tests its val-selected checkpoint at the end and writes
# args.json, log.jsonl, train.log, best.pth and last.pth to $OUT/<run>.
#
#   AVSBENCH_ROOT=/path/to/AVSBench GPU=0 ./run_all.sh
#
# Optional: OUT (default runs), PYTHON (default python), LIGHTAVSEG_WEIGHTS (default pretrained),
# TRAIN_ARGS (extra train.py arguments, e.g. TRAIN_ARGS="--epochs 1 --max_iters 5" for a dry run).
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=${PYTHON:-python}
OUT=${OUT:-runs}

run() {  # name, then the train.py arguments
  local name=$1; shift
  mkdir -p "$OUT/$name"
  $PY -W ignore train.py "$@" ${TRAIN_ARGS:-} --out "$OUT/$name" > "$OUT/$name/train.log" 2>&1
  tail -n 1 "$OUT/$name/train.log"
}

run lightavseg_s4          --task binary --subsets v1s
run lightavseg_ms3         --task binary --subsets v1m
run lightavseg_ms3_initS4  --task binary --subsets v1m --init "$OUT/lightavseg_s4/best.pth"
run lightavseg_avss        --task semantic
