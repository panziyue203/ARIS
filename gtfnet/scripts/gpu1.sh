#!/usr/bin/env bash
# GPU1: baselines, 2 seeds each
set -e
cd /home/pzy/gtfnet
mkdir -p results logs

run() {
  name=$1; shift
  echo "=== START $name $(date) ==="
  python3 src/main.py --out "results/$name" "$@" > "logs/$name.log" 2>&1
  echo "=== DONE  $name $(date) ==="
}

run frame_cnn_s0 --model frame_cnn --seed 0
run frame_cnn_s1 --model frame_cnn --seed 1
run mean_pool_s0 --model mean_pool --seed 0
run mean_pool_s1 --model mean_pool --seed 1
run cnn_lstm_s0 --model cnn_lstm --seed 0
run cnn_lstm_s1 --model cnn_lstm --seed 1
run cnn_tcn_s0 --model cnn_tcn --seed 0
run cnn_tcn_s1 --model cnn_tcn --seed 1
run geo_tcn_s0 --model geo_tcn --seed 0
run geo_tcn_s1 --model geo_tcn --seed 1
echo "ALL GPU1 JOBS DONE $(date)"
