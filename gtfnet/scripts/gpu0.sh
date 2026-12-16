#!/usr/bin/env bash
# GPU0: GTF-Net main runs (3 seeds) + app_attn (2 seeds) + key ablations
set -e
cd /home/pzy/gtfnet
mkdir -p results logs

run() {
  name=$1; shift
  echo "=== START $name $(date) ==="
  python3 src/main.py --out "results/$name" "$@" > "logs/$name.log" 2>&1
  echo "=== DONE  $name $(date) ==="
}

run gtfnet_s0 --model gtfnet --seed 0
run gtfnet_s1 --model gtfnet --seed 1
run gtfnet_s2 --model gtfnet --seed 2
run app_attn_s0 --model app_attn --seed 0
run app_attn_s1 --model app_attn --seed 1
run gtfnet_concat_s0 --model gtfnet_concat --seed 0
run gtfnet_sum_s0 --model gtfnet_sum --seed 0
run gtfnet_sum_s1 --model gtfnet_sum --seed 1
run gtfnet_sum_s2 --model gtfnet_sum --seed 2
run gtfnet_bi_s0 --model gtfnet_bi --seed 0
run gtfnet_T15_s0 --model gtfnet --seed 0 --T 15 --stride-train 8 --stride-eval 15
run gtfnet_geo_ear_s0 --model gtfnet --seed 0 --geo-slice ear
echo "ALL GPU0 JOBS DONE $(date)"
