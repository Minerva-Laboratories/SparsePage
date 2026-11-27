#!/bin/bash
cd ~/Desktop/SparsePage-work
for M in Qwen/Qwen3-0.6B Qwen/Qwen3.5-0.8B; do n=$(basename $M)
  ~/venvs/gen/bin/python experiments/analyze_scores.py --model $M --L 16384 --trials 5 --km full --out results/analysis/z_${n}_16384.jsonl 2>&1 | grep -E "DONE|rror:"
done
echo Z_DONE
