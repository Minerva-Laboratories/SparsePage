#!/bin/bash
# Key/attention statistics vs clustering gain (analyze_scores.py kstat rows), laptop GPU.
cd ~/Desktop/SparsePage-work
for L in 8192 16384 32768; do
  for M in Qwen/Qwen3-0.6B Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B; do
    n=$(basename $M)
    ~/venvs/gen/bin/python experiments/analyze_scores.py --model $M --L $L --trials 5 --out results/analysis/ks_${n}_${L}.jsonl 2>&1 | grep -E "trial|DONE|Error|error" | sed "s/^/$n $L: /"
  done
done
echo KSTAT_ALL_DONE
