#!/bin/bash
# Characterization batch (laptop GPU, sequential): sigma_eff grid, outlier score end to end, sparse-run probe on Qwen3.5-0.8B.
cd ~/Desktop/SparsePage-work
P=~/venvs/gen/bin/python
for x in "Qwen/Qwen3-0.6B 16384" "Qwen/Qwen3.5-0.8B 16384" "Qwen/Qwen3.5-2B 8192"; do
  set -- $x; n=$(basename $1)
  $P experiments/analyze_scores.py --model $1 --L $2 --trials 5 --km full --out results/analysis/sg_${n}_$2.jsonl 2>&1 | grep -E "DONE|rror:" | sed "s/^/sg $n: /"
done
S=exact,outlier10,clustered-outlier10
for M in Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B; do
  n=$(basename $M)
  $P experiments/eval_dense.py --model $M --task niah --lens 16384 --ndoc 4 --nkeys 4 --n 64 --qchunk 16 --out results/analysis/sigma_niah_$n.jsonl --schemes $S 2>&1 | grep -E "rror:" | tail -2
  $P experiments/eval_dense.py --model $M --lens 16384 --ndoc 6 --qchunk 16 --out results/analysis/sigma_ppl_$n.jsonl --schemes check,$S 2>&1 | grep -E "rror:" | tail -2
  echo "outlier $n done"
done
$P experiments/drift.py Qwen/Qwen3.5-0.8B results/analysis/probe_sparse_Qwen3.5-0.8B.jsonl 8192 sparsepage10,clustered10,sig2-10,clustered-sig2-10,oracle-mass10,clustered-oracle-mass10 10 2>&1 | grep -E "DONE|rror:"
echo CHAR_DONE
