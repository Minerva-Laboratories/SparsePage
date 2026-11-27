#!/bin/bash
# Prediction test (THEORY.md, key statistics): on Qwen3.5 (near-constant key norms, high-dim keys, right-skewed page logits) a larger
# sigma helps, most on clustered pages; on Qwen3 (massive channels, sub-Gaussian pages) it does not.
cd ~/Desktop/SparsePage-work
S=exact,sparsepage10,sig1-10,sig2-10,clustered10,clustered-sig1-10,clustered-sig2-10
for M in Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B; do
  n=$(basename $M)
  ~/venvs/gen/bin/python experiments/eval_dense.py --model $M --task niah --lens 16384 --ndoc 4 --nkeys 4 --n 64 --qchunk 16 \
     --out results/analysis/sigma_niah_$n.jsonl --schemes $S 2>&1 | grep -E "Error|error" | tail -2
  ~/venvs/gen/bin/python experiments/eval_dense.py --model $M --lens 16384 --ndoc 6 --qchunk 16 \
     --out results/analysis/sigma_ppl_$n.jsonl --schemes check,$S 2>&1 | grep -E "Error|error" | tail -2
  echo "$n done"
done
echo SIGMA_DONE
