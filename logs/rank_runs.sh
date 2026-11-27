#!/bin/bash
# Covariance rank end to end (THEORY.md 12): rank 4 and 8 with sigma 1, contiguous and clustered, 16K; rank 2 sigma 1 is in
# sigma_{niah,ppl}_*.jsonl (same trials and documents).
cd ~/Desktop/SparsePage-work
S=sig1-10,clustered-sig1-10
for RKV in 4 8; do
for M in Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B; do
  n=$(basename $M)
  GLANCE_RK=$RKV ~/venvs/gen/bin/python experiments/eval_dense.py --model $M --task niah --lens 16384 --ndoc 4 --nkeys 4 --n 64 --qchunk 16 \
     --out results/analysis/rank${RKV}_niah_$n.jsonl --schemes $S 2>&1 | grep -E "Error|error" | tail -2
  GLANCE_RK=$RKV ~/venvs/gen/bin/python experiments/eval_dense.py --model $M --lens 16384 --ndoc 6 --qchunk 16 \
     --out results/analysis/rank${RKV}_ppl_$n.jsonl --schemes check,$S 2>&1 | grep -E "Error|error" | tail -2
  echo "$n rank $RKV done"
done; done
echo RANK_E2E_DONE
