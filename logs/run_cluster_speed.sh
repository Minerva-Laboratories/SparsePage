#!/bin/bash
# Faster clustering: quality of batched balanced k-means with fewer iterations (Qwen3-0.6B, ppl + NIAH).
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONWARNINGS=ignore
RUN="systemd-run --user --scope -q -p MemoryMax=9G $HOME/venvs/gen/bin/python"
for IT in 2,2 0,1; do
  GLANCE_CLUSTER=$IT $RUN experiments/eval_dense.py --model Qwen/Qwen3-0.6B --lens 16384,32768 --ndoc 6 --schemes check,clustered5,clustered10 \
    --out results/qwen3-0.6b/dense_cluster_${IT/,/_}.jsonl 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
  GLANCE_CLUSTER=$IT $RUN experiments/eval_dense.py --model Qwen/Qwen3-0.6B --task niah --lens 16384 --ndoc 4 --nkeys 2 --n 64 --schemes clustered10 \
    --out results/qwen3-0.6b/niah_cluster_${IT/,/_}.jsonl 2>&1 | grep --line-buffered -E "niah|Error|Traceback"
done
echo CLUSTER_SPEED_DONE
