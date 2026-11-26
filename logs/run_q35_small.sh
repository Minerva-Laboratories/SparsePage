#!/bin/bash
# Qwen3.5-0.8B / 2B through eval_dense (decode-equivalent, sparse in the full-attention layers): clustered pages + NIAH.
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONWARNINGS=ignore
RUN="systemd-run --user --scope -q -p MemoryMax=9G $HOME/venvs/gen/bin/python"
S=exact,check,sparsepage5,sparsepage10,sparsepage20,clustered5,clustered10,clustered20,quest10,diag10
N=exact,sparsepage10,sparsepage20,clustered10,clustered20,quest10,diag10,sparsepage10-mean
for M in 0.8B 2B; do
  m=$(echo $M | tr A-Z a-z)
  $RUN experiments/eval_dense.py --model Qwen/Qwen3.5-$M --lens 16384,32768 --ndoc 6 --schemes $S \
    --out results/qwen3.5-$m/dense.jsonl 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
  for L in 16384 32768; do
    $RUN experiments/eval_dense.py --model Qwen/Qwen3.5-$M --task niah --lens $L --ndoc 4 --nkeys 4 --n 64 --schemes $N \
      --out results/qwen3.5-$m/niah.jsonl 2>&1 | grep --line-buffered -E "niah|Error|Traceback"
  done
  echo "PHASE_DONE $M"
done
echo Q35_SMALL_DONE
