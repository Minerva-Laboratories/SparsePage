#!/bin/bash
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for L in 8192 16384; do
  systemd-run --user --scope -q -p MemoryMax=9G $HOME/venvs/gen/bin/python experiments/eval_dense.py --model Qwen/Qwen3-0.6B --task niah --lens $L --ndoc 4 --nkeys 2 --n 64 \
    --schemes exact,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered10,clustered20,oracle-max10,oracle-mass10,diag10,gaussmax10 \
    --out results/qwen3-0.6b/niah.jsonl 2>&1 | grep --line-buffered -E "niah|Error|Traceback"
done
echo NIAH2_LAPTOP_DONE
