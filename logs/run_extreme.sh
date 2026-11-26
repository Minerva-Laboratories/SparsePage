#!/bin/bash
# Estimate vs drop at extreme sparsity (2%, then 5%): clustered 64-token nodes and contiguous 64-token nodes, 0.8B, 32K.
cd ~/Desktop/SparsePage-work
until grep -q "PHASE_DONE dense" logs/laptop_dense.log; do sleep 60; done     # one GPU job at a time
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 \
       SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code SPARSEPAGE_LENS=32768
for S in sparsepage2,tree-flat-r02,tree-drop-r02,tree-contig-flat-r02,tree-contig-drop-r02 tree-flat-r05,tree-drop-r05; do
  SPARSEPAGE_SCHEMES=$S systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
  echo "PHASE_DONE $S"
done
