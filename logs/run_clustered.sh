#!/bin/bash
# Clustered 128-token pages (kernels) and the contiguous 64-token control (tree machinery), 0.8B, 16K/32K, same docs.
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code
export SPARSEPAGE_LENS=16384,32768 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for S in clustered-exact,clustered5,clustered10,clustered20 tree-contig-drop-r10,tree-contig-drop-r20; do
  SPARSEPAGE_SCHEMES=$S systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|error|Traceback"
  echo "PHASE_DONE $S"
done
