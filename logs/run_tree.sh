#!/bin/bash
# Drop vs estimate on the 0.8B grid documents: research tree (k-means nodes), estimate (r10) vs drop (r20).
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code
export SPARSEPAGE_LENS=16384,32768 SPARSEPAGE_SCHEMES=tree-flat-r10,tree-drop-r10,tree-flat-r20,tree-drop-r20 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|error|Traceback"
echo TREE_DONE
