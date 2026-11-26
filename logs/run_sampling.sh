#!/bin/bash
# Residual sampling (uniform / mass-importance, 2% extra reads) vs estimate and drop at the same total reads (4%).
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code SPARSEPAGE_LENS=32768
SPARSEPAGE_SCHEMES=tree-usample-r02,tree-isample-r02,tree-flat-r04,tree-drop-r04 \
  systemd-run --user --scope -q -p MemoryMax=9G $HOME/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
echo SAMPLING_DONE
