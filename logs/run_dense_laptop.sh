#!/bin/bash
# One GPU job at a time: finish the contiguous-node control, then the dense Qwen3-0.6B grid.
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code SPARSEPAGE_LENS=16384,32768 \
SPARSEPAGE_SCHEMES=tree-contig-drop-r10,tree-contig-drop-r20 \
  systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
echo PHASE_DONE contig
systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_dense.py --model Qwen/Qwen3-0.6B \
  --lens 8192,16384,32768 --ndoc 6 --out results/qwen3-0.6b/dense.jsonl 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback|layers"
echo PHASE_DONE dense
