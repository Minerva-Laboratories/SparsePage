#!/bin/bash
# Overnight laptop queue (one GPU job at a time): wait for the dense ppl grid, then NIAH (0.6B), dense baselines (ppl),
# then the extreme-sparsity estimate-vs-drop runs (Qwen3.5-0.8B).
cd ~/Desktop/SparsePage-work
until grep -q "PHASE_DONE dense" logs/laptop_dense.log; do sleep 60; done
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN="systemd-run --user --scope -q -p MemoryMax=9G $HOME/venvs/gen/bin/python"
NIAH_S=exact,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered10,clustered20,oracle-max10,oracle-mass10,diag10,gaussmax10
for L in 8192 16384; do
  $RUN experiments/eval_dense.py --model Qwen/Qwen3-0.6B --task niah --lens $L --ndoc 4 --nkeys 2 --n 64 \
    --schemes $NIAH_S --out results/qwen3-0.6b/niah.jsonl 2>&1 | grep --line-buffered -E "niah|DONE|Error|Traceback"
done
echo PHASE_DONE niah
$RUN experiments/eval_dense.py --model Qwen/Qwen3-0.6B --lens 8192,16384,32768 --ndoc 6 \
  --schemes oracle-max10,oracle-mass10,diag10,gaussmax10,clustered5,clustered2,sparsepage2,clustered-oracle-mass10 \
  --out results/qwen3-0.6b/dense.jsonl 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
echo PHASE_DONE dense-baselines
export SPARSEPAGE_MODEL=Qwen/Qwen3.5-0.8B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code SPARSEPAGE_LENS=32768
for S in sparsepage2,tree-flat-r02,tree-drop-r02,tree-contig-flat-r02,tree-contig-drop-r02 tree-flat-r05,tree-drop-r05; do
  SPARSEPAGE_SCHEMES=$S $RUN experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|Traceback"
  echo "PHASE_DONE $S"
done
echo OVERNIGHT_LAPTOP_DONE
