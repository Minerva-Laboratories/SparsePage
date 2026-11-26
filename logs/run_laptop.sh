#!/bin/bash
# Laptop grid (RTX 4050 6GB): Qwen3.5-0.8B and -2B, 8K-64K, prose+code, 6 docs, 256 decoded tokens.
cd ~/Desktop/SparsePage-work
export PYTHONPATH=src SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code SPARSEPAGE_LENS=${LENS:-8192,16384,32768,65536}
export SPARSEPAGE_SCHEMES=exact,sparsepage5,sparsepage10,sparsepage20,sparsepage10-est,sparsepage10-mean,quest5,quest10,quest20
for m in ${MODELS:-Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B}; do
  SPARSEPAGE_MODEL=$m systemd-run --user --scope -q -p MemoryMax=9G ~/venvs/gen/bin/python experiments/eval_ppl.py 2>&1 | grep --line-buffered -E "PPL|DONE|Error|error|Traceback"
done
echo GRID_DONE
