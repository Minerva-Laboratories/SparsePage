#!/bin/bash
# Restart (2026-11-26, after the missing-outdir failure): Granite-3.3-8B, Ministral-3-8B, Qwen3.5-2B, Qwen3.5-0.8B at 32K.
cd ~/foveakv_study/sparsepage
bash logs/thor_model.sh ibm-granite/granite-3.3-8b-base results/granite-3.3-8b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh mistralai/Ministral-3-8B-Base-2512 results/ministral-3-8b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh Qwen/Qwen3.5-2B results/qwen3.5-2b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh Qwen/Qwen3.5-0.8B results/qwen3.5-0.8b 32768 "consolidated*" 0 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
echo QUEUE_END >> thor_queue.log
