#!/bin/bash
# After the Qwen3.5-9B job: delete its blobs, then Granite-3.3-8B, Ministral-3-8B, Qwen3.5-2B, Qwen3.5-0.8B at 32K.
cd ~/foveakv_study/sparsepage
until grep -q Q9B_END thor_q35_9b.log; do sleep 60; done
NAME=models--Qwen--Qwen3.5-9B; cd ~/.cache/huggingface/hub/blobs
for r in $(grep -rlE "^$NAME/" --include=*.refs .); do [ "$(grep -vcE "^$NAME/" $r)" = 0 ] && rm -f "${r%.refs}" "$r"; done
rm -rf ../$NAME; cd ~/foveakv_study/sparsepage
echo "$(date) CLEANED Qwen/Qwen3.5-9B: disk $(df -BG --output=avail ~ | tail -1)" >> thor_queue.log
bash logs/thor_model.sh ibm-granite/granite-3.3-8b-base results/granite-3.3-8b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh mistralai/Ministral-3-8B-Base-2512 results/ministral-3-8b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh Qwen/Qwen3.5-2B results/qwen3.5-2b 16384,32768 "consolidated*" 1 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
bash logs/thor_model.sh Qwen/Qwen3.5-0.8B results/qwen3.5-0.8b 32768 "consolidated*" 0 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
echo QUEUE_END >> thor_queue.log
