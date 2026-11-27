#!/bin/bash
# After the main queue: Granite-3.3-8B again, only the union schemes (+ check) for ppl and NIAH, then delete its blobs.
cd ~/foveakv_study/sparsepage
until grep -q QUEUE_END thor_queue.log; do grep -q "QUEUE_ABORT" thor_queue.log && exit 1; sleep 60; done
bash logs/thor_model.sh ibm-granite/granite-3.3-8b-base results/granite-3.3-8b-union 16384,32768 "consolidated*" 1 \
  check,union10,clustered-union10 exact,union10,clustered-union10 || { echo "$(date) QUEUE_ABORT" >> thor_queue.log; exit 1; }
echo GUNION_END >> thor_queue.log
