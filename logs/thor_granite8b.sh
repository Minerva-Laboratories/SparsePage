#!/bin/bash
# IBM Granite-3.3-8B-base (dense, Llama architecture; non-Qwen family) on the Thor: ppl grid + reviewer baselines, then multikey NIAH.
# Peer rules: download only if disk >= 35G; start only if MemAvailable >= 45G; watchdog SIGTERM if MemAvailable < 15G or
# disk < 15G (MemoryMax does not bound CUDA memory on the Thor). Delete the weights' blobs afterwards (by hand).
set -u
cd ~/foveakv_study/sparsepage
export PATH=$HOME/venvs/foveakv_study/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=src
LOG=~/foveakv_study/sparsepage/thor_granite8b.log
PY=~/venvs/foveakv_study/bin/python
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
disk()  { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
echo "$(date) start: mem $(avail)G disk $(disk)G" >> $LOG
[ "$(disk)" -ge 35 ] || { echo "$(date) ABORT disk $(disk)G < 35G" >> $LOG; exit 1; }
HF_TOKEN= hf download ibm-granite/granite-3.3-8b-base --exclude "*.gguf" >> $LOG 2>&1 &
dl=$!
while kill -0 $dl 2>/dev/null; do
  if [ "$(disk)" -lt 15 ]; then kill -TERM $dl; echo "$(date) ABORT download: disk $(disk)G" >> $LOG; exit 1; fi; sleep 10
done
wait $dl || { echo "$(date) download failed" >> $LOG; exit 1; }

run() {   # one job at a time, with the watchdog
  while [ "$(avail)" -lt 45 ]; do echo "$(date) waiting: mem $(avail)G" >> $LOG; sleep 60; done
  setsid systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 $PY -u "$@" >> $LOG 2>&1 &
  job=$!
  echo "$(date) job started: $*" >> $LOG
  while kill -0 $job 2>/dev/null; do
    m=$(avail); d=$(disk)
    if [ "$m" -lt 15 ] || [ "$d" -lt 15 ]; then
      echo "$(date) WATCHDOG: mem ${m}G disk ${d}G -> SIGTERM" >> $LOG
      pkill -TERM -f "experiments/eval_dense.py"; sleep 30; pkill -KILL -f "experiments/eval_dense.py"; echo GR8B_END >> $LOG; exit 2
    fi
    sleep 2
  done
  wait $job; echo "$(date) job ended rc=$? mem $(avail)G" >> $LOG
}
M=ibm-granite/granite-3.3-8b-base
run experiments/eval_dense.py --model $M --lens 16384,32768 --ndoc 6 --out results/granite-3.3-8b/dense.jsonl \
  --schemes exact,check,sparsepage5,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered5,clustered10,clustered20,oracle-mass10,diag10
for L in 16384 32768; do
  run experiments/eval_dense.py --model $M --task niah --lens $L --ndoc 4 --nkeys 4 --n 64 --out results/granite-3.3-8b/niah.jsonl \
    --schemes exact,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered10,clustered20,oracle-mass10,diag10
done
echo GR8B_END >> $LOG
