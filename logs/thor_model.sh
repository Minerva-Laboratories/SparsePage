#!/bin/bash
# One model on the Thor: [download] -> ppl grid -> NIAH -> [delete its blobs]. Peer rules: download only if disk >= 35G,
# abort below 15G; start each job only with MemAvailable >= 45G; MemoryMax=40G; SIGTERM watchdog below 15G mem or disk.
# usage: thor_model.sh MODEL OUTDIR "LENS" "EXCLUDE" CLEANUP(0|1) [PPL_SCHEMES] [NIAH_SCHEMES]
set -u
M=$1; OUT=$2; LENS=$3; EXCL=$4; CLEAN=$5
PS=${6:-exact,check,sparsepage5,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered5,clustered10,clustered20,oracle-mass10,diag10}
NS=${7:-exact,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered10,clustered20,oracle-mass10,diag10}
cd ~/foveakv_study/sparsepage; mkdir -p $OUT
export PATH=$HOME/venvs/foveakv_study/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=src
LOG=~/foveakv_study/sparsepage/thor_queue.log
PY=~/venvs/foveakv_study/bin/python
NAME="models--${M//\//--}"
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
disk()  { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
echo "$(date) MODEL_START $M: mem $(avail)G disk $(disk)G" >> $LOG
if [ ! -d ~/.cache/huggingface/hub/$NAME ]; then
  [ "$(disk)" -ge 35 ] || { echo "$(date) ABORT disk $(disk)G < 35G" >> $LOG; exit 1; }
  HF_TOKEN= hf download $M --exclude "*.gguf" --exclude "$EXCL" >> $LOG 2>&1 &
  dl=$!
  while kill -0 $dl 2>/dev/null; do
    if [ "$(disk)" -lt 15 ]; then kill -TERM $dl; echo "$(date) ABORT download: disk $(disk)G" >> $LOG; exit 1; fi; sleep 10
  done
  wait $dl || { echo "$(date) download failed" >> $LOG; exit 1; }
fi
run() {
  while [ "$(avail)" -lt 45 ]; do echo "$(date) waiting: mem $(avail)G" >> $LOG; sleep 60; done
  setsid systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 $PY -u "$@" >> $LOG 2>&1 &
  job=$!
  echo "$(date) job started: $*" >> $LOG
  while kill -0 $job 2>/dev/null; do
    m=$(avail); d=$(disk)
    if [ "$m" -lt 15 ] || [ "$d" -lt 15 ]; then
      echo "$(date) WATCHDOG: mem ${m}G disk ${d}G -> SIGTERM" >> $LOG
      pkill -TERM -f "experiments/eval_dense.py"; sleep 30; pkill -KILL -f "experiments/eval_dense.py"; exit 2
    fi
    sleep 2
  done
  wait $job; rc=$?; echo "$(date) job ended rc=$rc mem $(avail)G" >> $LOG
}
need() { [ -s "$1" ] || { echo "$(date) ABORT no rows in $1" >> $LOG; exit 1; }; }
run experiments/eval_dense.py --model $M --lens $LENS --ndoc 6 --out $OUT/dense.jsonl --schemes $PS
need $OUT/dense.jsonl
for L in ${LENS//,/ }; do
  run experiments/eval_dense.py --model $M --task niah --lens $L --ndoc 4 --nkeys 4 --n 64 --out $OUT/niah.jsonl --schemes $NS
done
need $OUT/niah.jsonl
if [ "$CLEAN" = 1 ]; then      # delete the blobs whose .refs name only this model (exact name match), then its dir
  cd ~/.cache/huggingface/hub/blobs
  for r in $(grep -rlE "^$NAME/" --include=*.refs .); do
    [ "$(grep -vcE "^$NAME/" $r)" = 0 ] && rm -f "${r%.refs}" "$r"
  done
  rm -rf ../$NAME; cd ~/foveakv_study/sparsepage
  echo "$(date) CLEANED $M: disk $(disk)G" >> $LOG
fi
echo "$(date) MODEL_END $M" >> $LOG
