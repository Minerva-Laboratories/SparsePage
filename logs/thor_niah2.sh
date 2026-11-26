#!/bin/bash
# Qwen3-8B NIAH rerun with digits-only scoring (niah2), after thor_dense8b.sh; same watchdog/peer rules. No download.
set -u
cd ~/foveakv_study/sparsepage
export PATH=$HOME/venvs/foveakv_study/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=src
LOG=~/foveakv_study/sparsepage/thor_niah2.log
PY=~/venvs/foveakv_study/bin/python
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
disk()  { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
until grep -q SP8B_END thor_dense8b.log; do sleep 60; done
echo "$(date) start: mem $(avail)G disk $(disk)G" >> $LOG
run() {
  while [ "$(avail)" -lt 45 ]; do echo "$(date) waiting: mem $(avail)G" >> $LOG; sleep 60; done
  setsid systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 $PY -u "$@" >> $LOG 2>&1 &
  job=$!
  echo "$(date) job started: $*" >> $LOG
  while kill -0 $job 2>/dev/null; do
    m=$(avail); d=$(disk)
    if [ "$m" -lt 15 ] || [ "$d" -lt 15 ]; then
      echo "$(date) WATCHDOG: mem ${m}G disk ${d}G -> SIGTERM" >> $LOG
      pkill -TERM -f "experiments/eval_dense.py"; sleep 30; pkill -KILL -f "experiments/eval_dense.py"; echo NIAH2_END >> $LOG; exit 2
    fi
    sleep 2
  done
  wait $job; echo "$(date) job ended rc=$? mem $(avail)G" >> $LOG
}
for L in 16384 32768; do
  run experiments/eval_dense.py --model Qwen/Qwen3-8B --task niah --lens $L --ndoc 4 --nkeys 4 --n 64 --out results/qwen3-8b/niah.jsonl \
    --schemes exact,sparsepage10,sparsepage20,sparsepage10-mean,quest10,quest20,clustered10,clustered20,oracle-max10,oracle-mass10,diag10,gaussmax10
done
echo NIAH2_END >> $LOG
