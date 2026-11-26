#!/bin/bash
# SparsePage 9B ppl grid on the Thor. Peer rules: start only if MemAvailable >= 45G and disk >= 35G before download;
# watchdog: SIGTERM the job if MemAvailable < 15G or free disk < 15G (MemoryMax does not bound CUDA memory on the Thor).
set -u
cd ~/foveakv_study/sparsepage
export PATH=$HOME/venvs/foveakv_study/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
LOG=~/foveakv_study/sparsepage/thor_sp9b.log
PY=~/venvs/foveakv_study/bin/python
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
disk()  { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
echo "$(date) start: mem $(avail)G disk $(disk)G" >> $LOG
[ "$(disk)" -ge 35 ] || { echo "$(date) ABORT disk $(disk)G < 35G" >> $LOG; exit 1; }
HF_TOKEN= HF_HUB_DISABLE_TELEMETRY=1 ~/venvs/foveakv_study/bin/hf download Qwen/Qwen3.5-9B --exclude "*.gguf" >> $LOG 2>&1 &
dl=$!
while kill -0 $dl 2>/dev/null; do
  if [ "$(disk)" -lt 15 ]; then kill -TERM $dl; echo "$(date) ABORT download: disk $(disk)G" >> $LOG; exit 1; fi; sleep 10
done
wait $dl || { echo "$(date) download failed" >> $LOG; exit 1; }
while [ "$(avail)" -lt 45 ]; do echo "$(date) waiting: mem $(avail)G" >> $LOG; sleep 60; done
export PYTHONPATH=src SPARSEPAGE_MODEL=Qwen/Qwen3.5-9B SPARSEPAGE_NDOC=6 SPARSEPAGE_N=256 SPARSEPAGE_SRCS=prose,code
export SPARSEPAGE_LENS=16384,32768,65536
export SPARSEPAGE_SCHEMES=exact,sparsepage5,sparsepage10,sparsepage20,sparsepage10-est,sparsepage10-mean,quest5,quest10,quest20
setsid systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 $PY -u experiments/eval_ppl.py >> $LOG 2>&1 &
job=$!
echo "$(date) job started pid $job" >> $LOG
peak=0
while kill -0 $job 2>/dev/null; do
  m=$(avail); d=$(disk)
  if [ "$m" -lt 15 ] || [ "$d" -lt 15 ]; then
    echo "$(date) WATCHDOG: mem ${m}G disk ${d}G -> SIGTERM" >> $LOG
    pkill -TERM -f "experiments/eval_ppl.py"; sleep 30; pkill -KILL -f "experiments/eval_ppl.py"; break
  fi
  sleep 2
done
wait $job; echo "$(date) job ended rc=$? mem $(avail)G" >> $LOG
echo SP9B_END >> $LOG
