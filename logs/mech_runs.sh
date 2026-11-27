#!/bin/bash
# PLAN_mechanism.md step 1: per-layer, exact inputs, 8K, 5 trials; H1 aggregation, H2 input-swap ladder, H3 tilt, H4 variance,
# H5 objective; both layouts. Laptop GPU, sequential.
cd ~/Desktop/SparsePage-work
C=(
 "A=e;sig=0.5;obj=mass;agg=max;norm=0"          # Glance
 "A=e;sig=0.5;obj=mass;agg=max"                 # H1: per-head normalised, max
 "A=e;sig=0.5;obj=mass;agg=sum"                 # H1: sum of normalised masses
 "A=e;sig=1;obj=mass;agg=sum"
 "A=t;obj=mass;agg=max;norm=0"                  # mass oracle
 "A=t;obj=mass;agg=sum"                         # H1 on the oracle
 "A=t;mu=t;o=t;obj=lr16;agg=sum"                # H2 ladder top (olr16)
 "A=e;sig=1;mu=t;o=t;obj=lr16;agg=sum"          # swap A
 "A=t;mu=m;o=t;obj=lr16;agg=sum"                # swap mu
 "A=t;mu=t;o=e;obj=lr16;agg=sum"                # swap o
 "A=e;sig=1;mu=m;o=t;obj=lr16;agg=sum"
 "A=e;sig=1;mu=t;o=e;obj=lr16;agg=sum"
 "A=t;mu=m;o=e;obj=lr16;agg=sum"
 "A=e;sig=1;mu=m;o=e;obj=lr16;agg=sum"          # all estimated (plug-in)
 "A=t;mu=tl;o=t;obj=lr16;agg=sum"               # H3
 "A=e;sig=1;mu=tl;o=e;obj=lr16;agg=sum"
 "A=e;sig=1;mu=tl;o=e;obj=lr16;agg=sum;var=m"   # H4
 "A=e;sig=1;mu=tl;o=e;obj=lr16;agg=sum;var=mv"
 "A=e;sig=1;obj=mass;agg=sum;var=m"
 "A=t;mu=t;o=t;obj=diag;agg=sum"                # H5
 "A=t;mu=t;o=t;obj=ex;agg=sum"
 "A=e;sig=1;mu=tl;o=e;obj=diag;agg=sum;var=m"
 "A=e;sig=1;mu=tl;o=e;obj=ex;agg=sum;var=m"
)
S=""
for c in "${C[@]}"; do S="$S,em:$c,clustered-em:$c"; done
S=${S#,}
for M in Qwen/Qwen3-0.6B Qwen/Qwen3.5-0.8B; do n=$(basename $M)
  GLANCE_PROBE_EXACT=1 ~/venvs/gen/bin/python experiments/drift.py $M results/analysis/mech_${n}_8192.jsonl 8192 "$S" 5 2>&1 | grep -E "Traceback|Error:" | tail -3
  echo "$n done"
done
echo MECH_DONE
