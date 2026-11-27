"""Mechanism sweep (PLAN_mechanism.md): per scheme, mean over trials and layers of E2 = |e|^2/|o|^2 (exact inputs), peak and
bulk parts, dropped mass W; both layouts side by side.
    python experiments/summarize_mech.py results/analysis/mech_*.jsonl"""
import json, sys
from collections import defaultdict

import numpy as np

for f in sys.argv[1:]:
    B = defaultdict(list)
    for l in open(f):
        r = json.loads(l)
        P = r["probe"]
        B[r["scheme"]].append([np.nanmean([P[x][j] for x in P]) for j in (0, 12, 14, 15)])
    print(f"== {f}   E2 x1e3 [peak | bulk]   contiguous || clustered")
    for s in [s for s in B if not s.startswith("clustered-")]:
        a = np.mean(B[s], 0) * 1e3
        b = np.mean(B["clustered-" + s], 0) * 1e3 if "clustered-" + s in B else [np.nan] * 4
        print(f"  {s[3:]:46s} {a[1]:6.2f} [{a[2]:5.2f} | {a[3]:5.2f}]  ||  {b[1]:6.2f} [{b[2]:5.2f} | {b[3]:5.2f}]")
