"""Line up per-head key/query/attention statistics (kstat rows) with the clustering gain per head.
gain = peak-key mass lost by Glance at 10% on contiguous pages - on clustered pages (> 0: clustering helps).
    python experiments/summarize_kstat.py results/analysis/ks_*.jsonl"""
import json, sys
from collections import defaultdict

import numpy as np

STATS = ["kn_cv", "kn_rng", "kn_p99", "kn_sink", "kn_min", "ch_top2", "ch_top8", "kmean", "k_pr", "q_pr", "kq_pr", "lvar",
         "qn_cv", "logit_sd", "logit_top", "sink", "far", "npeak", "ent", "pg_contig", "pg_cluster", "loc_contig",
         "loc_cluster", "lowfreq"]


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spear(a, b):
    a, b = rank(a), rank(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


heads = {}
for path in sys.argv[1:]:
    tag = path.split("ks_")[-1].replace(".jsonl", "")
    per = defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        key = (r.get("trial"), r.get("layer"), r.get("head"))
        if r.get("kind") == "kstat":
            p = np.array(r["pair"])
            r["lowfreq"] = float(p[3 * len(p) // 4:].sum())          # share of query energy on the slowest quarter of pairs
            per[key]["s"] = r
        elif r.get("kind") is None and "pklost_glance" in r:
            per[key][r["layout"]] = r
    H = [v for v in per.values() if {"s", "contig", "cluster"} <= v.keys()]
    if H:
        heads[tag] = H

print("== model means (heads x trials)")
print(f"{'':22s}" + "".join(f"{t:>22s}" for t in heads))
rowsf = [("gain glance (pklost c-k)", lambda h: h["contig"]["pklost_glance"] - h["cluster"]["pklost_glance"]),
         ("pklost glance contig", lambda h: h["contig"]["pklost_glance"]),
         ("pklost glance cluster", lambda h: h["cluster"]["pklost_glance"]),
         ("pklost oracle contig", lambda h: h["contig"]["pklost_oracle"]),
         ("pklost oracle cluster", lambda h: h["cluster"]["pklost_oracle"])]
rowsf += [(s, (lambda s_: lambda h: h["s"][s_])(s)) for s in STATS]
for name, f in rowsf:
    print(f"{name:22s}" + "".join(f"{np.mean([f(h) for h in H]):22.4f}" for H in heads.values()))

print("\n== Spearman across heads (pooled over trials): stat vs clustering gain (glance) | vs gain (oracle) | vs contig loss")
print(f"{'':12s}" + "".join(f"{t:>26s}" for t in heads))
for s in STATS:
    out = []
    for H in heads.values():
        x = np.array([h["s"][s] for h in H])
        g = np.array([h["contig"]["pklost_glance"] - h["cluster"]["pklost_glance"] for h in H])
        go = np.array([h["contig"]["pklost_oracle"] - h["cluster"]["pklost_oracle"] for h in H])
        c = np.array([h["contig"]["pklost_glance"] for h in H])
        out.append(f"{spear(x, g):+.2f} {spear(x, go):+.2f} {spear(x, c):+.2f}")
    print(f"{s:12s}" + "".join(f"{o:>26s}" for o in out))

# by layer depth (thirds): gain and a few stats
print("\n== by depth third: gain | kn_cv | ch_top2 | loc_contig | loc_cluster | far")
for t, H in heads.items():
    nl = max(h["s"]["layer"] for h in H) + 1
    parts = []
    for j in range(3):
        S = [h for h in H if j * nl / 3 <= h["s"]["layer"] < (j + 1) * nl / 3]
        if not S:
            continue
        m = lambda f: np.mean([f(h) for h in S])
        parts.append(f"{m(lambda h: h['contig']['pklost_glance'] - h['cluster']['pklost_glance']):+.4f} "
                     f"{m(lambda h: h['s']['kn_cv']):.2f} {m(lambda h: h['s']['ch_top2']):.2f} "
                     f"{m(lambda h: h['s']['loc_contig']):.2f} {m(lambda h: h['s']['loc_cluster']):.2f} {m(lambda h: h['s']['far']):.2f}")
    print(f"{t:22s} " + "  |  ".join(parts))
