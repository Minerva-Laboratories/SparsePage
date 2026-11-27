"""Effective sigma per page cell (analyze_scores.py sgrid): sig_eff = 2 sum(L - q.mu) / sum(q^T S q), rows = log2 q^T S q,
columns = z of the page's top key. Also the share of all pages and of the true top-10% pages per cell.
    python experiments/summarize_sgrid.py f.jsonl [...]"""
import json, sys

import numpy as np

VL = ["<-3"] + [f"{a}" for a in range(-3, 7)] + [">=7"]
ZL = ["<1.5", "1.5-2", "2-2.5", "2.5-3", "3-4", "4-6", "6-8", ">=8"]
for path in sys.argv[1:]:
    for lay in ("contig", "cluster"):
        G = np.zeros((96, 4))
        for l in open(path):
            r = json.loads(l)
            if r.get("layout") == lay and "sgrid" in r:
                G += np.array(r["sgrid"])
        if not G[:, 0].sum():
            continue
        G = G.reshape(12, 8, 4)
        n, top = G[..., 0].sum(), G[..., 3].sum()
        print(f"== {path} {lay}: sig_eff  [page share %, top-page share %]  (rows log2 qSq, cols z of top key)")
        print(f"{'':6s}" + "".join(f"{z:>20s}" for z in ZL))
        for i in range(12):
            if G[i, :, 0].sum() < 1e-3 * n:
                continue
            cells = []
            for j in range(8):
                c = G[i, j]
                cells.append(f"{2 * c[1] / c[2]:5.2f} [{100 * c[0] / n:4.1f},{100 * c[3] / top:4.1f}]" if c[0] > 50 else "")
            print(f"{VL[i]:6s}" + "".join(f"{x:>20s}" for x in cells))
        # marginals
        zt = G.sum(0)
        print("  by z:   " + "  ".join(f"{ZL[j]} {2 * zt[j, 1] / max(zt[j, 2], 1e-9):.2f} ({100 * zt[j, 3] / top:.0f}% top)" for j in range(8) if zt[j, 0] > 0))
        vt = G.sum(1)
        print("  by v:   " + "  ".join(f"{VL[i]} {2 * vt[i, 1] / max(vt[i, 2], 1e-9):.2f} ({100 * vt[i, 3] / top:.0f}% top)" for i in range(12) if vt[i, 0] > 0))
        print(f"  all pages {2 * G[..., 1].sum() / G[..., 2].sum():.2f}; true top-10% pages only: n/a (cells mix)")
