"""Aggregate analyze_scores.py rows: page-mass recall per score and layout, needle-mass recall weighted by how much each
head attends to the needle, and the cumulant diagnostics.  python experiments/summarize_analysis.py f.jsonl [...]"""
import json, sys
from collections import defaultdict

NAMES = ["mean", "diag", "lr", "glance", "lrM", "glanceM", "glanceO", "full", "fullz", "lrz", "lrzq", "pmax", "mixz", "rem", "remS", "r1", "r2", "r4", "r8", "quest", "oracle"]
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    ob = [r for r in rows if r.get("kind") == "obj"]
    blk = [r for r in rows if r.get("kind") == "block"]
    rows = [r for r in rows if r.get("kind") not in ("obj", "block", "kstat")]
    if blk:
        print("   block level (heads through o_proj): per-head err | block err | ratio | token coverage | head-pair Jaccard")
        for lay in ("contig", "cluster"):
            for n in ("mean", "glance", "full", "quest", "oracle"):
                B = [r for r in blk if r["layout"] == lay and r["name"] == n]
                if B:
                    a = lambda k: sum(r[k] for r in B) / len(B)
                    print(f"   {lay:7s} {n:7s} {a('perhead'):.3f} | {a('blk'):.3f} | {a('blk') / a('perhead'):.2f} | "
                          f"{a('cov'):.3f} | {a('jac'):.3f}")
    if ob:
        f = lambda k, j: sum(r[k][j] if isinstance(r[k], list) else r[k] for r in ob) / len(ob)
        print(f"   per-page spread tr(M S_p) (query metric), total {sum(r['total'] for r in ob) / len(ob):.1f}: "
              "mean | p10 p25 p50 p75 p90")
        for lay in ("contig", "cluster"):
            print(f"     {lay:7s} " + " ".join(f"{f(lay, j):8.1f}" for j in range(6)))
    print(f"== {path}  ({len(rows)} rows)")
    for lay in ("contig", "cluster"):
        R = [r for r in rows if r["layout"] == lay]
        if not R:
            continue
        w = [r.get("needle_mass", 0) for r in R]
        W = sum(w)
        top = sorted(R, key=lambda r: -r.get("needle_mass", 0))[: max(1, len(R) // 20)]    # the 5% most needle-attending
        print(f"-- {lay}: mean page-mass recall@10% | needle-mass recall (weighted by needle mass) | on top-5% needle heads")
        avg_ = lambda k: sum(r[k] for r in R) / len(R)
        for n in [x for x in NAMES if f"rec_{x}" in R[0]]:
            rec = sum(r[f"rec_{n}"] for r in R) / len(R)
            nrec = sum(r[f"nrec_{n}"] for r in R) / W if W else float("nan")       # fraction of all needle mass kept
            nt = sum(r[f"nrec_{n}"] for r in top) / sum(r["needle_mass"] for r in top)
            ex = (f" | group sel: out err {sum(r[f'oerr_{n}'] for r in R) / len(R):.3f}, mass lost "
                  f"{sum(r[f'lost_{n}'] for r in R) / len(R):.3f}" + (f", p90 {avg_(f'oerr90_{n}'):.3f}, max {avg_(f'oerrmax_{n}'):.3f}, "
                  f"top page missed {avg_(f'miss1_{n}'):.3f}" if f"oerr90_{n}" in R[0] else "")) if f"oerr_{n}" in R[0] else ""
            ex += f", peak-key mass lost {avg_(f'pklost_{n}'):.4f}" if f"pklost_{n}" in R[0] else ""
            print(f"   {n:7s} {rec:6.3f} | {nrec:6.3f} | {nt:6.3f}{ex}")
        avg = lambda k, S=R: sum(r[k] for r in S) / len(S)
        print(f"   2nd-cumulant term qSq {avg('qSq'):.3f} (sd across pages {avg('qSq_sd'):.3f}; mean-term sd {avg('m1_sd'):.3f})")
        print(f"   |diag - exact| {avg('err_qdiag'):.3f}   |lr - exact| {avg('err_qlr'):.3f}   (mass-weighted)")
        if "cerr_qdiag" in R[0]:
            print(f"   error spread across pages: diag {avg('cerr_qdiag'):.3f}, lr {avg('cerr_qlr'):.3f};  "
                  f"rank corr with exact: diag {avg('rho_qdiag'):.3f}, lr {avg('rho_qlr'):.3f}")
            print(f"   best sig (L - q.mu ~ sig/2 quad): exact {avg('sig_qSq'):.3f}, rank-2+iso {avg('sig_qlr'):.3f}")
        print(f"   remainder L - (m1 + qSq/2): {avg('rem'):+.3f} (|.| {avg('rem_abs'):.3f});  lse - max {avg('dom'):.3f} (flat = 4.85)")
        if "top_rem" in R[0]:
            print(f"   true top-10% pages: rem {avg('top_rem'):+.3f}, lse-max {avg('top_dom'):.3f}, qSq {avg('top_qSq'):.3f}; "
                  f"Glance underestimates them by {avg('top_gap_glance'):+.3f} more than the average page")
        print(f"   needle page (top heads): rem {avg('needle_rem', top):+.3f}, lse-max {avg('needle_dom', top):.3f}, "
              f"qSq {avg('needle_qSq', top):.3f}; all heads rem {avg('needle_rem'):+.3f}, lse-max {avg('needle_dom'):.3f}")

# lone-peak table (rows with peakhist)
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if "peakhist" in r]
    if not rows:
        continue
    print(f"== lone-peak test {path}: pages binned by # peak keys (a_t > 1%)")
    labels = ["0", "1", "2", "3-4", "5-8", "9+"]
    for lay in ("contig", "cluster"):
        R = [r for r in rows if r["layout"] == lay]
        print(f"-- {lay}: bin | share | L - glance | L - q.mu | glance quad | exact quad/2 | Glance sel | oracle sel | glanceM quad | glanceM sel | glanceO sel | L - glanceO")
        tot = sum(sum(r["peakhist"][j][0] for j in range(6)) for r in R)
        for j, lab in enumerate(labels):
            n = sum(r["peakhist"][j][0] for r in R)
            if n == 0:
                continue
            w = lambda c: sum(r["peakhist"][j][c] * r["peakhist"][j][0] for r in R if r["peakhist"][j][0]) / n
            print(f"   {lab:4s} | {n / tot:.4f} | {w(1):+6.2f} | {w(2):+6.2f} | {w(3):6.2f} | {w(4):6.2f} | {w(5):.3f} | {w(6):.3f}"
                  + (f" | {w(7):6.2f} | {w(8):.3f}" if len(R[0]["peakhist"][j]) > 7 else "")
                  + (f" | {w(9):.3f} | {w(10):+6.2f}" if len(R[0]["peakhist"][j]) > 9 else ""))
