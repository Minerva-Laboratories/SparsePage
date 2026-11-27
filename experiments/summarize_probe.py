"""Mass decomposition per scheme (THEORY.md 1, 2, 5): W dropped mass, W* oracle dropped mass (same layout, same budget),
R = W - W*, Delta = |o_S - o_D|, rel output error; all queries and the 'far' queries (> half their mass beyond sinks+window).
    python experiments/summarize_probe.py probe_sparse.jsonl probe_exact.jsonl"""
import json, sys
from collections import defaultdict
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]
    by = defaultdict(list)
    for r in R:
        by[r["scheme"]].append(r)
    print(f"== {f}")
    print("   scheme                   KL     | all queries: W     W*    R     Delta  |e|/|o| | far queries (frac): W     W*    R     Delta |e|/|o|")
    for s, rs in by.items():
        L = sorted(rs[0]["probe"], key=int)
        def m(j):
            v = [r["probe"][l][j] for r in rs for l in L if r["probe"][l][j] == r["probe"][l][j]]
            return sum(v) / len(v)
        kl = sum(r["kl"] for r in rs) / len(rs)
        n = (len(rs[0]["probe"][L[0]]) - 1) // 2
        print(f"   {s:24s} {kl:.4f} |  {m(0):.3f} {m(1):.3f} {m(0)-m(1):.3f} {m(2):.3f} {m(3):.3f} | ({m(2*n):.2f})"
              f" {m(n):.3f} {m(n+1):.3f} {m(n)-m(n+1):.3f} {m(n+2):.3f} {m(n+3):.3f}")
        if n >= 11:
            print(f"   {'':24s}        | peak keys dropped: top16 {m(6):.4f} top128 {m(7):.4f} a>1% {m(8):.4f}"
                  f"  (oracle: top16 {m(9):.4f} a>1% {m(10):.4f}) | far: top16 {m(n+6):.4f} a>1% {m(n+8):.4f}")
        if n >= 12:
            print(f"   {'':24s}        | pages holding the top-16 keys: all {m(11):.2f}, far queries {m(n+11):.2f}")
