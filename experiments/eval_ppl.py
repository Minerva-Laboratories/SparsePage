"""End-to-end perplexity on Qwen3.5 with SparsePage (and the research tree) in the decode loop, against exact attention.
Protocol: exact prefill of L-N tokens, N tokens teacher-forced through the cache (src/sparsepage/qwen.py).
Env: SPARSEPAGE_MODEL (default Qwen/Qwen3.5-9B), SPARSEPAGE_LENS (16384,32768), SPARSEPAGE_NDOC (3), SPARSEPAGE_N (256),
SPARSEPAGE_SCHEMES, SPARSEPAGE_SRCS (prose,code), SPARSEPAGE_OUT (results/<model>/ppl.jsonl, resumable)."""
import json, math, os, time

import torch

from sparsepage import OLD_READ, SparsePageCache
from sparsepage.qwen import DEV, Runner, code_text, doc_windows, prose_text
from sparsepage.clustered import ClusteredPageCache
from sparsepage.research.tree import Tree

MODEL = os.environ.get("SPARSEPAGE_MODEL", "Qwen/Qwen3.5-9B")
LENS = [int(x) for x in os.environ.get("SPARSEPAGE_LENS", "16384,32768").split(",")]
NDOC, N = int(os.environ.get("SPARSEPAGE_NDOC", 3)), int(os.environ.get("SPARSEPAGE_N", 256))
SRCS = os.environ.get("SPARSEPAGE_SRCS", "prose,code").split(",")


def sparsepage(rho, **kw):
    kw = {**OLD_READ, **kw, "rho": rho}                  # the sparsepage* schemes: the older read, as named in results/
    return lambda Hkv, Tmax: SparsePageCache(Hkv, Tmax, head_dim=R.hd, **kw)


def final(rho):                                             # the final read (the package defaults)
    return lambda Hkv, Tmax: SparsePageCache(Hkv, Tmax, head_dim=R.hd, rho=rho)


class QuestCache(SparsePageCache):
    """Quest: pages ranked by the min/max bound alone. (cov=False with the bound is NOT Quest: q.mu <= max_k q.k <= ub,
    so min(q.mu, ub) = q.mu and that ablation equals the mean-only score.) PyTorch reference path."""

    def __init__(self, *a, **kw):
        super().__init__(*a, cov=False, bound=True, use_kernel=False, pages="contiguous", exact_read=0, **kw)

    def page_scores(self, q):
        p, qs = self.npg, self._q(q)
        ub = (torch.einsum("hgd,hpd->hgp", qs.clamp_min(0), self.mx[:, :p].float())
              + torch.einsum("hgd,hpd->hgp", qs.clamp_max(0), self.mn[:, :p].float())).amax(1)
        ub[:, 0] = math.inf
        return ub

    def read_bits(self):
        bits = super().read_bits()                       # counts mu + mx + mn; Quest stores mx, mn only
        return bits - self.npg * 16 * self.D / (2 * self.D) / self.n if self.n else bits


def quest(rho):
    return lambda Hkv, Tmax: QuestCache(Hkv, Tmax, head_dim=R.hd, rho=rho)


def clustered(rho, **kw):
    kw = {**OLD_READ, "cluster_win": 0, **kw, "rho": rho}
    return lambda Hkv, Tmax: ClusteredPageCache(Hkv, Tmax, head_dim=R.hd, **kw)


def tree(**kw):
    class T(Tree):
        def after_prefill(self, qm):
            self.build_tree(qm)
    return lambda Hkv, Tmax: T(Hkv, Tmax, head_dim=R.hd, **kw)


SCHEMES = {"final10": lambda: final(0.10), "final20": lambda: final(0.20), "exact": lambda: sparsepage(1.0), "sparsepage5": lambda: sparsepage(0.05), "sparsepage10": lambda: sparsepage(0.10),
           "sparsepage20": lambda: sparsepage(0.20), "sparsepage10-bound": lambda: sparsepage(0.10, cov=False),
           "sparsepage10-mean": lambda: sparsepage(0.10, cov=False, bound=False),
           "sparsepage10-est": lambda: sparsepage(0.10, bound=False), "quest5": lambda: quest(0.05), "quest10": lambda: quest(0.10), "quest20": lambda: quest(0.20),
           "tree-flat-r10": lambda: tree(rho=0.1), "tree-drop-r20": lambda: tree(rho=0.2, drop=True),
           "tree-flat-r20": lambda: tree(rho=0.2), "tree-drop-r10": lambda: tree(rho=0.1, drop=True),
           "tree-contig-drop-r10": lambda: tree(rho=0.1, drop=True, contig=True),
           "tree-contig-drop-r20": lambda: tree(rho=0.2, drop=True, contig=True),
           "clustered5": lambda: clustered(0.05), "clustered10": lambda: clustered(0.10), "clustered20": lambda: clustered(0.20),
           "clustered-exact": lambda: clustered(1.0),
           "sparsepage2": lambda: sparsepage(0.02),
           "tree-flat-r02": lambda: tree(rho=0.02), "tree-drop-r02": lambda: tree(rho=0.02, drop=True),
           "tree-contig-flat-r02": lambda: tree(rho=0.02, contig=True), "tree-contig-drop-r02": lambda: tree(rho=0.02, drop=True, contig=True),
           "tree-flat-r05": lambda: tree(rho=0.05), "tree-drop-r05": lambda: tree(rho=0.05, drop=True),
           "tree-flat-r04": lambda: tree(rho=0.04), "tree-drop-r04": lambda: tree(rho=0.04, drop=True),
           "tree-usample-r02": lambda: tree(rho=0.02, sample="uniform", sfrac=0.02),
           "tree-isample-r02": lambda: tree(rho=0.02, sample="importance", sfrac=0.02)}
ORDER = os.environ.get("SPARSEPAGE_SCHEMES", "exact,final20,sparsepage5,sparsepage10,sparsepage20,sparsepage10-bound,sparsepage10-mean").split(",")
tag = MODEL.rstrip("/").split("/")[-1].lower()
out_p = os.environ.get("SPARSEPAGE_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", tag, "ppl.jsonl"))
os.makedirs(os.path.dirname(out_p), exist_ok=True)
done = {(r["src"], r["L"], r["doc"], r["scheme"]) for r in map(json.loads, open(out_p))} if os.path.exists(out_p) else set()

R = Runner(MODEL)
t0 = time.time()
for src in SRCS:
    text = prose_text() if src == "prose" else code_text()
    for L in LENS:
        for d, ids in enumerate(doc_windows(R.tok, text, L, NDOC, seed=L)):
            todo = [s for s in ORDER if (src, L, d, s) not in done]
            if not todo:
                continue
            x = torch.tensor(ids, device=DEV)
            snap = R.prefill(x[:L - N])
            for s in todo:
                ts = time.time()
                nll, st = R.decode_teacher(SCHEMES[s](), snap, x[L - N:])
                rec = dict(src=src, L=L, doc=d, scheme=s, nll=float(nll.mean()), nll_tok=[float(v) for v in nll], **st)
                with open(out_p, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{time.time() - t0:6.0f}s] {src} L={L} doc{d} {s:15s} PPL {math.exp(nll.mean()):8.4f} {st} "
                      f"({time.time() - ts:.0f}s)", flush=True)
            del snap
            torch.cuda.empty_cache()
print("SPARSEPAGE_PPL_DONE")
