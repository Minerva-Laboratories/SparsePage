"""SparsePageCache: decode attention that reads only the pages a query needs. The defaults are the final read.

Layout per attention layer: bf16 K/V (Hkv, Tcap, D); pages of 128 tokens. Every page older than the recent window gets
summaries (summaries.py) when it is written. After the prefill, after_prefill(qm) regroups the keys into clustered pages
(clustered.py). Per decode step and KV head: score all summarized pages, open the top ceil(rho * pages) (page 0 always),
read them exactly together with the exact recent window (the last `window`..`window + 127` tokens), drop the rest. While
the context has at most `exact_read` tokens, every token is read.

Options (default first; the second group is the older read, OLD_READ):
  rho           0.2                 | any fraction (older read: 0.1)
  score         "final"             | "capped": rank 2, sigma 0.5, min(estimate, Quest bound)
  heads         "sum"               | "max" over the GQA query group
  pages         "clustered"         | "contiguous"
  exact_read    1024                | 0 (select from the first summarized page)
  summary_bits  32                  | 4 (s4 codes), 16 (fp16; what the score kernels read)
  cluster_win   16384               | 0: the whole prefill is one clustering window
Passing cov or bound (the older score's ablation switches) without `score` selects the capped score.

The kernel path (attend_kernel) runs without host synchronization; it passes the page and token counts from the host, so
a CUDA graph captured from it is valid for the cache length at capture (the kernels' device-side counts, used by HgRT,
lift that). Scores come from a score kernel for heads="max" with summary_bits=16, else from PyTorch ops on the GPU.
attend_ref is the PyTorch reference.

Shapes: keys / values (T, Hkv, D) for prefill and (1, Hkv, D) for append; queries (Hkv * G, D) post-RoPE, unscaled."""
import math

import torch

from .clustered import balanced_kmeans_lean
from .summaries import PAGE, RK, RK_OLD, SIG_FINAL, SIG_OLD, page_scores, summarize

G = 4
KEEP, EXACT_READ, CLUSTER_WIN = 0.2, 1024, 16384
OLD_READ = dict(rho=0.1, score="capped", heads="max", pages="contiguous", exact_read=0, summary_bits=16)


def tokens_per_block(n, Hkv, target_blocks=160):
    """split-K block size: a multiple of 128 (whole pages; 4 warps x 32-token tiles), about target_blocks blocks."""
    t = max(PAGE, -(-n * Hkv // target_blocks))
    return -(-t // PAGE) * PAGE


class SparsePageCache:
    def __init__(self, Hkv, Tmax, head_dim=256, rho=KEEP, cov=True, bound=None, sig=None, window=128, device="cuda",
                 use_kernel=None, score=None, heads=None, pages="clustered", exact_read=EXACT_READ, summary_bits=None,
                 cluster_win=CLUSTER_WIN):
        score = score or ("capped" if bound or not cov else "final")
        assert score in ("capped", "final"), score
        final = score == "final"
        if final:
            assert cov and not bound, "the final score uses the covariance term and no cap"
        bound = (not final) if bound is None else bound
        sig = (SIG_FINAL if final else SIG_OLD) if sig is None else sig
        heads = heads or ("sum" if final else "max")
        summary_bits = summary_bits or (32 if final else 16)
        assert heads in ("sum", "max"), heads
        assert pages in ("clustered", "contiguous"), pages
        assert summary_bits in ((32, 16, 4) if final else (16,)), (score, summary_bits)
        assert window % PAGE == 0 and cluster_win % PAGE == 0
        self.score_kind, self.heads, self.pages = score, heads, pages
        self.exact_read, self.summary_bits, self.cluster_win = exact_read, summary_bits, cluster_win
        self.rk = RK if final else RK_OLD
        self.Hkv, self.D, self.rho, self.cov, self.bound, self.sig, self.window = Hkv, head_dim, rho, cov, bound, sig, window
        self.dev = device
        self.cap = -(-Tmax // PAGE) * PAGE
        npg = self.cap // PAGE
        self.k = torch.zeros(Hkv, self.cap, head_dim, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros_like(self.k)
        zeros = lambda dtype, *s: torch.zeros(*s, dtype=dtype, device=device)
        self.mu = self.U = self.sq = self.ss = self.mx = self.mn = None
        if summary_bits == 4:                # mu and U as 4-bit symmetric codes per vector, one fp16 absmax scale each
            self.sq = zeros(torch.uint8, Hkv, npg, self.rk + 1, head_dim // 2)
            self.ss = zeros(torch.float16, Hkv, npg, self.rk + 1)
        else:
            f = torch.float16 if summary_bits == 16 else torch.float32
            self.mu, self.U = zeros(f, Hkv, npg, head_dim), zeros(f, Hkv, npg, self.rk, head_dim)
        self.lamres = torch.zeros(Hkv, npg, self.rk + 1, device=device)
        if not final:
            self.mx, self.mn = zeros(torch.float16, Hkv, npg, head_dim), zeros(torch.float16, Hkv, npg, head_dim)
        self.scores = torch.empty(Hkv, npg, device=device)
        self.sel = torch.zeros(Hkv, npg, dtype=torch.int32, device=device)
        self.n = 0              # tokens stored
        self.npg = 0            # pages summarized (selectable); the rest [npg * PAGE, n) is the exact window
        self.qm = None          # query metric E[q q^T] per KV head (after_prefill)
        self.cl_end = 0         # end of the last completely clustered window
        self.scale = head_dim ** -0.5
        self.use_kernel = (str(device).startswith("cuda")) if use_kernel is None else use_kernel
        self.last_sel = None

    # ---------------------------------------------------------------------------------------------- writes
    def _store(self, k, v):
        t = k.shape[0]
        self.k[:, self.n:self.n + t] = k.transpose(0, 1).to(torch.bfloat16)
        self.v[:, self.n:self.n + t] = v.transpose(0, 1).to(torch.bfloat16)
        self.n += t
        target = max(0, (self.n - self.window) // PAGE)
        if target > self.npg:
            self._summarize(self.npg, target)
            self.npg = target
            w = self.cluster_win                        # windows completed while decoding are clustered too
            while self.qm is not None and w and self.cl_end + w <= self.npg * PAGE:
                self._cluster(max(self.cl_end, PAGE), self.cl_end + w)
                self.cl_end += w

    def _summarize(self, a, b):
        """(re)compute the summaries of pages [a, b) from the stored keys"""
        final = self.score_kind == "final"
        s = summarize(self.k[:, a * PAGE:b * PAGE].transpose(0, 1), rk=self.rk, bounds=not final, gs=final)
        self.lamres[:, a:b] = s["lamres"]
        if self.summary_bits == 4:
            vec = torch.cat([s["mu"][:, :, None], s["U"]], 2)                       # (Hkv, P, rank + 1, D)
            sc = (vec.abs().amax(-1, keepdim=True) / 7).half()
            c = (torch.round(vec / sc.float().clamp_min(1e-30)).clamp(-7, 7) + 8).to(torch.uint8)
            self.sq[:, a:b] = c[..., 0::2] | (c[..., 1::2] << 4)
            self.ss[:, a:b] = sc[..., 0]
        else:
            self.mu[:, a:b], self.U[:, a:b] = s["mu"].to(self.mu.dtype), s["U"].to(self.U.dtype)
        if not final:
            self.mx[:, a:b], self.mn[:, a:b] = s["mx"].half(), s["mn"].half()

    def _summaries(self, p):
        """(mu, U) of pages [0, p) as the score reads them"""
        if self.summary_bits != 4:
            return self.mu[:, :p], self.U[:, :p]
        c = torch.stack([self.sq[:, :p] & 15, self.sq[:, :p] >> 4], -1).flatten(-2).float() - 8
        vec = c * self.ss[:, :p].float()[..., None]
        return vec[:, :, 0], vec[:, :, 1:]

    def _cluster(self, a, b):
        """tokens [a, b) (whole pages) -> balanced clusters of PAGE tokens in the query metric, K / V stored permuted"""
        P = (b - a) // PAGE
        if P < 3:
            return
        for h in range(self.Hkv):
            ev, EV = torch.linalg.eigh(self.qm[h].double().cpu())
            QM = (EV @ torch.diag(ev.clamp_min(0).sqrt()) @ EV.T).float().to(self.k.device)
            lab = balanced_kmeans_lean(self.k[h, a:b].float() @ QM, P, PAGE)
            perm = torch.argsort(lab, stable=True) + a
            self.k[h, a:b] = self.k[h, perm]
            self.v[h, a:b] = self.v[h, perm]
        self._summarize(a // PAGE, b // PAGE)

    def after_prefill(self, qm):
        """qm (Hkv, D, D): E[q q^T] of the prefill's queries per KV head (clustered.query_metric). With
        pages="clustered", regroups the summarized region, window by window (the open window's summarized part too; it is
        clustered again, whole, once complete). Without this call the pages stay contiguous."""
        if self.pages != "clustered":
            return
        self.qm = qm.float()
        end, w = self.npg * PAGE, self.cluster_win or self.npg * PAGE
        for s in range(0, end, w or 1):
            self._cluster(max(s, PAGE), min(s + w, end))
        self.cl_end = end // self.cluster_win * self.cluster_win if self.cluster_win else 0

    def prefill(self, k, v):
        self._store(k, v)

    def append(self, k, v):
        self._store(k, v)

    # ---------------------------------------------------------------------------------------------- reads
    def n_open(self):
        return min(self.npg, max(1, math.ceil(self.rho * self.npg))) if self.npg else 0

    def _q(self, q):
        return (q.float() * self.scale).view(self.Hkv, G, self.D).contiguous()

    def _reads_all(self):
        return bool(self.exact_read) and self.n <= self.exact_read

    def _base(self, qs):
        """(Hkv, G): lse of the exact logits over page 0 and the recent window (the 'sum' rule's normaliser)"""
        k = torch.cat([self.k[:, :PAGE], self.k[:, self.npg * PAGE:self.n]], 1).float()
        return torch.logsumexp(torch.einsum("hgd,htd->hgt", qs, k), -1)

    def page_scores(self, q):
        p, qs = self.npg, self._q(q)
        mu, U = self._summaries(p)
        return page_scores(qs, mu, U, self.lamres[:, :p], None if self.mx is None else self.mx[:, :p],
                           None if self.mn is None else self.mn[:, :p], self.cov, self.bound, self.sig, heads=self.heads,
                           base=self._base(qs) if self.heads == "sum" else None)

    def attend_ref(self, q):
        """PyTorch reference: same selection, exact softmax over the opened pages + window."""
        qs = self._q(q)
        if self._reads_all():
            sel, w0 = torch.empty(self.Hkv, 0, dtype=torch.long, device=q.device), 0
        else:
            w0 = self.npg * PAGE
            sel = (torch.topk(self.page_scores(q), self.n_open(), dim=-1).indices if self.npg
                   else torch.empty(self.Hkv, 0, dtype=torch.long, device=q.device))
        self.last_sel = sel
        win = torch.arange(w0, self.n, device=q.device)
        out = []
        for h in range(self.Hkv):
            tok = torch.cat([(sel[h][:, None] * PAGE + torch.arange(PAGE, device=q.device)[None]).reshape(-1), win])
            Kh, Vh = self.k[h, tok].float(), self.v[h, tok].float()
            out.append(torch.softmax(qs[h] @ Kh.T, -1) @ Vh)
        return torch.cat(out)

    def _partials(self, nb):
        e = lambda *s: torch.empty(*s, device=self.dev)
        return e(nb, self.Hkv, G), e(nb, self.Hkv, G), e(nb, self.Hkv, G, self.D)

    def attend_kernel(self, q):
        from .ext import ext
        e = ext(self.D)
        qs = self._q(q)
        everything = self._reads_all()
        m = 0 if everything else self.n_open()
        if m:
            kernel = self.heads == "max" and self.summary_bits == 16
            if not kernel:
                self.scores[:, :self.npg] = self.page_scores(q)
            elif self.score_kind == "final":
                e.score_final(qs, self.mu, self.U, self.lamres, self.npg, self.sig, self.scores, None)
            else:
                e.score(qs, qs, self.mu, self.U, self.lamres, self.mx, self.mn, self.npg, int(self.cov), int(self.bound),
                        self.sig, self.scores, None)
            e.select(self.scores, self.npg, m, self.sel, None, 0.0, None)
        n1 = m * PAGE
        tpb1 = tokens_per_block(max(n1, 1), self.Hkv)
        nb1 = -(-n1 // tpb1)
        p1 = self._partials(max(nb1, 1))
        if nb1:
            e.pass_(qs, self.k, self.v, 0, n1, self.sel, tpb1, *p1)
        w0 = 0 if everything else self.npg * PAGE
        nw = self.n - w0
        nb2 = -(-nw // 64)
        p2 = self._partials(max(nb2, 1))
        if nb2:
            e.pass_(qs, self.k, self.v, w0, nw, None, 64, *p2)
        out = torch.empty(self.Hkv * G, self.D, device=self.dev)
        e.combine(*p1, nb1, *p2, nb2, None, out)
        return out

    def attend(self, q):
        return self.attend_kernel(q) if self.use_kernel else self.attend_ref(q)

    def read_bits(self):
        """bits read per cached token per step: opened pages + window in bf16, all summaries."""
        if self.n == 0 or self._reads_all():
            return 16.0
        vectors = (self.rk if self.cov else 0) + 1
        summ = (4 * self.D + 16) * vectors if self.summary_bits == 4 else self.summary_bits * self.D * vectors
        summ += (32 * self.D if self.bound else 0) + 32 * (self.rk + 1)
        per_head = (self.n_open() * PAGE + self.n - self.npg * PAGE) * 2 * 16 * self.D + self.npg * summ
        return per_head / (2 * self.D) / self.n


class ClusteredPageCache(SparsePageCache):
    """SparsePageCache with clustered pages (the default) whatever else is selected, e.g. **OLD_READ with clusters."""

    def __init__(self, *a, **kw):
        kw["pages"] = "clustered"
        super().__init__(*a, **kw)
