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
  group_size    None: infer Hq / Hkv | a positive number of query heads for each KV head
  head_map      None: contiguous groups | KV index per query head, equal group sizes
  scale         None: 1/sqrt(D)     | explicit layer scale (1 for already scaled queries)
  seed_policy   "legacy"            | "shared_v1": one subspace start for all pages
  stable_pages  False               | stable score ties, read selected pages in page order
  budget_rule   "legacy"            | "decimal": exact ceil on the decimal keep fraction
  mode          "compute" (resident KV) | "memory" (retired pages on host, optional shared PageStage)
  query_tile    4                   | 8, number of query heads per CUDA read tile
  coalesced_keys False              | load adjacent key vectors together in each warp
Passing cov or bound (the older score's ablation switches) without `score` selects the capped score.

The kernel path (attend_kernel) runs without host synchronization; it passes the page and token counts from the host, so
a CUDA graph captured from it is valid for the cache length at capture (the kernels' device-side counts, used by HgRT,
lift that). Scores come from a score kernel for heads="max" with summary_bits=16, else from PyTorch ops on the GPU.
attend_ref is the PyTorch reference.

Shapes: keys / values (T, Hkv, D) for prefill and (1, Hkv, D) for append; queries (Hkv * G, D) post-RoPE, unscaled."""
import math
from fractions import Fraction

import torch

from .clustered import _head_order, balanced_kmeans_lean
from .ext import CUDA_HEAD_DIMS
from .summaries import PAGE, RK, RK_OLD, SIG_FINAL, SIG_OLD, page_scores, summarize

SHARED_V1 = dict(seed_policy="shared_v1", stable_pages=True, budget_rule="decimal")
G = 4  # legacy export and CUDA score tile size
KEEP, EXACT_READ, CLUSTER_WIN = 0.2, 1024, 16384
OLD_READ = dict(rho=0.1, score="capped", heads="max", pages="contiguous", exact_read=0, summary_bits=16)


def tokens_per_block(n, Hkv, target_blocks=160):
    """split-K block size: a multiple of 128 (whole pages; 4 warps x 32-token tiles), about target_blocks blocks."""
    t = max(PAGE, -(-n * Hkv // target_blocks))
    return -(-t // PAGE) * PAGE


class SparsePageCache:
    def __init__(self, Hkv, Tmax, head_dim=256, rho=KEEP, cov=True, bound=None, sig=None, window=128, device="cuda",
                 use_kernel=None, score=None, heads=None, pages="clustered", exact_read=EXACT_READ, summary_bits=None,
                 cluster_win=CLUSTER_WIN, *, group_size=None, head_map=None, scale=None, seed_policy="legacy",
                 stable_pages=False, budget_rule="legacy", query_tile=4, coalesced_keys=False,
                 mode="compute", stage=None):
        if mode not in ("compute", "memory") or (stage is not None and mode != "memory"):
            raise ValueError("mode must be compute or memory, a stage applies only to memory mode")
        self.mode = mode
        if type(query_tile) is not int or query_tile not in (4, 8):
            raise ValueError("query_tile must be 4 or 8")
        if type(coalesced_keys) is not bool:
            raise ValueError("coalesced_keys must be a boolean")
        self.query_tile, self.coalesced_keys = query_tile, coalesced_keys
        for name, val in (("Hkv", Hkv), ("Tmax", Tmax), ("head_dim", head_dim), ("group_size", group_size)):
            if name == "group_size" and val is None:
                continue
            if type(val) is not int or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, val in (("window", window), ("cluster_win", cluster_win), ("exact_read", exact_read)):
            if type(val) is not int or val < 0 or (name != "exact_read" and val % PAGE):
                raise ValueError(f"invalid {name}: expected non-negative, page-aligned window or token count")
        if seed_policy not in ("legacy", "shared_v1") or budget_rule not in ("legacy", "decimal"):
            raise ValueError("invalid seed or budget policy")
        order = None if head_map is None else _head_order(head_map, Hkv)
        if order is not None:
            if group_size is not None and group_size * Hkv != len(order):
                raise ValueError("head_map disagrees with group_size")
            group_size = len(order) // Hkv
        self.Tmax, self.group_size = Tmax, group_size
        self.seed_policy, self.stable_pages, self.budget_rule = seed_policy, stable_pages, budget_rule
        self.scale = head_dim ** -0.5 if scale is None else float(scale)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be positive and finite")
        if score is None:
            score = "capped" if bound or not cov else "final"
        if score not in ("capped", "final"):
            raise ValueError("score must be capped or final")
        final = score == "final"
        if final and (not cov or bound):
            raise ValueError("the final score uses the covariance term and no cap")
        bound = (not final) if bound is None else bound
        sig = (SIG_FINAL if final else SIG_OLD) if sig is None else sig
        if heads is None:
            heads = "sum" if final else "max"
        if summary_bits is None:
            summary_bits = 32 if final else 16
        if heads not in ("sum", "max") or pages not in ("clustered", "contiguous"):
            raise ValueError("invalid head aggregation or page layout")
        if summary_bits not in ((32, 16, 4) if final else (16,)):
            raise ValueError("unsupported score and summary precision")
        if summary_bits == 4 and head_dim % 2:
            raise ValueError("4-bit summary packing requires an even head_dim")
        if not math.isfinite(sig):
            raise ValueError("sig must be finite")
        self.score_kind, self.heads, self.pages = score, heads, pages
        self.exact_read, self.summary_bits, self.cluster_win = exact_read, summary_bits, cluster_win
        self.rk = RK if final else RK_OLD
        if not 0 < self.rk < head_dim:
            raise ValueError("summary rank must be positive and less than head_dim")
        self.Hkv, self.D, self.rho, self.cov, self.bound, self.sig, self.window = Hkv, head_dim, rho, cov, bound, sig, window
        supported = torch.device(device).type == "cuda" and head_dim in CUDA_HEAD_DIMS
        if use_kernel and not supported:
            raise ValueError(f"CUDA extension requires CUDA tensors with head_dim in {CUDA_HEAD_DIMS}")
        self.use_kernel = supported if use_kernel is None else use_kernel
        self.cap = -(-Tmax // PAGE) * PAGE
        npg = self.cap // PAGE
        self._host = None
        if mode == "compute":
            self.k = torch.zeros(Hkv, self.cap, head_dim, dtype=torch.bfloat16, device=device)
            self.v = torch.zeros_like(self.k)
        else:
            from .host import HostPages
            self._host = HostPages(self, device, stage)
            self.k, self.v = self._host.k, self._host.v
        zeros = lambda dtype, *s: torch.zeros(*s, dtype=dtype, device=device)
        self.mu = self.U = self.sq = self.ss = self.mx = self.mn = None
        if summary_bits == 4:                # mu and U as 4-bit symmetric codes per vector, one fp16 absmax scale each
            self.sq = zeros(torch.uint8, Hkv, npg, self.rk + 1, head_dim // 2)
            self.ss = zeros(torch.float16, Hkv, npg, self.rk + 1)
        else:
            f = torch.float16 if summary_bits == 16 else torch.float32
            self.mu, self.U = zeros(f, Hkv, npg, head_dim), zeros(f, Hkv, npg, self.rk, head_dim)
        self.lamres = torch.zeros(Hkv, npg, self.rk + 1, dtype=torch.float32, device=device)
        if not final:
            self.mx, self.mn = zeros(torch.float16, Hkv, npg, head_dim), zeros(torch.float16, Hkv, npg, head_dim)
        self.scores = torch.empty(Hkv, npg, dtype=torch.float32, device=device)
        self.sel = torch.zeros(Hkv, npg, dtype=torch.int32, device=device)
        self.n = 0              # tokens stored
        self.npg = 0            # pages summarized (selectable); the rest [npg * PAGE, n) is the exact window
        self.qm = None          # query metric E[q q^T] per KV head (after_prefill)
        self.cl_end = 0         # end of the last completely clustered window
        self.dev = self.lamres.device
        self._order = self._inverse = None
        if order is not None:
            inverse = [0] * len(order)
            for new, old in enumerate(order):
                inverse[old] = new
            self._order = torch.tensor(order, device=self.dev)
            self._inverse = torch.tensor(inverse, device=self.dev)
        self.last_sel = None

    @property
    def rho(self):
        return self._rho

    @rho.setter
    def rho(self, value):
        value = float(value)
        if not 0.0 < value <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        ratio = Fraction(str(value)) if self.budget_rule == "decimal" else None
        self._rho, self._ratio = value, ratio

    # ---------------------------------------------------------------------------------------------- writes
    def _store(self, k, v, *, defer_clusters=False):
        if k.ndim != 3 or k.shape != v.shape or k.shape[1:] != (self.Hkv, self.D):
            raise ValueError("K and V must both have shape (tokens, Hkv, head_dim)")
        if k.device != self.dev or v.device != self.dev or not k.is_floating_point() or not v.is_floating_point():
            raise ValueError("K and V must be floating point on the cache device")
        t = k.shape[0]
        if t > self.Tmax - self.n:
            raise ValueError(f"KV capacity exceeded: {self.n} + {t} > {self.Tmax}")
        if not t:
            return
        target = max(0, (self.n + t - self.window) // PAGE)
        keys = None
        if self._host is None:
            self.k[:, self.n:self.n + t] = k.transpose(0, 1).to(torch.bfloat16)
            self.v[:, self.n:self.n + t] = v.transpose(0, 1).to(torch.bfloat16)
        else:
            keys = self._host.write(self.n, self.npg, target, k, v, defer_clusters=defer_clusters)
        self.n += t
        if target > self.npg:
            self._summarize(self.npg, target, keys)
            self.npg = target
            w = self.cluster_win                        # windows completed while decoding are clustered too
            while self.qm is not None and w and self.cl_end + w <= self.npg * PAGE:
                self._cluster(max(self.cl_end, PAGE), self.cl_end + w)
                self.cl_end += w

    def _summarize(self, a, b, keys=None):
        """(re)compute the summaries of pages [a, b) from the stored keys"""
        final = self.score_kind == "final"
        if keys is None:
            keys = (self.k[:, a * PAGE:b * PAGE] if self._host is None
                    else self._host.device_keys(a * PAGE, b * PAGE))
        s = summarize(keys.transpose(0, 1), rk=self.rk,
                      bounds=not final, gs=final, seed_policy=self.seed_policy)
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

    def _cluster(self, a, b, source=None):
        """tokens [a, b) (whole pages) -> balanced clusters of PAGE tokens in the query metric, K / V stored permuted"""
        P = (b - a) // PAGE
        if P < 3:
            if source is not None and b > a:
                for dst, src in zip((self.k, self.v), source):
                    for h in range(self.Hkv):
                        dst[h, a:b].copy_(src[h, a:b].contiguous(), non_blocking=self._host.pin)
            return
        reordered = (torch.empty((self.Hkv, b - a, self.D), device=self.dev, dtype=torch.bfloat16)
                     if source is not None else None)
        src_k, src_v = (self.k, self.v) if source is None else source
        for h in range(self.Hkv):
            ev, EV = torch.linalg.eigh(self.qm[h].double().cpu())
            QM = (EV @ torch.diag(ev.clamp_min(0).sqrt()) @ EV.T).float().to(self.dev)
            host = self._host is not None
            keys = src_k[h, a:b].to(self.dev, non_blocking=host)
            vals = src_v[h, a:b].to(self.dev, non_blocking=host)
            lab = balanced_kmeans_lean(keys.float() @ QM, P, PAGE)
            perm = torch.argsort(lab, stable=True)
            kp, vp = keys[perm], vals[perm]
            self.k[h, a:b].copy_(kp, non_blocking=host)
            self.v[h, a:b].copy_(vp, non_blocking=host)
            if reordered is not None:
                reordered[h].copy_(kp)
            if host and self._host.start < b:
                # An unusually long exact prefix may still include retired pages.
                self._host.tail_k[h, a:b].copy_(kp)
                self._host.tail_v[h, a:b].copy_(vp)
        self._summarize(a // PAGE, b // PAGE, reordered)

    def after_prefill(self, qm):
        """qm (Hkv, D, D): E[q q^T] of the prefill's queries per KV head (clustered.query_metric). With
        pages="clustered", regroups the summarized region, window by window (the open window's summarized part too; it is
        clustered again, whole, once complete). Without this call the pages stay contiguous."""
        if self.pages != "clustered":
            return
        self._check_metric(qm)
        self._finish_clusters(qm)

    def _check_metric(self, qm):
        if qm.shape != (self.Hkv, self.D, self.D) or qm.device != self.dev or not qm.is_floating_point():
            raise ValueError("expected query metric (Hkv, D, D) on the cache device")

    def _finish_clusters(self, qm, source=None):
        self.qm = qm.float()
        end, w = self.npg * PAGE, self.cluster_win or self.npg * PAGE
        for s in range(0, end, w or 1):
            self._cluster(max(s, PAGE), min(s + w, end), source)
        self.cl_end = end // self.cluster_win * self.cluster_win if self.cluster_win else 0

    def prefill_clustered(self, k, v, qm):
        """Build a fresh clustered archive directly from a read-only device snapshot."""
        if self.n or self.qm is not None or self.pages != "clustered" or self._host is None:
            raise ValueError("expected an empty clustered memory cache")
        self._check_metric(qm)
        if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("direct archive requires bf16 keys and values")
        # Preserve the initial summary batch shape for legacy page-dependent seeds.
        self._store(k, v, defer_clusters=True)
        self._finish_clusters(qm, (k.transpose(0, 1), v.transpose(0, 1)))

    def prefill(self, k, v):
        self._store(k, v)

    def append(self, k, v):
        self._store(k, v)

    # ---------------------------------------------------------------------------------------------- reads
    def n_open(self):
        if not self.npg:
            return 0
        if self._ratio is not None:
            return math.ceil(self._ratio * self.npg)
        return min(self.npg, max(1, math.ceil(self.rho * self.npg)))

    def _q(self, q):
        if not self.n:
            raise ValueError("cannot attend to an empty cache")
        if q.ndim != 2 or q.size(1) != self.D or not q.size(0) or q.size(0) % self.Hkv:
            raise ValueError("query must have shape (Hkv * group_size, head_dim)")
        group = q.size(0) // self.Hkv
        if self.group_size is not None and self.group_size != group:
            raise ValueError("query has the wrong number of heads")
        if q.device != self.dev or not q.is_floating_point():
            raise ValueError("query must be floating point on the cache device")
        if self._order is not None:
            q = q.index_select(0, self._order)
        return (q.float() * self.scale).reshape(self.Hkv, group, self.D).contiguous()

    def _restore_heads(self, out):
        return out if self._inverse is None else out.index_select(0, self._inverse)

    def _reads_all(self):
        return bool(self.exact_read) and self.n <= self.exact_read

    def _base_keys(self):
        if self._host is not None:
            return self._host.exact_keys(self.n, self.npg)
        return torch.cat([self.k[:, :PAGE], self.k[:, self.npg * PAGE:self.n]], 1)

    def _base(self, qs):
        """(Hkv, G): lse of the exact logits over page 0 and the recent window (the 'sum' rule's normaliser)"""
        k = self._base_keys().float()
        return torch.logsumexp(torch.einsum("hgd,htd->hgt", qs, k), -1)

    def page_scores(self, q):
        return self._page_scores(self._q(q))

    def _page_scores(self, qs):
        p = self.npg
        if not p:
            return self.scores[:, :0]
        mu, U = self._summaries(p)
        return page_scores(qs, mu, U, self.lamres[:, :p], None if self.mx is None else self.mx[:, :p],
                           None if self.mn is None else self.mn[:, :p], self.cov, self.bound, self.sig, heads=self.heads,
                           base=self._base(qs) if self.heads == "sum" else None)

    def _select(self, scores, m):
        if not self.stable_pages:
            return torch.topk(scores, m, dim=-1).indices
        # The first page wins by construction, ties among the others prefer a
        # lower page ID. Physical completion order never determines the read.
        order = scores[:, 1:].argsort(dim=-1, descending=True, stable=True)
        zero = order.new_zeros((self.Hkv, 1))
        return torch.cat((zero, (order[:, :m - 1] + 1).sort(dim=1).values), dim=1)

    def attend_ref(self, q):
        """PyTorch reference: same selection, exact softmax over the opened pages + window."""
        qs = self._q(q)
        if self._reads_all():
            sel, w0 = torch.empty(self.Hkv, 0, dtype=torch.long, device=q.device), 0
        else:
            w0 = self.npg * PAGE
            sel = (self._select(self._page_scores(qs), self.n_open()) if self.npg
                   else torch.empty(self.Hkv, 0, dtype=torch.long, device=q.device))
        self.last_sel = sel
        win = torch.arange(w0, self.n, device=q.device)
        out = []
        for h in range(self.Hkv):
            if self._host is None:
                tok = torch.cat([(sel[h][:, None] * PAGE + torch.arange(PAGE, device=q.device)[None]).reshape(-1), win])
                Kh, Vh = self.k[h, tok].float(), self.v[h, tok].float()
            else:
                Kh, Vh = self._host.reference_rows(h, sel[h], w0, self.n)
            out.append(torch.softmax(qs[h] @ Kh.T, -1) @ Vh)
        return self._restore_heads(torch.cat(out))

    def _partials(self, nb, group=G):
        e = lambda *s: torch.empty(*s, device=self.dev, dtype=torch.float32)
        return e(nb, self.Hkv, group), e(nb, self.Hkv, group), e(nb, self.Hkv, group, self.D)

    def _uses_score_kernel(self, group):
        return (group == G and self.heads == "max" and self.summary_bits == 16 and
                self.rk == (8 if self.score_kind == "final" else 2) and not self.stable_pages)

    def _read_pass(self, ext, qs, start, n, pages, block, partials, payload=None):
        k, v = (self.k, self.v) if payload is None else payload
        if self.query_tile == 4 and not self.coalesced_keys:
            ext.pass_(qs, k, v, start, n, pages, block, *partials)
        else:
            ext.pass_tiled(qs, k, v, start, n, pages, block, *partials, self.query_tile, self.coalesced_keys)

    def attend_kernel(self, q):
        from .ext import ext
        qs = self._q(q)
        if not qs.is_cuda or self.D not in CUDA_HEAD_DIMS:
            raise ValueError(f"CUDA extension requires CUDA tensors with head_dim in {CUDA_HEAD_DIMS}")
        group = qs.size(1)
        with torch.cuda.device(q.device):
            e = ext(self.D)
        everything = self._reads_all()
        m = 0 if everything else self.n_open()
        if m:
            if not self._uses_score_kernel(group):
                self.scores[:, :self.npg] = self._page_scores(qs)
            elif self.score_kind == "final":
                e.score_final(qs, self.mu, self.U, self.lamres, self.npg, self.sig, self.scores, None)
            else:
                e.score(qs, qs, self.mu, self.U, self.lamres, self.mx, self.mn, self.npg, int(self.cov), int(self.bound),
                        self.sig, self.scores, None)
            # Conservative fallback when the one-block histogram exceeds 48 KiB.
            if self.stable_pages or self.npg * 4 + 2048 > 48 * 1024:
                self.sel[:, :m].copy_(self._select(self.scores[:, :self.npg], m))
            else:
                e.select(self.scores, self.npg, m, self.sel, None, 0.0, None)
        n1 = m * PAGE
        tpb1 = tokens_per_block(max(n1, 1), self.Hkv)
        nb1 = -(-n1 // tpb1)
        p1 = self._partials(max(nb1, 1), group)
        if nb1:
            if self._host is None:
                self._read_pass(e, qs, 0, n1, self.sel, tpb1, p1)
            else:
                self._host.attention(self, e, qs, m, tpb1, p1)
        w0 = 0 if everything else self.npg * PAGE
        nw = self.n - w0
        nb2 = -(-nw // 64)
        p2 = self._partials(max(nb2, 1), group)
        if nb2:
            if self._host is None:
                self._read_pass(e, qs, w0, nw, None, 64, p2)
            else:
                self._read_pass(e, qs, w0 - self._host.start, nw, None, 64, p2,
                                (self._host.tail_k, self._host.tail_v))
        out = torch.empty(self.Hkv * group, self.D, device=self.dev, dtype=torch.float32)
        e.combine(*p1, nb1, *p2, nb2, None, out)
        return self._restore_heads(out)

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
