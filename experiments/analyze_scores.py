"""Why the page scores work or fail: measure each score against the true page log-mass on real queries and keys.

For a page p of n keys and a scaled query q, the true page log-mass and its cumulant expansion are
    L_p = log sum_{k in p} exp(q.k) - log n = q.mu + 1/2 q^T S_p q + sum_{j>=3} kappa_j(q.k) / j!
(S_p the page covariance, kappa_j the cumulants of the scalar q.k over the page's keys). Scores compared:
    mean   q.mu                                  (first cumulant)
    diag   q.mu + 1/2 sum_d q_d^2 S_dd           (EntmaxKV-style diagonal second cumulant)
    lr     q.mu + 1/2 q^T (U L U^T + res (I - UU^T)) q   (rank-2 + isotropic second cumulant: Glance with sig = 1)
    glance q.mu + 1/4 (same)                     (deployed shrinkage sig = 0.5)
    full   q.mu + 1/2 q^T S_p q                  (exact second cumulant)
    quest  sum_d max(q_d mx_d, q_d mn_d)         (upper bound on max_k q.k)
Per (layer, KV head, query head, query position) we record, over the selectable pages:
    recall    softmax mass of the top-10% pages by the score / mass of all selectable pages
    nrecall   the same for the attention mass on the asked needle's tokens (NIAH only)
    the 2nd-cumulant approximation errors (diag, lr vs the exact q^T S q) and the higher-cumulant remainder
    L_p - full_p, and the one-token dominance lse_p - max_p (0 = one key carries the page).
Layouts: contiguous pages and balanced k-means pages in the query metric E[qq^T]^1/2 (as eval_dense's clustered).

    python experiments/analyze_scores.py --model Qwen/Qwen3-0.6B --L 8192 --out results/analysis/qwen3-0.6b.jsonl"""
import argparse, json, math, os, random, sys

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sparsepage.summaries import PAGE, summarize, top_dirs
from sparsepage.clustered import balanced_kmeans, balanced_kmeans_batched
from sparsepage.qwen import prose_text, resolve_model
RK = int(os.environ.get("GLANCE_RK", "2"))                       # the analysis was run on rank 2

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--nkeys", type=int, default=4)
ap.add_argument("--nq", type=int, default=8, help="query positions analysed: the last nq (answer digits and the colon)")
ap.add_argument("--rho", type=float, default=0.10)
ap.add_argument("--km", default="fast", help="fast: batched iters=0 rounds=1; full: per-head balanced_kmeans (eval_dense default)")
args = ap.parse_args()
dev = "cuda"
FULL, STATE, ROWS, BLK = set(), {}, [], {}
WIN = PAGE


def scores(qh, kp, n_pages, QM=None):
    """qh (G, e, D) scaled queries; kp (P*PAGE, D) keys in page order. Returns dict name -> (G, e, P) and L (G, e, P),
    plus per-page stats."""
    D = kp.shape[-1]
    x = kp.view(n_pages, PAGE, D)
    s = summarize(kp[:, None], rk=RK, bounds=True, gs=False)                                       # (1, P, ...)
    mu, U, lr, mx, mn = s["mu"][0], s["U"][0], s["lamres"][0], s["mx"][0], s["mn"][0]
    xc = x - mu[:, None]
    S = xc.transpose(1, 2) @ xc / PAGE                               # (P, D, D) exact covariance
    lg = torch.einsum("ged,pnd->gepn", qh, x)                        # (G, e, P, PAGE)
    L = torch.logsumexp(lg, -1) - math.log(PAGE)
    mxl = lg.amax(-1) - math.log(PAGE)
    m1 = qh @ mu.T
    qSq = torch.einsum("ged,pdf,gef->gep", qh, S, qh)
    qdiag = (qh * qh) @ torch.diagonal(S, dim1=1, dim2=2).T
    z = torch.einsum("ged,prd->gepr", qh, U)
    qn2 = (qh * qh).sum(-1)[..., None]
    qlr = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
    ub = qh.clamp_min(0) @ mx.T + qh.clamp_max(0) @ mn.T
    sc = dict(mean=m1, diag=m1 + qdiag / 2, lr=m1 + qlr / 2, glance=m1 + qlr / 4, full=m1 + qSq / 2, quest=ub,
              oracle=L)
    # tail-aware sigma: sig(z) from the measured law (THEORY.md), z of the page's top key; true max (oracle z) or the
    # Quest upper bound on it (stored mx/mn), with the rank-2+iso or the exact quadratic form
    zt_ = torch.tensor([0., 1.25, 1.75, 2.25, 2.75, 3.5, 5., 7., 9., 20.], device=kp.device)
    sg_ = torch.tensor([0.3, 0.45, 0.68, 0.83, 0.99, 1.26, 1.95, 3.5, 6., 6.], device=kp.device)
    def sigz(z):
        z = z.clamp(0, 19.99)
        i = torch.bucketize(z, zt_).clamp(1, len(zt_) - 1)
        a, b = zt_[i - 1], zt_[i]
        return sg_[i - 1] + (sg_[i] - sg_[i - 1]) * (z - a) / (b - a)
    zo = (mxl + math.log(PAGE) - m1) / qSq.clamp_min(1e-6).sqrt()
    zl = (mxl + math.log(PAGE) - m1) / qlr.clamp_min(1e-6).sqrt()
    zq = (ub - m1) / qlr.clamp_min(1e-6).sqrt()
    sc["fullz"] = m1 + sigz(zo) * qSq / 2
    sc["lrz"] = m1 + sigz(zl) * qlr / 2
    sc["lrzq"] = m1 + sigz(zq) * qlr / 2
    sc["pmax"] = mxl                                                # control: the true page max alone (- log n)
    sc["mixz"] = torch.maximum(m1 + qlr / 4, mxl)                    # control: Glance floored by the true max
    # finite-sample (random-energy-model) log-mean-exp of n Gaussian logits of variance v: v/2 below the freezing point
    # v = 2 ln n, sqrt(2 v ln n) - ln n above it (the max takes over). sigma = 1, no tuning; THEORY.md 12
    ln_n = math.log(PAGE)
    rem = lambda v: torch.where(v <= 2 * ln_n, v / 2, (2 * v.clamp_min(0) * ln_n).sqrt() - ln_n)
    sc["rem"] = m1 + rem(qlr)
    sc["remS"] = m1 + rem(qSq)
    # covariance rank sweep (sigma = 1): rank-r + isotropic rest, r = 1, 2, 4, 8 (THEORY.md 12)
    for r_ in (1, 2, 4, 8):
        Ur, lamr, trr = top_dirs(xc, rk=r_, gs=False)                          # (P, D, r), (P, r), (P,)
        resr = ((trr - lamr.sum(-1)) / (D - r_)).clamp_min(0)
        zr = torch.einsum("ged,pdr->gepr", qh, Ur)
        qr = (lamr[None, None] * zr * zr).sum(-1) + resr[None, None] * (qn2 - (zr * zr).sum(-1))
        sc[f"r{r_}"] = m1 + qr / 2
    if QM is not None:   # rank-2 + iso summaries of the keys in the query metric: x = k M^1/2, q' = q M^-1/2 (q'.x = q.k)
        w_, U_ = torch.linalg.eigh(QM.cpu().double())
        w_ = w_.clamp_min(w_.max() * 1e-6)
        Mh = (U_ @ torch.diag(w_) @ U_.T).float().to(kp.device)        # QM is already M^1/2
        Mih = (U_ @ torch.diag(1 / w_) @ U_.T).float().to(kp.device)
        sM = summarize((kp @ Mh)[:, None], rk=RK, bounds=True, gs=False)
        UM, lrM = sM["U"][0], sM["lamres"][0]
        qq = qh @ Mih
        zM = torch.einsum("ged,prd->gepr", qq, UM)
        qn2M = (qq * qq).sum(-1)[..., None]
        qlrM = (lrM[None, None, :, :RK] * zM * zM).sum(-1) + lrM[None, None, :, RK] * (qn2M - (zM * zM).sum(-1))
        sc["glanceM"] = m1 + qlrM / 4
        sc["lrM"] = m1 + qlrM / 2
        # bulk + one outlier key (the key farthest from the page mean in the query metric): two-component log-mass
        dev_ = ((x - mu[:, None]) @ Mh).norm(dim=-1)                     # (P, PAGE)
        ko = x.gather(1, dev_.argmax(1)[:, None, None].expand(-1, 1, D))[:, 0]   # (P, D)
        xo = qh @ ko.T
        n_ = float(PAGE)
        sc["glanceO"] = torch.logaddexp(sc["glance"] + math.log((n_ - 1) / n_), xo - math.log(n_))
    st = dict(qSq=qSq, qdiag=qdiag, qlr=qlr, dom=L - mxl, rem=L - (m1 + qSq / 2))
    if QM is not None:
        st["qlrM"] = qlrM
    return sc, L, st


def analyse(layer, h, q, k, v, perm, needle_tok, G, layout, QM=None):
    """q (G, e, D) scaled, k (T, D). perm: token order of the page region (pages of PAGE). Records one row."""
    T, D = k.shape
    E = q.shape[1]
    P0 = T - E
    npg = (P0 - WIN) // PAGE                                         # selectable pages: 1..npg-1 (page 0 = sinks, open)
    kp = k[perm[: npg * PAGE]]
    sc, L, st = scores(q, kp, npg, QM)
    sel = slice(1, npg)
    w = torch.softmax(L[..., sel] + math.log(PAGE), -1)              # mass of each selectable page (within them)
    m = max(1, math.ceil(args.rho * (npg - 1)))
    row = dict(layer=layer, head=h, layout=layout, npg=npg)
    tok_page = torch.empty(T, dtype=torch.long, device=dev).fill_(-1)
    tok_page[perm[: npg * PAGE]] = torch.arange(npg * PAGE, device=dev) // PAGE
    # needle mass per page: attention mass on the asked needle's tokens, by page
    nmass = None
    if needle_tok is not None:
        lt = torch.einsum("ged,td->get", q, k[:P0])                  # (G, e, P0)
        pt = torch.softmax(lt, -1)
        nm = torch.zeros(q.shape[0], E, npg, device=dev)
        ids = needle_tok[tok_page[needle_tok] >= 0]
        nm.index_add_(2, tok_page[ids], pt[..., ids])
        nmass = nm[..., sel]                                         # (G, e, P-1)
        row["needle_mass"] = float(nmass.sum(-1).mean())             # how much this head looks at the needle
    # effective sigma per page, sig_eff = 2 (L - q.mu) / q^T S q, binned by log2 of the quadratic term and by how far the page's
    # top key stands out, z = (max q.k - q.mu) / sqrt(q^T S q). Cells: [n pages, sum K, sum v, n true-top-10% pages]
    v_ = st["qSq"][..., sel].clamp_min(1e-6)
    K_ = (L - sc["mean"])[..., sel]
    z_ = (L - st["dom"] + math.log(PAGE) - sc["mean"])[..., sel] / v_.sqrt()
    vb = torch.bucketize(v_.log2(), torch.arange(-3., 8., device=dev))            # 12 bins: <-3, [-3,-2) ... >= 7
    zb = torch.bucketize(z_, torch.tensor([1.5, 2., 2.5, 3., 4., 6., 8.], device=dev))   # 8 bins
    cell = (vb * 8 + zb).flatten()
    tt = torch.zeros_like(v_).scatter_(-1, L[..., sel].topk(m, -1).indices, 1.).flatten()
    g_ = torch.zeros(96, 4, device=dev)
    g_[:, 0].index_add_(0, cell, torch.ones_like(tt))
    g_[:, 1].index_add_(0, cell, K_.flatten())
    g_[:, 2].index_add_(0, cell, v_.flatten())
    g_[:, 3].index_add_(0, cell, tt)
    row["sgrid"] = g_.tolist()
    for name, s_ in sc.items():
        top = s_[..., sel].topk(m, -1).indices
        row[f"rec_{name}"] = float(w.gather(-1, top).sum(-1).mean())
        if nmass is not None:
            row[f"nrec_{name}"] = float(nmass.gather(-1, top).sum(-1).mean())
    # what the kernel does: one page set per KV head (max of the score over the GQA group), attention over the selected
    # pages + page 0 + the window of the prefix; relative output error vs full attention over the prefix, per query head
    lt = torch.einsum("ged,td->get", q, k[:P0])                      # (G, e, P0)
    vv = v[:P0]
    of = torch.softmax(lt, -1) @ vv
    tp = tok_page[:P0]
    # lone-peak test (THEORY.md): score error and selection rate by the number of peak keys (a_t > 1%) in the page
    pk = (torch.softmax(lt, -1) > 0.01).float()                      # (G, e, P0)
    okt = (tp >= 0).nonzero().squeeze(1)
    npk = torch.zeros(q.shape[0], E, npg, device=dev).index_add_(2, tp[okt], pk[..., okt])[..., sel]   # (G, e, P-1)
    gl = sc["glance"][..., sel]
    topg = torch.zeros_like(gl, dtype=torch.bool).scatter_(-1, gl.topk(m, -1).indices, True)
    topo = torch.zeros_like(gl, dtype=torch.bool).scatter_(-1, L[..., sel].topk(m, -1).indices, True)
    glM = sc["glanceM"][..., sel]
    topgM = torch.zeros_like(glM, dtype=torch.bool).scatter_(-1, glM.topk(m, -1).indices, True)
    glO = sc["glanceO"][..., sel]
    topgO = torch.zeros_like(glO, dtype=torch.bool).scatter_(-1, glO.topk(m, -1).indices, True)
    bins = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 10 ** 6)]
    hist = []
    for lo, hi in bins:
        b_ = (npk >= lo) & (npk <= hi)
        c_ = int(b_.sum())
        if c_ == 0:
            hist.append([0] + [float("nan")] * 10)
            continue
        f = lambda t: float(t[b_].mean())
        hist.append([c_, f(L[..., sel] - gl), f(L[..., sel] - sc["mean"][..., sel]), f(st["qlr"][..., sel] / 4),
                     f(st["qSq"][..., sel] / 2), f(topg.float()), f(topo.float()), f(st["qlrM"][..., sel] / 4), f(topgM.float()), f(topgO.float()), f(L[..., sel] - sc["glanceO"][..., sel])])
    row["peakhist"] = hist                                           # per bin: n, L-glance, L-q.mu, glance quad, exact quad/2, sel rate, oracle sel rate
    for name, s_ in sc.items():
        gs = s_.amax(0)[..., sel]                                    # (e, P-1)
        top = gs.topk(m, -1).indices + 1
        pm_ = torch.zeros(E, npg, dtype=torch.bool, device=dev).scatter_(1, top, True)
        pm_[:, 0] = True
        keep = torch.where(tp[None] >= 0, pm_.gather(1, tp.clamp_min(0)[None].expand(E, -1)), True)   # window kept
        os_ = torch.softmax(lt.masked_fill(~keep[None], -math.inf), -1) @ vv
        re_ = ((os_ - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-9))
        row[f"oerr_{name}"] = float(re_.mean())
        row[f"oerr90_{name}"] = float(re_.flatten().quantile(0.9))
        row[f"oerrmax_{name}"] = float(re_.max())
        t1 = (L[..., sel]).amax(0).argmax(-1, keepdim=True) + 1          # the group's top page by true mass
        row[f"miss1_{name}"] = float((~pm_.gather(1, t1)).float().mean())
        if name in ("mean", "glance", "oracle", "quest", "full"):
            BLK.setdefault((layout, name), []).append((os_, of, keep))
        row[f"pklost_{name}"] = float((torch.softmax(lt, -1) * (torch.softmax(lt, -1) > 0.01)).masked_fill(keep[None], 0).sum(-1).mean())
        row[f"lost_{name}"] = float(torch.softmax(lt, -1).masked_fill(keep[None], 0).sum(-1).mean())   # mass dropped
    # second-cumulant approximation errors, relative to the exact quadratic form, weighted by page mass
    for name in ("qdiag", "qlr"):
        d_ = (st[name] - st["qSq"])[..., sel]
        row[f"err_{name}"] = float((d_.abs() * w).sum(-1).mean())
        row[f"cerr_{name}"] = float(d_.std(-1).mean())                 # error spread across pages: what ranking sees
        a_, b_ = st[name][..., sel], st["qSq"][..., sel]               # rank agreement with the exact quadratic form
        ra, rb = a_.argsort(-1).argsort(-1).float(), b_.argsort(-1).argsort(-1).float()
        ra, rb = ra - ra.mean(-1, keepdim=True), rb - rb.mean(-1, keepdim=True)
        row[f"rho_{name}"] = float(((ra * rb).sum(-1) / (ra.norm(dim=-1) * rb.norm(dim=-1)).clamp_min(1e-9)).mean())
    # best sig for L - m1 ~ sig/2 * quad (least squares across pages, mass-weighted), exact and rank-2 + iso forms
    y = (L - sc["mean"])[..., sel]
    for name in ("qSq", "qlr"):
        x_ = st[name][..., sel] / 2
        row[f"sig_{name}"] = float(((w * x_ * y).sum(-1) / (w * x_ * x_).sum(-1).clamp_min(1e-9)).mean())
    row["qSq"] = float((st["qSq"][..., sel] * w).sum(-1).mean())       # size of the 2nd-cumulant term (mass-weighted)
    row["qSq_sd"] = float(st["qSq"][..., sel].std(-1).mean())          # its spread across pages (what ranking sees)
    row["m1_sd"] = float(sc["mean"][..., sel].std(-1).mean())
    row["rem"] = float((st["rem"][..., sel] * w).sum(-1).mean())       # higher-cumulant remainder (mass-weighted)
    row["rem_abs"] = float((st["rem"][..., sel].abs() * w).sum(-1).mean())
    row["dom"] = float((st["dom"][..., sel] * w).sum(-1).mean())
    tk = L[..., sel].topk(m, -1).indices                              # the true top-10% pages
    for key_ in ("rem", "dom", "qSq"):
        row[f"top_{key_}"] = float(st[key_][..., sel].gather(-1, tk).mean())
    row["top_gap_glance"] = float((L[..., sel] - sc["glance"][..., sel]).gather(-1, tk).mean()
                                  - (L[..., sel] - sc["glance"][..., sel]).mean())   # extra underestimate on top pages       # lse - max: 0 = one key dominates, log 128 = flat
    if nmass is not None:                                              # stats on the page that holds most needle mass
        pn = nmass.argmax(-1, keepdim=True)
        for key_, t_ in (("rem", st["rem"]), ("dom", st["dom"]), ("qSq", st["qSq"])):
            row[f"needle_{key_}"] = float(t_[..., sel].gather(-1, pn).mean())
    ROWS.append(row)


def layout_perm(k, qall, P0, D):
    """Contiguous and clustered token orders for one layer: k (T, Hkv, D), qall (T, Hq, D)."""
    T, Hkv, _ = k.shape
    npg = (P0 - WIN) // PAGE
    cont = torch.arange(T, device=dev)
    G = qall.shape[1] // Hkv
    Xs, QMs = [], []
    for h in range(Hkv):
        x = qall[:P0:4, h * G:(h + 1) * G].reshape(-1, D)
        w, U = torch.linalg.eigh((x.T @ x / len(x)).cpu())
        QM = (U @ torch.diag(w.clamp_min(0).sqrt()) @ U.T).to(dev)
        Xs.append(k[PAGE:npg * PAGE, h] @ QM)
        QMs.append(QM)
    if args.km == "full":
        lab = torch.stack([balanced_kmeans(x_, npg - 1, PAGE, seed=h) for h, x_ in enumerate(Xs)])
    else:
        lab = balanced_kmeans_batched(torch.stack(Xs), npg - 1, PAGE, iters=0, rounds=1)
    X = torch.stack(Xs)                                              # k-means objective tr(M S_p) per layout, per head
    def obj(l):                                                      # l (Hkv, N) page labels
        o = []
        for h in range(Hkv):
            c = torch.zeros(npg - 1, D, device=dev).index_add_(0, l[h], X[h]) / PAGE
            dpt = ((X[h] - c[l[h]]) ** 2).sum(-1)                      # per token
            pp = torch.zeros(npg - 1, device=dev).index_add_(0, l[h], dpt) / PAGE   # per page
            o.append(torch.cat([pp.mean()[None], pp.quantile(torch.tensor([.1, .25, .5, .75, .9], device=dev))]))
        return [float(v) for v in torch.stack(o).mean(0)]
    contig_lab = (torch.arange(X.shape[1], device=dev) // PAGE).repeat(Hkv, 1)
    if not STATE.get("obj_done"):
        STATE.setdefault("obj", []).append((obj(contig_lab), obj(lab), float((X - X.mean(1, keepdim=True)).pow(2).sum(-1).mean())))
    # per head: within-page spread in the query metric / total spread (1 = pages as mixed as random, 0 = pages are points)
    tot = (X - X.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)
    def within(l):
        r_ = []
        for h in range(Hkv):
            c = torch.zeros(npg - 1, D, device=dev).index_add_(0, l[h], X[h]) / PAGE
            r_.append(((X[h] - c[l[h]]) ** 2).sum(-1).mean())
        return torch.stack(r_)
    STATE["loc"] = ((within(contig_lab) / tot).tolist(), (within(lab) / tot).tolist())
    perms = []
    for h in range(Hkv):
        p = cont.clone()
        p[PAGE:npg * PAGE] = torch.argsort(lab[h], stable=True) + PAGE
        perms.append(p)
    return cont, perms, QMs


def kstats(layer, k, qall, P0, scale, perms):
    """Key / query / attention statistics per KV head (one 'kstat' row each), to line up against the clustering gain."""
    T, Hkv, D = k.shape
    G, E = qall.shape[1] // Hkv, args.nq
    npg = (P0 - WIN) // PAGE
    pr = lambda A: float(torch.diagonal(A).sum() ** 2 / (A * A).sum())   # participation ratio (effective dimension)
    loc_c, loc_k = STATE["loc"]
    for h in range(Hkv):
        K = k[:P0, h]
        n = K.norm(dim=-1)
        med = n.median()
        Q = qall[:P0:4, h * G:(h + 1) * G].reshape(-1, D) * scale
        M = Q.T @ Q / len(Q)                                         # query second moment (scaled)
        e2 = (K * K).mean(0)
        ch = e2.sort(descending=True).values / e2.sum()
        Kc = K - K.mean(0)
        C = Kc.T @ Kc / len(K)
        w_, U_ = torch.linalg.eigh(M.cpu().double())
        Mh = (U_ @ torch.diag(w_.clamp_min(0).sqrt()) @ U_.T).float().to(dev)
        Cq = Mh @ C @ Mh                                             # key covariance in the query metric
        q = qall[-E:, h * G:(h + 1) * G].transpose(0, 1) * scale     # (G, E, D)
        lt = torch.einsum("ged,td->get", q, K)
        a = torch.softmax(lt, -1)
        # pages holding the top-16 keys, contiguous vs clustered (window tokens each count as their own page)
        tpc = torch.arange(P0, device=dev) // PAGE
        tpk = torch.empty(P0, dtype=torch.long, device=dev)
        tpk[perms[h][:P0]] = torch.arange(P0, device=dev) // PAGE
        win = torch.arange(P0, device=dev) >= npg * PAGE
        tpc[win] = tpk[win] = 10 ** 6 + torch.arange(int(win.sum()), device=dev)
        top = a.topk(16, -1).indices.flatten(0, 1)                   # (G*E, 16)
        nun = lambda tp: float(torch.stack([tp[r].unique().numel() * torch.ones(()) for r in top]).mean())
        far = 1 - a[..., :PAGE].sum(-1) - a[..., npg * PAGE:].sum(-1)
        ROWS.append(dict(
            kind="kstat", layer=layer, head=h,
            kn_cv=float(n.std() / n.mean()), kn_rng=float((n.max() / med).log()), kn_p99=float(n.quantile(.99) / med),
            kn_sink=float(n[0] / med), kn_min=float(n.min() / med),
            ch_top2=float(ch[:2].sum()), ch_top8=float(ch[:8].sum()),
            kmean=float(K.mean(0).pow(2).sum() / (K * K).sum(-1).mean()),
            k_pr=pr(C), q_pr=pr(M), kq_pr=pr(Cq), lvar=float(torch.trace(M @ C)),
            qn_cv=float(Q.norm(dim=-1).std() / Q.norm(dim=-1).mean()),
            logit_sd=float(lt.std(-1).mean()), logit_top=float((lt.amax(-1) - lt.median(-1).values).mean()),
            sink=float(a[..., :4].sum(-1).mean()), far=float(far.mean()),
            npeak=float((a > 0.01).float().sum(-1).mean()), ent=float(-(a * a.clamp_min(1e-30).log()).sum(-1).mean()),
            pg_contig=nun(tpc), pg_cluster=nun(tpk), loc_contig=loc_c[h], loc_cluster=loc_k[h],
            pair=[float(v) for v in (torch.diagonal(M)[: D // 2] + torch.diagonal(M)[D // 2:]) / torch.trace(M)]))


def hook(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    out = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                 is_causal=is_causal, **kw)
    i = getattr(module, "layer_idx", None)
    if i not in FULL or query.shape[2] < 1024:
        return out
    scale = float(scaling if scaling is not None else query.shape[-1] ** -0.5)
    E = args.nq
    qall = query[0].float().transpose(0, 1)                          # (T, Hq, D)
    k = key[0].float().transpose(0, 1).contiguous()                 # (T, Hkv, D)
    T, Hkv, D = k.shape
    G = qall.shape[1] // Hkv
    cont, perms, QMs = layout_perm(k, qall, T - E, D)
    kstats(i, k, qall, T - E, scale, perms)
    for h in range(Hkv):
        q = qall[-E:, h * G:(h + 1) * G].transpose(0, 1) * scale     # (G, E, D)
        for lay, pm in (("contig", cont), ("cluster", perms[h])):
            analyse(i, h, q, k[:, h], value[0, h].float(), pm, STATE.get("needle"), G, lay, QMs[h])
    # block level: the heads combined through o_proj, and how much the heads' kept token sets overlap
    Wo = module.o_proj.weight.float()
    for (lay, name), lst in BLK.items():
        os_ = torch.cat([a for a, _, _ in lst], 0)                   # (Hq, E, D) in head order
        of = torch.cat([b for _, b, _ in lst], 0)
        keep = torch.stack([c for _, _, c in lst])                   # (Hkv, E, P0)
        ys, yf = os_.transpose(0, 1).reshape(E, -1) @ Wo.T, of.transpose(0, 1).reshape(E, -1) @ Wo.T
        blk = float(((ys - yf).norm(dim=-1) / yf.norm(dim=-1).clamp_min(1e-9)).mean())
        ph = float(((os_ - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-9)).mean())
        kf = keep.float()
        cov = float(kf.amax(0).mean())                               # tokens kept by >= 1 KV head
        inter = torch.einsum("aet,bet->abe", kf, kf)
        uni = kf.sum(-1)[:, None] + kf.sum(-1)[None] - inter
        jac = inter / uni.clamp_min(1)
        off = ~torch.eye(Hkv, dtype=torch.bool, device=dev)
        ROWS.append(dict(kind="block", layer=i, layout=lay, name=name, blk=blk, perhead=ph, cov=cov,
                         jac=float(jac[off].mean())))
    BLK.clear()
    return out


AttentionInterface.register("an", hook)
AttentionMaskInterface.register("an", sdpa_mask)

WORDS = ("amber anchor apple arrow aspen badger banjo basil beacon birch bison blossom cactus canyon cedar cobalt comet "
         "copper coral cricket crystal dahlia delta desert dragon ember falcon fern fjord garnet glacier granite harbor").split()


def trial(tok, hay, L, depth, rng):
    keys = rng.sample(WORDS, args.nkeys)
    nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
    nd = [tok(f" One of the special magic numbers for {k} is: {n}. ", add_special_tokens=False)["input_ids"]
          for k, n in zip(keys, nums)]
    q = tok(f"\nWhat is the special magic number for {keys[0]} mentioned in the provided text? "
            f"The special magic number for {keys[0]} mentioned in the provided text is", add_special_tokens=False)["input_ids"]
    a = tok(" " + nums[0], add_special_tokens=False)["input_ids"]
    nh = L - len(q) - len(a) - sum(map(len, nd))
    s0 = rng.randrange(0, len(hay) - nh)
    body = hay[s0:s0 + nh]
    at = {int(depth * nh): ("asked", nd[0])}
    for x in nd[1:]:
        at[rng.randrange(0, nh)] = ("other", x)
    ids, last, npos = [], 0, None
    for p_ in sorted(at):
        ids += body[last:p_]
        if at[p_][0] == "asked":
            npos = list(range(len(ids), len(ids) + len(at[p_][1])))
        ids += at[p_][1]
        last = p_
    ids += body[last:] + q + a
    return ids, npos


def main():
    path = resolve_model(args.model)
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", cfg)
    model = getattr(transformers, cfg.architectures[0]).from_pretrained(path, dtype=torch.bfloat16,
                                                                          attn_implementation="an", device_map=dev).eval()
    tok = AutoTokenizer.from_pretrained(path)
    types = list(getattr(tcfg, "layer_types", None) or ["full_attention"] * tcfg.num_hidden_layers)
    FULL.update(i for i, x in enumerate(types) if x == "full_attention")
    hay = tok(prose_text()[: 6 * args.L * (args.trials + 2)], add_special_tokens=False)["input_ids"]
    rng = random.Random(1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for t in range(args.trials):
        d = [0.1, 0.3, 0.5, 0.7, 0.9][t % 5]
        ids, npos = trial(tok, hay, args.L, d, rng)
        STATE["needle"] = torch.tensor(npos, device=dev)
        ROWS.clear()
        with torch.no_grad():
            model(input_ids=torch.tensor(ids, device=dev)[None, :-1], logits_to_keep=1, use_cache=False)
        with open(args.out, "a") as f:
            for oc, ok_, ot in STATE.pop("obj", []):
                f.write(json.dumps(dict(kind="obj", contig=oc, cluster=ok_, total=ot, trial=t)) + "\n")
            for r in ROWS:
                f.write(json.dumps(dict(r, trial=t, depth=d, model=args.model)) + "\n")
        print(f"trial {t} depth {d}: {len(ROWS)} rows", flush=True)
        torch.cuda.empty_cache()
    print("ANALYSIS_DONE")


if __name__ == "__main__":
    main()
