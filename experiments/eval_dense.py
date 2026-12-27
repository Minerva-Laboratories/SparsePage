"""End-to-end perplexity of SparsePage (and Quest / ablations / clustered pages) inside EVERY full-attention layer of any
Hugging Face decoder whose attention goes through transformers' AttentionInterface (dense models: Llama, Qwen3, Mistral...).

Protocol (decode-equivalent, one forward pass per (document, scheme)): the first L - N tokens are the prefill; each of the
last N query positions t attends, in every full-attention layer, exactly as a decode step with t + 1 cached tokens would:
pages = 128-token pages older than the exact window (npg = (t + 1 - 128) // 128, the window is [npg*128, t]), page 0
(sinks) always opened, the top m = ceil(rho * npg) pages per KV head (shared by its GQA group, max over the group's query
heads) read exactly, the rest dropped. Keys/values of the scored positions themselves come from the layers below, which
already attended sparsely. Summaries and scores are those of src/sparsepage/summaries.py (any GQA group size).
Clustered pages: the prefill's pages 1 .. Pp-1 are regrouped per KV head into balanced 128-token clusters in the query
metric E[q q^T]^(1/2) of the prefill's queries (src/sparsepage/clustered.py); later pages stay contiguous.

Schemes: exact, check (rho = 1 through the masked path; must equal exact), sparsepage2/5/10/20, sparsepage10-est (no bound),
sparsepage10-mean, quest5/10/20 (bound alone), clustered2/5/10/20; reviewer baselines at 10% (see CFG): oracle page max,
oracle page log-mass, diagonal second cumulant, EntmaxKV-style diagonal Gaussian page max.
--task niah: RULER-style multikey needle retrieval (greedy exact match of the answer through the cache, one forward).
Texts: prose (WikiText-2) and code (transformers sources), the same windows as experiments/eval_ppl.py.
    python experiments/eval_dense.py --model <id or dir> [--lens 16384,32768 --ndoc 6 --n 256 --schemes ...] --out f.jsonl"""
import argparse, json, math, os, sys, time

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sparsepage.summaries import PAGE, summarize
from sparsepage.clustered import balanced_kmeans, balanced_kmeans_batched
from sparsepage.qwen import code_text, doc_windows, prose_text, resolve_model
# the paper's tables: rank 2 / sigma 0.5 unless GLANCE_RK or a scheme says otherwise; max over the GQA group
RK, SIG = int(os.environ.get("GLANCE_RK", "2")), 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--lens", default="16384,32768")
ap.add_argument("--ndoc", type=int, default=6)
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--srcs", default="prose,code")
ap.add_argument("--schemes", default="exact,check,sparsepage5,sparsepage10,sparsepage20,sparsepage10-est,sparsepage10-mean,"
                                     "quest5,quest10,quest20,clustered10,clustered20")
ap.add_argument("--qchunk", type=int, default=128)
ap.add_argument("--task", default="ppl", choices=["ppl", "niah"])
ap.add_argument("--nkeys", type=int, default=4, help="niah: needles per context (one is asked; the others are distractors)")
ap.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9")
ap.add_argument("--variants", default="", help="niah: nuisance variants of each trial for the model's own noise floor, e.g. "
                "'s-48,s+48,h1,h2' (asked needle shifted by -48/+48 tokens; same needles in another haystack window). Rows "
                "get scheme '<scheme>~<variant>'; the base trials (and their random stream) are unchanged.")
args = ap.parse_args()
dev = os.environ.get("DENSE_DEVICE", "cuda")
WIN = PAGE
CFG = {"check": (1.0, "full", False), "sparsepage5": (.05, "full", False), "sparsepage10": (.10, "full", False),
       "sparsepage20": (.20, "full", False), "sparsepage10-est": (.10, "est", False), "sparsepage10-mean": (.10, "mean", False),
       "quest5": (.05, "quest", False), "quest10": (.10, "quest", False), "quest20": (.20, "quest", False),
       "clustered10": (.10, "full", True), "clustered20": (.20, "full", True),
       "clustered5": (.05, "full", True), "clustered2": (.02, "full", True), "sparsepage2": (.02, "full", False),
       # reviewer baselines at 10%: exact page max (oracle, CVSA-style), exact page log-mass (oracle upper bound for any
       # mass score), diagonal second cumulant (our estimate with a diagonal covariance), EntmaxKV-style diagonal Gaussian
       # page-max estimate mu + z sigma (z = Phi^-1(1 - 1/(PAGE+1)) = 2.42, softmax-adapted)
       "oracle-max10": (.10, "omax", False), "oracle-mass10": (.10, "omass", False), "diag10": (.10, "diag", False),
       "gaussmax10": (.10, "gmax", False), "clustered-oracle-mass10": (.10, "omass", True),
       # error oracle (THEORY.md 10): greedy page set minimising the true output error sum_g |o_S - o|^2 (true masses and
       # attention-weighted page values), against oracle-mass, which minimises the dropped mass only
       "oracle-err10": (.10, "oerr", False), "clustered-oracle-err10": (.10, "oerr", True),
       # value-weighted (weighted-MSE) page scores, THEORY.md 13: dropping page p adds A_p (o_S - mu^v_p(q)) to the error, so
       # rank by log A_p + log |mu^v_p(q) - o| instead of log A_p. owm: true masses, attention-weighted page values and output
       # (oracle of the diagonal model); vw: Glance's estimate, plain page value means, output estimated from the exact
       # window + page 0 and the estimated pages
       "owm10": (.10, "owm", False), "clustered-owm10": (.10, "owm", True),
       "vw10": (.10, "vw", False), "clustered-vw10": (.10, "vw", True),
       # low-rank weighted-MSE error model (THEORY.md 13): |e|^2 ~ |sum_D A_p c_p|^2 + sum_D A_p^2 |d_p - B c_p|^2, d_p = mu^v_p - o,
       # c_p = B^T d_p, B = top-r PCA of the head's page value means; greedy page selection. olr: true masses/values/output
       # (oracle of the model); vlr: Glance estimate, plain page value means, estimated output. r = 0 is the diagonal model.
       **{f"{c}{m}{r}-10": (.10, m, c == "clustered-", r) for c in ("", "clustered-") for m in ("olr", "vlr") for r in (0, 4, 16)},
       # vex: the exact error form (full value dimension, o_S not o) on Glance's estimates; greedy like oracle-err
       "vex10": (.10, "vex", False), "clustered-vex10": (.10, "vex", True),
       # predictive (not plug-in) error model, THEORY.md 14: E|e|^2 = |sum_D E[a_p](mu_p(q) - o)|^2 + sum_D Var[a_p] |mu_p(q) - o|^2
       # under Glance's page model (Gaussian keys, values linear in keys): E[a] = n e^(m + v/2), Var[a] = n e^(2m + v)(e^v - 1),
       # tilted value mean mu_bar + sum_r w_r (q.U_r). Variants: no variance term (nov), no tilt (not).
       **{f"{c}pexp{x}10": (.10, "pexp", c == "clustered-", x) for c in ("", "clustered-") for x in ("", "-nov", "-not", "-vv", "-vvnot")},
       # Granite diagnostics: larger variance weight; half the pages by the Glance score, half by the Quest bound
       "sig1-10": (.10, "full", False, 1.0), "sig2-10": (.10, "full", False, 2.0), "clustered-sig1-10": (.10, "full", True, 1.0), "clustered-sig2-10": (.10, "full", True, 2.0), "union10": (.10, "union", False),
       "clustered-union10": (.10, "union", True),
       # layout ablation: diversity across heads without clustering, clustering without diversity
       "shift10": (.10, "full", "shift"), "shared10": (.10, "full", "shared"),
       # bulk + outlier-key score (THEORY.md: lone peaks); replaces the inert Quest bound's mx/mn
       "outlier10": (.10, "outl", False), "clustered-outlier10": (.10, "outl", True), "outlier20": (.20, "outl", False),
       "clustered-outlier20": (.20, "outl", True), "outlier5": (.05, "outl", False), "clustered-outlier5": (.05, "outl", True)}
# final score (THEORY.md 16, paper Sec. final): est only (no Quest cap), sigma 1, max over the GQA group; run with GLANCE_RK=8
CFG.update({f"{c}final{r}": (r / 100, "est", c == "clustered-", 1.0) for c in ("", "clustered-") for r in (2, 5, 10, 20)})
ZMAX = 2.42
STATE = {"scheme": "exact", "bits": []}
PROBE = None          # dict layer -> list of (6, n) tensors when probing (set by drift.py)
FULL = set()


def page_layout(k, q, P0, clustered):
    """k (T, Hkv, D), q (T, Hq, D) -> perm (Hkv, Tp) token order (pages = consecutive runs of PAGE), page of each token
    (Hkv, T) (-1 = not in a complete page), number of complete pages."""
    T, Hkv, D = k.shape
    npg_all = T // PAGE
    Tp = npg_all * PAGE
    perm = torch.arange(Tp, device=dev).repeat(Hkv, 1)
    Pp = max(0, (P0 - WIN) // PAGE)                                  # pages summarized at the end of the prefill
    if clustered == "shift" and Pp >= 3:                              # contiguous, page boundaries offset per head
        a, b = PAGE, Pp * PAGE
        for h in range(Hkv):
            perm[h, a:b] = torch.roll(torch.arange(a, b, device=dev), -(h * PAGE) // Hkv)
    elif clustered == "shared" and Pp >= 3:                           # one clustering for all KV heads of the layer
        G = q.shape[1] // Hkv
        a, b = PAGE, Pp * PAGE
        Xs = []
        for h in range(Hkv):
            x = q[:P0:4, h * G:(h + 1) * G].reshape(-1, D)
            w, U = torch.linalg.eigh((x.T @ x / len(x)).cpu())
            QM = (U @ torch.diag(w.clamp_min(0).sqrt()) @ U.T).to(dev)
            Xs.append(k[a:b, h] @ QM)
        lab = balanced_kmeans_batched(torch.cat(Xs, -1)[None], Pp - 1, PAGE, iters=0, rounds=1)[0]
        perm[:, a:b] = (torch.argsort(lab, stable=True) + a)[None]
    elif clustered is True and Pp >= 3:
        G = q.shape[1] // Hkv
        a, b = PAGE, Pp * PAGE
        it = os.environ.get("GLANCE_CLUSTER")                     # "iters,rounds": batched over heads; unset = per-head 8,4
        Xs = []
        for h in range(Hkv):
            x = q[:P0:4, h * G:(h + 1) * G].reshape(-1, D)
            w, U = torch.linalg.eigh((x.T @ x / len(x)).cpu())            # D x D: CPU avoids cusolver on a full GPU
            w, U = w.to(dev), U.to(dev)
            QM = U @ torch.diag(w.clamp_min(0).sqrt()) @ U.T
            Xs.append(k[a:b, h] @ QM)
            if not it:
                lab = balanced_kmeans(Xs[-1], Pp - 1, PAGE, seed=h)
                perm[h, a:b] = torch.argsort(lab, stable=True) + a
        if it:
            i_, r_ = map(int, it.split(","))
            lab = balanced_kmeans_batched(torch.stack(Xs), Pp - 1, PAGE, iters=i_, rounds=r_)
            perm[:, a:b] = torch.argsort(lab, dim=1, stable=True) + a
    page_of = torch.full((Hkv, T), -1, dtype=torch.long, device=dev)
    page_of.scatter_(1, perm, (torch.arange(Tp, device=dev) // PAGE).repeat(Hkv, 1))
    return perm, page_of, npg_all


def sparse_attention(name, q, k, v, scale, P0):
    """q (E, Hq, D), k, v (T, Hkv, D) fp32; the E queries are the last E positions. Returns (E, Hq, D), mean bits."""
    E, Hq, D = q.shape
    T, Hkv, _ = k.shape
    G = Hq // Hkv
    if name not in CFG and "em:" in name:                             # configurable selection model (PLAN_mechanism.md)
        pre, cfg_ = name.split("em:", 1)
        CFG[name] = (.10, "em", pre == "clustered-", dict(kv.split("=") for kv in cfg_.split(";")))
    rho, mode, clustered, *xs = CFG[name]
    sig = xs[0] if xs else SIG
    qall = STATE["qall"]
    perm, page_of, npg_all = page_layout(k, qall, P0, clustered)
    kp = torch.stack([k[perm[h], h] for h in range(Hkv)], 1)        # (Tp, Hkv, D) pages in storage order
    s = summarize(kp, rk=RK, bounds=True, gs=False)                                                 # (Hkv, P, ...)
    if mode == "outl":   # bulk + one outlier key per page: the key farthest from the page mean in the query metric
        Gq = Hq // Hkv
        kos = []
        for h in range(Hkv):
            xq = qall[:k.shape[0] - E:4, h * Gq:(h + 1) * Gq].reshape(-1, D)
            w_, U_ = torch.linalg.eigh((xq.T @ xq / len(xq)).cpu())
            Mh = (U_ @ torch.diag(w_.clamp_min(0).sqrt()) @ U_.T).to(dev)
            xk = kp[:, h].view(-1, PAGE, D)
            dv = ((xk - s["mu"][h][:, None]) @ Mh).norm(dim=-1)
            kos.append(xk.gather(1, dv.argmax(1)[:, None, None].expand(-1, 1, D))[:, 0])
        s["ko"] = torch.stack(kos)                                    # (Hkv, P, D)
    if mode in ("diag", "gmax"):
        s["var"] = kp.view(-1, PAGE, Hkv, D).var(1, unbiased=False).permute(1, 0, 2)    # (Hkv, P, D)
    t = torch.arange(T, device=dev)
    out = torch.empty_like(q)
    bits = []
    summ = 16 * D * (RK + 3) + 32 * (RK + 1) if mode != "quest" else 16 * D * 2
    if "final" in name:                                               # no cap: mu + RK directions, no per-channel max/min
        summ = 16 * D * (RK + 1) + 32 * (RK + 1)   # outl: mx/mn replaced by one key (fewer bits; counted as full here)
    for e0 in range(0, E, args.qchunk):
        e1 = min(E, e0 + args.qchunk)
        qpos = torch.arange(T - E + e0, T - E + e1, device=dev)
        n = qpos + 1
        npg = torch.clamp((n - WIN) // PAGE, min=0)                   # (e,)
        m = torch.minimum(npg, torch.clamp(torch.ceil(rho * npg).long(), min=1))
        live = t[None] <= qpos[:, None]
        win = (t[None] >= (npg * PAGE)[:, None]) & live               # exact window
        pidx = torch.arange(npg_all, device=dev)
        valid = pidx[None] < npg[:, None]                              # (e, P)
        for h in range(Hkv):
            qh = q[e0:e1, h * G:(h + 1) * G].transpose(0, 1) * scale   # (G, e, D) scaled
            mu, lr = s["mu"][h], s["lamres"][h]
            if mode == "quest":
                sc = qh.clamp_min(0) @ s["mx"][h].T + qh.clamp_max(0) @ s["mn"][h].T
            elif mode in ("omax", "omass"):
                lgp = (qh @ kp[:, h].T).view(G, e1 - e0, npg_all, PAGE)
                sc = lgp.amax(-1) if mode == "omax" else torch.logsumexp(lgp, -1)
            elif mode in ("diag", "gmax"):
                qv = (qh * qh) @ s["var"][h].T                            # (G, e, P) = sum_d q_d^2 var_d
                sc = qh @ mu.T + (SIG / 2 * qv if mode == "diag" else ZMAX * qv.clamp_min(0).sqrt())
            elif mode == "em":
                c_ = {"A": "e", "sig": "0.5", "mu": "m", "o": "e", "obj": "mass", "agg": "max", "var": "0", **xs[0]}
                sg_ = float(c_["sig"])
                vh_ = v[:, h]
                vpg = v[perm[h], h].view(npg_all, PAGE, -1)
                kpg = kp[:, h].view(npg_all, PAGE, -1)
                vbar = vpg.mean(1)
                Uh = s["U"][h]
                base = (win | (page_of[h] == 0)[None]) & live
                cand = valid.clone()
                cand[:, 0] = False
                lw = (qh @ k[:, h].T).masked_fill(~base[None], -math.inf)          # exact window + page 0 (always read)
                z = torch.einsum("ged,prd->gepr", qh, Uh)
                qn2 = (qh * qh).sum(-1)[..., None]
                vq = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                m_ = qh @ mu.T
                lgp = (qh @ kp[:, h].T).view(G, e1 - e0, npg_all, PAGE)             # true page logits (oracle inputs only)
                lAt = torch.logsumexp(lgp, -1)
                lAe = m_ + sg_ * vq / 2 + math.log(PAGE)
                lA = (lAt if c_["A"] == "t" else lAe).masked_fill(~cand[None], -math.inf)
                M_ = torch.maximum(lw.amax(-1), lA.amax(-1))[..., None]
                ew, Au = (lw - M_).exp(), (lA - M_).exp()                          # unnormalised
                if c_["mu"] == "t":
                    muh = torch.einsum("gepk,pkd->gepd", torch.softmax(lgp, -1), vpg)
                elif c_["mu"] == "tl":
                    proj = torch.einsum("pnd,prd->pnr", kpg - mu[:, None], Uh)
                    w_ = torch.einsum("pnv,pnr->prv", vpg - vbar[:, None], proj) / PAGE
                    muh = vbar[None, None] + torch.einsum("gepr,prv->gepv", z, w_)
                else:
                    muh = vbar[None, None].expand(G, e1 - e0, -1, -1)
                if c_["o"] == "t":
                    lf = (qh @ k[:, h].T).masked_fill(~live[None], -math.inf)
                    pu = (lf - lf.amax(-1, keepdim=True)).exp()
                    o_ = pu @ vh_ / pu.sum(-1, keepdim=True)
                else:
                    o_ = (ew @ vh_ + (Au[..., None] * muh).sum(2)) / (ew.sum(-1) + Au.sum(-1))[..., None]
                Zt = (ew.sum(-1) + Au.sum(-1))[..., None]
                Ea = Au / Zt                                                        # normalised page masses (G, e, P)
                d_ = muh - o_[:, :, None]
                dn = (d_ * d_).sum(-1)
                Vd = torch.zeros_like(Ea)                                           # diagonal uncertainty per page
                if c_["var"] in ("m", "mv"):
                    vc_ = vq.clamp(max=2 * math.log(PAGE))
                    lVa = 2 * m_ + vc_ + torch.log(torch.expm1(vc_).clamp_min(1e-12)) + math.log(PAGE)
                    Vd = Vd + ((lVa - 2 * M_).exp() / Zt ** 2) * dn
                if c_["var"] == "mv":
                    vc_ = vq.clamp(max=2 * math.log(PAGE))
                    tau = ((vpg - vbar[:, None]) ** 2).sum(-1).mean(1)
                    lVv = 2 * m_ + 2 * vc_ + math.log(PAGE) + torch.log(tau.clamp_min(1e-12))[None, None]
                    Vd = Vd + (lVv - 2 * M_).exp() / Zt ** 2
                Vd = Vd * cand[None]
                red = (lambda x: x.sum(0)) if c_["agg"] == "sum" else (lambda x: x.amax(0))
                ob = c_["obj"]
                if ob in ("mass", "diag"):
                    gain = Ea if ob == "mass" else Ea * Ea * dn + Vd                # what keeping page p removes
                    if ob == "mass" and c_["var"] != "0":
                        gain = gain + Vd.sqrt()
                    if ob == "mass" and c_.get("norm", "1") == "0":                 # unnormalised log mass (as Glance)
                        gain = lA
                    sc = red(gain).masked_fill(~cand, -math.inf)[None].expand(G, -1, -1).clone()
                else:
                    if ob == "ex":
                        cp, res = d_, torch.zeros_like(dn)
                    else:
                        rr = int(ob[2:])
                        vc0 = vbar[1:] - vbar[1:].mean(0)
                        B = torch.linalg.svd(vc0, full_matrices=False)[2][:rr].T
                        cp = d_ @ B
                        res = dn - (cp * cp).sum(-1)
                    Ead = Ea * cand[None]
                    Ec = (Ead[..., None] * cp).sum(2)
                    Rd = (Ead * Ead * res + Vd).sum(2)
                    chosen = ~cand
                    rk = torch.full((e1 - e0, npg_all), -math.inf, device=dev)
                    ii = torch.arange(e1 - e0, device=dev)
                    for st in range(int(m.max())):
                        newE = Ec[:, :, None] - Ead[..., None] * cp
                        obj = red((newE * newE).sum(-1) + Rd[:, :, None] - Ead * Ead * res - Vd).masked_fill(chosen, math.inf)
                        j = obj.argmin(-1)
                        act = (st < m) & torch.isfinite(obj.gather(1, j[:, None])[:, 0])
                        af = act.float()
                        Ec = Ec - (Ead[:, ii, j][..., None] * cp[:, ii, j]) * af[None, :, None]
                        Rd = Rd - (Ead[:, ii, j] ** 2 * res[:, ii, j] + Vd[:, ii, j]) * af[None]
                        chosen[ii[act], j[act]] = True
                        rk[ii[act], j[act]] = -float(st)
                    sc = rk[None].expand(G, -1, -1).clone()
            elif mode == "pexp":
                var_on, tilt_on = "nov" not in xs[0], "not" not in xs[0][-3:]
                vh_ = v[:, h]
                vpg = v[perm[h], h].view(npg_all, PAGE, -1)
                kpg = kp[:, h].view(npg_all, PAGE, -1)
                vbar = vpg.mean(1)                                                  # (P, dv)
                Uh = s["U"][h]                                                      # (P, RK, D)
                base = (win | (page_of[h] == 0)[None]) & live
                z = torch.einsum("ged,prd->gepr", qh, Uh)
                qn2 = (qh * qh).sum(-1)[..., None]
                vq = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                m_ = qh @ mu.T
                lEa = m_ + vq / 2 + math.log(PAGE)                                  # log E[a_p] (sigma = 1)
                vc_ = vq.clamp(max=2 * math.log(PAGE))                              # finite-sample cap (THEORY.md 12)
                lVa = 2 * m_ + vc_ + torch.log(torch.expm1(vc_).clamp_min(1e-12)) + math.log(PAGE)
                if tilt_on:                                                         # value-key cross-covariance on U
                    proj = torch.einsum("pnd,prd->pnr", kpg - mu[:, None], Uh)
                    w_ = torch.einsum("pnv,pnr->prv", vpg - vbar[:, None], proj) / PAGE          # (P, RK, dv)
                    muh = vbar[None, None] + torch.einsum("gepr,prv->gepv", z, w_)
                else:
                    muh = vbar[None, None].expand(G, e1 - e0, -1, -1)
                lw = (qh @ k[:, h].T).masked_fill(~base[None], -math.inf)
                lEo = lEa.masked_fill(~valid[None], -math.inf).clone()
                lEo[..., 0] = -math.inf
                M_ = torch.maximum(lw.amax(-1), lEo.amax(-1))[..., None]
                ew, Ea = (lw - M_).exp(), (lEo - M_).exp()
                Zt = (ew.sum(-1) + Ea.sum(-1))[..., None]
                o_ = (ew @ vh_ + (Ea[..., None] * muh).sum(2)) / Zt
                Ea = Ea / Zt
                Va = ((lVa - 2 * M_).exp() / Zt ** 2).masked_fill(~valid[None], 0) if var_on else torch.zeros_like(Ea)
                Va[..., 0] = 0
                d_ = muh - o_[:, :, None]                                           # (G, e, P, dv)
                dn = (d_ * d_).sum(-1)
                if "vv" in xs[0]:   # value uncertainty: E[sum_i a_i^2] tr(Cov v | page) = n e^(2m + 2v) tau_p, tau_p per page
                    tau = ((vpg - vbar[:, None]) ** 2).sum(-1).mean(1)              # (P,)
                    lVv = 2 * m_ + 2 * vc_ + math.log(PAGE) + torch.log(tau.clamp_min(1e-12))[None, None]
                    Vv = ((lVv - 2 * M_).exp() / Zt ** 2).masked_fill(~valid[None], 0)
                    Vv[..., 0] = 0
                    dn = dn + Vv / Va.clamp_min(1e-30) * (Va > 0)                  # fold: Va * dn + Vv
                    dn = torch.where(Va > 0, dn, Vv)
                    Va = torch.where(Va > 0, Va, torch.ones_like(Va))
                Ec = (Ea[..., None] * d_).sum(2)                                    # expected coherent error, all dropped
                chosen = (~valid).clone()
                chosen[:, 0] = True
                rk = torch.full((e1 - e0, npg_all), -math.inf, device=dev)
                ii = torch.arange(e1 - e0, device=dev)
                for st in range(int(m.max())):
                    newE = Ec[:, :, None] - Ea[..., None] * d_
                    obj = ((newE * newE).sum(-1) - Va * dn).sum(0).masked_fill(chosen, math.inf)   # const sum_D Va dn dropped
                    j = obj.argmin(-1)
                    act = (st < m) & torch.isfinite(obj.gather(1, j[:, None])[:, 0])
                    af = act.float()
                    Ec = Ec - (Ea[:, ii, j][..., None] * d_[:, ii, j]) * af[None, :, None]
                    chosen[ii[act], j[act]] = True
                    rk[ii[act], j[act]] = -float(st)
                sc = rk[None].expand(G, -1, -1).clone()
            elif mode == "vex":
                vh_ = v[:, h]
                vbar = v[perm[h], h].view(npg_all, PAGE, -1).mean(1)
                base = (win | (page_of[h] == 0)[None]) & live
                z = torch.einsum("ged,prd->gepr", qh, s["U"][h])
                qn2 = (qh * qh).sum(-1)[..., None]
                quad = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                lA = qh @ mu.T + SIG / 2 * quad + math.log(PAGE)
                lw = (qh @ k[:, h].T).masked_fill(~base[None], -math.inf)
                lAo = lA.masked_fill(~valid[None], -math.inf).clone()
                lAo[..., 0] = -math.inf
                M_ = torch.maximum(lw.amax(-1), lAo.amax(-1))[..., None]
                ew, A_ = (lw - M_).exp(), (lAo - M_).exp()                         # unnormalised exact base, estimated pages
                Z0, N0 = ew.sum(-1), ew @ vh_
                o_ = (N0 + A_ @ vbar) / (Z0 + A_.sum(-1))[..., None]               # estimated full output
                Np = A_[..., None] * vbar                                          # (G, e, P, dv)
                chosen = (~valid).clone()
                chosen[:, 0] = True
                rk = torch.full((e1 - e0, npg_all), -math.inf, device=dev)
                ii = torch.arange(e1 - e0, device=dev)
                for st in range(int(m.max())):
                    on = (N0[:, :, None] + Np) / (Z0[:, :, None] + A_)[..., None]
                    er = ((on - o_[:, :, None]) ** 2).sum(-1).sum(0).masked_fill(chosen, math.inf)
                    j = er.argmin(-1)
                    act = (st < m) & torch.isfinite(er.gather(1, j[:, None])[:, 0])
                    af = act.float()
                    N0 = N0 + Np[:, ii, j] * af[None, :, None]
                    Z0 = Z0 + A_[:, ii, j] * af[None]
                    chosen[ii[act], j[act]] = True
                    rk[ii[act], j[act]] = -float(st)
                sc = rk[None].expand(G, -1, -1).clone()
            elif mode in ("olr", "vlr"):
                rr = int(xs[0])
                vh_ = v[:, h]
                vpg = v[perm[h], h].view(npg_all, PAGE, -1)
                vbar = vpg.mean(1)                                                  # (P, dv) plain page value means
                base = (win | (page_of[h] == 0)[None]) & live
                if mode == "olr":
                    lf = (qh @ k[:, h].T).masked_fill(~live[None], -math.inf)
                    mx_ = lf.amax(-1, keepdim=True)
                    pu = (lf - mx_).exp()
                    Zt = pu.sum(-1, keepdim=True)
                    o_ = pu @ vh_ / Zt
                    lgp = (qh @ kp[:, h].T).view(G, e1 - e0, npg_all, PAGE)
                    A_ = torch.logsumexp(lgp, -1).sub(mx_).exp() / Zt               # true normalised page masses (G, e, P)
                    mup = torch.einsum("gepk,pkd->gepd", torch.softmax(lgp, -1), vpg)
                else:
                    z = torch.einsum("ged,prd->gepr", qh, s["U"][h])
                    qn2 = (qh * qh).sum(-1)[..., None]
                    quad = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                    lA = qh @ mu.T + SIG / 2 * quad + math.log(PAGE)
                    lw = (qh @ k[:, h].T).masked_fill(~base[None], -math.inf)
                    lAo = lA.masked_fill(~valid[None], -math.inf).clone()
                    lAo[..., 0] = -math.inf
                    M_ = torch.maximum(lw.amax(-1), lAo.amax(-1))[..., None]
                    ew, ea = (lw - M_).exp(), (lAo - M_).exp()
                    Zt = (ew.sum(-1) + ea.sum(-1))[..., None]
                    o_ = (ew @ vh_ + ea @ vbar) / Zt
                    A_ = ea / Zt
                    mup = vbar[None, None].expand(G, e1 - e0, -1, -1)
                d_ = mup - o_[:, :, None]                                           # (G, e, P, dv) page contrasts
                cand = valid.clone()
                cand[:, 0] = False                                                  # page 0 always read
                Ad = A_ * cand[None]
                if rr > 0:
                    vc = vbar[1:] - vbar[1:].mean(0)
                    B = torch.linalg.svd(vc, full_matrices=False)[2][:rr].T         # (dv, r) shared value basis
                    cp = d_ @ B                                                     # (G, e, P, r)
                    res = (d_ * d_).sum(-1) - (cp * cp).sum(-1)
                else:
                    cp = d_[..., :0]
                    res = (d_ * d_).sum(-1)
                Ec = (Ad[..., None] * cp).sum(2)                                    # coherent dropped error (G, e, r): all dropped
                Rd = (Ad * Ad * res).sum(2)                                         # independent residual (G, e)
                chosen = ~cand
                rk = torch.full((e1 - e0, npg_all), -math.inf, device=dev)
                ii = torch.arange(e1 - e0, device=dev)
                for st in range(int(m.max())):
                    newE = Ec[:, :, None] - Ad[..., None] * cp                      # keep page j: remove it from the dropped set
                    obj = ((newE * newE).sum(-1) + Rd[:, :, None] - Ad * Ad * res).sum(0).masked_fill(chosen, math.inf)
                    j = obj.argmin(-1)
                    act = (st < m) & torch.isfinite(obj.gather(1, j[:, None])[:, 0])
                    af = act.float()
                    Ec = Ec - (Ad[:, ii, j][..., None] * cp[:, ii, j]) * af[None, :, None]
                    Rd = Rd - (Ad[:, ii, j] ** 2 * res[:, ii, j]) * af[None]
                    chosen[ii[act], j[act]] = True
                    rk[ii[act], j[act]] = -float(st)
                sc = rk[None].expand(G, -1, -1).clone()
            elif mode in ("owm", "vw"):
                vh_ = v[:, h]
                vpg = v[perm[h], h].view(npg_all, PAGE, -1)
                base = (win | (page_of[h] == 0)[None]) & live                      # always read: window + page 0
                if mode == "owm":
                    lf = (qh @ k[:, h].T).masked_fill(~live[None], -math.inf)
                    pu = (lf - lf.amax(-1, keepdim=True)).exp()
                    o_ = pu @ vh_ / pu.sum(-1, keepdim=True)
                    lgp = (qh @ kp[:, h].T).view(G, e1 - e0, npg_all, PAGE)
                    lA = torch.logsumexp(lgp, -1)
                    mup = torch.einsum("gepk,pkd->gepd", torch.softmax(lgp, -1), vpg)
                else:
                    z = torch.einsum("ged,prd->gepr", qh, s["U"][h])
                    qn2 = (qh * qh).sum(-1)[..., None]
                    quad = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                    lA = qh @ mu.T + sig / 2 * quad + math.log(PAGE)                # estimated log page mass
                    mup = vpg.mean(1)[None, None]                                   # (1, 1, P, dv)
                    lw = (qh @ k[:, h].T).masked_fill(~base[None], -math.inf)       # exact window + page 0
                    lAo = lA.masked_fill(~valid[None], -math.inf).clone()
                    lAo[..., 0] = -math.inf                                         # page 0 counted exactly in lw
                    M_ = torch.maximum(lw.amax(-1), lAo.amax(-1))[..., None]
                    ew, ea = (lw - M_).exp(), (lAo - M_).exp()
                    o_ = (ew @ vh_ + ea @ vpg.mean(1)) / (ew.sum(-1) + ea.sum(-1))[..., None]
                sc = lA + 0.5 * torch.log(((mup - o_[:, :, None]) ** 2).sum(-1) + 1e-12)
            elif mode == "oerr":
                vh_ = v[:, h]
                lf = (qh @ k[:, h].T).masked_fill(~live[None], -math.inf)          # (G, e, T)
                mx_ = lf.amax(-1, keepdim=True)
                pu = (lf - mx_).exp()
                o_ = pu @ vh_ / pu.sum(-1, keepdim=True)                            # full output (G, e, dv)
                ap = ((qh @ kp[:, h].T) - mx_).exp().view(G, e1 - e0, npg_all, PAGE)
                A_ = ap.sum(-1)                                                     # (G, e, P) unnormalised page mass
                Np = torch.einsum("gepk,pkd->gepd", ap, v[perm[h], h].view(npg_all, PAGE, -1))
                base = (win | (page_of[h] == 0)[None]) & live                      # always read: window + page 0
                wb = pu * base[None]
                Z0, N0 = wb.sum(-1), wb @ vh_
                chosen = (~valid).clone()
                chosen[:, 0] = True
                rk = torch.full((e1 - e0, npg_all), -math.inf, device=dev)
                ii = torch.arange(e1 - e0, device=dev)
                for st in range(int(m.max())):
                    on = (N0[:, :, None] + Np) / (Z0[:, :, None] + A_)[..., None]
                    er = ((on - o_[:, :, None]) ** 2).sum(-1).sum(0).masked_fill(chosen, math.inf)   # (e, P)
                    j = er.argmin(-1)
                    act = (st < m) & torch.isfinite(er.gather(1, j[:, None])[:, 0])
                    af = act.float()
                    N0 = N0 + Np[:, ii, j] * af[None, :, None]
                    Z0 = Z0 + A_[:, ii, j] * af[None]
                    chosen[ii[act], j[act]] = True
                    rk[ii[act], j[act]] = -float(st)
                sc = rk[None].expand(G, -1, -1).clone()
            else:
                sc = qh @ mu.T                                          # (G, e, P)
                if mode in ("full", "est", "union", "outl"):
                    z = torch.einsum("ged,prd->gepr", qh, s["U"][h])
                    qn2 = (qh * qh).sum(-1)[..., None]
                    quad = (lr[None, None, :, :RK] * z * z).sum(-1) + lr[None, None, :, RK] * (qn2 - (z * z).sum(-1))
                    sc = sc + sig / 2 * quad
                if mode == "outl":
                    sc = torch.logaddexp(sc + math.log((PAGE - 1) / PAGE), qh @ s["ko"][h].T - math.log(PAGE))
                if mode == "union":                                      # rank r = min(rank by est, rank by ub)
                    ub = qh.clamp_min(0) @ s["mx"][h].T + qh.clamp_max(0) @ s["mn"][h].T
                    sc = torch.stack([sc, ub])                              # (2, G, e, P)
                if mode == "full":
                    ub = qh.clamp_min(0) @ s["mx"][h].T + qh.clamp_max(0) @ s["mn"][h].T
                    sc = torch.minimum(sc, ub)
            sc = sc.amax(-3)                                            # max over the GQA group: (e, P), union (2, e, P)
            sc[..., 0] = math.inf
            sc = sc.masked_fill(~valid, -math.inf)
            order = sc.argsort(-1, descending=True)
            rank = torch.empty_like(order).scatter_(-1, order, torch.arange(npg_all, device=dev).expand_as(order))
            if mode == "union":                                         # interleave: est 1st, ub 1st, est 2nd, ub 2nd, ...
                rank = torch.minimum(2 * rank[0], 2 * rank[1] + 1)
                rank = torch.empty_like(rank).scatter_(1, rank.argsort(1), torch.arange(npg_all, device=dev).expand_as(rank))
            psel = (rank < m[:, None]) & valid                          # (e, P)
            po = page_of[h]
            tsel = torch.where(po[None] >= 0, psel.gather(1, po.clamp_min(0)[None].expand(e1 - e0, -1)), False)
            mask = (tsel | win) & live
            lg = (qh @ k[:, h].T).masked_fill(~mask[None], -math.inf)   # (G, e, T)
            out[e0:e1, h * G:(h + 1) * G] = (torch.softmax(lg, -1) @ v[:, h]).transpose(0, 1)
            if PROBE is not None:                                       # THEORY.md sections 1, 2, 5
                pf = torch.softmax((qh @ k[:, h].T).masked_fill(~live[None], -math.inf), -1)   # full attention
                vh = v[:, h]
                of, os_ = pf @ vh, torch.softmax(lg, -1) @ vh
                drop = (~mask)[None] & live[None]
                W = (pf * drop).sum(-1)                                     # dropped mass (G, e)
                oD = (pf * drop) @ vh / W[..., None].clamp_min(1e-12)
                Dl = (os_ - oD).norm(dim=-1)
                rel = (os_ - of).norm(dim=-1) / of.norm(dim=-1).clamp_min(1e-12)
                # oracle page set of the same size for this KV head's group: true page mass, summed over the group
                A = torch.zeros(e1 - e0, npg_all, device=dev)
                po_ = page_of[h]
                ok_ = po_ >= 0
                A.index_add_(1, po_[ok_], pf.sum(0)[:, ok_])
                A[:, 0] = math.inf
                A = A.masked_fill(~valid, -math.inf)
                ordA = A.argsort(-1, descending=True)
                rkA = torch.empty_like(ordA).scatter_(1, ordA, torch.arange(npg_all, device=dev).expand_as(ordA))
                pselA = (rkA < m[:, None]) & valid
                tA = torch.where(po_[None] >= 0, pselA.gather(1, po_.clamp_min(0)[None].expand(e1 - e0, -1)), False)
                Wo = (pf * (~((tA | win) & live))[None]).sum(-1)
                far = 1 - (pf * win[None]).sum(-1) - (pf * (po_ == 0)[None, None]).sum(-1)   # mass beyond sinks + window
                # mass dropped on the query's high-attention keys: top-16 / top-128 tokens, and tokens with a_t > 1%
                d_ = pf * drop
                t16 = torch.zeros_like(pf).scatter_(-1, pf.topk(16, -1).indices, 1.0)
                t128 = torch.zeros_like(pf).scatter_(-1, pf.topk(128, -1).indices, 1.0)
                W16, W128, Wpk = (d_ * t16).sum(-1), (d_ * t128).sum(-1), (d_ * (pf > 0.01)).sum(-1)
                dA = (pf * (~((tA | win) & live))[None])                    # the oracle's dropped tokens
                O16, Opk = (dA * t16).sum(-1), (dA * (pf > 0.01)).sum(-1)
                ti = pf.topk(16, -1).indices                                 # pages that hold the top-16 keys
                tp_ = po_[ti]                                                # (G, e, 16), -1 = window / tail
                hit = torch.zeros(*tp_.shape[:2], npg_all + 1, device=dev).scatter_(-1, (tp_ + 1).clamp_min(0), 1.0)
                npk = hit[..., 2:].sum(-1)                                   # distinct pages, excluding page 0 and window
                # FoveaKV-style decomposition of the exact error e = o_S - o = sum_{i dropped} p_i (o_S - v_i), relative to |o|^2:
                # E2 = |e|^2; P2 = sum p_i^2 |o_S - v_i|^2 (diagonal / independent part: peaks dominate);
                # E2/P2 > 1 when the dropped tokens' contributions add coherently (aggregate mass overrides the peaks);
                # |e_peak|^2, |e_bulk|^2: split by a_i > 1%; Cq = |mean over queries of e|^2 / mean |e|^2 (coherence over positions)
                e_ = os_ - of
                o2 = (of * of).sum(-1).clamp_min(1e-12)
                p2 = d_ * d_
                P2 = (p2 @ (vh * vh).sum(-1) - 2 * ((p2 @ vh) * os_).sum(-1) + p2.sum(-1) * (os_ * os_).sum(-1)) / o2
                dp = d_ * (pf > 0.01)
                epk = dp.sum(-1, keepdim=True) * os_ - dp @ vh
                ebk = e_ - epk
                E2 = (e_ * e_).sum(-1)
                Cq = ((e_.mean(1) ** 2).sum(-1) / E2.mean(1).clamp_min(1e-12))[:, None].expand_as(E2)
                PROBE.setdefault(STATE.get("layer"), []).append(torch.stack(
                    [W, Wo, Dl, rel, far, (W * Dl) / of.norm(dim=-1).clamp_min(1e-12), W16, W128, Wpk, O16, Opk, npk,
                     E2 / o2, P2, (epk * epk).sum(-1) / o2, (ebk * ebk).sum(-1) / o2, Cq]).flatten(1))
            nread = mask.sum(-1).float()
            bits.append((nread * 2 * 16 * D + npg * summ) / (2 * D * n))
    return out, float(torch.cat(bits).float().mean())


def e2e_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    out, w = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                    is_causal=is_causal, **kw)
    i = getattr(module, "layer_idx", None)
    name = STATE["scheme"]
    E = args.n
    if name == "exact" or i not in FULL or query.shape[2] < E + 1 or key.shape[2] != query.shape[2]:
        return out, w
    scale = float(scaling if scaling is not None else query.shape[-1] ** -0.5)
    Hq, Hkv = query.shape[1], key.shape[1]
    STATE["qall"] = query[0].float().transpose(0, 1)                  # (T, Hq, D) for the query metric
    q = query[0, :, -E:].float().transpose(0, 1).contiguous()
    k = key[0].float().transpose(0, 1).contiguous()
    v = value[0].float().transpose(0, 1).contiguous()
    STATE["layer"] = i
    o, b = sparse_attention(name, q, k, v, scale, k.shape[0] - E)   # prefill = positions before the sparse ones
    if os.environ.get("GLANCE_PROBE_EXACT"):                          # measure the sparse path, pass on the exact output
        STATE["bits"].append(b)
        return out, w
    STATE["bits"].append(b)
    out = out.clone()
    out[0, -E:] = o.to(out.dtype)
    return out, w


AttentionInterface.register("sp", e2e_attention)
AttentionMaskInterface.register("sp", sdpa_mask)


WORDS = ("amber anchor apple arrow aspen badger banjo basil beacon birch bison blossom cactus canyon cedar cobalt comet "
         "copper coral cricket crystal dahlia delta desert dragon ember falcon fern fjord garnet glacier granite harbor "
         "hazel heron indigo iris jasper juniper kestrel lagoon lantern lemon lilac lotus magnet maple marble meadow "
         "mercury nectar nickel oasis olive onyx orchid otter panda pebble pepper pine plum quartz raven reef saffron "
         "sapphire spruce summit tango thistle tiger topaz tulip velvet violet walnut willow zephyr").split()


def niah_trials(tok, text, L, n_trials, depths, nkeys, seed, variants=()):
    """RULER-style multikey needle in a haystack: nkeys needles 'One of the special magic numbers for <key> is: <7
    digits>.' at random depths (the asked one at the given depth), WikiText-2 prose as the haystack, the question at the
    end. Returns (ids, answer token span) per trial; the answer is scored by greedy exact match through the cache."""
    import random
    rng = random.Random(seed)
    hay = tok(text[: 6 * L * (n_trials + 2)], add_special_tokens=False)["input_ids"]
    out = []
    for d in depths:
        for i in range(n_trials):
            keys = rng.sample(WORDS, nkeys)
            nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
            needles = [tok(f" One of the special magic numbers for {k} is: {n}. ", add_special_tokens=False)["input_ids"]
                       for k, n in zip(keys, nums)]
            q = tok(f"\nWhat is the special magic number for {keys[0]} mentioned in the provided text? "
                    f"The special magic number for {keys[0]} mentioned in the provided text is", add_special_tokens=False)["input_ids"]
            a = tok(" " + nums[0], add_special_tokens=False)["input_ids"]
            nh = L - len(q) - len(a) - sum(map(len, needles))
            s0 = rng.randrange(0, len(hay) - nh)
            dpos = [rng.randrange(0, nh) for _ in needles[1:]]

            def build(s0_, shift):
                body = hay[s0_:s0_ + nh]
                at = {min(max(int(d * nh) + shift, 0), nh): needles[0]}   # the asked needle at depth d, distractors at random
                for nd, p_ in zip(needles[1:], dpos):
                    at[p_] = at.get(p_, []) + nd
                ids, last = [], 0
                for p_ in sorted(at):
                    ids += body[last:p_] + at[p_]
                    last = p_
                return ids + body[last:] + q
            na = len(a) - (tok.decode(a[:1]) == " ")          # score the digits only: a bare leading space is formatting
            out.append((d, i, "", build(s0, 0) + a, na))
            vr = random.Random(f"{seed}-{d}-{i}")              # separate stream: base trials stay identical
            for v_ in variants:
                if v_.startswith("s"):
                    out.append((d, i, v_, build(s0, int(v_[1:])) + a, na))
                else:
                    out.append((d, i, v_, build(vr.randrange(0, len(hay) - nh), 0) + a, na))
    return out


def main():
    path = resolve_model(args.model)
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", cfg)
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sp", device_map=dev).eval()
    tok = AutoTokenizer.from_pretrained(path)
    types = list(getattr(tcfg, "layer_types", None) or ["full_attention"] * tcfg.num_hidden_layers)
    FULL.update(i for i, x in enumerate(types) if x == "full_attention")
    print(f"{args.model}: {len(types)} layers, sparse in {len(FULL)}; heads {tcfg.num_attention_heads}/"
          f"{tcfg.num_key_value_heads}", flush=True)
    done = set()
    if os.path.exists(args.out):
        done = {(r["src"], r["L"], r["doc"], r["scheme"]) for r in map(json.loads, open(args.out))}
    E = args.n
    if args.task == "niah":
        trials = niah_trials(tok, prose_text(), [int(x) for x in args.lens.split(",")][0], args.ndoc,
                             [float(x) for x in args.depths.split(",")], args.nkeys, seed=1,
                             variants=[x for x in args.variants.split(",") if x])
        L = len(trials[0][3])
        for d, i, var, ids, na in trials:
            x = torch.tensor(ids, device=dev)[None]
            for sch0 in args.schemes.split(","):
                sch = f"{sch0}~{var}" if var else sch0
                if ("niah2", L, f"{d}-{i}", sch) in done:
                    continue
                STATE.update(scheme=sch0, bits=[])
                with torch.no_grad():
                    lg = model(input_ids=x[:, :-1], logits_to_keep=E - 1, use_cache=False).logits[0].float()
                tgt = x[0, -(E - 1):]
                pred = lg.argmax(-1)
                ok = bool((pred[-na:] == tgt[-na:]).all())
                lp = float(torch.log_softmax(lg[-na:], -1).gather(1, tgt[-na:, None]).sum())
                r = dict(src="niah2", L=L, doc=f"{d}-{i}", depth=d, scheme=sch, correct=ok, ans_logprob=lp, nkeys=args.nkeys,
                         read_bits=sum(STATE["bits"]) / max(len(STATE["bits"]), 1) if STATE["bits"] else 16.0)
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"niah L={L} depth {d} #{i} {sch:18s} {'OK ' if ok else 'BAD'} logp {lp:7.2f}", flush=True)
        print("DENSE_DONE")
        return
    for src in args.srcs.split(","):
        text = prose_text() if src == "prose" else code_text()
        for L in [int(x) for x in args.lens.split(",")]:
            for d, ids in enumerate(doc_windows(tok, text, L, args.ndoc, seed=L)):
                x = torch.tensor(ids, device=dev)[None]
                tgt = x[0, L - E:]
                for sch in args.schemes.split(","):
                    if (src, L, d, sch) in done:
                        continue
                    STATE.update(scheme=sch, bits=[])
                    t0 = time.time()
                    with torch.no_grad():
                        lg = model(input_ids=x[:, :L - 1], logits_to_keep=E - 1, use_cache=False).logits[0].float()
                    nll_tok = torch.nn.functional.cross_entropy(lg, tgt[1:], reduction="none")
                    r = dict(src=src, L=L, doc=d, scheme=sch, nll=float(nll_tok.mean()),
                             nll_tok=[float(v) for v in nll_tok], read_bits=sum(STATE["bits"]) / max(len(STATE["bits"]), 1)
                             if STATE["bits"] else 16.0, sec=round(time.time() - t0, 1))
                    with open(args.out, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(f"{src} L={L} doc{d} {sch:18s} PPL {math.exp(r['nll']):8.4f} bits {r['read_bits']:.2f} "
                          f"({r['sec']}s)", flush=True)
                    del lg
                    torch.cuda.empty_cache()
    print("DENSE_DONE")


if __name__ == "__main__":
    main()
