"""Per-page key summaries (one page = 128 tokens of one KV head), computed once when a page is written:
  mu      the page's mean key
  U, lam  its top-RK covariance directions and their variances (subspace iteration on the 128 centered keys)
  res     the isotropic remainder: (trace - sum lam) / (D - RK)
The final read (the defaults) scores a page for a query q (pre-scaled by the softmax scale) by a log-mass estimate
  est = q.mu + sig/2 (sum_r lam_r (q.U_r)^2 + res (|q|^2 - sum_r (q.U_r)^2))        (second cumulant, Gaussian keys)
with RK = 8, sig = 1 and no cap, and combines the query heads of the GQA group with the 'sum' rule: each head's page
masses are normalised (by the exact mass of page 0 and the recent window plus every page's estimated mass) and summed
over the group (group_scores). Page 0 (attention sinks) always opens.
The older read is selectable: RK = 2, sig = 0.5, score = min(est, ub) with Quest's per-channel bound
ub = sum_d max(q_d mx_d, q_d mn_d) (summarize(k, rk=RK_OLD, bounds=True)), 'max' over the group.
This module has no package imports, so it can be loaded on its own as a reference."""
from functools import lru_cache
import math
import os

import torch

PAGE = 128
RK_FINAL, SIG_FINAL = 8, 1.0                                    # the final read
RK_OLD, SIG_OLD = 2, 0.5                                        # the older capped score
RK = int(os.environ.get("GLANCE_RK", str(RK_FINAL)))            # default covariance rank
SIG = SIG_FINAL


@lru_cache(maxsize=16)
def _initial_basis(rows, width, rank, device, gs, dtype):
    generator = torch.Generator(device=device).manual_seed(0)
    initial = torch.randn(rows, width, rank, device=device, dtype=dtype, generator=generator)
    return (_orth_gs if gs else _orth)(initial)


def _orth(A):
    """(B, D, rk) -> orthonormal columns spanning the same subspace. rk = 2: Gram-Schmidt in plain tensor ops (no
    cuSOLVER call, so it is CUDA-graph capturable and cheap for tiny batches); equal to torch.linalg.qr's Q up to
    column signs and rounding. Summaries only enter scores through (q . U_r)^2, so signs do not matter."""
    if A.shape[-1] != 2:
        return torch.linalg.qr(A)[0]
    a, b = A[..., 0], A[..., 1]
    u1 = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    b = b - (u1 * b).sum(-1, keepdim=True) * u1
    return torch.stack([u1, b / b.norm(dim=-1, keepdim=True).clamp_min(1e-30)], -1)


def _orth_gs(A):
    """(B, D, rk) -> orthonormal columns, any rk: classical Gram-Schmidt with one re-orthogonalization pass per column
    (CGS2, orthogonal to rounding even for the nearly collinear columns of subspace iteration). Plain tensor ops, no
    solver call, so it is CUDA-graph capturable; equals torch.linalg.qr's Q up to column signs and rounding."""
    cols = []
    for j in range(A.shape[-1]):
        v = A[..., j]
        if cols:
            Q = torch.stack(cols, -1)                                          # (B, D, j)
            for _ in range(2):
                v = v - (Q @ (Q.transpose(1, 2) @ v[..., None]))[..., 0]
        cols.append(v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30))
    return torch.stack(cols, -1)


def top_dirs(X, rk=RK, iters=6, gs=True, seed_policy="legacy"):
    """X (B, n, D) centered rows -> U (B, D, rk) top covariance directions, lam (B, rk), total variance (B,).
    Subspace iteration from a fixed random start (seed 0, cached per shape so no generator is created per call).
    gs=True (default) orthonormalizes with Gram-Schmidt at every rank (no solver call); gs=False is the older behaviour
    (Gram-Schmidt at rank 2, torch.linalg.qr otherwise), which the research scripts' numbers were produced with."""
    B, n, D = X.shape
    orth = _orth_gs if gs else _orth
    if seed_policy not in ("legacy", "shared_v1"):
        raise ValueError("seed_policy must be legacy or shared_v1")
    if not 0 < rk < D:
        raise ValueError("summary rank must be positive and less than key width")
    # Legacy assigns a different random start to each slot in the flattened batch.
    # One basis per width/rank avoids changing a page's start when a prefix is split.
    rows = B if seed_policy == "legacy" else 1
    U = _initial_basis(rows, D, rk, X.device, gs, X.dtype).expand(B, -1, -1)
    for _ in range(iters):
        U = orth(X.transpose(1, 2) @ (X @ U) / n)
    XU = X @ U
    return U, (XU * XU).sum(1) / n, (X * X).sum((1, 2)) / n


def summarize(k, rk=None, bounds=False, gs=True, seed_policy="legacy"):
    """k (P*PAGE, Hkv, D) keys of whole pages -> dict of (Hkv, P, ...) summaries (fp32). rk defaults to RK (8;
    GLANCE_RK); bounds=True adds the per-channel max / min (only the older capped score reads them); gs: see top_dirs."""
    rk = RK if rk is None else rk
    T, Hkv, D = k.shape
    if not T or T % PAGE:
        raise ValueError("summarize requires one or more complete pages")
    P = T // PAGE
    x = k.float().view(P, PAGE, Hkv, D).permute(2, 0, 1, 3)                  # (Hkv, P, PAGE, D)
    mu = x.mean(2)
    U, lam, tr = top_dirs((x - mu[:, :, None]).reshape(-1, PAGE, D), rk=rk, gs=gs, seed_policy=seed_policy)
    res = ((tr - lam.sum(-1)) / (D - rk)).clamp_min(0)
    s = dict(mu=mu, U=U.transpose(1, 2).reshape(Hkv, P, rk, D), lamres=torch.cat([lam, res[:, None]], -1).view(Hkv, P, rk + 1))
    if bounds:
        s.update(mx=x.amax(2), mn=x.amin(2))
    return s


def head_estimates(q_s, mu, U, lamres, mx=None, mn=None, cov=True, bound=False, sig=SIG, q_b=None):
    """Per query head estimates (Hkv, G, P). q_s (Hkv, G, D) query in the summaries' domain (scaled), q_b the same in
    the bound's domain (defaults to q_s); summaries (Hkv, P, ...), rank taken from lamres (Hkv, P, rank + 1); mx, mn are
    read only when bound=True."""
    q_b = q_s if q_b is None else q_b
    rk = lamres.shape[-1] - 1
    est = torch.einsum("hgd,hpd->hgp", q_s, mu.float())
    if cov:
        z = torch.einsum("hgd,hprd->hgpr", q_s, U.float())
        lr = lamres.float()
        qn2 = (q_s * q_s).sum(-1)[..., None]
        quad = (lr[:, None, :, :rk] * z * z).sum(-1) + lr[:, None, :, rk] * (qn2 - (z * z).sum(-1))
        est = est + sig / 2 * quad
    if bound:
        ub = (torch.einsum("hgd,hpd->hgp", q_b.clamp_min(0), mx.float())
              + torch.einsum("hgd,hpd->hgp", q_b.clamp_max(0), mn.float()))
        est = torch.minimum(est, ub)
    return est


def group_scores(est, heads="sum", base=None):
    """(Hkv, G, P) per-head log-mass estimates -> (Hkv, P) page scores of the KV head, page 0 = +inf.
      'sum' (final read): logZ_g = logaddexp(base_g, lse_{p>=1}(est_g(p) + ln 128)); score(p) = lse_g(est_g(p) + ln 128
                          - logZ_g), the log of the page's normalised mass summed over the group. base (Hkv, G) is the
                          lse of the exact logits over page 0 and the recent window (None: no exact part).
      'max' (older read): max_g est_g(p)."""
    if heads not in ("sum", "max"):
        raise ValueError("heads must be sum or max")
    if not est.size(-1):
        return est.new_empty((est.size(0), 0))
    if heads == "max":
        sc = est.amax(1)
    else:
        e = est + math.log(PAGE)
        logZ = torch.logsumexp(e[..., 1:], -1)
        if base is not None:
            logZ = torch.logaddexp(base, logZ)
        sc = torch.logsumexp(e - logZ[..., None], 1)
    sc[:, 0] = math.inf
    return sc


def page_scores(q_s, mu, U, lamres, mx=None, mn=None, cov=True, bound=False, sig=SIG, q_b=None, heads=None, base=None):
    """PyTorch reference, (Hkv, P) with page 0 = +inf: head_estimates, then group_scores. heads None: 'sum', or 'max'
    with the older capped score (bound=True)."""
    heads = heads or ("max" if bound else "sum")
    return group_scores(head_estimates(q_s, mu, U, lamres, mx, mn, cov, bound, sig, q_b), heads, base)


def final_scores(q, mu, U, lamres, sig=SIG_FINAL, heads="sum", base=None):
    """PyTorch reference of the final score, written out per page from the formula (independent of page_scores), in fp64:
    est_g(p) = q_g.mu_p + sig/2 (sum_r lam_{p,r} (q_g.U_{p,r})^2 + nu_p (|q_g|^2 - sum_r (q_g.U_{p,r})^2)), no cap;
    heads / base as in group_scores; page 0 = +inf. q (Hkv, G, D) scaled by 1/sqrt(D); mu (Hkv, P, D),
    U (Hkv, P, R, D), lamres (Hkv, P, R + 1) = [lam_1..lam_R, nu]. Returns fp32 (Hkv, P)."""
    q, mu, U, lr = q.double(), mu.double(), U.double(), lamres.double()
    R = U.shape[2]
    y = torch.einsum("hgd,hprd->hgpr", q, U)                                  # q . U_{p,r}
    y2 = y * y
    lam, nu = lr[..., :R], lr[..., R]
    qn2 = (q * q).sum(-1)                                                     # |q|^2, (Hkv, G)
    est = (torch.einsum("hgd,hpd->hgp", q, mu)
           + sig / 2 * ((lam[:, None] * y2).sum(-1) + nu[:, None] * (qn2[..., None] - y2.sum(-1))))
    return group_scores(est, heads, None if base is None else base.double()).float()
