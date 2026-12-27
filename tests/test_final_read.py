"""The defaults are the final read; the older read stays selectable. CPU only."""
import inspect
import math

import pytest
import torch

from sparsepage import (OLD_READ, PAGE, RK, SIG, ClusteredPageCache, SparsePageCache, final_scores, group_scores,
                        page_scores, query_metric, summarize)

H, D = 2, 128


def _kv(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    nt = -(-T // 32)
    mu = torch.randn(nt, 1, H, D, generator=g) * 0.8
    K = mu.expand(nt, 32, H, D).reshape(-1, H, D)[:T] + 0.6 * torch.randn(T, H, D, generator=g)
    return K, torch.randn(T, H, D, generator=g), torch.randn(H * 4, D, generator=g) * 1.5


def _cache(K, V, qm=None, **kw):
    kw.setdefault("head_dim", D)
    c = SparsePageCache(H, len(K) + 4 * PAGE, device="cpu", **kw)
    c.prefill(K, V)
    if qm is not None:
        c.after_prefill(qm)
    return c


def _dense(c, K, V, q):
    qs = (q * D ** -0.5).view(H, 4, D)
    Kb, Vb = K.to(torch.bfloat16).float(), V.to(torch.bfloat16).float()
    return torch.cat([torch.softmax(qs[h] @ Kb[:, h].T, -1) @ Vb[:, h] for h in range(H)])


def test_defaults_are_the_final_read():
    d = {k: p.default for k, p in inspect.signature(SparsePageCache).parameters.items()}
    assert d["rho"] == 0.2 and d["exact_read"] == 1024 and d["pages"] == "clustered" and d["cluster_win"] == 16384
    c = SparsePageCache(H, 2048, head_dim=D, device="cpu")
    assert (c.score_kind, c.heads, c.rk, c.sig, c.bound, c.summary_bits) == ("final", "sum", 8, 1.0, False, 32)
    assert c.mu.dtype == c.U.dtype == torch.float32 and c.mx is None and (RK, SIG, PAGE) == (8, 1.0, 128)
    s = summarize(torch.randn(PAGE, H, D))
    assert s["U"].shape == (H, 1, 8, D) and "mx" not in s


def test_old_read_is_selectable():
    c = SparsePageCache(H, 2048, head_dim=D, device="cpu", **OLD_READ)
    assert (c.score_kind, c.heads, c.rk, c.sig, c.bound, c.pages, c.rho, c.exact_read) == (
        "capped", "max", 2, 0.5, True, "contiguous", 0.1, 0)
    assert c.mu.dtype == torch.float16 and c.mx is not None
    b = SparsePageCache(H, 2048, head_dim=D, device="cpu", cov=False)          # the old ablation switches
    assert (b.score_kind, b.heads, b.rk) == ("capped", "max", 2)
    assert SparsePageCache(H, 2048, head_dim=D, device="cpu", heads="max").score_kind == "final"


def test_sum_rule_formula():
    """score(p) = log sum_g mass_g(p) / Z_g, Z_g = exact mass of page 0 and the window + the other pages' estimates."""
    K, V, q = _kv(12 * PAGE + 40)
    c = _cache(K, V, pages="contiguous")
    p = c.npg
    qs = c._q(q).double()
    mu, U, lr = c.mu[:, :p].double(), c.U[:, :p].double(), c.lamres[:, :p].double()
    y = torch.einsum("hgd,hprd->hgpr", qs, U)
    est = torch.einsum("hgd,hpd->hgp", qs, mu) + 0.5 * (
        (lr[:, None, :, :8] * y * y).sum(-1) + lr[:, None, :, 8] * ((qs * qs).sum(-1)[..., None] - (y * y).sum(-1)))
    mass = PAGE * est.exp()
    exact = torch.cat([c.k[:, :PAGE], c.k[:, p * PAGE:c.n]], 1).double()
    Z = torch.einsum("hgd,htd->hgt", qs, exact).exp().sum(-1) + mass[..., 1:].sum(-1)
    want = (mass / Z[..., None]).sum(1).log()
    got = c.page_scores(q)
    assert torch.allclose(got[:, 1:].double(), want[:, 1:], rtol=1e-4, atol=1e-3) and torch.isinf(got[:, 0]).all()
    ref = final_scores(c._q(q), mu, U, lr, base=c._base(c._q(q)))
    assert torch.allclose(got[:, 1:], ref[:, 1:], rtol=1e-4, atol=1e-3)


def test_max_rule():
    est = torch.randn(H, 4, 7)
    sc = group_scores(est, "max")
    assert torch.equal(sc[:, 1:], est.amax(1)[:, 1:]) and torch.isinf(sc[:, 0]).all()
    K, V, q = _kv(8 * PAGE)
    c = _cache(K, V, pages="contiguous", heads="max")
    ref = final_scores(c._q(q), c.mu[:, :c.npg], c.U[:, :c.npg], c.lamres[:, :c.npg], heads="max")
    assert torch.allclose(c.page_scores(q)[:, 1:], ref[:, 1:], rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("bits", [32, 16, 4])
def test_summary_storage(bits):
    K, V, q = _kv(10 * PAGE)
    c = _cache(K, V, pages="contiguous", summary_bits=bits, exact_read=0)
    full = _cache(K, V, pages="contiguous", exact_read=0)
    assert torch.allclose(c.page_scores(q)[:, 1:], full.page_scores(q)[:, 1:], atol=0.01 if bits > 4 else 1.0)
    assert 0 < c.read_bits() <= full.read_bits()


def test_exact_read():
    K, V, q = _kv(1024)
    c = _cache(K, V)
    assert torch.allclose(c.attend(q), _dense(c, K, V, q), atol=1e-5) and c.read_bits() == 16.0
    c.append(K[:1], V[:1])
    c.attend(q)
    assert c.last_sel.shape == (H, c.n_open()) and c.n_open() == 2          # ceil(0.2 * 7) pages


@pytest.mark.parametrize("win", [0, 8 * PAGE])
def test_clustered_pages(win):
    """the summarized region is permuted within its windows (page 0 stays), attention over all pages is unchanged,
    windows completed while decoding are clustered too."""
    K, V, q = _kv(14 * PAGE + 40)
    qm = query_metric(torch.randn(H * 4, 64, D), H)
    c = _cache(K, V, qm=qm, cluster_win=win, rho=1.0, exact_read=0)
    plain = _cache(K, V, pages="contiguous", rho=1.0, exact_read=0)
    assert not torch.equal(c.k, plain.k) and torch.equal(c.k[:, :PAGE], plain.k[:, :PAGE])
    assert torch.equal(c.k[:, c.npg * PAGE:], plain.k[:, c.npg * PAGE:])
    for h in range(H):                                                       # same (key, value) pairs
        a, b = (torch.cat([x.k[h, :x.n].float(), x.v[h, :x.n].float()], -1) for x in (c, plain))
        w = torch.randn(a.shape[1], dtype=torch.float64)                     # order rows by a random projection
        assert torch.equal(a[(a.double() @ w).argsort()], b[(b.double() @ w).argsort()])
    assert torch.allclose(c.attend(q), plain.attend(q), atol=1e-5)
    s = summarize(c.k[:, :c.npg * PAGE].transpose(0, 1))
    assert torch.allclose(c.mu[:, :c.npg], s["mu"], atol=1e-6)
    K2, V2, _ = _kv(4 * PAGE, seed=5)
    for t in range(len(K2)):
        c.append(K2[t:t + 1], V2[t:t + 1])
    assert c.cl_end == (16 * PAGE if win else 0)
    assert ClusteredPageCache(H, 2048, head_dim=D, device="cpu", **{**OLD_READ, "pages": "contiguous"}).pages == "clustered"


def test_page_scores_function_defaults():
    K, V, q = _kv(6 * PAGE)
    s = summarize(K)
    qs = (q * D ** -0.5).view(H, 4, D)
    a = page_scores(qs, s["mu"], s["U"], s["lamres"])
    b = final_scores(qs, s["mu"], s["U"], s["lamres"])
    assert torch.allclose(a[:, 1:], b[:, 1:], atol=1e-4)
    assert math.isinf(float(a[0, 0]))
