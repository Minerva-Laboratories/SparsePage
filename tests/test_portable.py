"""Contract tests for head geometry, storage safety and reproducible page selection."""
import math

import pytest
import torch

from sparsepage import SparsePageCache, summarize


def data(n, h=2, d=128, group=4, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(73)
    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=device)
    return rand(n, h, d), rand(n, h, d), rand(h * group, d)


def build(k, v, *, chunks=None, **opts):
    n, h, d = k.shape
    cache = SparsePageCache(h, n, head_dim=d, device=k.device, **opts)
    step = chunks or n
    for i in range(0, n, step):
        cache.prefill(k[i:i + step], v[i:i + step])
    return cache


@pytest.mark.parametrize("n", [129, 256, 257])
def test_capacity_is_transactional(n):
    k, v, q = data(n)
    c = build(k, v)
    original = c.k.clone(), c.v.clone(), c.npg, c.attend(q)
    with pytest.raises(ValueError, match="capacity"):
        c.append(k[:1], v[:1])
    assert c.n == n and c.npg == original[2]
    assert torch.equal(c.k, original[0]) and torch.equal(c.v, original[1])
    assert torch.equal(c.attend(q), original[3])


def test_axes_before_mutation():
    k, v, q = data(300)
    c = SparsePageCache(2, 300, 128, device="cpu", group_size=4)
    with pytest.raises(ValueError, match="empty"):
        c.attend(q)
    for bad in (v[:1], v[:, :1], v.long(), v[..., :64]):
        with pytest.raises(ValueError):
            c.prefill(k, bad)
        assert c.n == 0 and not c.k.any()
    c.prefill(k, v)
    for bad in (q.view(4, 256), q[:3], q[:2], q[:0], q.long()):
        with pytest.raises(ValueError):
            c.attend(bad)


@pytest.mark.parametrize("bad", [
    dict(group_size=0), dict(group_size=1.5), dict(rho=0), dict(rho=1.1),
    dict(rho=-.1), dict(rho=float("nan")), dict(scale=0), dict(sig=float("inf")),
    dict(exact_read=-1), dict(window=33), dict(cluster_win=-128),
    dict(head_dim=31, summary_bits=4), dict(head_dim=8), dict(budget_rule="random"),
    dict(seed_policy="unknown"), dict(pages="unknown"), dict(heads="average"), dict(summary_bits=0), dict(score=""), dict(heads="")
])
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        SparsePageCache(1, 1024, device="cpu", **bad)


def test_summary_input_validation():
    with pytest.raises(ValueError):
        summarize(torch.zeros(128, 1, 32), rk=32)
    with pytest.raises(ValueError):
        summarize(torch.zeros(129, 1, 32))


@pytest.mark.parametrize("h,group,d", [(1, 1, 64), (1, 3, 96), (3, 1, 80), (2, 2, 128),
                                        (3, 5, 192), (2, 8, 256), (1, 16, 128)])
@pytest.mark.parametrize("rule", ["max", "sum"])
def test_selected_attention(h, group, d, rule):
    k, v, q = data(1337, h, d, group)
    c = build(k, v, heads=rule, scale=.125, stable_pages=True, rho=.35)
    actual = c.attend(q)
    assert actual.shape == (h * group, d)
    assert c.last_sel.shape == (h, 4) and (c.last_sel[:, 0] == 0).all()
    expected = []
    for i in range(h):
        idx = torch.cat([torch.cat([torch.arange(p * 128, p * 128 + 128) for p in c.last_sel[i]]),
                         torch.arange(128 * c.npg, c.n)])
        scores = (q[i * group:(i + 1) * group] * .125) @ k[idx, i].bfloat16().float().T
        expected.append(scores.softmax(-1) @ v[idx, i].bfloat16().float())
    assert torch.equal(actual, torch.cat(expected))


@pytest.mark.parametrize("rho,pages,budget", [(.07, 100, 7), (.15, 100, 15), (.3, 50, 15), (1, 1, 1)])
def test_decimal_budget(rho, pages, budget):
    c = SparsePageCache(1, 128 * (pages + 1), 16, device="cpu", budget_rule="decimal")
    c.rho = rho
    c.prefill(*data((pages + 1) * 128, 1, 16)[:2])
    assert c.n_open() == budget
    with pytest.raises(ValueError):
        c.rho = -1
    assert c.n_open() == budget


def test_equal_scores():
    k, v, q = data(1411)
    c = build(k.zero_(), v, rho=.3, stable_pages=True)
    c.attend(q)
    assert c.last_sel.tolist() == [[0, 1, 2], [0, 1, 2]]


@pytest.mark.parametrize("bits", [32, 16, 4])
@pytest.mark.parametrize("rule", ["max", "sum"])
def test_shared_start_independent_of_chunk_schedule(bits, rule):
    k, v, q = data(2965)
    opts = dict(seed_policy="shared_v1", stable_pages=True, summary_bits=bits, heads=rule)
    a = build(k, v, **opts)
    b = build(k, v, chunks=512, **opts)
    assert torch.equal(a.lamres, b.lamres)
    assert torch.equal(a.page_scores(q), b.page_scores(q))
    assert torch.equal(a.attend(q), b.attend(q))
    assert torch.equal(a.last_sel, b.last_sel)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("d", [64, 96, 128, 192, 256])
@pytest.mark.parametrize("group", [1, 2, 3, 4, 5, 8, 16])
@pytest.mark.parametrize("rule", ["max", "sum"])
def test_cuda_group_tiles(d, group, rule):
    k, v, q = data(1301, d=d, group=group, device="cuda")
    c = build(k, v, group_size=group, heads=rule, stable_pages=True, seed_policy="shared_v1", rho=.4)
    ref = c.attend_ref(q)
    result = c.attend_kernel(q)
    m = c.n_open()
    assert torch.equal(c.last_sel, c.sel[:, :m])
    torch.testing.assert_close(result, ref, rtol=1e-3, atol=2e-4)
    # Read the same physical pages with the original four-head tile, including padded tails.
    # Recomputing a selection per tile would change the group normaliser.
    from sparsepage.ext import ext
    from sparsepage.cache import tokens_per_block
    e = ext(d)
    n = m * 128
    tail = c.npg * 128
    tpb = tokens_per_block(n, c.Hkv)
    nb = math.ceil(n / tpb)
    nt = math.ceil((c.n - tail) / 64)
    a, b = c._partials(nb, 4), c._partials(nt, 4)
    expected = []
    for qs in c._q(q).split(4, dim=1):
        size = qs.shape[1]
        tile = torch.nn.functional.pad(qs, (0, 0, 0, 4 - size)).contiguous()
        e.pass_(tile, c.k, c.v, 0, n, c.sel, tpb, *a)
        e.pass_(tile, c.k, c.v, tail, c.n - tail, None, 64, *b)
        out = torch.empty(c.Hkv, 4, d, device="cuda")
        e.combine(*a, nb, *b, nt, None, out)
        expected.append(out[:, :size])
    assert torch.equal(result, torch.cat(expected, 1).reshape_as(result))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_graph_group_tail_and_ties():
    k, v, q = data(1425, group=5, device="cuda")
    c = build(k.zero_(), v, stable_pages=True, rho=.3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = c.attend(q)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = c.attend(q)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(actual, expected)
    assert c.sel[:, :3].tolist() == [[0, 1, 2], [0, 1, 2]]



@pytest.mark.parametrize("chunk", [1, 3, 4, 5, 7, 512])
def test_recorder_global_stride(monkeypatch, chunk):
    from sparsepage import qwen, query_metric
    monkeypatch.setattr(qwen, "DEV", "cpu")
    n, d = 37, 16
    recorder = qwen._Recorder(2, n, d, global_stride=True)
    q = torch.arange(6 * n * d).view(6, n, d).remainder(7).float()
    k, v, _ = data(n, 2, d)
    for i in range(0, n, chunk):
        recorder.store(k[i:i + chunk], v[i:i + chunk], q[:, i:i + chunk])
    assert recorder.nq == 3 * math.ceil(n / 4)
    assert torch.equal(recorder.qq / recorder.nq, query_metric(q, 2))
    with pytest.raises(ValueError):
        recorder.store(k[:1], v[:1], q[:, :1])
    assert recorder.n == n


def test_invalid_metric():
    from sparsepage import query_metric
    for shape in [(4, 0, 32), (3, 8, 32), (4, 32)]:
        with pytest.raises(ValueError):
            query_metric(torch.zeros(shape), 2)
    with pytest.raises(ValueError):
        query_metric(torch.zeros(4, 8, 32), 2, stride=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("bits", [4, 16, 32])
@pytest.mark.parametrize("rule", ["sum", "max"])
@pytest.mark.parametrize("d", [128, 256])
def test_cuda_chunks(d, rule, bits):
    from sparsepage import SHARED_V1
    k, v, q = data(2965, d=d, group=8, device="cuda")
    opts = dict(SHARED_V1, heads=rule, summary_bits=bits)
    a = build(k, v, **opts)
    b = build(k, v, chunks=509, **opts)
    x, y = a.attend(q), b.attend(q)
    assert torch.equal(a.sel, b.sel)
    assert torch.equal(x, y)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_fallback():
    from sparsepage.ext import ext
    k, v, q = data(1411, d=80, group=3, device="cuda")
    cache = build(k, v)
    assert not cache.use_kernel
    assert torch.equal(cache.attend(q), cache.attend_ref(q))
    with pytest.raises(ValueError):
        build(k, v, use_kernel=True)
    with pytest.raises(ValueError):
        ext(80)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_low_level_validation():
    from sparsepage.ext import ext
    k, v, q = data(256, device="cuda")
    c = build(k, v)
    e = ext(128)
    qs = c._q(q)
    p = c._partials(1, 4)
    for bad in (qs.half(), qs[:, :2], qs[..., :-1], qs.cpu()):
        with pytest.raises(RuntimeError):
            e.pass_(bad, c.k, c.v, 0, 128, None, 128, *p)
    with pytest.raises(RuntimeError):
        e.pass_(qs, c.k, c.v, 0, 257, None, 128, *p)
    with pytest.raises(RuntimeError):
        e.pass_(qs, c.k, c.v, 0, 256, None, 128, *p)
    with pytest.raises(RuntimeError):
        e.select(c.scores, 2, 3, c.sel, None, 0., None)
    with pytest.raises(RuntimeError):
        e.combine(*p, 2, *p, 0, None, torch.empty_like(q))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu,
                          pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")])])
@pytest.mark.parametrize("rule", ["sum", "max"])
def test_interleaved_head_map(device, rule):
    from sparsepage import SHARED_V1, query_metric
    k, v, q = data(1409, h=3, group=5, device=device)
    mapping = [2, 0, 1] * 5
    order = sorted(range(15), key=mapping.__getitem__)
    grouped = build(k, v, **SHARED_V1, heads=rule)
    mapped = build(k, v, **SHARED_V1, heads=rule, head_map=mapping)
    assert torch.equal(mapped.page_scores(q), grouped.page_scores(q[order]))
    assert torch.equal(mapped.attend(q)[order], grouped.attend(q[order]))
    assert torch.equal(query_metric(q[:, None], 3, head_map=mapping), query_metric(q[order, None], 3))


@pytest.mark.parametrize("mapping", [[], [0, 1, 0], [1, 2], [-1, 0], [0, .5], [0, 0]])
def test_invalid_maps(mapping):
    with pytest.raises(ValueError):
        SparsePageCache(2, 128, head_map=mapping, device="cpu")
