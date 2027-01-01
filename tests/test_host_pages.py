"""Native storage must preserve the resident selector, exact region and fp32 attention."""
import pytest
import torch

from sparsepage import OLD_READ, PAGE, PageStage, SHARED_V1, SparsePageCache


def same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("opts", [
    {"mode": "hybrid"},
    {"mode": "memory", "stage": False},
    {"mode": "memory", "stage": PageStage(1, 64, 1, "cpu")},
    {"stage": PageStage(2, 64, 2, "cpu")},
])
def test_invalid_mode_or_stage(opts):
    with pytest.raises(ValueError):
        SparsePageCache(2, 320, 64, device="cpu", **opts)


def test_invalid_capacity_leaves_memory_state_intact():
    c = SparsePageCache(1, 129, 64, device="cpu", window=0, mode="memory", exact_read=0)
    k, v = torch.randn(2, 129, 1, 64)
    c.prefill(k, v)
    q = torch.randn(3, 64)
    expected = c.attend(q)
    for a, b in [(k[:1], v[:1]), (k[:0], v[:1]), (k.int(), v), (k[..., :-1], v[..., :-1])]:
        with pytest.raises(ValueError):
            c.append(a, b)
    assert (c.n, c.npg, c._host.start) == (129, 1, 128)
    same_bits(expected, c.attend(q))


def compare_memory(device, d, group, h, opts, lengths, stage=None, cluster_at=0):
    n = sum(lengths)
    rng = torch.Generator(device=device).manual_seed(38)
    k, v = torch.randn(2, n, h, d, device=device, generator=rng)
    query = torch.randn(h * group, d, device=device, generator=rng)
    options = dict(head_map=list(range(h)) * group, device=device, **opts)
    ref = SparsePageCache(h, n, d, **options)
    mem = SparsePageCache(h, n, d, mode="memory", stage=stage, **options)
    assert ref._host is None and mem.k.device.type == "cpu" and mem.v.device.type == "cpu"
    assert mem._host.tail_k.shape[1] <= max(mem.exact_read, mem.window + PAGE)
    if device == "cuda":
        assert mem.k.is_pinned() and mem.v.is_pinned()
        assert mem._host.tail_k.is_cuda and mem._host.sink_v.is_cuda
    for j, t in enumerate(lengths):
        i = ref.n
        for c in (ref, mem):
            (c.append if t == 1 else c.prefill)(k[i:i + t], v[i:i + t])
            if cluster_at and i + t == cluster_at:
                c.after_prefill(torch.eye(d, device=device).expand(h, -1, -1))
        assert ref.npg == mem.npg and ref.n == mem.n and ref.n_open() == mem.n_open()
        if device == "cuda":
            torch.cuda.synchronize()
        for name in ("k", "v"):
            closed = ref.npg * PAGE
            same_bits(getattr(ref, name)[:, :closed].cpu(), getattr(mem, name)[:, :closed])
            start = mem._host.start
            same_bits(getattr(ref, name)[:, start:ref.n], getattr(mem._host, "tail_" + name)[:, :ref.n - start])
        for name in ("mu", "U", "sq", "ss", "lamres", "mx", "mn"):
            a, b = getattr(ref, name), getattr(mem, name)
            if a is not None:
                same_bits(a[:, :ref.npg], b[:, :mem.npg])
        same_bits(ref.page_scores(query), mem.page_scores(query))
        same_bits(ref.attend(query), mem.attend(query))
        if device == "cuda" and ref.use_kernel and not ref._reads_all():
            same_bits(ref.sel[:, :ref.n_open()], mem.sel[:, :mem.n_open()])
    return ref, mem, query


@pytest.mark.parametrize("h,group", [(1, 3), (2, 4), (2, 8)])
@pytest.mark.parametrize("opts", [
    dict(window=128, exact_read=0, summary_bits=4),
    dict(window=0, **OLD_READ),
    dict(window=256, **SHARED_V1),
    dict(window=0, exact_read=1024, heads="max", summary_bits=16, cluster_win=512),
    dict(window=128, exact_read=800, rho=1., cluster_win=512),
])
def test_memory_writes(h, group, opts):
    compare_memory("cpu", 64, group, h, opts, [1, 126, 1, 127, 1, 400, 143, 1, 1, 223, 1, 128, 404],
                   cluster_at=656)


@pytest.mark.parametrize("size", [1, 5, 129, 513, 1176])
def test_memory_short_context(size):
    compare_memory("cpu", 80, 1, 1, {"window": 256}, [size])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("d,group", [(64, 1), (80, 3), (96, 4), (128, 5), (192, 8), (256, 16)])
@pytest.mark.parametrize("opts", [
    dict(summary_bits=4, rho=.6, window=128, query_tile=8, coalesced_keys=True, **SHARED_V1),
    dict(window=0, **OLD_READ),
    dict(window=256, rho=1., exact_read=800, stable_pages=True),
])
def test_memory_cuda_stage_reuse(d, group, opts):
    stage = PageStage(2, d, 2)
    ref, mem, q = compare_memory("cuda", d, group, 2, opts, [1, 255, 1, 399, 144, 1, 223, 1, 1100],
                                 stage, cluster_at=656)
    if not mem.use_kernel:
        return
    assert mem._host.stage is stage
    x = q.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mem.attend(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = mem.attend(x)
    torch.cuda.current_stream().wait_stream(stream)
    for factor in (1., -1., .01, 4.):
        stage.k.fill_(float("nan"))
        stage.v.fill_(float("nan"))
        x.copy_(factor * q)
        graph.replay()
        same_bits(result, ref.attend(x))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_gather_selects_only_live_pages_and_uses_the_local_first_page():
    from sparsepage.ext import host_ext

    e = host_ext()
    h, p, d = 2, 5, 128
    k = torch.arange(h * p, dtype=torch.float32).view(h, p, 1, 1).expand(h, p, PAGE, d).contiguous()
    k = k.view(h, -1, d).bfloat16().pin_memory()
    v = (-k).pin_memory()
    k0 = torch.full((h, PAGE, d), 18., dtype=torch.bfloat16, device="cuda")
    v0 = -k0
    ids = torch.tensor([[2, 0, 3, 1], [2, 1, 0, 3]], device="cuda", dtype=torch.int32)
    stage = PageStage(h, d, 2)
    args = [k, v, k0, v0, ids, 4, 1, 2, stage.k, stage.v]
    e.gather(*args)
    expect = torch.tensor([[18., 3.], [6., 18.]], device="cuda", dtype=torch.bfloat16)
    expect = expect[:, :, None, None].expand(h, 2, PAGE, d).reshape(h, 2 * PAGE, d)
    same_bits(stage.k, expect)
    same_bits(stage.v, -expect)
    for j, bad in [(0, torch.empty(k.shape, dtype=k.dtype, device="cpu")), (0, k.float()),
                   (1, v[:, :-PAGE]), (4, ids.long()), (5, p + 1), (6, -1), (7, 3), (8, stage.v)]:
        broken = args.copy()
        broken[j] = bad
        with pytest.raises(RuntimeError):
            e.gather(*broken)
        same_bits(stage.k, expect)
        same_bits(stage.v, -expect)
    for bad in (-1, 4, -(2**31), 2**31 - 1):
        ids[0, 2] = bad
        e.gather(*args)
        assert torch.isnan(stage.k[0, PAGE:]).all() and torch.isnan(stage.v[0, PAGE:]).all()
        same_bits(stage.k[1], expect[1])
        same_bits(stage.v[1], -expect[1])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_stage_too_small_for_one_split():
    # Two KV heads and more than 80 pages give a split spanning at least two pages.
    n = 82 * PAGE
    opts = dict(device="cuda", mode="memory", stage=PageStage(2, 64, 1),
                window=0, exact_read=0, rho=1., stable_pages=True)
    c = SparsePageCache(2, n, 64, **opts)
    k, v = torch.randn(2, n, 2, 64, device="cuda")
    c.prefill(k, v)
    with pytest.raises(ValueError, match="stage too small"):
        c.attend(torch.randn(8, 64, device="cuda"))


@pytest.mark.parametrize("n", [64, 256, 512, 641, 1000, 1415, 2304])
@pytest.mark.parametrize("policy", ["legacy", "shared_v1"])
def test_direct_archive(n, policy, monkeypatch):
    torch.manual_seed(147)
    def cache():
        return SparsePageCache(2, 2560, 64, mode="memory", device="cpu", cluster_win=1024,
                               exact_read=1024, seed_policy=policy, summary_bits=4, score="final")
    a, b = cache(), cache()
    k, v = (torch.randn(2, 2560, 64).bfloat16().transpose(0, 1) for _ in range(2))
    original = k.clone(), v.clone()
    qm = torch.eye(64).expand(2, -1, -1)
    a.prefill(k[:n], v[:n])
    a.after_prefill(qm)
    with monkeypatch.context() as patch:
        patch.setattr(b._host, "device_keys", lambda *args: pytest.fail("archive readback"))
        b.prefill_clustered(k[:n], v[:n], qm)
    for stop in (n, n + 129):
        if stop > n:
            for c in (a, b):
                c.append(k[n:stop], v[n:stop])
        assert (a.n, a.npg, a.cl_end) == (b.n, b.npg, b.cl_end)
        for name in ("k", "v"):
            same_bits(getattr(a, name)[:, :a.npg * PAGE], getattr(b, name)[:, :b.npg * PAGE])
            tail = "tail_" + name
            t = stop - a._host.start
            same_bits(getattr(a._host, tail)[:, :t], getattr(b._host, tail)[:, :t])
        for name in ("sq", "ss", "lamres"):
            same_bits(getattr(a, name), getattr(b, name))
    same_bits(k, original[0])
    same_bits(v, original[1])
