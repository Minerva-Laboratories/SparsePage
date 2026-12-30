"""The CUDA tile size is independent of the model's head grouping and page budget."""
import pytest
import torch

from sparsepage import SparsePageCache
from sparsepage.ext import CUDA_HEAD_DIMS, ext

gpu_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


@pytest.mark.parametrize("bad", [0, 1, 3, 5, 16, 4.0, None, True])
def test_invalid_tile(bad):
    with pytest.raises(ValueError, match="query_tile"):
        SparsePageCache(1, 128, device="cpu", query_tile=bad)


@pytest.mark.parametrize("bad", [0, 1, "yes", None])
def test_invalid_load_option(bad):
    with pytest.raises(ValueError, match="coalesced_keys"):
        SparsePageCache(1, 128, device="cpu", coalesced_keys=bad)


def test_tile_preserves_default_and_cpu_fallback():
    c = SparsePageCache(1, 400, 80, device="cpu", group_size=3)
    assert c.query_tile == 4 and not c.coalesced_keys
    other = SparsePageCache(1, 400, 80, device="cpu", group_size=3, query_tile=8, coalesced_keys=True)
    rng = torch.Generator().manual_seed(28)
    k, v = torch.randn(2, 257, 1, 80, generator=rng)
    q = torch.randn(3, 80, generator=rng)
    c.prefill(k, v)
    other.prefill(k, v)
    assert torch.equal(c.attend(q), other.attend(q))


@pytest.mark.gpu
@gpu_only
@pytest.mark.parametrize("d", CUDA_HEAD_DIMS)
@pytest.mark.parametrize("group", [1, 2, 3, 4, 5, 8, 9, 16])
def test_reader_tile_partial_vectors(d, group):
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(741)
    h, cap = 2, 1024
    e = ext(d)
    q = torch.randn(h, group, d, device=device, generator=g)
    k, v = torch.randn(2, h, cap, d, device=device, dtype=torch.bfloat16, generator=g)
    pages = torch.tensor([[4, 0, 6, 5], [3, 2, 1, 0]], dtype=torch.int32, device=device)
    for start, n, indices, block in [(0, 384, pages, 256), (11, 97, None, 64), (525, 1, None, 64),
                                     (27, 179, None, 127), (0, 512, pages, 384)]:
        nb = -(-n // block)
        ref = tuple(torch.empty(nb, h, group, *extra, device=device) for extra in [[], [], [d]])
        got = tuple(torch.empty_like(t) for t in ref)
        args = (q, k, v, start, n, indices, block)
        e.pass_(*args, *ref)
        for tile, stage in [(8, True), (8, False), (4, True), (4, False)]:
            e.pass_tiled(*args, *got, tile, stage)
            for expect, actual in zip(ref, got):
                assert torch.isfinite(actual).all()
                assert torch.equal(actual.view(torch.int32), expect.view(torch.int32))


@pytest.mark.gpu
@gpu_only
@pytest.mark.parametrize("group", [3, 4, 5, 8, 16])
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("heads", ["sum", "max"])
def test_cache_graph_crosses_tiles(d, group, heads):
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(914)
    k, v = torch.randn(2, 1427, 2, d, device=device, dtype=torch.bfloat16, generator=rng)
    q = torch.randn(2 * group, d, device=device, generator=rng)
    opts = dict(head_map=[0, 1] * group, stable_pages=True, rho=.3, summary_bits=4, heads=heads, pages="contiguous")
    c = SparsePageCache(2, 1536, d, device=device, **opts)
    c.prefill(k, v)
    count = c.n_open()
    ref = c.attend(q)
    pages = c.sel[:, :count].clone()
    c.query_tile, c.coalesced_keys = 8, True
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        c.attend(q)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            actual = c.attend(q)
        g.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(c.sel[:, :count], pages)
    refq = q.clone()
    q.copy_(-q)
    g.replay()
    c.query_tile, c.coalesced_keys = 4, False
    expected = c.attend(-refq)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.gpu
@gpu_only
def test_invalid_tile_leaves_outputs_untouched():
    d = 128
    e = ext(d)
    q = torch.zeros((1, 5, d), device="cuda")
    k = torch.zeros((1, 128, d), dtype=torch.bfloat16, device="cuda")
    out = [torch.full((1, 1, 5, *shape), 1.5, device="cuda") for shape in [[], [], [d]]]
    with pytest.raises(RuntimeError, match="query tile"):
        e.pass_tiled(q, k, k, 0, 32, None, 64, *out, 2, True)
    assert all((t == 1.5).all() for t in out)
