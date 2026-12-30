"""Latency per attention call of SparsePage against exact attention (same kernel, all pages), eager and inside a CUDA graph
of 8 calls (the 9B's attention layers). Synthetic caches with drifting topic means (batch 1, G defaults to 4).
Env: BENCH_GROUP (4), BENCH_HKV (4 = Qwen3.5-9B), BENCH_D (256), BENCH_CTX (32768,131072,262144), BENCH_RHO (0.1,0.2), BENCH_OUT,
BENCH_SCORE (capped,final): which page scores to time, each with the same caches, rhos and timing; "capped" is the earlier
score (rank 2, sigma 0.5, capped) of the paper's latency table, "final" the final score (rank 8, sigma 1, no cap).
Paper Table latency: BENCH_CTX=32768,131072 BENCH_RHO=0.05,0.1,0.2, (BENCH_HKV, BENCH_D) = (8, 128) and (4, 256)."""
import json, os

import numpy as np
import torch

from sparsepage import SparsePageCache

torch.manual_seed(0)
HKV, D = int(os.environ.get("BENCH_HKV", 4)), int(os.environ.get("BENCH_D", 256))
GROUP = int(os.environ.get("BENCH_GROUP", 4))
if GROUP <= 0:
    raise ValueError("BENCH_GROUP must be positive")
CTX = [int(x) for x in os.environ.get("BENCH_CTX", "32768,131072,262144").split(",")]
RHOS = [float(x) for x in os.environ.get("BENCH_RHO", "0.1,0.2").split(",")]
SCORES = os.environ.get("BENCH_SCORE", "capped,final").split(",")
assert all(x in ("capped", "final") for x in SCORES), SCORES
N = 30


def synth(T):
    K = torch.empty(T, HKV, D, device="cuda", dtype=torch.bfloat16)
    for a in range(0, T, 512 * 256):                                   # topic means drifting every 512 tokens
        b = min(T, a + 512 * 256)
        nt = -(-(b - a) // 512)
        mu = torch.randn(nt, HKV, D, device="cuda") * 0.8
        K[a:b] = (mu.repeat_interleave(512, 0)[: b - a] + torch.randn(b - a, HKV, D, device="cuda") * 0.6).to(torch.bfloat16)
    V = torch.randn(T, HKV, D, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(HKV * GROUP, D, device="cuda") * 1.5
    return K, V, q


def timed(f):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(N):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def graph_ms(f, calls=8):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            f()
    return timed(g.replay) / calls


from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION}

rows = []
for T in CTX:
    K, V, q = synth(T)
    Kt, Vt = K.permute(1, 0, 2)[None].contiguous(), V.permute(1, 0, 2)[None].contiguous()   # (1, Hkv, T, D)
    qt = q.to(torch.bfloat16).view(1, HKV * GROUP, 1, D)
    for name, be in BACKENDS.items():                    # standard full decode attention over the whole cache
        def f(be=be):
            with sdpa_kernel(be):
                return F.scaled_dot_product_attention(qt, Kt, Vt, enable_gqa=True)
        try:
            row = dict(T=T, Hkv=HKV, D=D, group=GROUP, baseline=f"sdpa-{name}", ms_eager=timed(f), ms_graph_per_call=graph_ms(f))
        except Exception as e:
            print(f"T={T:8d} sdpa-{name}: unavailable ({type(e).__name__})", flush=True)
            continue
        rows.append(row)
        print(f"T={T:8d} sdpa-{name:9s} eager {row['ms_eager'] * 1e3:8.1f} us  graph/call {row['ms_graph_per_call'] * 1e3:8.1f} us", flush=True)
    del Kt, Vt
    for score, rho in [(sc, r) for sc in SCORES for r in [1.0] + RHOS]:
        c = SparsePageCache(HKV, T + 256, head_dim=D, group_size=GROUP, use_kernel=True, rho=rho, score=score, heads="max", pages="contiguous",
                            exact_read=0, summary_bits=16)          # the score kernels (fp16 summaries, max rule)
        c.prefill(K, V)
        row = dict(T=T, Hkv=HKV, D=D, group=GROUP, score=score, rho=rho, read_bits=c.read_bits())
        row["score_backend"] = "cuda" if c._uses_score_kernel(GROUP) else "torch"
        if rho < 1:
            ref, out = c.attend_ref(q), c.attend_kernel(q)
            row["out_rel_diff_vs_ref"] = float((out - ref).norm() / ref.norm())
        row["ms_eager"] = timed(lambda: c.attend_kernel(q))
        row["ms_graph_per_call"] = graph_ms(lambda: c.attend_kernel(q))
        if rho == 1.0:                                   # the score kernel alone (all pages; independent of rho)
            from sparsepage.ext import ext
            e, qs = ext(D), c._q(q)
            if not c._uses_score_kernel(GROUP):
                f_sc = lambda: c.scores[:, :c.npg].copy_(c._page_scores(qs))
            elif score == "final":
                f_sc = lambda: e.score_final(qs, c.mu, c.U, c.lamres, c.npg, c.sig, c.scores, None)
            else:
                f_sc = lambda: e.score(qs, qs, c.mu, c.U, c.lamres, c.mx, c.mn, c.npg, 1, 1, c.sig, c.scores, None)
            row["ms_graph_score_only"] = graph_ms(f_sc)
        rows.append(row)
        print(f"T={T:8d} {score:6s} rho={rho:4.2f} eager {row['ms_eager'] * 1e3:8.1f} us  graph/call {row['ms_graph_per_call'] * 1e3:8.1f} us"
              f"  bits/step {row['read_bits']:.2f}" + (f"  out vs ref {row['out_rel_diff_vs_ref']:.1e}" if rho < 1 else
                                                         f"  score {row['score_backend']} {row['ms_graph_score_only'] * 1e3:.1f} us"),
              flush=True)
        del c
        torch.cuda.empty_cache()
    del K, V
    torch.cuda.empty_cache()
suffix = "" if GROUP == 4 else f"_g{GROUP}"
out = os.environ.get("BENCH_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"bench_h{HKV}_d{D}{suffix}.json"))
json.dump(rows, open(out, "w"), indent=1)
print("SPARSEPAGE_BENCH_DONE")
