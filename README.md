<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Minerva-Laboratories/SparsePage/main/docs/assets/sparsepage-dark.png">
  <img alt="SparsePage" src="https://raw.githubusercontent.com/Minerva-Laboratories/SparsePage/main/docs/assets/sparsepage-light.png" width="520">
</picture>

### Decode attention that reads only the pages a query needs

Every 128-token page of the KV cache gets a small key summary. Each decode step scores all of them on the GPU,<br>
reads the top 20% of pages exactly and drops the rest. Nothing is trained. No host synchronization on the decode path.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-1d9bd1.svg)](https://github.com/Minerva-Laboratories/SparsePage/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d9bd1.svg)](https://github.com/Minerva-Laboratories/SparsePage/blob/main/pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/pytorch-2.4%2B-1d9bd1.svg)](https://github.com/Minerva-Laboratories/SparsePage/blob/main/pyproject.toml)
[![CUDA kernels](https://img.shields.io/badge/CUDA-score%20%C2%B7%20select%20%C2%B7%20pass%20%C2%B7%20combine-1d9bd1.svg)](https://github.com/Minerva-Laboratories/SparsePage/blob/main/src/sparsepage/csrc/sparsepage.cu)
[![Tests: 19 CPU + 34 GPU](https://img.shields.io/badge/tests-19%20CPU%20%2B%2034%20GPU-1baf7a.svg)](https://github.com/Minerva-Laboratories/SparsePage/blob/main/tests/test_sparsepage.py)
[![Part of: HgRT](https://img.shields.io/badge/part%20of-HgRT-2a78d6.svg)](https://github.com/Minerva-Laboratories/HgRT)

[**How a page is scored**](#how-a-page-is-scored) ·
[**Results**](#results) ·
[**Quickstart**](#quickstart) ·
[**Kernels**](#how-the-kernels-work) ·
[**Raw results**](https://github.com/Minerva-Laboratories/SparsePage/blob/main/results/README.md) ·
[**HgRT**](https://github.com/Minerva-Laboratories/HgRT) ·
[**FoveaKV**](https://github.com/Minerva-Laboratories/FoveaKV) ·
[**DepthSkip**](https://github.com/Minerva-Laboratories/DepthSkip)

</div>

---

At long context, decode attention is a memory-bandwidth problem: every step reads the whole KV cache for one query,
although most of the softmax mass sits on a small part of it. SparsePage keeps, for every 128-token page and KV head, a
summary of its keys (mean, the eight main covariance directions and an isotropic remainder). After the prefill it regroups
the keys once into clustered pages. At each decode step it:

1. **scores** every page from its summary: an estimate of the page's share of the attention mass, summed over the query
   heads of the GQA group;
2. **selects** the top `ceil(0.2 * pages)` pages per KV head on the GPU (page 0, the attention sinks, always);
3. **reads** those pages exactly, together with the exact recent window;
4. **drops** the rest. Their mass is neither read nor estimated.

Nothing is trained or fitted to data: summaries, clusters and selection come from the model's own keys and prefill queries,
and the kept fraction is the one budget the user sets. Contexts of up to 1024 tokens are read in full.

The method and its measurements are described in the preprint *SparsePage: Training-Free Sparse Decode Attention over
Clustered KV Pages for Any Model* (Minerva Laboratories).

This repository holds the method on bf16 pages: the CUDA kernels, the PyTorch reference, a Qwen3.5 harness, and the design
study that led to dropping the unread pages. The package defaults are the current read. The read of the first public version
(rank-2 score capped by Quest's bound, maximum over the query group, contiguous pages) stays selectable as `OLD_READ`.

> The project was first called **Riffle**. The raw result files in `results/` predate the rename and are kept as they
> were written; [`results/README.md`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/results/README.md) maps their scheme names to the rows below.

## The read, and its options

| part | default | option (older read: `OLD_READ`) |
|---|---|---|
| score (`score`) | `"final"`: rank-8 covariance + isotropic remainder, `sigma = 1`, no cap | `"capped"`: rank 2, `sigma = 0.5`, capped by Quest's min/max bound (old) |
| GQA group (`heads`) | `"sum"` of the normalised page masses | `"max"` of the per-head scores (old) |
| pages (`pages`) | `"clustered"`, in windows of `cluster_win = 16384` tokens | `"contiguous"` (old); `cluster_win=0` clusters the whole prefill at once |
| kept fraction (`rho`) | 0.2 | any (old: 0.1) |
| exact read (`exact_read`) | contexts up to 1024 tokens | 0 (old) |
| summaries (`summary_bits`) | fp32 | 4-bit codes, or fp16 (old) |

**Which measurements used what.** The preprint's quality numbers with the rank-8 score were taken with the `max` group rule,
fp16 summaries and clustering of the whole prefill. The `sum` rule is the current default; the preprint reports that against
`max` it gives slightly better perplexity on clustered Qwen3.5-0.8B and Qwen3-0.6B, slightly worse retrieval, and is worse
on Qwen3-4B. To run the measured configuration: `heads="max", summary_bits=16, cluster_win=0`.

## How a page is scored

Per page (128 tokens of one KV head), computed when the page leaves the exact window, and again if clustering reorders it
(`src/sparsepage/summaries.py`):

| summary | per page | meaning |
|---|---|---|
| `mu` | D | mean key |
| `U`, `lam` | 8 x D, 8 | top-8 covariance directions and their variances (6 steps of subspace iteration on the 128 centered keys, Gram-Schmidt, no solver call) |
| `res` | 1 | isotropic remainder of the variance: `(trace - sum lam) / (D - 8)` |

For each query head `g` of the KV head's group, with `q` already multiplied by the softmax scale `1/sqrt(D)`:

```text
est_g(p) = q.mu + sig/2 * ( sum_r lam_r (q.U_r)^2 + res * (|q|^2 - sum_r (q.U_r)^2) )     # second cumulant, sig = 1
Z_g      = exact mass of page 0 and the recent window  +  sum over the other pages of 128 * exp(est_g(p))
score(p) = log sum_g 128 * exp(est_g(p)) / Z_g ;   page 0 (attention sinks) = +inf          # "sum"
score(p) = max_g est_g(p)                                                                   # "max"
```

- `est` is the second-order cumulant expansion of `log mean_k exp(q.k)` for keys with mean `mu` and covariance
  `U diag(lam) U^T + res (I - U U^T)`; `sig = 1` is the exact value for Gaussian keys.
- With `"sum"`, each head's page masses are normalised before they are added, so a head counts by where its own attention
  goes and not by the size of its logits. The query heads of a group share one selection.
- The older capped score adds Quest's bound `ub = sum_d max(q_d mx_d, q_d mn_d)` and takes `min(est, ub)`. A page's mean
  logit never exceeds the bound, so the cap can only act through the covariance term.

The top `m = min(pages, max(1, ceil(rho * pages)))` pages per KV head are opened (page 0 counts toward `m`), read in bf16
and merged in one softmax with the exact recent window (between `window` and `window + 127` tokens). Everything else is
skipped.

### Clustered pages

After the prefill, the keys of each KV head (page 0 excepted) are regrouped into balanced clusters of exactly 128 tokens,
in the query metric `E[qq^T]^(1/2)` estimated from the prefill's own queries. K and V are stored permuted, so each cluster
is one page. Keys are post-RoPE, so attention does not depend on the storage order, and the paged pass is unchanged. Call
`after_prefill(qm)` for this; without it the pages stay contiguous. Windows completed during decoding are clustered with
the prefill's metric.

## Results

### Clustered pages with the rank-8 score (preprint; `max` rule)

Qwen3.5-0.8B (6 full-attention layers), 14 documents per length, ΔPPL against the full bf16 cache, `rho` as the fraction of
pages kept; clustering of the whole prefill, fp16 summaries.

| pages kept | 32K | 64K | 128K | 256K | bits read per K/V element at 256K (full: 16) |
|---|---:|---:|---:|---:|---:|
| contiguous 20% | +1.48% | +1.45% | +0.94% | +0.41% | 3.77 |
| clustered 10% | +1.05% | +0.50% | +0.47% | +0.27% | 2.18 |
| clustered 20% | +0.26% | +0.20% | +0.13% | +0.00% | 3.77 |

Clustered 20% finds as many RULER-style needles as full attention at 128K and 256K (our reimplementation of the needle
tasks). Clustering took about 25 s per 256K document in the unoptimised PyTorch implementation. The raw files of these runs
are not in this repository.

On dense Qwen3-8B at 10% of the pages, with the **older rank-2 score**, clustered pages give -0.2% / -0.9% perplexity at
16K / 32K against +0.8% / +2.0% for contiguous pages, and retrieve 39 of 40 multi-key needles (full attention: 40).

The preprint evaluates nine checkpoints from four families (Qwen3 0.6B, 4B, 8B; Granite-3.3 2B, 8B; Ministral-3-8B; the
Qwen3.5 hybrids 0.8B, 2B, 9B), all GQA with head sizes 64, 128 and 256; several of those tables use the older score. MLA,
sliding-window and plain multi-head models have not been run.

### Latency per attention call with the rank-8 score (preprint; `max` rule)

`experiments/bench.py`, RTX 4050 laptop GPU, synthetic bf16 caches, contiguous pages, fp16 summaries, inside a CUDA graph,
against PyTorch SDPA over the whole cache (µs per call).

| KV heads x D | context | SDPA | 5% | 10% | 20% | speedup at 10% |
|---|---:|---:|---:|---:|---:|---:|
| 8 x 128 | 32K | 720 | 68 | 81 | 189 | 8.9x |
| 8 x 128 | 128K | 2863 | 309 | 462 | 798 | 6.2x |
| 4 x 256 | 32K | 838 | 73 | 93 | 237 | 9.0x |
| 4 x 256 | 128K | 2882 | 345 | 518 | 874 | 5.6x |

The default `sum` rule with fp32 summaries scores pages with PyTorch ops on the GPU instead of the score kernel; its latency
has not been measured. Per-step summary updates and clustering are not included in these times.

### Memory mode (preprint; measured in pieces, not part of this package)

Keeping the pages in host memory and only the summaries on the GPU trades decode speed for context length. 4-bit summaries
change the NLL per token by at most 0.0003 against fp16 at 10% and 20% kept (Qwen3.5-0.8B) and take 0.29 GiB at 1M tokens
for Qwen3.5-9B shapes, against 32 GiB for the bf16 cache. A page cache of 40% of the pages hits 0.88 of the selections at
10% kept. A zero-copy gather reaches the laptop's PCIe rate, 6.7 GB/s. With bf16 pages the transfer dominates, and the mode
has not been measured end to end.

### Older read: latency on Jetson AGX Orin (bf16 pages)

Jetson AGX Orin 64 GB, power mode MODE_50W, batch 1. `experiments/bench.py`: synthetic caches with topic means drifting
every 512 tokens, 4 KV heads x 4 query heads, head_dim 256, median of 30 runs, the older capped score. "All pages" is
`rho = 1` with the same kernels, scoring included. "Graph" is the time per call inside a CUDA graph of 8 calls.

| context | all pages (graph) | **10% (graph)** | 20% (graph) | all pages (eager) | 10% (eager) | 20% (eager) | bits / value / step at 10% / 20% / all |
|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | 1.94 ms | **0.36 ms** (5.4x) | 0.65 ms (3.0x) | 2.00 ms | 0.49 ms | 0.65 ms | 2.00 / 3.56 / 16.31 |
| 128K | 5.57 ms | **1.13 ms** (4.9x) | 1.89 ms (3.0x) | 8.16 ms | 1.15 ms | 1.81 ms | 1.94 / 3.53 / 16.31 |
| 256K | 11.12 ms | **2.11 ms** (5.3x) | 2.97 ms (3.7x) | 15.90 ms | 2.06 ms | 3.43 ms | 1.92 / 3.52 / 16.31 |

<sub>Source: [`results/bench_h4_d256.json`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/results/bench_h4_d256.json) (fields `ms_graph_per_call`, `ms_eager`,
`read_bits`; speedups are against "all pages" in the graph). Bits count K and V of the opened pages and the window in
bf16, plus every page's summaries, per cached value. Kernel output against the PyTorch reference: relative difference
1.2e-6 to 1.3e-6 on every row (`out_rel_diff_vs_ref`). The file was written before the rename; it has no scheme
names.</sub>

At 10% the call costs about a fifth of the all-pages call, not a tenth: every page is still scored, and the sink page
and the recent window are always read.

### Design study: drop vs estimate

Before the kernels, a Barnes-Hut-style tree over the keys (`src/sparsepage/research/tree.py`) tested whether the mass of
the unread keys has to be estimated. Protocol: Qwen3.5-9B, exact prefill, 256 tokens teacher-forced through the cache,
prose (WikiText-2) and code (`transformers` sources), 3 documents per length (64K: 2 prose documents); ΔPPL against
exact attention. Selection here is over **64-token k-means nodes** (clustered in the query metric), not contiguous
pages. "Compute vs dense" counts exact tokens plus node evaluations in token equivalents.

| scheme | compute vs dense | 16K | 32K | 64K |
|---|---:|---:|---:|---:|
| tree, open 10%, unopened nodes estimated | 0.17 | +0.29% | -0.10% | -0.19% |
| tree, open 20%, unopened estimated | 0.27 | +0.25% | +0.06% | +0.02% |
| tree, two-level (children of the 6 heaviest parents), open 20%, estimated | 0.23 | +0.46% | -0.07% | - |
| **open 20%, unopened dropped** | 0.27 | **+0.02%** | **-0.31%** | **-0.02%** |
| Quest, 5% of pages (min/max bound only) | 0.18 | +1.15% | +0.60% | +0.32% |
| Quest, 15% of pages | 0.28 | +0.39% | -0.34% | -0.05% |
| FoveaKV, 5% hot (reads every token at 2 bits; reference) | 1.00 | +0.34% | +0.18% | +0.39% |

<sub>Source: [`results/research/tree_ppl_qwen3.5-9b.jsonl`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/results/research/tree_ppl_qwen3.5-9b.jsonl), mean over
documents of `exp(nll - nll_bf16) - 1`. The file was produced in FoveaKV's harness before the rename and uses that
harness's names (`tree-flat-r10`, `tree-flat-r20`, `tree-pp6-r20`, `drop-flat-r20`, `quest5`, `quest15`, `dyn5`); see
[`results/README.md`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/results/README.md). With 2-3 documents per cell, differences of a few tenths of a percent are
within noise.</sub>

At 10-20% kept, estimating the unopened mass bought nothing over dropping it, so SparsePage drops it. The preprint reports
that at 2% kept, estimating does better than dropping. That removes the value summaries
and the work on unopened nodes, and leaves one exact softmax over the opened pages and the window.

### Older read in HgRT, on FoveaKV pages

With the same score / select / combine kernels on contiguous FoveaKV 4-bit pages (HgRT's stack, synthetic caches, 4 KV
heads, CUDA graph of 8 calls), an attention call takes **0.36 / 0.79 / 1.45 ms** at 32K / 128K / 256K at 10% (HgRT
reports 2.57 ms at 256K in a rerun), against 5.5 / 21.5 / 42.3 ms for an exact bf16 kernel. On Qwen3.5-9B (16K and
32K, prose and code, 3 documents each) the stack gives ΔPPL **+0.21% at 20%** (1.27 bits read per value per step) and
**+0.63% at 10%** (0.86 bits). At 10%, the covariance + bound score is slightly better than the bound alone (+0.85%),
but the confidence intervals overlap.

<sub>Source: the previous version of this README and the [HgRT README](https://github.com/Minerva-Laboratories/HgRT)
(`experiments/stack_bench.py`, `experiments/stack_ppl.py`, `results/qwen3.5-9b/stack_ppl.jsonl` in that repository).
The exact bf16 kernel there is a different kernel from the "all pages" column above.</sub>

### Not measured yet

The current default configuration (`sum` rule, fp32 summaries, 16K clustering windows) has not been measured end to end with
this package, and its latency has not been timed. `experiments/eval_ppl.py` (schemes `final10`, `final20`) is the harness.

## Quickstart

```bash
git clone https://github.com/Minerva-Laboratories/SparsePage && cd SparsePage
pip install -e .                 # torch, numpy; the kernels build on first use (nvcc matching torch's CUDA)
pip install -e ".[eval,test]"    # + transformers, pyarrow (Qwen3.5 harness) and pytest
```

One `SparsePageCache` per full-attention layer:

```python
import torch
from sparsepage import SparsePageCache, query_metric

Hkv, D, T = 4, 256, 4096                                # Qwen3.5-9B shapes: 4 KV heads, 16 query heads, head_dim 256
dev = "cuda" if torch.cuda.is_available() else "cpu"
k, v = torch.randn(T, Hkv, D, device=dev), torch.randn(T, Hkv, D, device=dev)   # post-RoPE keys and values of the prompt
q_prompt = torch.randn(Hkv * 4, T, D, device=dev)       # the prompt's queries, post-RoPE

c = SparsePageCache(Hkv, Tmax=8192, head_dim=D, device=dev)
c.prefill(k, v)
c.after_prefill(query_metric(q_prompt, Hkv))            # clustered pages

c.append(k[:1], v[:1])                                  # (1, Hkv, D) per decoded token
out = c.attend(q_prompt[:, -1])                         # (Hkv * 4, D) unscaled -> (Hkv * 4, D) float32
```

The older read: `SparsePageCache(Hkv, Tmax, head_dim=D, **OLD_READ)`. The full signature (`src/sparsepage/cache.py`):

```python
SparsePageCache(Hkv, Tmax, head_dim=256, rho=0.2, cov=True, bound=None, sig=None, window=128, device="cuda",
                use_kernel=None, score=None, heads=None, pages="clustered", exact_read=1024, summary_bits=None,
                cluster_win=16384, *, group_size=None, head_map=None, scale=None,
                seed_policy="legacy", stable_pages=False, budget_rule="legacy")
```

| argument | meaning |
|---|---|
| `Hkv`, `Tmax`, `head_dim` | KV heads, logical capacity in tokens, key and value width. Storage rounds up to pages, while writes stop at `Tmax` |
| `rho` | fraction of summarized pages opened per step; `1.0` opens all pages (exact attention) |
| `score`, `heads`, `pages`, `cluster_win`, `exact_read`, `summary_bits` | see [the options](#the-read-and-its-options); `None` picks the value that goes with the score |
| `cov`, `bound`, `sig` | ablation switches of the score; passing `bound=True` or `cov=False` selects the capped score |
| `window` | minimum exact recent window in tokens (a multiple of 128) |
| `device`, `use_kernel` | `None` selects CUDA for widths 64, 96, 128, 192 and 256 on CUDA devices. Other shapes use PyTorch. `True` requires a supported CUDA configuration |
| `group_size`, `head_map` | Infer the number of queries per KV head or require a specific count. Pass a list of KV indices in model query order for interleaved groups |
| `mode`, `stage` | `"compute"` keeps all bf16 pages on device. `"memory"` archives retired pages on the host. Pass a `PageStage` to reuse bounded GPU scratch across layers |
| `query_tile`, `coalesced_keys` | CUDA reads four query heads per tile by default. Set `query_tile=8` to use eight. Set `coalesced_keys=True` for contiguous key loads through shared memory. These options leave the model's query grouping and page budget unchanged |
| `scale` | Query multiplier, normally `head_dim ** -0.5`. Pass 1 for queries that already include the model scale |
| `seed_policy` | `legacy` assigns subspace starts by batch slot. `shared_v1` uses a common starting basis for every page |
| `stable_pages` | `True` reserves page zero, breaks score ties by lower page ID and reads pages in ascending order |
| `budget_rule` | `legacy` uses floating point. `decimal` computes the ceiling from the decimal spelling of the keep fraction |

For example, with two KV heads and interleaved query heads, pass `head_map=[0, 1, 0, 1]` to both the cache and
`query_metric`. The cache restores the output to model order. Every KV head must have the same number of queries.

The opt-in `from sparsepage import SHARED_V1` preset combines the shared start, stable page order and decimal budget.
Use it as `SparsePageCache(Hkv, Tmax, head_dim=D, **SHARED_V1)` and record the policy with the run. Rebuild summaries
when changing policies. A different basis can change selected pages and a different read order can change rounding.
For the Qwen runner, `prefill(ids, chunk=509, global_stride=True)` samples every fourth query from the beginning of
the prompt across chunk boundaries. Chunked floating-point reductions can still round differently.

Other entry points: `attend_kernel(q)` and `attend_ref(q)` (force one path), `page_scores(q)` (the `(Hkv, pages)`
scores), `n_open()`, `read_bits()` (bits read per cached value per step), `last_sel` (pages chosen by the last
reference call).

**Qwen3.5 end to end.** `sparsepage.qwen.Runner` runs Qwen3.5's layers directly (Gated DeltaNet + full attention), with
any object that has `prefill(k, v)`, `append(k, v)` and `attend(q)` as the attention cache (and optionally
`after_prefill(qm)`). The model must be a local directory or already in the Hugging Face hub cache (it is not downloaded);
WikiText-2 is read from the hub cache too.

```bash
python experiments/bench.py       # latency of the two score kernels, writes results/bench_h4_d256.json
python experiments/eval_ppl.py    # perplexity vs exact attention, writes results/qwen3.5-9b/ppl.jsonl (resumable)
```

## How the kernels work

`src/sparsepage/csrc/sparsepage.cu`, built once per head_dim by `torch.utils.cpp_extension.load`
(`src/sparsepage/ext.py`). Selection covers the whole query group once per KV head. For a group of size G, the
reader reuses the selection across ceil(G / query_tile) tiles, including a partial final tile. Only groups of four with matching rank, fp16 summaries,
`max` aggregation and legacy ordering use the specialized CUDA score. Other cases compute scores with PyTorch on
the same device. The low-level reader expects a list of valid, complete pages from the current cache. An empty
list cannot describe a nonzero paged read. Each CUDA block checks its page IDs on every replay. A negative ID
or an ID outside the complete pages of the allocation produces a NaN output for the affected KV head. The
selector remains responsible for excluding pages that have capacity but contain no live tokens.

| kernel | launch | what it does |
|---|---|---|
| `score` (capped) | (≤ 48, Hkv) blocks of 4 warps | warps grid-stride over pages; each warp keeps its KV head's 4 queries and their norms in registers, so the work per page is five vector loads per lane (`mu`, `U_1`, `U_2`, `mx`, `mn`, fp16) and warp reductions. Writes one fp32 score per page, `+inf` for page 0. |
| `score_final` (rank 8, `max`, fp16 summaries) | (≤ 48, Hkv) blocks of 4 warps | the same page walk over `mu` and `U_1..U_8`; no per-channel max/min. Used with `heads="max", summary_bits=16`; the other final-score settings are computed with PyTorch ops on the device. |
| `select` | Hkv blocks of 1024 threads | top-m per KV head by radix select: scores mapped to order-preserving 32-bit keys in shared memory, four rounds of 8-bit histograms find the m-th key, then a compaction writes exactly m page indices (ties included up to m). No sort, no host sync. |
| `pass_`, `pass_tiled` | (blocks, Hkv, ceil(G / query_tile)) of 4 warps | A split-K read processes a token range or a page list. Each block computes up to four or eight queries, keeps the reference accumulation order and writes one partial maximum, denominator and value vector per query. |
| `combine` | Hkv·G blocks of D threads | merges the two partial sets (opened pages, window) into the output; the first set may be in a transformed domain and is rotated back by an optional `R` (`acc @ R`). |

**Storage modes.** Both modes compute the same summaries and select a single ordered list per KV head.
In compute mode, the CUDA reader addresses that list directly in device memory. Memory mode stores retired
bf16 KV pages in pinned host RAM. The first page and the recent tokens stay on the device, alongside the
summaries and a reusable staging buffer. The exact prefix can grow to `exact_read` tokens before sparse
decode starts. When the prefix grows past this point, the buffer for the exact region is reused for the
recent window. A retirement copies each closed page once, while clustering can reload and reorder a segment.

```python
from sparsepage import PageStage, SparsePageCache

stage = PageStage(Hkv=2, head_dim=256, pages=32, device="cuda")
cache = SparsePageCache(2, 131072, 256, mode="memory", stage=stage, device="cuda")
```

Use a shared stage only for sequential attention calls on the same CUDA stream. Its capacity is per KV
head. Each transfer covers one or more complete split-K blocks so the partial sums and their combination
keep the resident order. A stage smaller than a single required block raises an error. The default stage
fits a full block even at a keep fraction of one. The host reader loads each selected page from host RAM
once per step, except for page zero, which comes from the local copy. Head grouping changes the work on
the GPU without multiplying these transfers. A stage of S pages per head uses `4 * Hkv * S * 128 * head_dim`
bytes. Allocate pinned memory only when the archive fits in host RAM.

In memory mode `cache.k` and `cache.v` contain only the retired prefix through `cache.npg * 128` on the
host. Wait for device work to complete before inspecting these tensors on the CPU. Use the cache methods
for writes and reads. The reference path for unsupported widths gathers the selection on the host and
synchronizes. Only the CUDA path supports asynchronous capture. Build the optional `host_ext()` from
`sparsepage.ext` in addition to the width-specific reader before capturing a memory-mode decode.

**Graph capture.** No kernel reads a value back to the host. `SparsePageCache.attend_kernel` passes the page count and
`m` from the host, so a graph captured from it is valid for the cache length at capture time (this is what
`experiments/bench.py` and the graph test replay). For a graph that stays valid while the cache grows, `score` and
`select` also take the page count as a device tensor (`npg_dev`); `select` then derives `m = ceil(rho * npg)` on the
GPU and publishes the `m * 128` selected tokens (`ntok_dev`) for the paged pass. HgRT's decode step uses this path.

**Quantized pages.** The capped `score` takes the query twice: `q_s` in the domain of the summaries (`mu`, `U`) and `q_b` in the
domain of the bound (`mx`, `mn`). They are the same tensor on bf16 pages; on rotated pages (FoveaKV) they differ, and
`combine`'s `R` rotates the paged result back.

**Summaries.** Pages are summarized in PyTorch when they leave the window (`summarize`). The covariance directions use
subspace iteration from a cached seeded start with Gram-Schmidt instead of `torch.linalg.qr` (same subspace; column signs
may differ, and scores never see them), so no cuSOLVER call is needed.

## Environment variables

| variable | used by | default |
|---|---|---|
| `SPARSEPAGE_BUILD_DIR` | `ext.py`: where the JIT-built kernels are cached | `~/.cache/sparsepage` |
| `TORCH_CUDA_ARCH_LIST` | `ext.py`: target architecture; if unset, set to the local GPU's compute capability | local GPU |
| `HF_HUB_CACHE` | `qwen.py`: where models and WikiText-2 are looked up | `~/.cache/huggingface/hub` |
| `SPARSEPAGE_MODEL` | `eval_ppl.py` | `Qwen/Qwen3.5-9B` |
| `SPARSEPAGE_LENS`, `SPARSEPAGE_NDOC`, `SPARSEPAGE_N` | `eval_ppl.py`: context lengths, documents per length, decoded tokens | `16384,32768`, `3`, `256` |
| `SPARSEPAGE_SRCS` | `eval_ppl.py`: text sources | `prose,code` |
| `SPARSEPAGE_SCHEMES` | `eval_ppl.py`: schemes to run (also available: `tree-flat-r10`, `tree-drop-r20`) | `exact,final20,sparsepage5,sparsepage10,sparsepage20,sparsepage10-bound,sparsepage10-mean` (`sparsepage*`: the older read) |
| `SPARSEPAGE_OUT` | `eval_ppl.py`: output file (appended to, resumable) | `results/<model>/ppl.jsonl` |
| `BENCH_HKV`, `BENCH_D` | `bench.py`: KV heads, head_dim | `4`, `256` |
| `BENCH_CTX`, `BENCH_RHO` | `bench.py`: context lengths, opened fractions | `32768,131072,262144`, `0.1,0.2` |
| `BENCH_OUT` | `bench.py`: output file | `results/bench_h<HKV>_d<D>.json` |
| `GLANCE_RK` | `summaries.py`: default covariance rank (the score kernels need 8 for `final`, 2 for `capped`) | `8` |
| `TITLE_CHROME` | `scripts/make_title.py`: headless Chromium for the PNG title art | Playwright's, else `google-chrome` |

## Repository layout

```text
src/sparsepage/
  csrc/sparsepage.cu     score, select, paged pass, combine (CUDA)
  ext.py                 JIT build of the kernels, once per head_dim
  summaries.py           page summaries and the reference score
  clustered.py           balanced clustering in the query metric
  cache.py               SparsePageCache: kernel path + PyTorch reference
  qwen.py                Qwen3.5 decode harness (any cache in the loop), prose and code texts
  research/tree.py       Barnes-Hut tree over the keys: the design study (PyTorch)
experiments/
  bench.py               latency per attention call, eager and in a CUDA graph
  eval_ppl.py            end-to-end perplexity on Qwen3.5 against exact attention
results/                 raw outputs (see results/README.md)
tests/                   CPU tests (defaults = the final read; both reads); -m gpu: kernels vs reference, graph capture
scripts/make_title.py    the title artwork in docs/assets/
```

## Testing

```bash
python -m pytest -q -m "not gpu"   # 19 CPU tests
python -m pytest -q                # + 34 GPU tests (build the kernels)
```

The CPU tests check that the defaults are the final read and the older one is selectable; the `sum` rule against its formula
written out; clustering (a permutation within windows that leaves attention over all pages unchanged); the exact read; the
summary formats; that subspace iteration recovers a planted subspace; that `rho = 1` equals dense attention; and
token-by-token appends against a single prefill. The GPU tests compare scores, selected page sets and outputs with the
reference (head_dim 128 and 256) and replay a captured CUDA graph.

## Related work and what is new

Page selection by summaries is established: Quest (arXiv:2406.10774; min/max bound, top pages), ArkVale (page digests,
NeurIPS 2024), InfLLM, LServe (arXiv:2502.14866; hierarchical query-centric page selection with fused kernels), and
cluster-based variants that also approximate the unselected keys: Multipole Attention (arXiv:2506.13059), RetroInfer
(arXiv:2505.02922), ClusterKV, MagicPIG.

What SparsePage adds:

- a second-cumulant (low-rank plus isotropic covariance) estimate of each page's log-mass, with no bound;
- pages formed by clustering each KV head's keys in the query metric, which keeps the paged layout;
- the unselected pages are dropped;
- selection on the GPU with optional device-side counts, and kernels that compose with quantized, rotated pages.

## Related repositories

| repository | role |
|---|---|
| [HgRT](https://github.com/Minerva-Laboratories/HgRT) | the long-context stack: DepthSkip prefill, then FoveaKV pages + page selection in one CUDA-graph decode step; includes this repository as `third_party/sparsepage`. Its `stack<keep%>` cache runs the older read |
| [FoveaKV](https://github.com/Minerva-Laboratories/FoveaKV) | 2-bit KV cache with 2-bit residuals for the attended tokens; the SparsePage kernels are adapted from its decode kernels, and the tree study ran in its harness |
| [DepthSkip](https://github.com/Minerva-Laboratories/DepthSkip) | training-free layer skipping for the prompt pass |

## Limitations

- **Shapes.** One sequence per cache, equal-sized query groups, equal K and V widths, and bf16 pages of 128
  tokens. The approximation requires a rank below the key width. Packed 4-bit summaries require even widths.
- **The default configuration** is not measured end to end yet (see [Not measured yet](#not-measured-yet)).
- **Latencies** are single attention calls on synthetic caches, not full decode steps.
- **Clustering** costs host time after the prefill and copies the keys and values it reorders.
- **Dropped mass is gone.** Pages outside the selection contribute nothing. This was harmless in the tests above
  (perplexity on prose and code); tasks that need many scattered tokens at once may need a larger `rho`.
- **Scoring with the default `sum` rule and summaries run in PyTorch**, not in a fused kernel, and the cache's write path decides on the host when a page is
  summarized.

## License

Apache-2.0, see [`LICENSE`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/LICENSE) and [`NOTICE`](https://github.com/Minerva-Laboratories/SparsePage/blob/main/NOTICE). The page-selection and paged-attention CUDA kernels are
adapted from the FoveaKV decode kernels (Minerva Laboratories), and the Qwen3.5 harness from FoveaKV's evaluation
harness.
