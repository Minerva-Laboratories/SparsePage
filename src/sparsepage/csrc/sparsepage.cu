// SparsePage decode kernels (batch 1, 4- or 8-query tiles, head_dim D = SP_HEAD_DIM in {64, 96, 128, 192, 256}).
//
//   score   : warps grid-stride over pages, each keeping its head's queries in registers; score of a page for a KV head
//             = max over its G query heads of
//             min(q_s . mu + sig/2 (sum_r lam_r (q_s . U_r)^2 + res (|q_s|^2 - sum_r (q_s . U_r)^2)),   [cov]
//                 sum_d max(q_b,d mx_d, q_b,d mn_d))                                                  [bound]
//             q_s lives in the summaries' domain (mu, U), q_b in the bound's domain (mx, mn); they are the same tensor
//             unless the pages are stored in a transformed (e.g. rotated) domain. Page 0 (attention sinks) = +inf.
//             This is the earlier score (RK = 2, sig 0.5, capped), kept so the paper's latency numbers stay reproducible.
//   score_final : the final score (RK = 8, sig 1, no cap): max over the G query heads of
//             q . mu + sig/2 (sum_r lam_r (q . U_r)^2 + res (|q|^2 - sum_r (q . U_r)^2)); no per-channel max/min read.
//             Warp per page, queries in registers; the 36 dot products (mu + 8 directions, x 4 heads) are reduced with a
//             butterfly reduce-scatter (31 shuffles for 32 of them) + 4 warp sums instead of 36 x 5 shuffles.
//   select  : top-m pages per KV head, radix select (4 x 8-bit digits) in shared memory + compaction; no host sync.
//             With npg_dev the page count is read on the GPU, m = clamp(ceil(rho npg), 1, npg) is derived there and
//             m * PAGE is published to ntok_dev, so score + select can be captured once and replayed as the page count grows
//             (npg passed from the host is then the capacity that sizes the grid and shared memory).
//   pass    : split-K flash-decoding over bf16 K/V (Hkv, Tcap, D): token range [t0, t0+n) or a page list
//             pages[h][i] (n = 128 m). Lane-per-token logits over 32-token tiles, dims-parallel values.
//             Writes partials (m, l, acc) per (block, h, g).
//   combine : merges two partial sets (pages, window); the first may be in a transformed domain (acc @ R), R optional.
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>

#ifndef SP_HEAD_DIM
#define SP_HEAD_DIM 256
#endif
constexpr int D = SP_HEAD_DIM;
static_assert(D == 64 || D == 96 || D == 128 || D == 192 || D == 256, "unsupported head_dim");
constexpr int G = 4;  // score specialisation and default reader tile
constexpr int LD = D / 32;
constexpr int WARPS = 4;
constexpr int TILE = 32;
constexpr int PAGE = 128;
constexpr int RK = 2;
constexpr int RKF = 8;                       // rank of the final score
static_assert(G * RKF == 32, "score_final_k reduce-scatters G x (mu + RKF - 1 directions) = 32 dot products");

template <typename T> __device__ __forceinline__ void load_lane16(const T* src, T* dst) {
  if constexpr (LD == 8) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
  else if constexpr (LD == 4) *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
  else {
#pragma unroll
    for (int i = 0; i < LD; i++) dst[i] = src[i];
  }
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
  return x;
}

// ------------------------------------------------------------------------------------------- page scores
__global__ void score_k(const float* qs, const float* qb, const __half* mu, const __half* U, const float* lamres,
                        const __half* kmx, const __half* kmn, int npg, int npg_cap, int cov, int bound, float sig,
                        float* scores, const int* npg_dev) {
  // grid-stride over pages: each warp keeps its head's queries (and their norms) in registers and scores many
  // pages, so the per-page work is the five 16-byte loads and the reductions, not reloading q
  const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (npg_dev) npg = max(0, min(npg, *npg_dev));
  float ql[G][LD], qbl[G][LD], qn[G];
#pragma unroll
  for (int g = 0; g < G; g++) {
    float n = 0.f;
#pragma unroll
    for (int i = 0; i < LD; i++) {
      ql[g][i] = qs[(h * G + g) * D + lane * LD + i];
      qbl[g][i] = qb[(h * G + g) * D + lane * LD + i];
      n += ql[g][i] * ql[g][i];
    }
    qn[g] = cov ? warp_sum(n) : 0.f;
  }
  for (int pg = blockIdx.x * WARPS + w; pg < npg; pg += gridDim.x * WARPS) {
    const size_t prow = (size_t)h * npg_cap + pg;
    float a[G], z0[G], z1[G], ub[G];
    __half m[LD];
    load_lane16(mu + prow * D + lane * LD, m);
#pragma unroll
    for (int g = 0; g < G; g++) {
      a[g] = 0.f; z0[g] = 0.f; z1[g] = 0.f; ub[g] = 0.f;
#pragma unroll
      for (int i = 0; i < LD; i++) a[g] += ql[g][i] * __half2float(m[i]);
    }
    if (cov) {
      __half u0[LD], u1[LD];
      load_lane16(U + (prow * RK + 0) * D + lane * LD, u0);
      load_lane16(U + (prow * RK + 1) * D + lane * LD, u1);
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < LD; i++) { z0[g] += ql[g][i] * __half2float(u0[i]); z1[g] += ql[g][i] * __half2float(u1[i]); }
    }
    if (bound) {
      __half mx[LD], mn[LD];
      load_lane16(kmx + prow * D + lane * LD, mx);
      load_lane16(kmn + prow * D + lane * LD, mn);
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < LD; i++)
          ub[g] += fmaxf(qbl[g][i] * __half2float(mx[i]), qbl[g][i] * __half2float(mn[i]));
    }
    float best = -INFINITY;
    const float* lr = lamres + prow * (RK + 1);
#pragma unroll
    for (int g = 0; g < G; g++) {
      float est = warp_sum(a[g]);
      if (cov) {
        const float y0 = warp_sum(z0[g]), y1 = warp_sum(z1[g]);
        est += 0.5f * sig * (lr[0] * y0 * y0 + lr[1] * y1 * y1 + lr[2] * (qn[g] - y0 * y0 - y1 * y1));
      }
      if (bound) est = fminf(est, warp_sum(ub[g]));
      best = fmaxf(best, est);
    }
    if (lane == 0) scores[prow] = (pg == 0) ? INFINITY : best;
  }
}

// ------------------------------------------------------------------------------------------- final page scores
template <int S> __device__ __forceinline__ void rs_stage(float* v, int lane) {
  const bool up = lane & S;
#pragma unroll
  for (int i = 0; i < S; i++) {
    const float send = up ? v[i] : v[i + S];
    const float keep = up ? v[i + S] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffff, send, S);
  }
}

// mu (Hkv, npg_cap, D) fp16, U (Hkv, npg_cap, RKF, D) fp16, lamres (Hkv, npg_cap, RKF + 1) fp32 = [lam_1..lam_RKF, res].
// est_g = q_g.mu + sig/2 (sum_r (lam_r - res) y_gr^2 + res |q_g|^2), y_gr = q_g.U_r (same as the formula above).
__global__ void __launch_bounds__(32 * WARPS) score_final_k(const float* __restrict__ qs, const __half* __restrict__ mu,
                                                           const __half* __restrict__ U, const float* __restrict__ lamres,
                                                           int npg, int npg_cap, float sig, float* __restrict__ scores,
                                                           const int* npg_dev) {
  const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (npg_dev) npg = max(0, min(npg, *npg_dev));
  float ql[G][LD], qn[G];
#pragma unroll
  for (int g = 0; g < G; g++) {
    float n = 0.f;
#pragma unroll
    for (int i = 0; i < LD; i++) { ql[g][i] = qs[(h * G + g) * D + lane * LD + i]; n += ql[g][i] * ql[g][i]; }
    qn[g] = warp_sum(n);
  }
  const int vec_l = lane >> 2, g_l = lane & 3;     // after the reduce-scatter lane l holds vector l/4 (0 = mu, k = U_{k-1}), head l%4
  float qn_l = qn[0];
#pragma unroll
  for (int g = 1; g < G; g++) if (g_l == g) qn_l = qn[g];
  for (int pg = blockIdx.x * WARPS + w; pg < npg; pg += gridDim.x * WARPS) {
    const size_t prow = (size_t)h * npg_cap + pg;
    float v[32], e[G];                             // v[k * G + g]: partial q_g . (mu, U_0 .. U_6)[k]; e[g]: q_g . U_7
#pragma unroll
    for (int k = 0; k <= RKF; k++) {
      __half x[LD];
      load_lane16((k == 0 ? mu + prow * D : U + (prow * RKF + (k - 1)) * D) + lane * LD, x);
#pragma unroll
      for (int g = 0; g < G; g++) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < LD; i++) a += ql[g][i] * __half2float(x[i]);
        if (k < RKF) v[k * G + g] = a; else e[g] = a;
      }
    }
    // butterfly reduce-scatter: lane l ends with the warp sum of v[l] (stages as templates so every index is a
    // compile-time constant and v stays in registers; a runtime-stride loop put v on the stack)
    rs_stage<16>(v, lane); rs_stage<8>(v, lane); rs_stage<4>(v, lane); rs_stage<2>(v, lane); rs_stage<1>(v, lane);
    const float* lr = lamres + prow * (RKF + 1);
    const float res = lr[RKF];
    const float z = v[0];
    float t = (vec_l == 0) ? z : 0.5f * sig * (lr[vec_l - 1] - res) * z * z;
    float y7[G];
#pragma unroll
    for (int g = 0; g < G; g++) y7[g] = warp_sum(e[g]);
    if (vec_l == 0) {
      float yy = y7[0];
#pragma unroll
      for (int g = 1; g < G; g++) if (g_l == g) yy = y7[g];
      t += 0.5f * sig * ((lr[RKF - 1] - res) * yy * yy + res * qn_l);
    }
    t += __shfl_xor_sync(0xffffffff, t, 4);
    t += __shfl_xor_sync(0xffffffff, t, 8);
    t += __shfl_xor_sync(0xffffffff, t, 16);       // every lane: est of head l%4
    t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, 1));
    t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, 2));
    if (lane == 0) scores[prow] = (pg == 0) ? INFINITY : t;
  }
}

// ------------------------------------------------------------------------------------------- top-m select
__device__ __forceinline__ unsigned fkey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void select_k(const float* scores, int npg, int npg_cap, int m, int* sel, int sel_stride,
                         const int* npg_dev, double rho, int* ntok_dev) {
  extern __shared__ unsigned keys[];
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_mask, s_rem, s_cnt, s_eq;
  const int h = blockIdx.x;
  if (npg_dev) {                         // counts on the GPU: m = clamp(ceil(rho npg), 1, npg); publish m * PAGE tokens
    npg = max(0, min(npg, *npg_dev));
    m = min(npg, max(1, (int)ceil(rho * (double)npg)));   // same as Python ceil(rho * npg)
    if (h == 0 && threadIdx.x == 0 && ntok_dev) *ntok_dev = m * PAGE;
  }
  for (int i = threadIdx.x; i < npg; i += blockDim.x) keys[i] = fkey(scores[(size_t)h * npg_cap + i]);
  if (threadIdx.x == 0) { s_prefix = 0u; s_mask = 0u; s_rem = (unsigned)m; s_cnt = 0u; s_eq = 0u; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    const unsigned pre = s_prefix, msk = s_mask;
    for (int i = threadIdx.x; i < npg; i += blockDim.x)
      if ((keys[i] & msk) == pre) atomicAdd(&hist[(keys[i] >> shift) & 255u], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned above = 0u, rem = s_rem;
      int d = 255;
      for (; d > 0; d--) { if (above + hist[d] >= rem) break; above += hist[d]; }
      s_rem = rem - above;
      s_prefix = pre | ((unsigned)d << shift);
      s_mask = msk | (255u << shift);
    }
    __syncthreads();
  }
  const unsigned thr = s_prefix, ties = s_rem;
  for (int i = threadIdx.x; i < npg; i += blockDim.x) {
    const unsigned k = keys[i];
    if (k > thr) sel[(size_t)h * sel_stride + atomicAdd(&s_cnt, 1u)] = i;
    else if (k == thr && atomicAdd(&s_eq, 1u) < ties) sel[(size_t)h * sel_stride + atomicAdd(&s_cnt, 1u)] = i;
  }
}

// ------------------------------------------------------------------------------------------- bf16 pass
struct PassArgs {
  int Hkv, Tcap, t0, n, tokens_per_block, group;
  const int* pages; int pages_stride;
  const float* q;                              // (Hkv, G, D), pre-multiplied by the softmax scale
  const __nv_bfloat16 *kb, *vb;                // (Hkv, Tcap, D)
  float *pm, *pl, *pacc;                       // (nb, Hkv, G), (nb, Hkv, G, D)
};

// QH counts queries computed per block. The logical group still supplies a single
// page list. The optional shared-memory tile transposes the key loads within each
// warp. Each query accumulates its dimensions and token values in reference order.
template<int QH, bool STAGE_K>
__global__ void __launch_bounds__(32 * WARPS) pass_k(PassArgs p) {
  static_assert(QH == 4 || QH == 8);
  constexpr int G = QH, PACKS = G / 4;
  static_assert(D % 32 == 0 && TILE == 32 && WARPS >= PACKS);
  const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  constexpr int QBYTES = D * G * 4, PBYTES = WARPS * TILE * G * 4, ACCBYTES = WARPS * G * D * 4;
  constexpr int KBYTES = STAGE_K ? WARPS * 32 * 5 * 16 : 0;
  constexpr int SMEM = (QBYTES + PBYTES + KBYTES) > ACCBYTES ? (QBYTES + PBYTES + KBYTES) : ACCBYTES;
  __shared__ __align__(16) unsigned char smem[SMEM];
  float4 (*qw)[D] = reinterpret_cast<float4(*)[D]>(smem);
  float4 (*ps)[WARPS][TILE] = reinterpret_cast<float4(*)[WARPS][TILE]>(smem + QBYTES);
  uint4 (*sk)[32][5] = reinterpret_cast<uint4(*)[32][5]>(smem + QBYTES + PBYTES);
  // All tiles for this KV head use the same page list and payload.
  const int first = blockIdx.z * G;
  const int count = min(G, p.group - first);
  const float* q = p.q + ((size_t)h * p.group + first) * D;
  if (w < PACKS)
#pragma unroll
    for (int i = 0; i < LD; i++) {
      const int d = lane * LD + i;
      int g = w * 4;
      qw[w][d] = make_float4(count > g ? q[g * D + d] : 0.f, count > g + 1 ? q[(g + 1) * D + d] : 0.f,
                             count > g + 2 ? q[(g + 2) * D + d] : 0.f, count > g + 3 ? q[(g + 3) * D + d] : 0.f);
    }
  // Validate every page touched by this block before reading K or V. The page
  // list can change on each graph replay, so an eager host check isn't enough.
  // Fold the vote into the existing block barrier after loading the queries.
  const int begin = blockIdx.x * p.tokens_per_block;
  const int end = min(begin + p.tokens_per_block, p.n);
  bool invalid = false;
  if (p.pages) {
    for (int i = begin / PAGE + threadIdx.x; i <= (end - 1) / PAGE; i += blockDim.x) {
      const int page = p.pages[(size_t)h * p.pages_stride + i];
      invalid |= static_cast<unsigned>(page) >= static_cast<unsigned>(p.Tcap / PAGE);
    }
  }
  if (__syncthreads_or(invalid)) {
    // Poison this partial instead of silently dropping a page or substituting
    // a valid one. The combined result stays nonfinite for that KV head.
    const size_t ob = ((size_t)blockIdx.x * p.Hkv + h) * p.group + first;
    for (int e = threadIdx.x; e < count * D; e += blockDim.x) {
      p.pacc[ob * D + e] = CUDART_NAN_F;
      if (e < count) p.pm[ob + e] = p.pl[ob + e] = CUDART_NAN_F;
    }
    return;
  }
  float m_run[G], l_run[G], acc[G][LD];
#pragma unroll
  for (int g = 0; g < G; g++) { m_run[g] = -INFINITY; l_run[g] = 0.f;
#pragma unroll
    for (int i = 0; i < LD; i++) acc[g][i] = 0.f; }
  const int per_warp = 1 + (p.tokens_per_block - 1) / WARPS;
  const int b0 = begin + min(w * per_warp, end - begin);
  const int b1 = b0 + min(per_warp, end - b0);
  auto tok_of = [&](int it) -> int {
    if (p.pages) return p.pages[(size_t)h * p.pages_stride + it / PAGE] * PAGE + (it % PAGE);
    return p.t0 + it;
  };
  for (int it0 = b0; it0 < b1; it0 += TILE) {
    const int it = it0 + lane;
    float s[G];
#pragma unroll
    for (int g = 0; g < G; g++) s[g] = 0.f;
    auto key = [&](uint4 r, int c) {
      const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float kv = __bfloat162float(bf[i]);
#pragma unroll
        for (int u = 0; u < PACKS; ++u) {
          const float4 t = qw[u][c * 8 + i];
          s[4 * u] += t.x * kv; s[4 * u + 1] += t.y * kv; s[4 * u + 2] += t.z * kv; s[4 * u + 3] += t.w * kv;
        }
      }
    };
    if constexpr (STAGE_K) {
      // Four adjacent lanes load 32 contiguous bf16 values for one token.
      // The fifth vector pads each row to avoid a 4-way bank conflict.
      // All lanes participate in both warp barriers, including the last tile.
#pragma unroll 1
      for (int c = 0; c < D / 8; c += 4) {
#pragma unroll
        for (int v = 0; v < 32; v += 8) {
          int t = v + lane / 4;
          uint4 value = {};
          if (it0 + t < b1) {
            const size_t row = (size_t)h * p.Tcap + tok_of(it0 + t);
            value = reinterpret_cast<const uint4*>(p.kb + row * D)[c + lane % 4];
          }
          sk[w][t][lane % 4] = value;
        }
        __syncwarp();
#pragma unroll
        for (int v = 0; v < 4; ++v) key(sk[w][lane][v], c + v);
        __syncwarp();
      }
    } else if (it < b1) {
      const size_t row = (size_t)h * p.Tcap + tok_of(it);
      const uint4* kp = reinterpret_cast<const uint4*>(p.kb + row * D);
#pragma unroll 4
      for (int c = 0; c < D / 8; c++) key(kp[c], c);
    }
    if (it >= b1)
#pragma unroll
      for (int g = 0; g < G; g++) s[g] = -INFINITY;
    float pr[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      float mt = s[g];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, o));
      const float mn = fmaxf(m_run[g], mt);
      const float sc = (mn == -INFINITY) ? 1.f : __expf(m_run[g] - mn);
      pr[g] = (s[g] == -INFINITY) ? 0.f : __expf(s[g] - mn);
      l_run[g] = l_run[g] * sc + warp_sum(pr[g]);
      m_run[g] = mn;
#pragma unroll
      for (int i = 0; i < LD; i++) acc[g][i] *= sc;
    }
#pragma unroll
    for (int u = 0; u < PACKS; ++u)
      ps[u][w][lane] = make_float4(pr[4 * u], pr[4 * u + 1], pr[4 * u + 2], pr[4 * u + 3]);
    __syncwarp();
    const int nt = min(TILE, b1 - it0);
    for (int j = 0; j < nt; j++) {
      float4 pv[PACKS];
#pragma unroll
      for (int u = 0; u < PACKS; ++u) pv[u] = ps[u][w][j];
      __nv_bfloat16 b[LD];
      load_lane16(p.vb + ((size_t)h * p.Tcap + tok_of(it0 + j)) * D + lane * LD, b);
#pragma unroll
      for (int i = 0; i < LD; i++) {
        const float x = __bfloat162float(b[i]);
#pragma unroll
        for (int u = 0; u < PACKS; ++u) {
          float4 pj = pv[u];
          acc[4 * u][i] += pj.x * x; acc[4 * u + 1][i] += pj.y * x; acc[4 * u + 2][i] += pj.z * x; acc[4 * u + 3][i] += pj.w * x;
        }
      }
    }
    __syncwarp();
  }
  __shared__ float sm[WARPS][G], sl[WARPS][G];
  __syncthreads();
  float (*sacc)[G][D] = reinterpret_cast<float(*)[G][D]>(smem);
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < G; g++) { sm[w][g] = m_run[g]; sl[w][g] = l_run[g]; }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) sacc[w][g][lane * LD + i] = acc[g][i];
  __syncthreads();
  const size_t ob = ((size_t)blockIdx.x * p.Hkv + h) * p.group + first;
  for (int e = threadIdx.x; e < count * D; e += blockDim.x) {
    const int g = e / D, dd = e % D;
    float M = -INFINITY;
    for (int ww = 0; ww < WARPS; ww++) M = fmaxf(M, sm[ww][g]);
    float L = 0.f, A = 0.f;
    if (M > -INFINITY)
      for (int ww = 0; ww < WARPS; ww++) {
        if (sm[ww][g] == -INFINITY) continue;
        const float f = __expf(sm[ww][g] - M); L += sl[ww][g] * f; A += sacc[ww][g][dd] * f;
      }
    p.pacc[(ob + g) * D + dd] = A;
    if (dd == 0) { p.pm[ob + g] = M; p.pl[ob + g] = L; }
  }
}

// ------------------------------------------------------------------------------------------- combine
__global__ void combine_k(const float* pm1, const float* pl1, const float* pa1, int nb1,
                          const float* pm2, const float* pl2, const float* pa2, int nb2, int HG,
                          const float* R, float* out) {
  const int hg = blockIdx.x, dd = threadIdx.x;
  __shared__ float sa[D];
  float M = -INFINITY;
  for (int b = 0; b < nb1; b++) M = fmaxf(M, pm1[(size_t)b * HG + hg]);
  for (int b = 0; b < nb2; b++) M = fmaxf(M, pm2[(size_t)b * HG + hg]);
  float L = 0.f, A1 = 0.f, A2 = 0.f;
  for (int b = 0; b < nb1; b++) {
    const float f = (pm1[(size_t)b * HG + hg] > -INFINITY) ? __expf(pm1[(size_t)b * HG + hg] - M) : 0.f;
    L += pl1[(size_t)b * HG + hg] * f; A1 += pa1[((size_t)b * HG + hg) * D + dd] * f;
  }
  for (int b = 0; b < nb2; b++) {
    const float f = (pm2[(size_t)b * HG + hg] > -INFINITY) ? __expf(pm2[(size_t)b * HG + hg] - M) : 0.f;
    L += pl2[(size_t)b * HG + hg] * f; A2 += pa2[((size_t)b * HG + hg) * D + dd] * f;
  }
  float o = A2;
  if (R) {
    sa[dd] = A1;
    __syncthreads();
    for (int j = 0; j < D; j++) o += sa[j] * R[j * D + dd];
  } else {
    o += A1;
  }
  out[(size_t)hg * D + dd] = o / L;
}

// ------------------------------------------------------------------------------------------- host
static const void* ptr(const c10::optional<torch::Tensor>& t) { return (t.has_value() && t->defined()) ? t->data_ptr() : nullptr; }

// Host checks use tensor metadata only, so captured calls do not synchronise the device.
static void check_tensor(const torch::Tensor& x, const torch::Tensor& ref, at::ScalarType dtype,
                         at::IntArrayRef sizes, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.device() == ref.device() && x.scalar_type() == dtype &&
              x.is_contiguous() && x.sizes() == sizes, name, ": incompatible device, dtype, strides or shape");
}

static void check_count(const c10::optional<torch::Tensor>& x, const torch::Tensor& ref) {
  if (x.has_value()) TORCH_CHECK(x->device() == ref.device() && x->scalar_type() == torch::kInt &&
                         x->numel() == 1, "expected one int32 device count");
}

static void check_score(const torch::Tensor& qs, const torch::Tensor& mu, const torch::Tensor& U,
                        const torch::Tensor& lr, int64_t n, int rank, const torch::Tensor& scores,
                        const c10::optional<torch::Tensor>& count) {
  const auto h = mu.size(0), cap = mu.size(1);
  TORCH_CHECK(h > 0 && h <= 65535 && n >= 0 && n <= cap && cap <= INT_MAX / PAGE, "invalid score capacity");
  check_tensor(qs, mu, torch::kFloat, {h, G, D}, "score queries");
  check_tensor(mu, mu, torch::kHalf, {h, cap, D}, "means");
  check_tensor(U, mu, torch::kHalf, {h, cap, rank, D}, "directions");
  TORCH_CHECK((uintptr_t)mu.data_ptr() % 16 == 0 && (uintptr_t)U.data_ptr() % 16 == 0,
              "summaries require aligned storage");
  check_tensor(lr, mu, torch::kFloat, {h, cap, rank + 1}, "variances");
  check_tensor(scores, mu, torch::kFloat, {h, cap}, "page scores");
  check_count(count, mu);
}

void score(torch::Tensor qs, torch::Tensor qb, torch::Tensor mu, torch::Tensor U, torch::Tensor lamres,
           torch::Tensor kmx, torch::Tensor kmn, int64_t npg, int64_t cov, int64_t bound, double sig, torch::Tensor scores,
           c10::optional<torch::Tensor> npg_dev) {
  const int Hkv = mu.size(0), npg_cap = mu.size(1);
  check_score(qs, mu, U, lamres, npg, RK, scores, npg_dev);
  check_tensor(qb, mu, torch::kFloat, {Hkv, G, D}, "bound queries");
  check_tensor(kmx, mu, torch::kHalf, {Hkv, npg_cap, D}, "upper bounds");
  check_tensor(kmn, mu, torch::kHalf, {Hkv, npg_cap, D}, "lower bounds");
  TORCH_CHECK((uintptr_t)kmx.data_ptr() % 16 == 0 && (uintptr_t)kmn.data_ptr() % 16 == 0,
              "bounds require aligned storage");
  const c10::cuda::CUDAGuard guard(mu.device());
  if (npg == 0) return;
  const int nbx = std::min((int)((npg + WARPS - 1) / WARPS), 48);
  score_k<<<dim3(nbx, Hkv), 32 * WARPS, 0, c10::cuda::getCurrentCUDAStream()>>>(
      qs.data_ptr<float>(), qb.data_ptr<float>(), (const __half*)mu.data_ptr(), (const __half*)U.data_ptr(),
      lamres.data_ptr<float>(), (const __half*)kmx.data_ptr(), (const __half*)kmn.data_ptr(), npg, npg_cap, cov, bound,
      (float)sig, scores.data_ptr<float>(), (const int*)ptr(npg_dev));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void score_final(torch::Tensor qs, torch::Tensor mu, torch::Tensor U, torch::Tensor lamres, int64_t npg, double sig,
                 torch::Tensor scores, c10::optional<torch::Tensor> npg_dev) {
  check_score(qs, mu, U, lamres, npg, RKF, scores, npg_dev);
  const c10::cuda::CUDAGuard guard(mu.device());
  const int Hkv = mu.size(0), npg_cap = mu.size(1);
  if (npg == 0) return;                  // with npg_dev, npg is the upper bound that sizes the grid
  const int nbx = std::min((int)((npg + WARPS - 1) / WARPS), 48);
  score_final_k<<<dim3(nbx, Hkv), 32 * WARPS, 0, c10::cuda::getCurrentCUDAStream()>>>(
      qs.data_ptr<float>(), (const __half*)mu.data_ptr(), (const __half*)U.data_ptr(), lamres.data_ptr<float>(), npg, npg_cap,
      (float)sig, scores.data_ptr<float>(), (const int*)ptr(npg_dev));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void select_pages(torch::Tensor scores, int64_t npg, int64_t m, torch::Tensor sel, c10::optional<torch::Tensor> npg_dev,
                  double rho, c10::optional<torch::Tensor> ntok_dev) {
  const auto Hkv = scores.size(0), npg_cap = scores.size(1);
  TORCH_CHECK(Hkv > 0 && Hkv <= INT_MAX && npg_cap <= INT_MAX && sel.size(1) <= INT_MAX &&
              npg <= INT_MAX / PAGE && npg >= 0 && npg <= npg_cap && m >= 0 && m <= npg &&
              sel.size(1) >= m && (!ptr(npg_dev) || (rho > 0 && rho <= 1 &&
              sel.size(1) >= std::ceil(rho * npg))), "invalid page selection capacity");
  check_tensor(scores, scores, torch::kFloat, {Hkv, npg_cap}, "scores");
  check_tensor(sel, scores, torch::kInt, {Hkv, sel.size(1)}, "selection");
  check_count(npg_dev, scores);
  check_count(ntok_dev, scores);
  const c10::cuda::CUDAGuard guard(scores.device());
  const size_t smem = (size_t)npg * sizeof(unsigned);
  if (!ptr(npg_dev) && (npg == 0 || m == 0)) return;
  if (smem + 256 * sizeof(unsigned) + 5 * sizeof(unsigned) > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(select_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  select_k<<<Hkv, 1024, smem, c10::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(), npg, npg_cap, m,
                                                                   sel.data_ptr<int>(), sel.size(1), (const int*)ptr(npg_dev),
                                                                   rho, (int*)ptr(ntok_dev));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pass_tiled(torch::Tensor q, torch::Tensor kb, torch::Tensor vb, int64_t t0, int64_t n, c10::optional<torch::Tensor> pages,
          int64_t tokens_per_block, torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc,
          int64_t tile, bool coalesced) {
  TORCH_CHECK(tile == 4 || tile == 8, "query tile must be 4 or 8");
  const auto h = kb.size(0), cap = kb.size(1), group = q.size(1);
  TORCH_CHECK(h > 0 && h <= 65535 && group > 0 && group <= 65535 * G && cap <= INT_MAX - TILE &&
              t0 >= 0 && t0 <= cap && n >= 0 && n <= cap - t0 &&
              tokens_per_block > 0 && tokens_per_block <= INT_MAX - n, "invalid read bounds");
  const c10::cuda::CUDAGuard guard(kb.device());
  check_tensor(q, kb, torch::kFloat, {h, group, D}, "queries");
  check_tensor(kb, kb, torch::kBFloat16, {h, cap, D}, "keys");
  TORCH_CHECK((uintptr_t)kb.data_ptr() % 16 == 0 && (uintptr_t)vb.data_ptr() % 16 == 0,
              "K/V require aligned storage");
  check_tensor(vb, kb, torch::kBFloat16, {h, cap, D}, "values");
  if (pages.has_value()) {
    TORCH_CHECK(t0 == 0 && n % PAGE == 0 && pages->dim() == 2 && pages->size(1) <= INT_MAX &&
                pages->size(1) >= n / PAGE, "invalid page span");
    check_tensor(*pages, kb, torch::kInt, {h, pages->size(1)}, "page indices");
  }
  const auto blocks = pm.size(0);
  TORCH_CHECK(blocks >= (n + tokens_per_block - 1) / tokens_per_block, "insufficient output blocks");
  check_tensor(pm, kb, torch::kFloat, {blocks, h, group}, "maxima");
  check_tensor(pl, kb, torch::kFloat, {blocks, h, group}, "denominators");
  check_tensor(pacc, kb, torch::kFloat, {blocks, h, group, D}, "accumulators");
  PassArgs p{};
  p.group = group;
  p.Hkv = kb.size(0); p.Tcap = kb.size(1); p.t0 = t0; p.n = n; p.tokens_per_block = tokens_per_block;
  p.pages = (const int*)ptr(pages); p.pages_stride = pages.has_value() ? pages->size(1) : 0;
  p.q = q.data_ptr<float>(); p.kb = (const __nv_bfloat16*)kb.data_ptr(); p.vb = (const __nv_bfloat16*)vb.data_ptr();
  p.pm = pm.data_ptr<float>(); p.pl = pl.data_ptr<float>(); p.pacc = pacc.data_ptr<float>();
  const int nb = (n + tokens_per_block - 1) / tokens_per_block;
  if (nb == 0) return;
  dim3 grid(nb, p.Hkv, (p.group + tile - 1) / tile);
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (tile == 8) {
    if (coalesced) pass_k<8, true><<<grid, 32 * WARPS, 0, stream>>>(p);
    else pass_k<8, false><<<grid, 32 * WARPS, 0, stream>>>(p);
  } else {
    if (coalesced) pass_k<4, true><<<grid, 32 * WARPS, 0, stream>>>(p);
    else pass_k<4, false><<<grid, 32 * WARPS, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pass(torch::Tensor q, torch::Tensor kb, torch::Tensor vb, int64_t t0, int64_t n, c10::optional<torch::Tensor> pages,
          int64_t tokens_per_block, torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc) {
  pass_tiled(q, kb, vb, t0, n, pages, tokens_per_block, pm, pl, pacc, 4, false);
}

void combine(torch::Tensor pm1, torch::Tensor pl1, torch::Tensor pa1, int64_t nb1,
             torch::Tensor pm2, torch::Tensor pl2, torch::Tensor pa2, int64_t nb2, c10::optional<torch::Tensor> R,
             torch::Tensor out) {
  const auto h = pm1.size(1), group = pm1.size(2);
  const c10::cuda::CUDAGuard guard(pm1.device());
  auto check_set = [&](const torch::Tensor& m, const torch::Tensor& l, const torch::Tensor& a, int64_t n) {
    TORCH_CHECK(n >= 0 && n <= m.size(0) && n <= INT_MAX, "invalid partial count");
    check_tensor(m, pm1, torch::kFloat, {m.size(0), h, group}, "maxima");
    check_tensor(l, pm1, torch::kFloat, {m.size(0), h, group}, "denominators");
    check_tensor(a, pm1, torch::kFloat, {m.size(0), h, group, D}, "accumulators");
  };
  check_set(pm1, pl1, pa1, nb1);
  check_set(pm2, pl2, pa2, nb2);
  TORCH_CHECK(nb1 + nb2 > 0 && h * group > 0 && h * group <= INT_MAX, "empty read or invalid heads");
  const int HG = h * group;
  if (R.has_value()) check_tensor(*R, pm1, torch::kFloat, {D, D}, "rotation");
  TORCH_CHECK(out.numel() == (int64_t)HG * D, "invalid output size");
  check_tensor(out, pm1, torch::kFloat, out.sizes(), "output");
  combine_k<<<HG, D, 0, c10::cuda::getCurrentCUDAStream()>>>(pm1.data_ptr<float>(), pl1.data_ptr<float>(),
      pa1.data_ptr<float>(), nb1, pm2.data_ptr<float>(), pl2.data_ptr<float>(), pa2.data_ptr<float>(), nb2, HG,
      (const float*)ptr(R), out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("score", &score); m.def("score_final", &score_final); m.def("select", &select_pages); m.def("pass_", &pass);
  m.def("pass_tiled", &pass_tiled); m.def("combine", &combine);
}
