// Transfer a selected tile of native bf16 pages from mapped host memory. Each
// vector is read once, regardless of how many query heads share this KV head.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>

namespace {
constexpr int PAGE = 128;
constexpr int THREADS = 256;
using Tensor = torch::Tensor;

__global__ void fetch_pages(const uint4* archive_k, const uint4* archive_v,
                            const uint4* first_k, const uint4* first_v,
                            const int* ids, int stride, int live, int start,
                            int total, int n, int room, int vectors, uint4* out_k, uint4* out_v) {
  const int h = blockIdx.y;
  const size_t flat = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= (size_t)n * vectors) return;
  const int j = flat / vectors;
  const int p = ids[(size_t)h * stride + start + j];
  const int k = flat % vectors;
  uint4 value;
  if ((unsigned)p >= (unsigned)live) {
    // An invalid page must never access uninitialized archive data, including
    // a retired slot after rollback. Signal it in the same way as the reader.
    value = make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u);
  } else if (p == 0) {
    value = (blockIdx.z ? first_v : first_k)[(size_t)h * vectors + k];
  } else {
    value = (blockIdx.z ? archive_v : archive_k)[((size_t)h * total + p) * vectors + k];
  }
  (blockIdx.z ? out_v : out_k)[(size_t)h * room * vectors + flat] = value;
}

const uint4* mapped(const Tensor& t) {
  TORCH_CHECK(t.device().is_cpu() && t.is_pinned(), "expected pinned host archive");
  void* p = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&p, t.data_ptr(), 0));
  return static_cast<const uint4*>(p);
}

void gather(Tensor k, Tensor v, Tensor k0, Tensor v0, Tensor ids, int64_t live, int64_t start,
            int64_t n, Tensor dst_k, Tensor dst_v) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.scalar_type() == torch::kInt && ids.is_contiguous(),
              "expected contiguous CUDA int32 page IDs");
  const c10::cuda::CUDAGuard guard(ids.device());
  TORCH_CHECK(k.dim() == 3 && dst_k.dim() == 3, "expected head-major cache and stage");
  const auto h = k.size(0), d = k.size(2), total = k.size(1) / PAGE, room = dst_k.size(1) / PAGE;
  TORCH_CHECK(h > 0 && h <= 65535 && d > 0 && d % 8 == 0 && d <= INT_MAX / PAGE &&
              total > 0 && total <= INT_MAX / PAGE && room > 0 && room <= INT_MAX / PAGE,
              "invalid page geometry");
  TORCH_CHECK(live > 0 && live <= total && ids.size(0) == h && ids.size(1) <= INT_MAX &&
              start >= 0 && start <= live && n > 0 && n <= room && n <= live - start &&
              start + n <= ids.size(1), "invalid selection span or stage capacity");
  auto check = [&](const Tensor& t, int64_t size, bool device) {
    TORCH_CHECK(t.dim() == 3 && t.size(0) == h && t.size(1) == size && t.size(2) == d &&
                t.is_contiguous() && t.scalar_type() == torch::kBFloat16 && (uintptr_t)t.data_ptr() % 16 == 0 &&
                (!device || t.device() == ids.device()), "invalid page storage");
  };
  check(k, total * PAGE, false);
  check(v, total * PAGE, false);
  check(k0, PAGE, true);
  check(v0, PAGE, true);
  check(dst_k, room * PAGE, true);
  check(dst_v, room * PAGE, true);
  for (auto& dst : {dst_k, dst_v}) {
    TORCH_CHECK(!dst.is_alias_of(k0) && !dst.is_alias_of(v0) && !dst.is_alias_of(ids),
                "stage must not alias the exact page or selector");
  }
  TORCH_CHECK(!dst_k.is_alias_of(dst_v), "separate key and value stage storage required");
  const auto vectors = PAGE * d / 8;
  const auto blocks = (n * vectors + THREADS - 1) / THREADS;
  TORCH_CHECK(blocks <= INT_MAX, "gather grid exceeds CUDA limits");
  const auto hk = mapped(k), hv = mapped(v);
  fetch_pages<<<dim3(blocks, h, 2), THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
      hk, hv, static_cast<const uint4*>(k0.data_ptr()), static_cast<const uint4*>(v0.data_ptr()),
      ids.data_ptr<int>(), ids.size(1), live, start, total, n, room, vectors,
      static_cast<uint4*>(dst_k.data_ptr()), static_cast<uint4*>(dst_v.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather", &gather);
}
