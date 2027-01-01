"""Host-backed native bf16 pages. All copies and reads of a cache use one ordered stream.

Only retired pages live in the archive. The device holds an exact tail, the first page, summaries and
a staging buffer. A stage can be shared by layers whose attention calls execute serially on one stream.
"""
import torch

from .summaries import PAGE


class PageStage:
    """Scratch for a limited number of selected pages per KV head, in the selector's original order."""

    def __init__(self, Hkv, head_dim, pages, device="cuda"):
        if any(type(x) is not int or x < 1 for x in (Hkv, head_dim, pages)):
            raise ValueError("stage geometry and page count must be positive integers")
        self.pages = pages
        self.k = torch.empty(Hkv, pages * PAGE, head_dim, dtype=torch.bfloat16, device=device)
        self.v = torch.empty_like(self.k)

    @property
    def nbytes(self):
        return self.k.nbytes + self.v.nbytes

    def check(self, h, d, device):
        for x in (self.k, self.v):
            if (x.shape != (h, self.pages * PAGE, d) or x.dtype != torch.bfloat16
                    or x.device != device or not x.is_contiguous()):
                raise ValueError("stage must match cache geometry and device")
        if self.k.data_ptr() == self.v.data_ptr():
            raise ValueError("stage keys and values must not overlap")


class HostPages:
    def __init__(self, cache, device, stage):
        h, n, d = cache.Hkv, cache.cap, cache.D
        dev = torch.empty(0, device=device).device
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("host pages support CUDA and the CPU reference")
        if stage is not None and not isinstance(stage, PageStage):
            raise ValueError("stage must be a PageStage")
        if cache.use_kernel:
            if stage is None:
                # One whole split-K block must fit, even if the user later opens every page.
                p = n // PAGE
                minimum = (p * h + 159) // 160
                stage = PageStage(h, d, min(p, max(32, minimum)), dev)
        if stage is not None:
            stage.check(h, d, dev)
        self.stage = stage
        self.device = dev
        self.pin = dev.type == "cuda"
        self.k = torch.empty(h, n, d, dtype=torch.bfloat16, device="cpu", pin_memory=self.pin)
        self.v = torch.empty_like(self.k, pin_memory=self.pin)
        self.limit = cache.exact_read
        # Until exact_read all tokens can participate in the exact pass. Afterwards
        # only the window and at most PAGE - 1 more tokens remain unretired.
        size = min(n, max(self.limit, cache.window + PAGE))
        self.tail_k = torch.empty(h, size, d, dtype=torch.bfloat16, device=dev)
        self.tail_v = torch.empty_like(self.tail_k)
        self.sink_k = torch.empty(h, PAGE, d, dtype=torch.bfloat16, device=dev)
        self.sink_v = torch.empty_like(self.sink_k)
        self.start = 0

    def write(self, n, npg, target, k, v, *, defer_clusters=False):
        """Append an input chunk. Copy each retired row to the host only once, never the whole history.

        Return the exact key batch for summarization so the host-backed path uses the same starts,
        reduction shapes and page order as the resident path.
        """
        stop = n + k.shape[0]
        next_start = 0 if stop <= self.limit else target * PAGE
        left = npg * PAGE
        right = target * PAGE
        retired_keys = None
        for x, tail, archive, first in ((k, self.tail_k, self.k, self.sink_k), (v, self.tail_v, self.v, self.sink_v)):
            new = x.transpose(0, 1).to(torch.bfloat16)
            if right > left:
                prev = tail[:, left - self.start:min(right, n) - self.start]
                added = new[:, :max(0, right - n)]
                if prev.shape[1] and added.shape[1]:
                    closed = torch.cat((prev, added), 1)
                else:
                    closed = prev.clone() if prev.shape[1] else added
                # Per-head contiguous transfers avoid temporary host views with different strides.
                # Initial clustered prefill writes the other pages in final order.
                closed = closed.contiguous()
                end = PAGE if defer_clusters else right - left
                for h in range(closed.size(0)):
                    archive[h, left:left + end].copy_(closed[h, :end], non_blocking=self.pin)
                if not left:
                    first.copy_(closed[:, :PAGE])
                if tail is self.tail_k:
                    retired_keys = closed
            keep = max(0, n - next_start)
            if keep and next_start != self.start:
                tail[:, :keep].copy_(tail[:, next_start - self.start:n - self.start].clone())
            tail[:, keep:stop - next_start].copy_(new[:, max(0, next_start - n):])
        self.start = next_start
        return retired_keys

    def exact_keys(self, n, npg):
        return torch.cat((self.sink_k, self.tail_k[:, npg * PAGE - self.start:n - self.start]), 1)

    def device_keys(self, a, b):
        """Reload a clustering segment, preserving the head-major layout of the resident reader."""
        if not self.pin:
            return self.k[:, a:b]
        # Avoid an implicit CPU contiguous copy while earlier D2H writes are pending.
        keys = torch.empty(self.k.size(0), b - a, self.k.size(2), device=self.device, dtype=self.k.dtype)
        for h in range(self.k.size(0)):
            keys[h].copy_(self.k[h, a:b], non_blocking=True)
        return keys

    def reference_rows(self, h, sel, w0, n):
        # Explicit slow path for reference arithmetic and widths without CUDA kernels.
        if self.pin and sel.numel():
            torch.cuda.current_stream(self.device).synchronize()
        tok = (sel.cpu()[:, None] * PAGE + torch.arange(PAGE, device="cpu")[None]).reshape(-1)
        def materialize(src, tail):
            exact = tail[h, w0 - self.start:n - self.start]
            if not tok.numel():
                return exact.float()
            return torch.cat((src[h, tok].to(self.device), exact), 0).float()
        return materialize(self.k, self.tail_k), materialize(self.v, self.tail_v)

    def attention(self, cache, e, qs, m, tpb, partials):
        """Batch selected reads on whole split-K blocks to preserve the original fp32 order."""
        stage = self.stage
        if stage is None:
            raise ValueError("kernel use requires a preallocated PageStage")
        per_block = tpb // PAGE
        if stage.pages < min(m, per_block):
            raise ValueError(f"stage too small for a complete read block, need {min(m, per_block)} pages per head")
        step = max(1, stage.pages // per_block) * per_block
        from .ext import host_ext
        reader = host_ext()
        for start in range(0, m, step):
            take = min(m - start, step)
            reader.gather(self.k, self.v, self.sink_k, self.sink_v, cache.sel, cache.npg, start, take, stage.k, stage.v)
            off = start // per_block
            blocks = -(-take // per_block)
            out = tuple(t[off:off + blocks] for t in partials)
            cache._read_pass(e, qs, 0, take * PAGE, None, tpb, out, (stage.k, stage.v))
