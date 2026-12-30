"""JIT build of the CUDA kernels (csrc/sparsepage.cu), once per head_dim, cached under ~/.cache/sparsepage (SPARSEPAGE_BUILD_DIR)."""
import os

import torch

CUDA_HEAD_DIMS = (64, 96, 128, 192, 256)
_EXT = {}


def ext(head_dim: int = 256):
    if type(head_dim) is not int or head_dim not in CUDA_HEAD_DIMS:
        raise ValueError(f"CUDA head_dim must be one of {CUDA_HEAD_DIMS}")
    if head_dim not in _EXT:
        from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:           # build for the GPU in this machine
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        name = f"sparsepage_kernels_d{head_dim}"
        bd = os.path.join(os.environ.get("SPARSEPAGE_BUILD_DIR", os.path.expanduser("~/.cache/sparsepage")), name)
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "sparsepage.cu")
        _EXT[head_dim] = load(name, [src], build_directory=bd, verbose=False,
                              extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler", f"-DSP_HEAD_DIM={head_dim}"])
    return _EXT[head_dim]


def host_ext():
    """One width-independent staging kernel for all supported native KV geometries."""
    name = "sparsepage_host_pages"
    if name not in _EXT:
        from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        root = os.environ.get("SPARSEPAGE_BUILD_DIR", os.path.expanduser("~/.cache/sparsepage"))
        bd = os.path.join(root, name)
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "host.cu")
        _EXT[name] = load(name, [src], build_directory=bd, verbose=False,
                          extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"])
    return _EXT[name]
