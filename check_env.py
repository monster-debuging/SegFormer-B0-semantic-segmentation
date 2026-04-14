#!/usr/bin/env python3
"""Environment self-check: CUDA / cuDNN / GPU / PyTorch / BF16 support."""

import sys

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
    if CUDA_AVAILABLE:
        cuda_ver = torch.version.cuda
        cudnn_ver = torch.backends.cudnn.version()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_cap = torch.cuda.get_device_capability(0)
        bf16_supported = gpu_cap[0] >= 8  # Ampere or newer

        print("=" * 60)
        print("  Environment Check")
        print("=" * 60)
        print(f"  PyTorch version  : {torch.__version__}")
        print(f"  CUDA version    : {cuda_ver}")
        print(f"  cuDNN version   : {cudnn_ver}")
        print(f"  GPU             : {gpu_name}")
        print(f"  Compute Cap.    : {gpu_cap[0]}.{gpu_cap[1]}")
        print(f"  BF16 supported  : {bf16_supported}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
        print(f"  Total VRAM      : {vram_gb:.1f} GB")
        print(f"  GPU count       : {torch.cuda.device_count()}")
        print("=" * 60)
        print("  All checks PASSED")
        print("=" * 60)
    else:
        print("CUDA not available — training will run on CPU")
        sys.exit(1)
except ImportError as e:
    print(f"PyTorch not installed: {e}")
    sys.exit(1)
