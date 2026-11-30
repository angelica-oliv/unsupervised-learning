"""Utility functions for reproducibility, device synchronization, FLOPs, parameters, and latency profiling."""

import os
import platform
import random
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Returns the optimal available computing device: CUDA, MPS (Apple Silicon), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronizes asynchronous GPU streams on both CUDA and MPS for accurate wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def get_hardware_label(device: torch.device = None) -> str:
    """Returns a human-readable hardware label for plots and logs."""
    if device is None:
        device = get_device()
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if brand:
                return brand
        except Exception:
            pass
        return "Apple Silicon (MPS)"
    return platform.processor() or "CPU"


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def count_parameters(model: nn.Module) -> dict:
    """Returns total and trainable parameter counts of a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "total_millions": round(total / 1e6, 3),
        "trainable_millions": round(trainable / 1e6, 3),
    }


def compute_flops(model: nn.Module, input_size: tuple = (1, 3, 64, 64)) -> dict:
    """Computes forward-pass FLOPs for a single image using PyTorch's FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    orig_device = next(model.parameters()).device
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(*input_size, device="cpu")

    with torch.no_grad():
        with FlopCounterMode(display=False) as flop_counter:
            _ = cpu_model(dummy)
        total_flops = int(flop_counter.get_total_flops())

    model.to(orig_device)
    model.train(was_training)
    per_image_flops = total_flops // input_size[0]
    return {
        "flops_per_image": per_image_flops,
        "mflops_per_image": round(per_image_flops / 1e6, 2),
        "gflops_per_image": round(per_image_flops / 1e9, 4),
    }


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    input_size: tuple = (64, 3, 64, 64),
    device: torch.device = None,
    warmup: int = 10,
    repetitions: int = 50,
    use_fp16: bool = False,
) -> dict:
    """Measures average forward inference latency per batch and per image (in milliseconds)."""
    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()
    dummy_input = torch.randn(*input_size, device=device)

    def _run():
        if use_fp16 and device.type in ("cuda", "mps"):
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                return model(dummy_input)
        return model(dummy_input)

    for _ in range(warmup):
        _ = _run()

    sync_device(device)
    start_time = time.perf_counter()
    for _ in range(repetitions):
        _ = _run()
    sync_device(device)

    elapsed = time.perf_counter() - start_time
    batch_ms = (elapsed / repetitions) * 1000.0
    img_ms = batch_ms / input_size[0]
    return {
        "batch_ms": round(batch_ms, 3),
        "per_image_ms": round(img_ms, 4),
        "batch_size": input_size[0],
        "img_per_sec": round(input_size[0] / (elapsed / repetitions), 1),
    }
