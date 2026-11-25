#!/usr/bin/env python3
import sys

print(f"--- Python Version ---")
print(f"Executable: {sys.executable}")
print(f"Version: {sys.version}")

print("\n--- Testing Core Packages ---")
packages = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("sklearn", "Scikit-Learn"),
    ("scipy", "SciPy"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("cv2", "OpenCV"),
    ("torchio", "TorchIO"),
    ("torchsummary", "Torch-Summary"),
    ("torch_snippets", "Torch Snippets"),
    ("batchgenerators", "BatchGenerators"),
    ("spacy", "spaCy"),
    ("graphviz", "Graphviz"),
]

for mod, name in packages:
    try:
        m = __import__(mod)
        version = getattr(m, "__version__", "installed")
        print(f"✓ {name}: {version}")
    except Exception as e:
        print(f"✗ {name}: FAILED ({e})")

print("\n--- Testing PyTorch MPS (Apple Silicon GPU) ---")
try:
    import torch
    mps_available = torch.backends.mps.is_available()
    print(f"Apple Silicon MPS Acceleration Available: {mps_available}")
    if mps_available:
        device = torch.device("mps")
        x = torch.ones(5, device=device)
        print(f"Successfully allocated PyTorch Tensor on MPS device: {x}")
except Exception as e:
    print(f"Error testing PyTorch MPS: {e}")
