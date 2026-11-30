"""Data pipelines, zero-leakage splits, and subset generation for MO433 Project (EuroSAT).
Implements:
1. EuroSAT dataset download (27,000 RGB 64x64 satellite images across 10 land-use classes).
2. Persistent deterministic 80/20 stratified train/test split (eurosat_splits.pkl: 21,600 train / 5,400 test).
   - Test split is strictly held out and NEVER touched during pretraining, distillation, or SVM CV.
3. Persistent stratified labeled subsets (label_subsets.pkl: 1%, 10%, 50%, 100% x 3 draws).
4. Persistent 50% unlabeled subset (unlabeled_50pct.pkl: 10,800 images) for the mandatory ablation.
5. Strict separation of:
   - Training Transforms (strong stochastic SSL augmentations adapted to 64x64 per Section 4.3,
     with labels completely discarded per Section 4.2).
   - Evaluation Transforms (strictly deterministic ToDtype + ImageNet Normalize).
"""

import math
import os
import pickle
import ssl
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms.v2 as v2
from torchvision.datasets import EuroSAT
from torchvision.transforms.functional import pil_to_tensor
from sklearn.model_selection import train_test_split


# Standard ImageNet statistics (matching pretrained DINO ViT-S/16 teacher expectations)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def get_eval_transform(img_size: int = 64) -> v2.Compose:
    """Strictly deterministic evaluation transform: resize, center crop, normalize (used on all 4 rows)."""
    return v2.Compose([
        v2.Resize((img_size, img_size), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop((img_size, img_size)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_ssl_train_transform(img_size: int = 64) -> v2.Compose:
    """Strong stochastic CPU SSL training transform matching GPUSSLTransform (brightness/contrast/saturation=0.4, hue=0.0)."""
    return v2.Compose([
        v2.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.3, 1.0),
            interpolation=v2.InterpolationMode.BICUBIC,
            antialias=True,
        ),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomApply([v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.0)], p=0.8),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class EvalTensorDataset(Dataset):
    """Deterministic evaluation dataset over preloaded uint8 tensors (N, 3, H, W)."""

    def __init__(self, images_uint8: torch.Tensor, labels: np.ndarray, img_size: int = 64):
        self.images = images_uint8
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = get_eval_transform(img_size=img_size)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.transform(self.images[idx])
        return img, int(self.labels[idx])


class UnlabeledTwoViewDataset(Dataset):
    """Unlabeled 2-view dataset for Row B (VICReg).

    Strictly discards all labels (Section 4.2) and returns two independently augmented views
    (view1, view2) per image on every epoch (Standard Live Training).
    """

    def __init__(self, images_uint8: torch.Tensor, img_size: int = 64):
        self.images = images_uint8
        self.transform = get_ssl_train_transform(img_size=img_size)

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        raw = self.images[idx]
        v1 = self.transform(raw)
        v2 = self.transform(raw)
        return v1, v2


class UnlabeledSingleViewDataset(Dataset):
    """Unlabeled single-view dataset for Row C (Distillation).

    Strictly discards all labels (Section 4.2) and applies the exact same strong SSL
    augmentation pipeline as Row B (Section 3.1 & 3.5). Both Student (64x64) and Teacher
    (upsampled 224x224 inside TeacherWrapper) receive this exact same augmented view!
    """

    def __init__(self, images_uint8: torch.Tensor, img_size: int = 64):
        self.images = images_uint8
        self.transform = get_ssl_train_transform(img_size=img_size)

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        raw = self.images[idx]
        return self.transform(raw)


class RawUnlabeledDataset(Dataset):
    """Zero-overhead unlabeled dataset returning raw uint8 (3, 64, 64) images with labels stripped.

    Paired with GPUSSLTransform on MPS/CUDA to perform independent per-image stochastic SSL
    augmentations directly on the GPU (Section 3.9, bullet 4).
    """

    def __init__(self, images_uint8: torch.Tensor):
        self.images = images_uint8

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.images[idx]


class GPUSSLTransform(nn.Module):
    """Vectorized per-image stochastic SSL augmentation on GPU (MPS/CUDA) for 64x64 images.

    Every image in a batch (B, 3, H, W) receives its OWN independent random crop, horizontal flip,
    brightness/contrast/saturation/hue-style color jitter, grayscale, and Gaussian blur, followed
    by ImageNet normalization. Eliminates CPU DataLoader bottlenecks while preserving exact
    per-sample stochasticity for VICReg (Row B) and Distillation (Row C).
    """

    def __init__(self, img_size: int = 64, scale: Tuple[float, float] = (0.3, 1.0)):
        super().__init__()
        self.img_size = img_size
        self.scale = scale
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("luma", torch.tensor([0.2989, 0.5870, 0.1140], dtype=torch.float32).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        device = x_uint8.device
        x = x_uint8.to(dtype=torch.float32) / 255.0
        B, C, H, W = x.shape

        # 1. Independent per-image RandomResizedCrop via affine grid_sample
        areas = torch.empty(B, device=device).uniform_(self.scale[0], self.scale[1])
        log_ratio = (math.log(3.0 / 4.0), math.log(4.0 / 3.0))
        aspect = torch.empty(B, device=device).uniform_(log_ratio[0], log_ratio[1]).exp()

        scale_w = (areas * aspect).sqrt().clamp(max=1.0)
        scale_h = (areas / aspect).sqrt().clamp(max=1.0)

        max_dx = 1.0 - scale_w
        max_dy = 1.0 - scale_h
        tx = (torch.rand(B, device=device) * 2.0 - 1.0) * max_dx
        ty = (torch.rand(B, device=device) * 2.0 - 1.0) * max_dy

        theta = torch.zeros((B, 2, 3), dtype=torch.float32, device=device)
        theta[:, 0, 0] = scale_w
        theta[:, 1, 1] = scale_h
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=[B, C, self.img_size, self.img_size], align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 2. Independent RandomHorizontalFlip (p=0.5)
        flip_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.5)
        x = torch.where(flip_mask, x.flip(-1), x)

        # 3. Independent ColorJitter (p=0.8: brightness=0.4, contrast=0.4, saturation=0.4)
        cj_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.8)
        b_fac = torch.empty((B, 1, 1, 1), device=device).uniform_(0.6, 1.4)
        c_fac = torch.empty((B, 1, 1, 1), device=device).uniform_(0.6, 1.4)
        s_fac = torch.empty((B, 1, 1, 1), device=device).uniform_(0.6, 1.4)

        x_cj = (x * b_fac).clamp(0.0, 1.0)
        mean_spatial = x_cj.mean(dim=(2, 3), keepdim=True)
        x_cj = ((x_cj - mean_spatial) * c_fac + mean_spatial).clamp(0.0, 1.0)
        gray = (x_cj * self.luma).sum(dim=1, keepdim=True)
        x_cj = ((x_cj - gray) * s_fac + gray).clamp(0.0, 1.0)
        x = torch.where(cj_mask, x_cj, x)

        # 4. Independent RandomGrayscale (p=0.2)
        gs_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.2)
        gray_full = (x * self.luma).sum(dim=1, keepdim=True).expand_as(x)
        x = torch.where(gs_mask, gray_full, x)

        # 5. Independent Random GaussianBlur (p=0.5, kernel_size=5, sigma in [0.1, 2.0])
        blur_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.5)
        sigmas = torch.empty((B, 1, 1), device=device).uniform_(0.1, 2.0)
        coords = torch.arange(-2, 3, dtype=torch.float32, device=device).view(1, 5, 1)
        k1d = torch.exp(-0.5 * (coords / sigmas) ** 2)
        k1d = k1d / k1d.sum(dim=1, keepdim=True)
        k2d = torch.bmm(k1d, k1d.transpose(1, 2))  # (B, 5, 5)
        weight = k2d.unsqueeze(1).repeat(1, C, 1, 1).view(B * C, 1, 5, 5)

        x_pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        x_blur = F.conv2d(x_pad.view(1, B * C, self.img_size + 4, self.img_size + 4), weight, groups=B * C)
        x_blur = x_blur.view(B, C, self.img_size, self.img_size)
        x = torch.where(blur_mask, x_blur, x)

        # 6. Normalize with ImageNet mean/std
        x = (x - self.mean) / self.std
        return x


def prepare_eurosat_data(data_dir: str = "./data") -> dict:
    """Downloads EuroSAT (if needed), caches raw uint8 tensor archive for fast zero-I/O loading,
    and creates/verifies all persistent split files:
    - eurosat_splits.pkl (80% train = 21,600 / 20% test = 5,400, stratified, seed=42)
    - label_subsets.pkl (1%, 10%, 50%, 100% x 3 draws on train split)
    - unlabeled_50pct.pkl (50% = 10,800 stratified subset of train split for ablation)
    """
    os.makedirs(data_dir, exist_ok=True)

    cache_pt = os.path.join(data_dir, "eurosat_uint8_cache.pt")
    if os.path.exists(cache_pt):
        cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
        all_images = cached["images"]
        all_labels = cached["labels"]
        classes = cached["classes"]
    else:
        # Scope macOS Python SSL cert fallback strictly around EuroSAT download
        orig_https_ctx = ssl._create_default_https_context
        try:
            ssl._create_default_https_context = ssl._create_unverified_context
            raw_ds = EuroSAT(root=data_dir, download=True)
        finally:
            ssl._create_default_https_context = orig_https_ctx
        classes = list(raw_ds.classes)
        n = len(raw_ds)
        all_images = torch.empty((n, 3, 64, 64), dtype=torch.uint8)
        all_labels = np.empty(n, dtype=np.int64)
        for i in range(n):
            pil_img, lbl = raw_ds[i]
            all_images[i] = pil_to_tensor(pil_img)
            all_labels[i] = lbl
        torch.save({"images": all_images, "labels": all_labels, "classes": classes}, cache_pt)

    # 1. Train / Test Split (80% = 21,600 train, 20% = 5,400 held-out test)
    splits_path = os.path.join(data_dir, "eurosat_splits.pkl")
    if os.path.exists(splits_path):
        with open(splits_path, "rb") as f:
            splits = pickle.load(f)
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(all_labels)),
            test_size=0.20,
            stratify=all_labels,
            random_state=42,
        )
        splits = {
            "train_idx": np.sort(train_idx),
            "test_idx": np.sort(test_idx),
        }
        with open(splits_path, "wb") as f:
            pickle.dump(splits, f)

    train_images = all_images[splits["train_idx"]]
    train_labels = all_labels[splits["train_idx"]]
    test_images = all_images[splits["test_idx"]]
    test_labels = all_labels[splits["test_idx"]]

    # 2. Stratified Labeled Subsets for Probing (1%, 10%, 50%, 100% x 3 draws)
    subsets_path = os.path.join(data_dir, "label_subsets.pkl")
    if os.path.exists(subsets_path):
        with open(subsets_path, "rb") as f:
            label_subsets = pickle.load(f)
    else:
        label_subsets = generate_and_save_label_subsets(train_labels, save_path=subsets_path)

    # 3. 50% Unlabeled Subset for Mandatory Ablation (10,800 images)
    ablation_50_path = os.path.join(data_dir, "unlabeled_50pct.pkl")
    if os.path.exists(ablation_50_path):
        with open(ablation_50_path, "rb") as f:
            unlabeled_50_idx = pickle.load(f)
    else:
        idx_50, _ = train_test_split(
            np.arange(len(train_labels)),
            train_size=0.50,
            stratify=train_labels,
            random_state=42,
        )
        unlabeled_50_idx = np.sort(idx_50)
        with open(ablation_50_path, "wb") as f:
            pickle.dump(unlabeled_50_idx, f)

    return {
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
        "label_subsets": label_subsets,
        "unlabeled_50_idx": unlabeled_50_idx,
        "classes": classes,
    }


def generate_and_save_label_subsets(
    y_train: np.ndarray,
    save_path: str = "./data/label_subsets.pkl",
    fractions: list = [0.01, 0.10, 0.50, 1.00],
    num_draws: int = 3,
) -> Dict[Tuple[float, int], np.ndarray]:
    """Generates stratified subsets across label fractions (1%, 10%, 50%, 100%) and 3 draws."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    subsets = {}
    for frac in fractions:
        for draw in range(num_draws):
            if frac == 1.0:
                subsets[(frac, draw)] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(
                    np.arange(len(y_train)),
                    train_size=frac,
                    stratify=y_train,
                    random_state=draw,
                )
                subsets[(frac, draw)] = idx

    with open(save_path, "wb") as f:
        pickle.dump(subsets, f)
    return subsets


def load_label_subsets(save_path: str = "./data/label_subsets.pkl") -> Dict[Tuple[float, int], np.ndarray]:
    """Loads pre-generated stratified subsets from disk."""
    with open(save_path, "rb") as f:
        return pickle.load(f)
