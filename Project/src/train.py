"""Self-Supervised Direct Training (Row B: VICReg) and Unsupervised Distillation (Row C: DINO ViT -> ConvNet).

Strict Budget Matching:
- Exact same student backbone architecture and seed initialization in B and C.
- Exact same unlabeled dataset split (labels discarded) and GPUSSLTransform pipeline.
- Exact same batch size, optimizer (AdamW, lr=1e-3, weight_decay=1e-4), and CosineAnnealingLR schedule.
- Exact same number of student epochs and optimizer steps.
- Projectors (VICRegProjector in B, DistillationProjector in C) are discarded after training;
  only the student backbone weights are saved for feature extraction and probing.
"""

import json
import math
import os
import time
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from lightly.loss import VICRegLoss

from src.dataset import RawUnlabeledDataset, GPUSSLTransform
from src.models import (
    build_student,
    VICRegProjector,
    DistillationProjector,
    TeacherWrapper,
)
from src.utils import set_seed, sync_device


_LEGACY_DEFAULTS = {"lr": 1e-3, "weight_decay": 1e-4}


def _checkpoint_matches_config(
    ckpt_path: str,
    log_path: str,
    expected: dict,
    force: bool = False,
) -> bool:
    """Validates that both checkpoint and log exist and match all requested training hyperparameters."""
    if force or ckpt_path is None or not os.path.exists(ckpt_path):
        return False
    if log_path is None or not os.path.exists(log_path):
        return False
    try:
        with open(log_path, "r") as f:
            meta = json.load(f)
    except Exception:
        return False

    for key, val in expected.items():
        if key not in meta:
            if key not in _LEGACY_DEFAULTS:
                return False
            if not math.isclose(float(val), _LEGACY_DEFAULTS[key], rel_tol=1e-9, abs_tol=1e-12):
                return False
            continue
        logged_val = meta[key]
        if isinstance(val, float) and isinstance(logged_val, (int, float)):
            if not math.isclose(float(logged_val), val, rel_tol=1e-9, abs_tol=1e-12):
                return False
        elif logged_val != val:
            return False
    return True


def train_direct_vicreg(
    variant: str,
    seed: int,
    unlabeled_images_uint8: torch.Tensor,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    proj_dim: int = 2048,
    ckpt_path: str = None,
    log_path: str = None,
    force: bool = False,
) -> Tuple[nn.Module, bool]:
    """Trains the custom ConvNet student directly from scratch using VICReg (Row B).

    Returns:
        (eval_student_model, was_retrained)
    """
    expected = {
        "row": "B",
        "variant": variant,
        "seed": seed,
        "num_unlabeled": int(len(unlabeled_images_uint8)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
    }
    if _checkpoint_matches_config(ckpt_path, log_path, expected, force=force):
        student = build_student(variant)
        student.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        return student.to(device).eval(), False

    set_seed(seed)
    student = build_student(variant).to(device)
    projector = VICRegProjector(student_dim=student.feat_dim, proj_dim=proj_dim).to(device)
    aug = GPUSSLTransform(img_size=64).to(device)

    criterion = VICRegLoss(lambda_param=25.0, mu_param=25.0, nu_param=1.0)
    params = list(student.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    dataset = RawUnlabeledDataset(unlabeled_images_uint8)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    history = []
    sync_device(device)
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        student.train()
        projector.train()
        ep_loss = 0.0
        ep_t0 = time.perf_counter()

        for raw_batch in loader:
            raw_batch = raw_batch.to(device, non_blocking=True)
            v1 = aug(raw_batch)
            v2 = aug(raw_batch)

            z1 = projector(student(v1))
            z2 = projector(student(v2))
            loss = criterion(z1, z2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())

        sync_device(device)
        mean_loss = ep_loss / len(loader)
        ep_sec = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "loss": round(mean_loss, 5), "seconds": round(ep_sec, 2)})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  [Row B | {variant} | seed={seed}] Epoch {epoch:02d}/{epochs} | VICReg Loss: {mean_loss:.4f} | {ep_sec:.1f}s", flush=True)

    total_sec = time.perf_counter() - t_start

    if ckpt_path is not None:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(student.cpu().state_dict(), ckpt_path)
        student.to(device)

    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump({
                **expected,
                "method": "VICReg",
                "proj_dim": proj_dim,
                "steps_per_epoch": len(loader),
                "total_steps": total_steps,
                "total_seconds": round(total_sec, 2),
                "gpu_hours": round(total_sec / 3600.0, 5),
                "history": history,
            }, f, indent=2)

    return student.eval(), True


def train_distilled_student(
    variant: str,
    seed: int,
    unlabeled_images_uint8: torch.Tensor,
    teacher: TeacherWrapper,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 2048,
    ckpt_path: str = None,
    log_path: str = None,
    force: bool = False,
) -> Tuple[nn.Module, bool]:
    """Trains the custom ConvNet student to mimic frozen DINO ViT-S/16 embeddings via cosine loss (Row C).

    Returns:
        (eval_student_model, was_retrained)
    """
    expected = {
        "row": "C",
        "variant": variant,
        "seed": seed,
        "num_unlabeled": int(len(unlabeled_images_uint8)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
    }
    if _checkpoint_matches_config(ckpt_path, log_path, expected, force=force):
        student = build_student(variant)
        student.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        return student.to(device).eval(), False

    set_seed(seed)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = build_student(variant).to(device)
    projector = DistillationProjector(
        student_dim=student.feat_dim,
        teacher_dim=teacher.feat_dim,
        hidden_dim=hidden_dim,
    ).to(device)
    aug = GPUSSLTransform(img_size=64).to(device)

    params = list(student.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    dataset = RawUnlabeledDataset(unlabeled_images_uint8)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    history = []
    teacher_forward_sec = 0.0
    sync_device(device)
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        student.train()
        projector.train()
        teacher.eval()
        ep_loss = 0.0
        ep_t0 = time.perf_counter()

        for raw_batch in loader:
            raw_batch = raw_batch.to(device, non_blocking=True)
            view = aug(raw_batch)

            sync_device(device)
            t_f0 = time.perf_counter()
            with torch.no_grad():
                t_feat = teacher(view, use_fp16=True)
            sync_device(device)
            teacher_forward_sec += (time.perf_counter() - t_f0)

            s_feat = projector(student(view))
            loss = 1.0 - F.cosine_similarity(s_feat, t_feat, dim=-1).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())

        sync_device(device)
        mean_loss = ep_loss / len(loader)
        ep_sec = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "loss": round(mean_loss, 5), "seconds": round(ep_sec, 2)})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  [Row C | {variant} | seed={seed}] Epoch {epoch:02d}/{epochs} | Cosine Loss: {mean_loss:.4f} | {ep_sec:.1f}s", flush=True)

    total_sec = time.perf_counter() - t_start

    if ckpt_path is not None:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(student.cpu().state_dict(), ckpt_path)
        student.to(device)

    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump({
                **expected,
                "method": "CosineDistillation_DINO_ViTS16",
                "hidden_dim": hidden_dim,
                "steps_per_epoch": len(loader),
                "total_steps": total_steps,
                "total_seconds": round(total_sec, 2),
                "teacher_forward_seconds": round(teacher_forward_sec, 2),
                "student_only_seconds": round(total_sec - teacher_forward_sec, 2),
                "gpu_hours": round(total_sec / 3600.0, 5),
                "teacher_gpu_hours": round(teacher_forward_sec / 3600.0, 5),
                "history": history,
            }, f, indent=2)

    return student.eval(), True
