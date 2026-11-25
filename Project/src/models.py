"""Modular neural network definitions for MO433 Project.
Includes:
1. Custom Student ConvNet Family (S_small and S_large) designed from scratch for 64x64 / 96x96 inputs.
2. VICReg Expander / Projector head (used strictly during Row B training, then discarded).
3. Distillation MLP Projector head (used strictly during Row C training, then discarded).
4. Frozen Teacher Wrapper for pretrained self-supervised DINO ViT-S/16 (Row D).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Basic 2-layer 3x3 Residual Block with BatchNorm2d, GELU, and 1x1 projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + residual)
        return out


class StudentConvNet(nn.Module):
    """Custom Convolutional Backbone for Unsupervised Representation Learning.

    Architectural Design Justification (Section 2.1 & 4.3):
    - Stem: 3x3 Conv2d with stride 1 and NO initial max-pooling, preserving fine spatial
      textures on 64x64 EuroSAT satellite images (avoids aggressive 4x spatial collapse).
    - Stages: 4 progressive residual stages (2 ResidualBlocks each) with spatial resolution
      64x64 -> 64x64 -> 32x32 -> 16x16 -> 8x8.
    - Normalization & Activation: BatchNorm2d stabilizes variance across channels; GELU
      provides smooth, non-zero negative gradients aligned with ViT teachers.
    - Headless Output: Global Average Pooling -> 1D embedding vector (no classification head).
    - Controlled Size Family: Single-factor scaling strictly along channel width (base_channels).
    """

    def __init__(self, base_channels: int = 20, num_blocks_per_stage: int = 2):
        super().__init__()
        self.base_channels = base_channels
        self.num_blocks = num_blocks_per_stage

        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
        )

        channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        ]

        self.stage1 = self._make_stage(channels[0], channels[0], stride=1)
        self.stage2 = self._make_stage(channels[0], channels[1], stride=2)
        self.stage3 = self._make_stage(channels[1], channels[2], stride=2)
        self.stage4 = self._make_stage(channels[2], channels[3], stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feat_dim = channels[3]

    def _make_stage(self, in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, self.num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.stage4(out)
        out = self.global_pool(out)
        return torch.flatten(out, 1)


def build_student_small() -> StudentConvNet:
    """Builds S_small (base_channels=20 -> ~1.09M parameters, feat_dim=160)."""
    return StudentConvNet(base_channels=20, num_blocks_per_stage=2)


def build_student_large() -> StudentConvNet:
    """Builds S_large (base_channels=40 -> ~4.37M parameters, feat_dim=320; exact 2x width scale)."""
    return StudentConvNet(base_channels=40, num_blocks_per_stage=2)


def build_student(variant: str) -> StudentConvNet:
    """Factory helper for 'small' or 'large' student variants."""
    if variant == "small":
        return build_student_small()
    if variant == "large":
        return build_student_large()
    raise ValueError(f"Unknown student variant: {variant}")


class VICRegProjector(nn.Module):
    """3-layer MLP expander head for VICReg (Bardes et al., 2022), discarded after Row B training."""

    def __init__(self, student_dim: int, proj_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(student_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DistillationProjector(nn.Module):
    """2-layer MLP projector for Row C distillation (Section 3.5), discarded after training."""

    def __init__(self, student_dim: int, teacher_dim: int = 384, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(student_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, teacher_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TeacherWrapper(nn.Module):
    """Frozen pretrained ViT Teacher wrapper (Row D & Row C target).

    Enforces eval() mode and requires_grad=False permanently, and upsamples low-res inputs
    to 224x224 bicubically as required by Section 3.3.
    """

    def __init__(self, backbone: nn.Module, target_res: int = 224, feat_dim: int = 384):
        super().__init__()
        self.backbone = backbone
        self.target_res = target_res
        self.feat_dim = feat_dim

        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        # Never allow dropout or drop-path to turn on
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, use_fp16: bool = True) -> torch.Tensor:
        if x.shape[-1] != self.target_res or x.shape[-2] != self.target_res:
            x = F.interpolate(
                x,
                size=(self.target_res, self.target_res),
                mode="bicubic",
                align_corners=False,
            )
        if use_fp16 and x.device.type in ("cuda", "mps"):
            with torch.autocast(device_type=x.device.type, dtype=torch.float16):
                out = self.backbone(x)
            return out.float()
        return self.backbone(x)


def load_dino_teacher(device: torch.device = None) -> Tuple[TeacherWrapper, int]:
    """Loads public pretrained DINO ViT-S/16 checkpoint (Caron et al., ICCV 2021)."""
    try:
        import timm
        # Loads exact facebookresearch/dino ViT-S/16 weights without GitHub API rate-limit issues;
        # if local torch.hub checkpoint exists, load it directly first for instant offline loading!
        import os
        hub_ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/dino_deitsmall16_pretrain.pth")
        raw_teacher = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
        if os.path.exists(hub_ckpt):
            state = torch.load(hub_ckpt, map_location="cpu", weights_only=True)
            raw_teacher.load_state_dict(state, strict=True)
        else:
            raw_teacher = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0)
    except Exception:
        raw_teacher = torch.hub.load(
            "facebookresearch/dino:main",
            "dino_vits16",
            pretrained=True,
            verbose=False,
        )

    feat_dim = 384
    wrapper = TeacherWrapper(raw_teacher, target_res=224, feat_dim=feat_dim)
    if device is not None:
        wrapper = wrapper.to(device)
    wrapper.eval()
    return wrapper, feat_dim
