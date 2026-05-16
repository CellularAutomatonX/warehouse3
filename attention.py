"""Attention modules used by the net1 change-detection network."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def eca_kernel_size(channels: int, gamma: int = 2, b: int = 1) -> int:
    """Compute the odd 1D kernel size used by ECA-style channel attention."""
    k = int(abs((math.log2(channels) + b) / gamma))
    return k if k % 2 else k + 1


class ECA(nn.Module):
    """Efficient Channel Attention."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        kernel_size = eca_kernel_size(channels, gamma=gamma, b=b)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.avg_pool(x).flatten(2).transpose(1, 2)
        weights = self.sigmoid(self.conv(weights)).transpose(1, 2).unsqueeze(-1)
        return x * weights


class CBAM(nn.Module):
    """Convolutional Block Attention Module with ECA-style channel kernel."""

    def __init__(self, in_channel: int) -> None:
        super().__init__()
        kernel_size = eca_kernel_size(in_channel)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.avg_pool(x).squeeze(-1).transpose(1, 2)
        max_ = self.max_pool(x).squeeze(-1).transpose(1, 2)
        channel_weight = self.sigmoid(self.channel_conv(torch.cat([avg, max_], dim=1)))
        x = x * channel_weight.transpose(1, 2).unsqueeze(-1)

        avg_spatial = x.mean(dim=1, keepdim=True)
        max_spatial = x.max(dim=1, keepdim=True)[0]
        spatial_weight = self.sigmoid(self.spatial_conv(torch.cat([avg_spatial, max_spatial], dim=1)))
        return x * spatial_weight


class GAMAttention(nn.Module):
    """Global Attention Mechanism used inside the encoder block."""

    def __init__(self, in_channels: int, out_channels: int | None = None, rate: int = 4) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        hidden = max(in_channels // rate, 1)
        self.channel_attention = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=7, padding=3),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        channel_weight = self.channel_attention(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        channel_weight = channel_weight.reshape(b, h, w, c).permute(0, 3, 1, 2)
        x = x * channel_weight
        spatial_weight = self.spatial_attention(x).sigmoid()
        return x * spatial_weight


class LocalGlobalAttention(nn.Module):
    """Fast local-global attention branch used by PPA.

    The original implementation unfolded patches and used two linear layers on each
    patch. This version keeps the same input/output contract but replaces the
    heavy patch-token path with pooled local context + 1x1 projection, which is
    much cheaper and easier to maintain.
    """

    def __init__(self, output_dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Sequential(
            nn.Conv2d(output_dim, output_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        p = self.patch_size
        pooled = F.avg_pool2d(x, kernel_size=p, stride=p, ceil_mode=True)
        weights = self.proj(pooled)
        weights = F.interpolate(weights, size=(h, w), mode="bilinear", align_corners=False)
        return x * weights


class ChannelExchange(nn.Module):
    """Exchange periodically selected channels between two feature maps."""

    def __init__(self, p: int = 2) -> None:
        super().__init__()
        self.p = p

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x1.shape != x2.shape:
            raise ValueError(f"ChannelExchange expects equal shapes, got {x1.shape} and {x2.shape}")
        _, c, _, _ = x1.shape
        mask = (torch.arange(c, device=x1.device) % self.p == 0).view(1, c, 1, 1)
        return torch.where(mask, x1, x2), torch.where(mask, x2, x1)


class TimeAttention2(nn.Module):
    """Lightweight temporal feature mixer for concatenated T1/T2 features."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden_channels = max(channels // 4, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels * 2, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor, *_, **__) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.chunk(self.mlp(x), chunks=2, dim=1)


# Backwards-compatible class names used by the old code.
GAM_Attention = GAMAttention
Changer_channel_exchange = ChannelExchange
