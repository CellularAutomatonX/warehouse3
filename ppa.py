"""Pyramid Pooling Attention module."""

from __future__ import annotations

import torch
from torch import nn

from .attention import CBAM, ECA, LocalGlobalAttention


class ConvBlock(nn.Module):
    """Small configurable convolution block used inside PPA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_size: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
        dilation: tuple[int, int] = (1, 1),
        norm_type: str | None = "bn",
        activation: bool = True,
        use_bias: bool = True,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_features,
            out_features,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=use_bias,
            groups=groups,
        )
        if norm_type == "bn":
            self.norm: nn.Module | None = nn.BatchNorm2d(out_features)
        elif norm_type == "gn":
            self.norm = nn.GroupNorm(32 if out_features >= 32 else out_features, out_features)
        elif norm_type is None:
            self.norm = None
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")
        self.activation = nn.ReLU(inplace=True) if activation else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.activation(x)


class PPA(nn.Module):
    """PPA block combining local convolutions, local-global branches, ECA, and CBAM."""

    def __init__(self, in_features: int, filters: int) -> None:
        super().__init__()
        self.skip = ConvBlock(in_features, filters, kernel_size=(1, 1), padding=(0, 0), activation=False)
        self.c1 = ConvBlock(in_features, filters, kernel_size=(3, 3), padding=(1, 1), activation=True)
        self.c2 = ConvBlock(filters, filters, kernel_size=(3, 3), padding=(1, 1), activation=True)
        self.eca = ECA(filters)
        self.lga2 = LocalGlobalAttention(filters, patch_size=2)
        self.lga4 = LocalGlobalAttention(filters, patch_size=4)
        self.cbam = CBAM(filters)
        self.dropout = nn.Dropout2d(0.1)
        self.bn = nn.BatchNorm2d(filters)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        x1 = self.c1(x)
        x2 = self.c2(x1)
        out = x1 + x2 + skip + self.lga2(skip) + self.lga4(skip)
        out = self.eca(out)
        out = self.cbam(out)
        out = self.dropout(out)
        out = self.bn(out)
        return self.relu(out)


# Backwards-compatible name used by old imports.
conv_block = ConvBlock
