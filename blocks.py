"""Reusable convolution, encoder, and decoder blocks."""

from __future__ import annotations

import torch
from torch import nn

from .attention import GAMAttention


def _dropout_p(default: float = 0.0) -> float:
    try:
        from utils.path_hyperparameter import ph

        return float(getattr(ph, "dropout_p", default))
    except Exception:
        return default


def channel_split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split feature channels into two interleaved halves."""
    batch, channels, height, width = x.shape
    if channels % 4 != 0:
        raise ValueError(f"channel_split requires channels % 4 == 0, got {channels}")
    x = x.reshape(batch * channels // 2, 2, height * width)
    x = x.permute(1, 0, 2).reshape(2, -1, channels // 2, height, width)
    return x[0], x[1]


class ConvBNReLU(nn.Module):
    """Conv2d + BatchNorm2d + ReLU."""

    def __init__(self, in_channel: int, out_channel: int, kernel: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=kernel, stride=stride, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CGSU(nn.Module):
    """Channel Group Split Unit."""

    def __init__(self, in_channel: int) -> None:
        super().__init__()
        mid_channel = in_channel // 2
        self.conv = nn.Sequential(
            nn.Conv2d(mid_channel, mid_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Dropout(p=_dropout_p()),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = channel_split(x)
        return torch.cat([self.conv(x1), x2], dim=1)


class CGSUDown(nn.Module):
    """Downsampling CGSU branch with a max-pooling residual path."""

    def __init__(self, in_channel: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(inplace=True),
            nn.Dropout(p=_dropout_p()),
        )
        self.residual = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.conv(x), self.residual(x)], dim=1)


class EncoderBlock(nn.Module):
    """Encoder block: downsample + CGSU refinement + GAM residual attention."""

    def __init__(self, in_channel: int, out_channel: int) -> None:
        super().__init__()
        if out_channel != in_channel * 2:
            raise ValueError("EncoderBlock requires out_channel == in_channel * 2")
        self.conv = nn.Sequential(
            CGSUDown(in_channel),
            CGSU(out_channel),
            CGSU(out_channel),
            ConvBNReLU(out_channel, out_channel, kernel=3, stride=1),
        )
        self.attention = GAMAttention(out_channel, out_channel, rate=4)

    def forward(self, x: torch.Tensor, *_, **__) -> torch.Tensor:
        x = self.conv(x)
        return x + self.attention(x)


class DecoderBlock(nn.Module):
    """Upsample decoder features and fuse them with same-scale encoder features."""

    def __init__(self, in_channel: int, out_channel: int) -> None:
        super().__init__()
        if out_channel != in_channel // 2:
            raise ValueError("DecoderBlock requires out_channel == in_channel // 2")
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channel + out_channel, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )

    def forward(self, decoder_feature: torch.Tensor, encoder_feature: torch.Tensor) -> torch.Tensor:
        decoder_feature = self.up(decoder_feature)
        return self.fuse(torch.cat([decoder_feature, encoder_feature], dim=1))


# Backwards-compatible names used by the old repository.
Conv_BN_ReLU = ConvBNReLU
CGSU_DOWN = CGSUDown
Encoder_Block = EncoderBlock
Decoder_Block = DecoderBlock
