"""Dual-pooling feature attention module for bi-temporal feature fusion."""

from __future__ import annotations

import torch
from torch import nn

from .attention import eca_kernel_size


class DPFA(nn.Module):
    """Dual-pooling feature attention for fusing bi-temporal features."""

    def __init__(self, in_channel: int) -> None:
        super().__init__()
        kernel_size = eca_kernel_size(in_channel)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_conv1 = nn.Conv1d(4, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.channel_conv2 = nn.Conv1d(4, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.spatial_conv1 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(dim=0)

    def forward(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        log: bool | None = None,
        module_name: str | None = None,
        img_name=None,
    ) -> torch.Tensor:
        channel_pool = torch.cat(
            [self.avg_pool(t1), self.max_pool(t1), self.avg_pool(t2), self.max_pool(t2)],
            dim=2,
        ).squeeze(-1).transpose(1, 2)
        t1_channel = self.channel_conv1(channel_pool)
        t2_channel = self.channel_conv2(channel_pool)
        channel_stack = torch.stack([t1_channel, t2_channel], dim=0)
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)

        spatial_pool = torch.cat(
            [
                t1.mean(dim=1, keepdim=True),
                t1.max(dim=1, keepdim=True)[0],
                t2.mean(dim=1, keepdim=True),
                t2.max(dim=1, keepdim=True)[0],
            ],
            dim=1,
        )
        t1_spatial = self.spatial_conv1(spatial_pool)
        t2_spatial = self.spatial_conv2(spatial_pool)
        spatial_stack = self.softmax(torch.stack([t1_spatial, t2_spatial], dim=0))

        weights = channel_stack + spatial_stack + 1.0
        fused = weights[0] * t1 + weights[1] * t2

        if log:
            from utils.visualization import log_feature

            log_feature(
                [t1, t2, t1_spatial, t2_spatial, fused],
                module_name=module_name or "dpfa",
                feature_name_list=["t1", "t2", "t1_spatial_attention", "t2_spatial_attention", "fuse"],
                img_name=img_name,
                module_output=True,
            )
        return fused
