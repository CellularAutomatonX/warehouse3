"""Smoke tests for the optimized project."""

from __future__ import annotations

import torch

from models import net1, PPA
from models.net1_parts import DPFA, Changer_channel_exchange, Decoder_Block, Encoder_Block


def main() -> None:
    torch.set_num_threads(1)
    model = net1().eval()
    x1 = torch.randn(1, 3, 64, 64)
    x2 = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        change, seg1, seg2 = model(x1, x2)
    print("change:", tuple(change.shape))
    print("seg1:", tuple(seg1.shape))
    print("seg2:", tuple(seg2.shape))
    print("compat imports OK:", PPA, DPFA, Changer_channel_exchange, Encoder_Block, Decoder_Block)


if __name__ == "__main__":
    main()
