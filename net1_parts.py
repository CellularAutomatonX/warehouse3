"""Compatibility wrapper for reusable net1 model parts.

New code should import from `models.blocks`, `models.attention`, `models.dpfa`, or `utils.visualization`.
"""

from .attention import (
    CBAM,
    ECA,
    GAMAttention,
    GAM_Attention,
    ChannelExchange,
    Changer_channel_exchange,
    LocalGlobalAttention,
    TimeAttention2,
    eca_kernel_size as kernel_size,
)
from .dpfa import DPFA
from .blocks import (
    CGSU,
    CGSUDown,
    CGSU_DOWN,
    ConvBNReLU,
    Conv_BN_ReLU,
    DecoderBlock,
    Decoder_Block,
    EncoderBlock,
    Encoder_Block,
    channel_split,
)
from utils.visualization import log_feature

__all__ = [
    "CBAM",
    "DPFA",
    "ECA",
    "GAMAttention",
    "GAM_Attention",
    "ChannelExchange",
    "Changer_channel_exchange",
    "LocalGlobalAttention",
    "TimeAttention2",
    "kernel_size",
    "CGSU",
    "CGSUDown",
    "CGSU_DOWN",
    "ConvBNReLU",
    "Conv_BN_ReLU",
    "DecoderBlock",
    "Decoder_Block",
    "EncoderBlock",
    "Encoder_Block",
    "channel_split",
    "log_feature",
]
