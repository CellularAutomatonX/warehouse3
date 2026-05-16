"""net1 change-detection network."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import init

from .attention import ChannelExchange, TimeAttention2
from .dpfa import DPFA
from .blocks import CGSU, ConvBNReLU, DecoderBlock, EncoderBlock
from .ppa import PPA
from utils.visualization import log_feature


class net1(nn.Module):
    """Lightweight Siamese change-detection network."""

    def __init__(self, channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512)) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = channels

        self.stem = nn.Sequential(
            ConvBNReLU(3, c1, kernel=3, stride=1),
            CGSU(c1),
            CGSU(c1),
        )
        self.ppa1 = PPA(c1, c1)
        self.encoder2 = EncoderBlock(c1, c2)
        self.ppa2 = PPA(c2, c2)
        self.encoder3 = EncoderBlock(c2, c3)
        self.ppa3 = PPA(c3, c3)
        self.encoder4 = EncoderBlock(c3, c4)
        self.ppa4 = PPA(c4, c4)
        self.encoder5 = EncoderBlock(c4, c5)

        self.exchange2 = TimeAttention2(c2)
        self.exchange3 = TimeAttention2(c3)
        self.exchange4 = ChannelExchange()

        self.decoder4 = DecoderBlock(c5, c4)
        self.decoder3 = DecoderBlock(c4, c3)
        self.decoder2 = DecoderBlock(c3, c2)

        self.dpfa5 = DPFA(c5)
        self.dpfa4 = DPFA(c4)
        self.dpfa3 = DPFA(c3)
        self.dpfa2 = DPFA(c2)

        self.change4 = DecoderBlock(c5, c4)
        self.change3 = DecoderBlock(c4, c3)
        self.change2 = DecoderBlock(c3, c2)

        self.seg_out1 = nn.Conv2d(c2, 1, kernel_size=3, padding=1)
        self.seg_out2 = nn.Conv2d(c2, 1, kernel_size=3, padding=1)
        self.change_head = nn.Sequential(
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(8, 1, kernel_size=7, padding=3),
        )

    def init_params(self) -> None:
        """Optional Kaiming initialization, kept for backwards compatibility."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d)):
                init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                init.constant_(module.weight, 1)
                init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                init.normal_(module.weight, std=0.001)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def _encode_one(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.ppa1(self.stem(x))
        f2 = self.ppa2(self.encoder2(f1))
        f3 = self.ppa3(self.encoder3(f2))
        f4 = self.ppa4(self.encoder4(f3))
        f5 = self.encoder5(f4)
        return [f1, f2, f3, f4, f5]

    def _decode_one(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        f1, f2, f3, f4, f5 = features
        d5 = f5
        d4 = self.decoder4(d5, f4)
        d3 = self.decoder3(d4, f3)
        d2 = self.decoder2(d3, f2)
        return [d2, d3, d4, d5]

    def _log_stages(self, tensors: list[torch.Tensor], names: list[str], img_name) -> None:
        if tensors:
            log_feature(tensors, "mdef_stages1", names, img_name=img_name, module_output=True)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor, log: bool = False, img_name=None, labels=None):
        t1_features = self._encode_one(t1)
        t2_features = self._encode_one(t2)

        t1_features[1], t2_features[1] = self.exchange2(torch.cat([t1_features[1], t2_features[1]], dim=1))
        t1_features[2], t2_features[2] = self.exchange3(torch.cat([t1_features[2], t2_features[2]], dim=1))
        t1_features[3], t2_features[3] = self.exchange4(t1_features[3], t2_features[3])

        t1_dec = self._decode_one(t1_features)
        t2_dec = self._decode_one(t2_features)
        de1_2, de1_3, de1_4, de1_5 = t1_dec
        de2_2, de2_3, de2_4, de2_5 = t2_dec

        seg_out1 = self.seg_out1(de1_2)
        seg_out2 = self.seg_out2(de2_2)

        change_5 = self.dpfa5(de1_5, de2_5, log=log, module_name="de1_5_de2_5_dpfa1", img_name=img_name)
        change_4 = self.change4(
            change_5,
            self.dpfa4(de1_4, de2_4, log=log, module_name="de1_4_de2_4_dpfa2", img_name=img_name),
        )
        change_3 = self.change3(
            change_4,
            self.dpfa3(de1_3, de2_3, log=log, module_name="de1_3_de2_3_dpfa3", img_name=img_name),
        )
        change_2 = self.change2(
            change_3,
            self.dpfa2(de1_2, de2_2, log=log, module_name="de1_2_de2_2_dpfa4", img_name=img_name),
        )
        change_out = self.change_head(change_2)

        if log:
            stage_tensors = [
                *t1_features,
                *t2_features,
                de1_4,
                de2_4,
                de1_3,
                de2_3,
                de1_2,
                de2_2,
            ]
            stage_names = [
                "t1_en1",
                "t1_en2",
                "t1_en3",
                "t1_en4",
                "t1_en5",
                "t2_en1",
                "t2_en2",
                "t2_en3",
                "t2_en4",
                "t2_en5",
                "t1_de4",
                "t2_de4",
                "t1_de3",
                "t2_de3",
                "t1_de2",
                "t2_de2",
            ]
            self._log_stages(stage_tensors, stage_names, img_name)
            log_feature(
                [change_out, seg_out1, seg_out2],
                module_name="model1",
                feature_name_list=["change_out", "seg_out1", "seg_out2"],
                img_name=img_name,
                module_output=False,
                labels=labels,
            )

        return change_out, seg_out1, seg_out2
