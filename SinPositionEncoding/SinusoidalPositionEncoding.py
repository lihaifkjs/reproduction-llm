"""正弦位置编码：继承 base.py 的 PositionEncoding。"""
import math

import torch

from base import PositionEncoding


class SinusoidalPositionEncoding(PositionEncoding):
    """原版 Transformer 的固定正弦位置编码，无可训练参数。"""

    def __init__(self, max_len, d_model):
        super().__init__(max_len, d_model)
        assert d_model % 2 == 0, "sin/cos 位置编码要求 d_model 为偶数"
        pos = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]
