"""正弦位置编码及模型变体：继承 base.py 的 NaiveTransformerModel。"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import NaiveTransformerModel


class SinusoidalPositionEncoding(nn.Module):
    """原版 Transformer 的固定正弦位置编码，无可训练参数。"""

    def __init__(self, max_len, d_model, scale=0.02 * math.sqrt(2)):
        super().__init__()
        assert d_model % 2 == 0, "sin/cos 位置编码要求 d_model 为偶数"
        pos = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe)
        # pe 每个元素 RMS≈0.707，而 token embedding 初始化 std=0.02（见 base.py）；
        # 乘 scale 后两者量级一致，pe 整行 L2 范数从 sqrt(d_model/2) 降到 ~0.55。
        self.scale = scale

    def forward(self, x):
        # x: [B, T, d_model]，pe[:T]: [T, d_model] 广播相加
        return x + self.pe[: x.size(1)] * self.scale


class SinusoidalModel(NaiveTransformerModel):
    """把 base 模型的位置编码替换为正弦位置编码。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pos_enc = SinusoidalPositionEncoding(cfg.max_seq_len, cfg.d_model)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = SinusoidalModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               log_path=str(here / "003_sinPositionEncoding.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
