"""无位置编码模型变体：继承 base.py 的 NaiveTransformerModel。"""
import sys
from pathlib import Path

import torch.nn as nn

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import NaiveTransformerModel


class NoPositionEncodingModel(NaiveTransformerModel):
    """移除位置编码，只用 token embedding。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pos_enc = nn.Identity()


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = NoPositionEncodingModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               log_path=str(here / "002_noPositionEncoding.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
