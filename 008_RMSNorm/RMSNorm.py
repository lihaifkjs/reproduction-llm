"""RMSNorm 及模型变体：继承 base.py 的 Block/NaiveTransformerModel。

文件开头为运行命令：
    python 008_RMSNorm/RMSNorm.py
"""
# 运行命令：python 008_RMSNorm/RMSNorm.py

import sys
from pathlib import Path

import torch
import torch.nn as nn

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Block, NaiveTransformerModel


class RMSNorm(nn.Module):
    """RMSNorm：仅按均方根缩放，不减均值、无 bias。x: [..., C]"""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class RMSNormBlock(Block):
    """将 base Block 的两个 pre-norm LayerNorm 替换为 RMSNorm。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)


class RMSNormModel(NaiveTransformerModel):
    """将 base 模型的 Block 与最终 norm 全部替换为 RMSNorm 版本。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(RMSNormBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = RMSNormModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               log_path=str(here / "008_rmsnorm.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
