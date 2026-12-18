"""MQA（Multi-Query Attention）变体：复用 base.py 的 Attention/Block/NaiveTransformerModel。"""
import sys
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Attention, Block, NaiveTransformerModel


class MQAAttention(Attention):
    """多查询注意力：所有 query 头共享 1 个 K 头和 1 个 V 头。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.k_proj = nn.Linear(cfg.d_model, cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.head_dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        k = k.repeat_interleave(self.n_heads, dim=1)
        v = v.repeat_interleave(self.n_heads, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(y)


class MQABlock(Block):
    """把 base 的注意力换成 MQAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = MQAAttention(cfg)


class MQAModel(NaiveTransformerModel):
    """把 base 模型的注意力换成 MQAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(MQABlock(cfg) for _ in range(cfg.n_layers))
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            block.apply(self._init_weights)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = MQAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               log_path=str(here / "006_mqa.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
