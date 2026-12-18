"""GQA（Grouped-Query Attention）变体：复用 base.py 的 Attention/Block/NaiveTransformerModel。"""
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Attention, Block, ModelConfig, NaiveTransformerModel


@dataclass
class GQAConfig(ModelConfig):
    n_kv_heads: int = 4


class GQAAttention(Attention):
    """分组查询注意力：n_kv_heads 个 KV 头，组内 query 头共享 K/V。"""

    def __init__(self, cfg, n_kv_heads=None):
        super().__init__(cfg)
        self.n_kv_heads = (getattr(cfg, "n_kv_heads", 4)
                           if n_kv_heads is None else n_kv_heads)
        assert 1 <= self.n_kv_heads <= cfg.n_heads
        assert cfg.n_heads % self.n_kv_heads == 0, "n_heads 必须能被 n_kv_heads 整除"
        kv_dim = self.n_kv_heads * self.head_dim
        self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        repeat = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(y)


class GQABlock(Block):
    """把 base 的注意力换成 GQAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = GQAAttention(cfg)


class GQAModel(NaiveTransformerModel):
    """把 base 模型的注意力换成 GQAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(GQABlock(cfg) for _ in range(cfg.n_layers))
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            block.apply(self._init_weights)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = GQAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=GQAConfig(max_seq_len=1024),
               log_path=str(here / "005_gqa.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
