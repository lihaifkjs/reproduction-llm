"""RoPE 旋转位置编码及模型变体：继承 base.py 的 Attention/Block/NaiveTransformerModel。"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Attention, Block, NaiveTransformerModel


class RoPE(nn.Module):
    """旋转位置编码（rotate_half 约定），预计算 cos/sin 表。"""

    def __init__(self, max_len, head_dim, theta=10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE 要求 head_dim 为偶数"
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x):
        # x: [B, H, T, D]
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        cos = self.cos[None, None, : x.shape[2], :]
        sin = self.sin[None, None, : x.shape[2], :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEAttention(Attention):
    """在 base 的注意力上对 Q/K 施加 RoPE。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.rope = RoPE(cfg.max_seq_len, cfg.head_dim)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.rope(q)
        k = self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(y)


class RoPEBlock(Block):
    """把 base 的注意力换成 RoPEAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = RoPEAttention(cfg)


class RoPEModel(NaiveTransformerModel):
    """把 base 模型的注意力换成 RoPEAttention，不使用加性位置编码。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pos_enc = nn.Identity()
        self.blocks = nn.ModuleList(RoPEBlock(cfg) for _ in range(cfg.n_layers))
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            block.apply(self._init_weights)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = RoPEModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               log_path=str(here / "003_rope.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
