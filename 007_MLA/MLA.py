"""MLA（Multi-head Latent Attention）模型变体：继承 base.py 的 Block/NaiveTransformerModel。

KV 通过低秩潜向量 c_kv 联合压缩（W_dkv 下投影，W_uk/W_uv 上投影）；
Q 可选地也做低秩压缩（q_lora_rank）。
位置信息沿用 base 的可学习绝对位置编码，不引入 RoPE，保证相对 base 变量唯一。

文件开头为运行命令：
    python 007_MLA/MLA.py
"""
# 运行命令：python 007_MLA/MLA.py

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Block, ModelConfig, NaiveTransformerModel


@dataclass
class MLAConfig(ModelConfig):
    """在 base ModelConfig 上增加 MLA 维度配置。"""

    q_lora_rank: int = 384
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 64
    v_head_dim: int = 64


class MLAAttention(nn.Module):
    """多头潜在注意力。张量形状：B=batch, T=序列长, H=头数。"""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qk_nope_dim = cfg.qk_nope_head_dim
        self.v_dim = cfg.v_head_dim
        self.q_lora_rank = cfg.q_lora_rank
        self.kv_lora_rank = cfg.kv_lora_rank

        # Q:[B,T,C] -> c_q:[B,T,q_lora_rank] -> q_nope（逐头）
        if self.q_lora_rank:
            self.q_down = nn.Linear(cfg.d_model, self.q_lora_rank, bias=False)
            q_in = self.q_lora_rank
        else:
            self.q_down = None
            q_in = cfg.d_model
        self.q_nope = nn.Linear(q_in, cfg.n_heads * self.qk_nope_dim, bias=False)

        # KV:[B,T,C] -> c_kv:[B,T,kv_lora_rank]
        self.kv_down = nn.Linear(cfg.d_model, self.kv_lora_rank, bias=False)
        self.k_up = nn.Linear(self.kv_lora_rank, cfg.n_heads * self.qk_nope_dim, bias=False)
        self.v_up = nn.Linear(self.kv_lora_rank, cfg.n_heads * self.v_dim, bias=False)

        self.o_proj = nn.Linear(cfg.n_heads * self.v_dim, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        H = self.n_heads

        q = self.q_down(x) if self.q_down is not None else x
        q = self.q_nope(q).view(B, T, H, self.qk_nope_dim).transpose(1, 2)

        c_kv = self.kv_down(x)                                     # [B,T,kv_lora_rank]
        k = self.k_up(c_kv).view(B, T, H, self.qk_nope_dim).transpose(1, 2)
        v = self.v_up(c_kv).view(B, T, H, self.v_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [B,H,T,D_v]
        y = y.transpose(1, 2).reshape(B, T, H * self.v_dim)
        return self.o_proj(y)


class MLABlock(Block):
    """只把 base Block 的 Attention 换成 MLAAttention，norm/MLP 保持不变。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = MLAAttention(cfg)


class MLAModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 MLABlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(MLABlock(cfg) for _ in range(cfg.n_layers))
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = MLAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=MLAConfig(),
               log_path=str(here / "007_mla.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
