"""RoPE 旋转位置编码：作用于 attention 的 Q/K，可直接运行训练。"""
import sys
from pathlib import Path

import torch
import torch.nn as nn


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


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from base import ModelConfig, train

    train(cfg=ModelConfig(pos_encoding="rope"), log_path="RoPE/003_rope.log")
