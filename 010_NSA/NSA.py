"""NSA（Native Sparse Attention）模型变体：继承 base.py 的 Attention/Block/NaiveTransformerModel。

三分支：块压缩注意、Top-n 压缩块选择后的原始 token 注意、滑动窗口注意，
三路输出由 token 级 sigmoid 门控加权。只替换 Attention，其余沿用 base。

文件开头为运行命令：
    python 010_NSA/NSA.py
"""
# 运行命令：python 010_NSA/NSA.py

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
class NSAConfig(ModelConfig):
    nsa_block_size: int = 32
    nsa_select_blocks: int = 2
    nsa_window: int = 64


class NSAAttention(Attention):
    """含压缩/选择/滑窗三支路的注意力。q,k,v: [B,H,T,D]。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.block_size = cfg.nsa_block_size
        self.select_blocks = cfg.nsa_select_blocks
        self.window = cfg.nsa_window
        D = cfg.head_dim
        l = self.block_size
        # 把一个块内 l 个 token 的投影拼起来，线性压缩成 1 个 key/value 向量
        self.k_compress = nn.Linear(l * D, D, bias=False)
        self.v_compress = nn.Linear(l * D, D, bias=False)
        self.gate = nn.Linear(cfg.d_model, 3 * cfg.n_heads, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
        scale = D ** -0.5
        l = self.block_size
        t_idx = torch.arange(T, device=x.device)

        # ---- 块压缩 [B,H,nb,D] ----
        nb = (T + l - 1) // l
        pad = nb * l - T
        kp = F.pad(k, (0, 0, 0, pad)) if pad else k
        vp = F.pad(v, (0, 0, 0, pad)) if pad else v
        k_c = self.k_compress(kp.reshape(B, H, nb, l * D))
        v_c = self.v_compress(vp.reshape(B, H, nb, l * D))

        # 只有块尾 <= 当前 query 位置的压缩块才因果可见
        block_end = (torch.arange(nb, device=x.device) + 1) * l - 1
        valid = block_end[None, :] <= t_idx[:, None]               # [T,nb]

        # 没有完整历史块时用一个零向量 dummy 占位，保证 softmax 不出现全 -inf
        k_c_aug = torch.cat([k_c, k_c.new_zeros(B, H, 1, D)], dim=2)
        v_c_aug = torch.cat([v_c, v_c.new_zeros(B, H, 1, D)], dim=2)
        no_valid = ~valid.any(-1, keepdim=True)                    # [T,1]
        valid_aug = torch.cat([valid, no_valid], dim=-1)           # [T,nb+1]
        scores_c = torch.matmul(q, k_c_aug.transpose(-1, -2)) * scale
        scores_c = scores_c.masked_fill(~valid_aug[None, None], float("-inf"))
        probs_c = torch.softmax(scores_c, dim=-1)
        o_cmp = torch.matmul(probs_c, v_c_aug)                     # [B,H,T,D]

        # ---- Top-n 压缩块选择，再注意这些块里的原始 token ----
        with torch.no_grad():
            s = torch.matmul(q.detach(), k_c.detach().transpose(-1, -2)) * scale
            s = s.masked_fill(~valid[None, None], float("-inf")).mean(dim=1)
            n_sel = min(self.select_blocks, nb)
            top = s.topk(n_sel, dim=-1).indices                    # [B,T,n_sel]
        block_mask = torch.zeros(B, T, nb, dtype=torch.bool, device=x.device)
        block_mask.scatter_(-1, top, True)
        block_mask &= valid[None]
        sel_tok = block_mask[:, :, t_idx // l]                     # [B,T,T]
        has_sel = block_mask.any(-1)
        eye = torch.eye(T, dtype=torch.bool, device=x.device)[None]
        sel_tok = sel_tok | ((~has_sel).unsqueeze(-1) & eye)       # 早期 fallback 到自身
        o_slc = F.scaled_dot_product_attention(q, k, v, attn_mask=sel_tok[:, None])

        # ---- 滑动窗口 ----
        dist = t_idx[:, None] - t_idx[None, :]
        win = (dist >= 0) & (dist < self.window)
        o_win = F.scaled_dot_product_attention(q, k, v, attn_mask=win[None, None])

        # ---- 三路门控融合 ----
        g = torch.sigmoid(self.gate(x)).view(B, T, H, 3).permute(0, 2, 1, 3)
        o = g[..., 0:1] * o_cmp + g[..., 1:2] * o_slc + g[..., 2:3] * o_win
        o = o.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(o)


class NSABlock(Block):
    """只把 base Block 的 Attention 换成 NSAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = NSAAttention(cfg)


class NSAModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 NSABlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(NSABlock(cfg) for _ in range(cfg.n_layers))
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = NSAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=NSAConfig(),
               log_path=str(here / "010_nsa.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
