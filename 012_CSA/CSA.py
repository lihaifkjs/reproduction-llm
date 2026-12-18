"""CSA（Compressed Sparse Attention）模型变体：继承 base.py 的 Attention/Block/NaiveTransformerModel。

先按 comp_ratio 把连续 token 的 K/V 用可学习 softmax 权重池化成压缩 entry，
indexer 在压缩序列上做 Top-k 选择，核心注意力在“选中压缩 entry + 原始滑动窗口”
上做因果注意力；indexer 输入 detach，用 KL 辅助损失单独训练。只替换 Attention。

文件开头为运行命令：
    python 012_CSA/CSA.py
"""
# 运行命令：python 012_CSA/CSA.py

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
class CSAConfig(ModelConfig):
    csa_comp_ratio: int = 4
    csa_topk: int = 64
    csa_window: int = 64
    csa_index_heads: int = 2
    csa_index_dim: int = 32
    csa_kl_coef: float = 0.1


class CSAAttention(Attention):
    """压缩 entry 的稀疏选择 + 滑动窗口注意。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ratio = cfg.csa_comp_ratio
        self.topk = cfg.csa_topk
        self.window = cfg.csa_window
        self.index_heads = cfg.csa_index_heads
        self.index_dim = cfg.csa_index_dim
        self.kl_coef = cfg.csa_kl_coef
        D, C = cfg.head_dim, cfg.d_model
        # 压缩权重：每个 token 标量权重 + 可学习位置偏置，组内 softmax 后加权求和
        self.k_comp_w = nn.Linear(D, 1, bias=False)
        self.v_comp_w = nn.Linear(D, 1, bias=False)
        self.k_comp_pos = nn.Parameter(torch.zeros(self.ratio))
        self.v_comp_pos = nn.Parameter(torch.zeros(self.ratio))
        self.index_q = nn.Linear(C, self.index_heads * self.index_dim, bias=False)
        self.index_k = nn.Linear(C, self.index_dim, bias=False)
        self.index_w = nn.Linear(C, self.index_heads, bias=False)

    def _compress(self, x, weight_layer, pos_bias, T):
        # x: [B,H,T,D] -> [B,H,nb,D]
        B, H, _, D = x.shape
        m = self.ratio
        nb = (T + m - 1) // m
        pad = nb * m - T
        xp = F.pad(x, (0, 0, 0, pad)) if pad else x
        blocks = xp.reshape(B, H, nb, m, D)                        # [B,H,nb,m,D]
        logits = weight_layer(blocks) + pos_bias.view(1, 1, 1, m, 1)
        if pad:
            valid_pos = (torch.arange(nb * m, device=x.device) < T).view(1, 1, nb, m, 1)
            logits = logits.masked_fill(~valid_pos, float("-inf"))
        alpha = torch.softmax(logits, dim=3)                       # [B,H,nb,m,1]
        return (alpha * blocks).sum(dim=3)                         # [B,H,nb,D]

    def _pool_index(self, raw, T):
        # raw: [B,T,dI] -> [B,nb,dI]，组内均值
        B, _, d = raw.shape
        m = self.ratio
        nb = (T + m - 1) // m
        pad = nb * m - T
        if pad:
            xp = F.pad(raw, (0, 0, 0, pad))
            blocks = xp.reshape(B, nb, m, d)
            valid = (torch.arange(nb * m, device=raw.device) < T).view(1, nb, m, 1)
            return (blocks * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1)
        return raw.reshape(B, nb, m, d).mean(dim=2)

    def _indexer_kl(self, q, k_c, logits, valid):
        # valid: [T,nb]；只对至少有一个可见压缩 entry 的行计算 KL
        B, H, T, D = q.shape
        nb = k_c.shape[2]
        has = valid.any(-1)
        if not has.any():
            return logits.sum() * 0.0
        scale = D ** -0.5
        with torch.no_grad():
            p = torch.zeros(B, T, nb, device=q.device, dtype=torch.float32)
            for h in range(H):
                s = torch.matmul(q[:, h].float(), k_c[:, h].float().transpose(-1, -2)) * scale
                s = s.masked_fill(~valid[None], float("-inf"))
                p += torch.softmax(s, dim=-1)
            p = torch.nan_to_num(p / H, nan=0.0)
        logq = torch.log_softmax(
            logits.float().masked_fill(~valid[None], float("-inf")), dim=-1)
        logq = torch.nan_to_num(logq, nan=0.0, neginf=0.0)
        p_v, logq_v, valid_v = p[:, has], logq[:, has], valid[has]
        terms = p_v * (p_v.clamp_min(1e-9).log() - logq_v)
        terms = terms.masked_fill(~valid_v[None], 0.0)
        return terms.sum(-1).mean()

    def forward(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        k_c = self._compress(k, self.k_comp_w, self.k_comp_pos, T)
        v_c = self._compress(v, self.v_comp_w, self.v_comp_pos, T)
        nb = k_c.shape[2]

        t_idx = torch.arange(T, device=x.device)
        block_end = (torch.arange(nb, device=x.device) + 1) * self.ratio - 1
        valid = block_end[None, :] <= t_idx[:, None]               # [T,nb]

        xd = x.detach()
        qI = self.index_q(xd).view(B, T, self.index_heads, self.index_dim)
        kI = self._pool_index(self.index_k(xd), T)                 # [B,nb,dI]，单头共享
        wI = self.index_w(xd)                                       # [B,T,H_I]
        I = None
        for j in range(self.index_heads):
            dots = F.relu(torch.matmul(qI[:, :, j], kI.transpose(-1, -2))) * wI[:, :, j].unsqueeze(-1)
            I = dots if I is None else I + dots                     # [B,T,nb]
        I_masked = I.masked_fill(~valid[None], float("-inf"))
        k_sel = min(self.topk, nb)
        top = I_masked.topk(k_sel, dim=-1).indices
        sel_c = torch.zeros(B, T, nb, dtype=torch.bool, device=x.device)
        sel_c.scatter_(-1, top, True)
        sel_c &= valid[None]

        # 候选 KV = 压缩 entry + 原始 token；mask = 选中压缩 entry ∪ 滑动窗口
        k_comb = torch.cat([k_c, k], dim=2)                        # [B,H,nb+T,D]
        v_comb = torch.cat([v_c, v], dim=2)
        dist = t_idx[:, None] - t_idx[None, :]
        win = (dist >= 0) & (dist < self.window)                   # [T,T]
        mask = torch.cat([sel_c, win[None].expand(B, T, T)], dim=-1)
        o = F.scaled_dot_product_attention(q, k_comb, v_comb, attn_mask=mask[:, None])

        if self.training:
            self.aux_loss = self.kl_coef * self._indexer_kl(q.detach(), k_c.detach(), I, valid)
        else:
            self.aux_loss = None
        o = o.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(o)


class CSABlock(Block):
    """只把 base Block 的 Attention 换成 CSAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = CSAAttention(cfg)


class CSAModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 CSABlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(CSABlock(cfg) for _ in range(cfg.n_layers))
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)

    def forward(self, input_ids):
        out = super().forward(input_ids)
        aux = [b.attn.aux_loss for b in self.blocks if b.attn.aux_loss is not None]
        self.aux_loss = sum(aux) if aux else None
        return out


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = CSAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=CSAConfig(),
               log_path=str(here / "012_csa.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
