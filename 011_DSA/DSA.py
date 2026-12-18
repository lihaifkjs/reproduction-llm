"""DSA（DeepSeek Sparse Attention）模型变体：继承 base.py 的 Attention/Block/NaiveTransformerModel。

lightning indexer 用少量 index head 计算 ReLU 打分（key 为单头共享），
每个 query 因果地选 Top-k token 后再做普通多头注意力；indexer 输入 detach，
用主注意力分布作为目标、以 KL 辅助损失单独训练 indexer。只替换 Attention。

文件开头为运行命令：
    python 011_DSA/DSA.py
"""
# 运行命令：python 011_DSA/DSA.py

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
class DSAConfig(ModelConfig):
    dsa_index_heads: int = 2
    dsa_index_dim: int = 32
    dsa_topk: int = 128
    dsa_kl_coef: float = 0.1


class DSAAttention(Attention):
    """lightning indexer + 因果 Top-k token 稀疏注意力。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.index_heads = cfg.dsa_index_heads
        self.index_dim = cfg.dsa_index_dim
        self.topk = cfg.dsa_topk
        self.kl_coef = cfg.dsa_kl_coef
        C = cfg.d_model
        self.index_q = nn.Linear(C, self.index_heads * self.index_dim, bias=False)
        self.index_k = nn.Linear(C, self.index_dim, bias=False)
        self.index_w = nn.Linear(C, self.index_heads, bias=False)

    def _indexer_kl(self, q, k, logits, causal):
        """KL(主注意力分布 || indexer 分布)；目标跨 head 求和后归一化。"""
        B, H, T, D = q.shape
        scale = D ** -0.5
        with torch.no_grad():
            p = torch.zeros(B, T, T, device=q.device, dtype=torch.float32)
            for h in range(H):
                s = torch.matmul(q[:, h].float(), k[:, h].float().transpose(-1, -2)) * scale
                s = s.masked_fill(~causal[None], float("-inf"))
                p += torch.softmax(s, dim=-1)
            p /= H
        logq = torch.log_softmax(
            logits.float().masked_fill(~causal[None], float("-inf")), dim=-1)
        logq = logq.masked_fill(~causal[None], 0.0)
        terms = p * (p.clamp_min(1e-9).log() - logq)
        terms = terms.masked_fill(~causal[None], 0.0)
        return terms.sum(-1).mean()

    def forward(self, x):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        causal = torch.arange(T, device=x.device)[None, :] <= \
            torch.arange(T, device=x.device)[:, None]               # [T,T]

        # indexer 输入 detach：aux loss 只训练 indexer，主模型不向 indexer 回传梯度
        xd = x.detach()
        qI = self.index_q(xd).view(B, T, self.index_heads, self.index_dim)
        kI = self.index_k(xd)                                       # [B,T,dI]，单头共享
        wI = self.index_w(xd)                                       # [B,T,H_I]
        I = None
        for j in range(self.index_heads):
            dots = F.relu(torch.matmul(qI[:, :, j], kI.transpose(-1, -2))) * wI[:, :, j].unsqueeze(-1)
            I = dots if I is None else I + dots                     # [B,T,T]
        I = I.masked_fill(~causal[None], float("-inf"))
        k_sel = min(self.topk, T)
        top = I.topk(k_sel, dim=-1).indices                        # [B,T,k]
        sel = torch.zeros(B, T, T, dtype=torch.bool, device=x.device)
        sel.scatter_(-1, top, True)
        sel &= causal[None]

        o = F.scaled_dot_product_attention(q, k, v, attn_mask=sel[:, None])

        if self.training:
            self.aux_loss = self.kl_coef * self._indexer_kl(q.detach(), k.detach(), I, causal)
        else:
            self.aux_loss = None
        o = o.transpose(1, 2).reshape(B, T, H * D)
        return self.o_proj(o)


class DSABlock(Block):
    """只把 base Block 的 Attention 换成 DSAAttention。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.attn = DSAAttention(cfg)


class DSAModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 DSABlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(DSABlock(cfg) for _ in range(cfg.n_layers))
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
    base.NaiveTransformerModel = DSAModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=DSAConfig(),
               log_path=str(here / "011_dsa.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
