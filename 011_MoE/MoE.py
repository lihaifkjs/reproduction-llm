"""MoE（Mixture-of-Experts）模型变体：继承 base.py 的 Block/NaiveTransformerModel。

只把每个 block 的 FFN 替换为 top-k 稀疏专家：router 对每个 token 在 E 个
MLP 专家上打分，取概率最高的 k 个专家加权求和；专家结构沿用 base 的 MLP。
使用标准负载均衡辅助损失，通过 base.train 中可选的 model.aux_loss 钩子加入。

文件开头为运行命令：
    python 011_MoE/MoE.py
"""
# 运行命令：python 011_MoE/MoE.py

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Block, MLP, ModelConfig, NaiveTransformerModel


@dataclass
class MoEConfig(ModelConfig):
    n_experts: int = 4
    top_k: int = 1
    aux_loss_coef: float = 0.01


class MoEMLP(nn.Module):
    """稀疏专家 FFN。张量形状：x [B,T,C] -> [B,T,C]，N=B*T。"""

    def __init__(self, cfg):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(MLP(cfg) for _ in range(cfg.n_experts))
        self.aux_loss_coef = cfg.aux_loss_coef

    def forward(self, x):
        B, T, C = x.shape
        N = B * T
        xf = x.reshape(N, C)

        logits = self.gate(xf)                                  # [N, E]
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = probs.topk(self.top_k, dim=-1)           # [N, k]

        y = torch.zeros_like(xf)
        for slot in range(self.top_k):
            token_idx = top_i[:, slot]
            weight = top_w[:, slot]
            for e in range(self.n_experts):
                mask = token_idx == e
                if mask.any():
                    tok = mask.nonzero(as_tuple=True)[0]
                    out = self.experts[e](xf[tok]) * weight[tok].unsqueeze(-1)
                    y = y.index_add(0, tok, out)

        if self.training:
            # Switch 式负载均衡：E * sum(f_e * P_e)，f_e 为分到该专家的 token 比例
            with torch.no_grad():
                counts = torch.bincount(top_i.reshape(-1), minlength=self.n_experts).float()
                frac = counts / counts.sum()
            prob_mean = probs.mean(dim=0)                       # [E]
            self.aux_loss = self.aux_loss_coef * self.n_experts * torch.sum(frac * prob_mean)
        else:
            self.aux_loss = None
        return y.view(B, T, C)


class MoEBlock(Block):
    """只把 base Block 的 MLP 换成 MoEMLP。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mlp = MoEMLP(cfg)


class MoEModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 MoEBlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(MoEBlock(cfg) for _ in range(cfg.n_layers))
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            for expert in block.mlp.experts:
                nn.init.normal_(expert.fc2.weight, mean=0.0, std=scaled_std)

    def forward(self, input_ids):
        out = super().forward(input_ids)
        # 多个 block 的辅助损失相加，供 base.train 的 aux_loss 钩子使用
        aux = [b.mlp.aux_loss for b in self.blocks if b.mlp.aux_loss is not None]
        self.aux_loss = sum(aux) if aux else None
        return out


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = MoEModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=MoEConfig(),
               log_path=str(here / "011_moe.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
