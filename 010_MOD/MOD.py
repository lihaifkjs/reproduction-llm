"""MOD（Mixture-of-Depths）模型变体：继承 base.py 的 Block/NaiveTransformerModel。

每个 block 用轻量 router 给每个 token 打分，只让每条样本内分数最高的
top-k 个 token（k = int(T * capacity_factor)）通过该 block，其余 token
直接走残差恒等；选中 token 的 block 输出按 sigmoid(router score) 门控，
使 router 能通过主语言模型损失端到端训练。不引入位置编码/归一化等额外变量。

文件开头为运行命令：
    python 010_MOD/MOD.py
"""
# 运行命令：python 010_MOD/MOD.py

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import Block, ModelConfig, NaiveTransformerModel


@dataclass
class MODConfig(ModelConfig):
    capacity_factor: float = 0.5


class MODBlock(Block):
    """Mixture-of-Depths block。张量形状：B=batch, T=序列长, C=d_model。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.capacity_factor = cfg.capacity_factor
        self.router = nn.Linear(cfg.d_model, 1, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        k = max(1, int(T * self.capacity_factor))

        logits = self.router(x).squeeze(-1)                 # [B,T]
        idx = logits.topk(k, dim=-1).indices                # [B,k]
        idx = idx.sort(dim=-1).values                       # 保持原时间顺序
        x_sel = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, C))  # [B,k,C]

        block_sel = super().forward(x_sel)                  # [B,k,C]
        gate = torch.sigmoid(logits.gather(1, idx)).unsqueeze(-1)  # [B,k,1]
        y_sel = x_sel + gate * (block_sel - x_sel)

        y = x.clone()
        y.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, C), y_sel)
        return y


class MODModel(NaiveTransformerModel):
    """将 base 模型的 Block 全部替换为 MODBlock。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(MODBlock(cfg) for _ in range(cfg.n_layers))
        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)


if __name__ == "__main__":
    import base

    here = Path(__file__).resolve().parent
    base.NaiveTransformerModel = MODModel
    base.train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
               cfg=MODConfig(),
               log_path=str(here / "010_mod.log"),
               ckpt_path=str(here / "checkpoints" / "pretrain.ckpt"))
