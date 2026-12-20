"""DMC（Dynamic Memory Compression）变体：复用 base.py 的 NaiveTransformerModel。

实现参考 MyLLM/src/dmc/model.py：
- 每个 (层,头) 把 T 个 token 的 KV 按 α 合并成若干缓存项，段内 ω 加权平均
- 训练用软 α + Hillis-Steele 并行扫描；评估用硬 α + cumsum 段内平均
- causal：α/ω 只看当前位置 q/k；nc：额外用双向编码器读出的未来信息修正决策
- 损失 = CE + ℓ_CR，target_cr 控制目标压缩率
"""
import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "001_base"))

from base import MLP, Block, ModelConfig, NaiveTransformerModel


# ---------------------------------------------------------------- 并行原语
def _assoc_scan(a, b):
    """一阶线性递推 s_t = a_t·s_{t-1} + b_t 的并行前缀解（Hillis-Steele 扫描）。"""
    T = a.size(2)
    A, B = a, b
    offset = 1
    while offset < T:
        A_sh = F.pad(A, (offset, 0), value=1.0)[:, :, :T]
        B_sh = F.pad(B, (0, 0, offset, 0))[:, :, :T]
        B = B_sh * A.unsqueeze(-1) + B
        A = A_sh * A
        offset *= 2
    return B


def soft_segment_states(a_soft, omega, k, v):
    """软 α 的部分累积状态，返回 (k̃, ṽ)，各 (B,H,T,d)。"""
    d = k.size(-1)
    b = torch.cat([omega.unsqueeze(-1), omega.unsqueeze(-1) * k,
                   omega.unsqueeze(-1) * v], -1).float()
    S = _assoc_scan(a_soft.float(), b)
    z = S[..., :1].clamp_min(1e-6)
    return S[..., 1:1 + d] / z, S[..., 1 + d:] / z


def soft_visibility_mask(a_soft):
    """论文 Fig.3 的软加性掩码 (B,H,T,T)。"""
    B, H, T = a_soft.shape
    idx = torch.arange(T, device=a_soft.device)
    col = torch.log((1 - a_soft[:, :, 1:]).clamp_min(1e-6))
    add = torch.zeros(B, H, T, T, device=a_soft.device, dtype=a_soft.dtype)
    add[:, :, :, :T - 1] = col[:, :, None, :]
    add = add.masked_fill(idx[None, :] > idx[:, None], float("-inf"))
    return add.masked_fill(torch.eye(T, dtype=torch.bool, device=a_soft.device), 0.0)


# ---------------------------------------------------------------- 硬 α 推理路径
def segment_partial_mean(w, x, alpha_hard):
    """硬 α 下段内截至位置 t 的加权平均（cumsum 并行，与软路径在 α∈{0,1} 等价）。"""
    B, H, T, d = x.shape
    pos = torch.arange(T, device=x.device)
    start = torch.where(alpha_hard < 0.5, pos, torch.zeros_like(pos)).cummax(-1).values
    off = (start - 1).clamp(min=0)
    has_off = (start > 0).unsqueeze(-1)
    w32 = w.float()
    cw = w32.cumsum(-1)
    cx = (w32.unsqueeze(-1) * x.float()).cumsum(2)
    cw0 = torch.gather(cw, -1, off).unsqueeze(-1) * has_off
    cx0 = torch.gather(cx, 2, off.unsqueeze(-1).expand(B, H, T, d)) * has_off
    z = (cw.unsqueeze(-1) - cw0).clamp_min(1e-6)
    return ((cx - cx0) / z).to(x.dtype)


def segment_visibility(alpha_hard):
    """硬可见性掩码 (B,H,T,T) bool：q_i 看段末状态与自己的对角线。"""
    B, H, T = alpha_hard.shape
    end = torch.ones_like(alpha_hard, dtype=torch.bool)
    end[:, :, :-1] = alpha_hard[:, :, 1:] < 0.5
    causal = torch.ones(T, T, dtype=torch.bool, device=alpha_hard.device).tril_()
    eye = torch.eye(T, dtype=torch.bool, device=alpha_hard.device)
    return causal[None, None] & (eye[None, None] | end[:, :, None, :])


class BlockOutput(NamedTuple):
    x: torch.Tensor
    l_soft: torch.Tensor
    l_hard: torch.Tensor


class DMCBlock(Block):
    """DMC 合并注意力 + base 的 MLP；mode 决定 α/ω 决策来源。"""

    def __init__(self, cfg, mode="causal"):
        super().__init__(cfg)
        del self.attn
        assert mode in ("causal", "nc")
        assert cfg.head_dim >= 2, "第 0 通道要留作决策分数"
        self.mode = mode
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if mode == "causal":
            self.dec_bias = nn.Parameter(torch.ones(cfg.n_heads))
        else:
            self.dec_head = nn.Linear(cfg.d_model, 2 * cfg.n_heads, bias=False)
            self.dec_bias = nn.Parameter(torch.ones(cfg.n_heads))

    def decide(self, q, k, h=None, nc_mask=None):
        """返回 (α_soft, ω)，形状 (B,H,T)；α 在位置 0 恒为 0。"""
        if self.mode == "causal":
            a_logit = k[..., 0] - self.dec_bias[None, :, None]
            w_logit = q[..., 0]
        else:
            dec = self.dec_head(h)
            a_nc = dec[..., : self.n_heads].transpose(1, 2)
            w_nc = dec[..., self.n_heads:].transpose(1, 2)
            a_ca = k[..., 0] - self.dec_bias[None, :, None]
            w_ca = q[..., 0]
            if nc_mask is None:
                a_logit, w_logit = a_ca + a_nc, w_ca + w_nc
            else:
                a_logit = torch.where(nc_mask, a_ca + a_nc, a_ca)
                w_logit = torch.where(nc_mask, w_ca + w_nc, w_ca)
        a_soft = a_logit.sigmoid()
        pos_mask = torch.ones_like(a_soft)
        pos_mask[:, :, 0] = 0.0
        return a_soft * pos_mask, w_logit.sigmoid()

    def forward(self, x, h=None, nc_mask=None):
        B, T, _ = x.shape
        xn = self.attn_norm(x)
        q = self.q_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        a_soft, omega = self.decide(q, k, h, nc_mask)
        q = F.pad(q[..., 1:], (1, 0))
        k = F.pad(k[..., 1:], (1, 0))

        if self.training:
            k_m, v_m = soft_segment_states(a_soft, omega, k, v)
            k_m = k_m.to(q.dtype)
            v_m = v_m.to(q.dtype)
            scores = (q @ k_m.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores + soft_visibility_mask(a_soft)
        else:
            a_hard = (a_soft > 0.5).to(x.dtype)
            self.last_alpha = a_hard.detach()
            k_m = segment_partial_mean(omega, k, a_hard)
            v_m = segment_partial_mean(omega, v, a_hard)
            scores = (q @ k_m.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~segment_visibility(a_hard), float("-inf"))

        out = scores.softmax(-1).to(q.dtype) @ v_m
        out = out.transpose(1, 2).reshape(B, T, -1)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.mlp_norm(x))

        a_hard = (a_soft > 0.5).to(x.dtype)
        self.last_alpha = a_hard.detach()
        l_soft = 1 + (1 - a_soft[..., 1:]).sum(-1)
        l_hard = (1 + (1 - a_hard[..., 1:]).sum(-1)).detach()
        return BlockOutput(x, l_soft, l_hard)


class BiEncoderBlock(nn.Module):
    """nc 决策特征编码器：一个非因果注意力 block（复用 base.MLP）。"""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.attn_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.mlp_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, key_mask=None):
        B, T, _ = x.shape
        xn = self.attn_norm(x)
        q = self.q_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        x = x + self.o_proj(y.transpose(1, 2).reshape(B, T, -1))
        return x + self.mlp(self.mlp_norm(x))


class DMCModel(NaiveTransformerModel):
    """base 主干 + 每层 DMCBlock；forward(input_ids, prompt_len=None) -> logits。"""

    def __init__(self, cfg, mode="causal", target_cr=4.0, grad_checkpoint=True):
        super().__init__(cfg)
        assert mode in ("causal", "nc")
        self.mode = mode
        self.target_cr = target_cr
        self.grad_checkpoint = grad_checkpoint
        self.encoder = BiEncoderBlock(cfg) if mode == "nc" else None
        self.blocks = nn.ModuleList(DMCBlock(cfg, mode) for _ in range(cfg.n_layers))
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            block.apply(self._init_weights)
            nn.init.normal_(block.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)
        if self.encoder is not None:
            self.encoder.apply(self._init_weights)
        self.aux_penalty = torch.tensor(0.0)
        self._cache_cr = torch.tensor(1.0)

    def forward(self, input_ids, prompt_len=None):
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(f"序列长度 {input_ids.shape[1]} 超过 max_seq_len={self.cfg.max_seq_len}")
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        nc_mask = key_mask = None
        if self.mode == "nc" and prompt_len is not None:
            nc_mask = (pos[None, :] < prompt_len[:, None])[:, None, :]
            key_mask = nc_mask[:, None, :, :]
        x = self.embed_tokens(input_ids)
        x = self.pos_enc(x)
        h = self.encoder(x, key_mask) if self.encoder is not None else None
        outs = []
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                out = grad_ckpt(block, x, h, nc_mask, use_reentrant=False)
            else:
                out = block(x, h, nc_mask)
            outs.append(out)
            x = out.x
        keep = torch.stack([o.l_soft for o in outs])
        L, _, H = keep.shape
        excess = (keep.sum(dim=(0, 2)) - L * H * T / self.target_cr).clamp_min(0)
        self.aux_penalty = (excess / (L * H * T)).mean()
        with torch.no_grad():
            l_hard = torch.stack([o.l_hard for o in outs]).float().mean()
            self._cache_cr = T / l_hard
        return self.lm_head(self.norm(x))

    @property
    def last_cache_cr(self):
        """最近一次前向的实测压缩率（硬 α 口径）：T / 平均缓存项数。"""
        return float(self._cache_cr)


def _masked_ce(logits, y, prompt_len):
    r = torch.arange(y.size(1), device=y.device)
    keep = r[None, :] >= (prompt_len[:, None] - 1)
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                         reduction="none").view(y.shape)
    return (ce * keep).sum() / keep.sum().clamp(min=1)


def train(data_path="data/tokens_for_pretrain.bin", seq_len=1024, micro_batch=4,
          grad_accum=64, steps=None, cfg=None, log_path="005_DMC/005_dmc.log",
          ckpt_path="checkpoints/dmc.ckpt", resume=False, mode="causal",
          target_cr=4.0, grad_checkpoint=True):
    """在 uint16 token 文件上训练 DMCModel（CE + ℓ_CR）。"""
    import logging
    from contextlib import nullcontext

    import numpy as np

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=log_path, filemode="a", level=logging.INFO,
                        format="%(asctime)s  %(message)s", force=True)
    log = logging.getLogger(__name__)

    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    tokens = np.memmap(data_path, dtype=np.uint16, mode="r")
    n_val = int(len(tokens) * 0.01)
    train_tokens, val_tokens = tokens[:-n_val], tokens[-n_val:]

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    def autocast_ctx():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def get_batch(data, batch_size, rng):
        starts = rng.integers(0, len(data) - seq_len, size=batch_size)
        buf = np.stack([data[s:s + seq_len + 1] for s in starts]).astype(np.int64)
        return (torch.from_numpy(buf[:, :-1]).to(device),
                torch.from_numpy(buf[:, 1:]).to(device))

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cfg = cfg or ModelConfig(max_seq_len=seq_len)
    model = DMCModel(cfg, mode=mode, target_cr=target_cr,
                     grad_checkpoint=grad_checkpoint).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95),
                            weight_decay=0.1)
    total_steps = steps or len(train_tokens) // (micro_batch * grad_accum * seq_len)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps, eta_min=3e-5)
    vx, vy = get_batch(val_tokens, micro_batch, np.random.default_rng(0))
    out = Path(ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "step": step}, out)
        log.info("checkpoint saved: %s  step %d", out, step)

    start_step = 0
    if resume:
        if not out.exists():
            raise FileNotFoundError(f"checkpoint 不存在: {out}")
        ckpt = torch.load(out, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        log.info("resumed from %s  step %d", out, start_step)

    log.info("device=%s  params=%d  total_steps=%d  mode=%s  target_cr=%.2f",
             device, sum(p.numel() for p in model.parameters()), total_steps,
             mode, target_cr)
    for step in range(start_step, total_steps):
        model.target_cr = 1 + (target_cr - 1) * min(1.0, 2 * step / max(1, total_steps))
        opt.zero_grad(set_to_none=True)
        ce_sum = aux_sum = 0.0
        pl = None
        for _ in range(grad_accum):
            x, y = get_batch(train_tokens, micro_batch, rng)
            if mode == "nc":
                pl = torch.from_numpy(rng.integers(seq_len // 4, 3 * seq_len // 4,
                                                   size=micro_batch)).to(device)
                with autocast_ctx():
                    logits = model(x, prompt_len=pl)
                    ce = _masked_ce(logits, y, pl)
                    loss = (ce + model.aux_penalty) / grad_accum
            else:
                with autocast_ctx():
                    logits = model(x)
                    ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
                    loss = (ce + model.aux_penalty) / grad_accum
            loss.backward()
            ce_sum += ce.item() / grad_accum
            aux_sum += float(model.aux_penalty.detach()) / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 10 == 0 or step + 1 == total_steps:
            with torch.no_grad():
                if mode == "nc":
                    mask = torch.arange(y.size(1), device=device)[None, :] >= (pl[:, None] - 1)
                    acc = (logits.argmax(-1)[mask] == y[mask]).float().mean().item()
                else:
                    acc = (logits.argmax(-1) == y).float().mean().item()
            log.info("step %d/%d  loss %.4f  acc %.3f  aux %.4f  cache_cr %.2f",
                     step + 1, total_steps, ce_sum + aux_sum, acc, aux_sum,
                     model.last_cache_cr)
        if (step + 1) % 100 == 0 or step + 1 == total_steps:
            model.eval()
            with torch.no_grad(), autocast_ctx():
                if mode == "nc":
                    pl_val = torch.full((vx.size(0),), seq_len // 2,
                                        dtype=torch.long, device=device)
                    val_logits = model(vx, prompt_len=pl_val)
                    val_loss = _masked_ce(val_logits, vy, pl_val)
                    mask = torch.arange(vy.size(1), device=device)[None, :] >= (pl_val[:, None] - 1)
                    val_acc = (val_logits.argmax(-1)[mask] == vy[mask]).float().mean().item()
                else:
                    val_logits = model(vx)
                    val_loss = F.cross_entropy(val_logits.reshape(-1, cfg.vocab_size),
                                               vy.reshape(-1))
                    val_acc = (val_logits.argmax(-1) == vy).float().mean().item()
                cr = model.last_cache_cr
            model.train()
            log.info("step %d/%d  val_loss %.4f  ppl %.2f  val_acc %.3f  cache_cr %.2f",
                     step + 1, total_steps, val_loss.item(),
                     math.exp(min(val_loss.item(), 20.0)), val_acc, cr)
        if (step + 1) % 100 == 0 and step + 1 < total_steps:
            save_checkpoint(step + 1)
    save_checkpoint(total_steps)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    train(data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
          log_path=str(here / "005_dmc.log"),
          ckpt_path=str(here / "checkpoints" / "dmc.ckpt"))
