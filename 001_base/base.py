"""极简 decoder-only Transformer（NaiveTransformerModel）。

LayerNorm + 可学习位置编码 + ReLU FFN + 因果自注意力。
张量形状约定：B=batch, T=序列长, C=通道维(模型宽度), V=词表大小。
"""
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ffn_hidden: int = 3072            # 4 × d_model
    max_seq_len: int = 1024
    norm_eps: float = 1e-5
    tie_weights: bool = True

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


class LearnedPositionEncoding(nn.Module):
    """可学习的绝对位置编码：每个位置一个可训练向量，与 token embedding 相加。"""

    def __init__(self, max_len, d_model):
        super().__init__()
        self.emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        return x + self.emb(pos)


class Attention(nn.Module):
    """多头因果自注意力。"""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(y)


class MLP(nn.Module):
    """ReLU FFN：fc2(relu(fc1(x)))"""

    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class Block(nn.Module):
    """pre-norm 残差块：x = x + attn(LayerNorm(x)); x = x + mlp(LayerNorm(x))"""

    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class NaiveTransformerModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_enc = LearnedPositionEncoding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        scaled_std = 0.02 / (2 * cfg.n_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=scaled_std)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(f"序列长度 {input_ids.shape[1]} 超过 max_seq_len={self.cfg.max_seq_len}")
        x = self.embed_tokens(input_ids)
        x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)


def train(data_path="data/tokens_for_pretrain.bin", seq_len=1024, micro_batch=4,
          grad_accum=64, steps=None, cfg=None,
          log_path="001_base/001_base_NaiveTransformerModel.log",
          ckpt_path="001_base/checkpoints/pretrain.ckpt", resume=False,
          seed=42, random_val_split=False):
    """在 uint16 token 文件上预训练 NaiveTransformerModel。"""
    import logging
    from contextlib import nullcontext
    from pathlib import Path

    import numpy as np
    from torch.utils.flop_counter import FlopCounterMode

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
    if random_val_split:
        # 该 seed 随机选一段连续 1% token 作 val；train 被挖成两段分别采样，避免跨段拼接
        split_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
        val_start = int(split_rng.integers(0, len(tokens) - n_val + 1))
        train_tokens = [tokens[:val_start], tokens[val_start + n_val:]]
        val_tokens = tokens[val_start:val_start + n_val]
    else:
        val_start = len(tokens) - n_val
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
        if not isinstance(data, list):
            starts = rng.integers(0, len(data) - seq_len, size=batch_size)
            buf = np.stack([data[s:s + seq_len + 1] for s in starts]).astype(np.int64)
        else:
            usable = np.array([len(s) - seq_len for s in data], dtype=np.float64)
            weights = usable / usable.sum()
            seg_idx = rng.choice(len(data), size=batch_size, p=weights)
            starts = [int(rng.integers(0, int(usable[i]))) for i in seg_idx]
            buf = np.stack([data[i][s:s + seq_len + 1]
                            for i, s in zip(seg_idx, starts)]).astype(np.int64)
        x = torch.from_numpy(buf[:, :-1]).to(device)
        y = torch.from_numpy(buf[:, 1:]).to(device)
        return x, y

    torch.manual_seed(seed)
    if random_val_split:
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[1])
    else:
        rng = np.random.default_rng(seed)
    cfg = cfg or ModelConfig(max_seq_len=seq_len)
    model = NaiveTransformerModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95),
                            weight_decay=0.1)
    n_train = sum(len(s) for s in train_tokens) if isinstance(train_tokens, list) else len(train_tokens)
    total_steps = steps or n_train // (micro_batch * grad_accum * seq_len)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps, eta_min=3e-5)
    vx, vy = get_batch(val_tokens, micro_batch, np.random.default_rng(0))
    out = Path(ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "step": step}, out)
        log.info("checkpoint saved: %s  step %d", out, step)

    log.info("device=%s  seed=%s  params=%d  total_steps=%d  val_start=%d  val_len=%d",
             device, seed, sum(p.numel() for p in model.parameters()), total_steps,
             val_start, n_val)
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

    tokens_per_step = micro_batch * grad_accum * seq_len
    flops_per_step = None
    t0 = time.perf_counter()
    logged_step = start_step
    for step in range(start_step, total_steps):
        opt.zero_grad(set_to_none=True)
        for micro in range(grad_accum):
            x, y = get_batch(train_tokens, micro_batch, rng)
            measure = flops_per_step is None and micro == 0
            counter = FlopCounterMode(display=False) if measure else nullcontext()
            with counter:
                with autocast_ctx():
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
                    aux_loss = getattr(model, "aux_loss", None)
                    if aux_loss is not None:
                        loss = loss + aux_loss
                (loss / grad_accum).backward()
            if measure:
                # 只测第一个 microbatch 的 fwd+bwd，再按 grad_accum 放大到整个 step
                flops_per_step = counter.get_total_flops() * grad_accum
                log.info("flops: %.2f MFLOPs/token (measured fwd+bwd, one microbatch)",
                         flops_per_step / tokens_per_step / 1e6)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 10 == 0 or step + 1 == total_steps:
            # .item() 会触发同步，确保前面提交的 GPU 内核已完成，之后再取 wall time
            loss_val = loss.item()
            train_acc = (logits.argmax(-1) == y).float().mean().item()
            elapsed = time.perf_counter() - t0
            n_steps = step + 1 - logged_step
            tok_per_s = n_steps * tokens_per_step / elapsed
            step_per_s = n_steps / elapsed
            tflops = n_steps * (flops_per_step or 0) / elapsed / 1e12
            log.info("step %d/%d  loss %.4f  acc %.3f  tok/s %.0f  step/s %.2f  TFLOPs %.2f",
                     step + 1, total_steps, loss_val, train_acc,
                     tok_per_s, step_per_s, tflops)
            logged_step = step + 1
            t0 = time.perf_counter()
        if (step + 1) % 100 == 0 or step + 1 == total_steps:
            model.eval()
            with torch.no_grad(), autocast_ctx():
                val_logits = model(vx)
                val_loss = F.cross_entropy(val_logits.reshape(-1, cfg.vocab_size),
                                           vy.reshape(-1))
                val_acc = (val_logits.argmax(-1) == vy).float().mean().item()
            model.train()
            log.info("step %d/%d  val_loss %.4f  ppl %.2f  val_acc %.3f",
                     step + 1, total_steps, val_loss.item(),
                     math.exp(min(val_loss.item(), 20.0)), val_acc)
        if (step + 1) % 100 == 0 and step + 1 < total_steps:
            save_checkpoint(step + 1)
    save_checkpoint(total_steps)


if __name__ == "__main__":
    train()
