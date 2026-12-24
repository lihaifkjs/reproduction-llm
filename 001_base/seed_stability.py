"""001_base 多 seed 稳定性实验：每个 seed 独立随机划分 val。

复用 base.train，只传 seed 与 random_val_split=True。
日志/ckpt 按 seed 命名，互不覆盖。
"""
import argparse
from pathlib import Path

import base

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=[42, 43, 44])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    for seed in args.seeds:
        base.train(
            data_path=str(here.parent / "data" / "tokens_for_pretrain.bin"),
            seed=seed,
            random_val_split=True,
            resume=args.resume,
            log_path=str(here / "seeds" / f"base_seed{seed}_run4.log"),
            ckpt_path=str(here / "seeds" / "checkpoints" / f"pretrain_seed{seed}_run4.ckpt"),
        )
