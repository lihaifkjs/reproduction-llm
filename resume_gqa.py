"""从 GQA checkpoint 第 1400 步续训到 2107 步（cfg 与 GQA.py 入口一致）。"""
import sys

sys.path.insert(0, r"E:\reproduction")

sys.path.insert(0, r"E:\reproduction\001_base")
import base
sys.path.insert(0, r"E:\reproduction\005_GQA")
from GQA import GQAModel, GQAConfig

base.NaiveTransformerModel = GQAModel
base.train(
    data_path=r"E:\reproduction\data\tokens_for_pretrain.bin",
    cfg=GQAConfig(max_seq_len=1024),
    log_path=r"E:\reproduction\005_GQA\005_gqa.log",
    ckpt_path=r"E:\reproduction\005_GQA\checkpoints\pretrain.ckpt",
    resume=True,
)
