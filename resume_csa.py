"""从 CSA checkpoint 第 100 步续训到 2107 步（cfg 与 014_CSA/CSA.py 入口一致）。"""
import sys

sys.path.insert(0, r"E:\reproduction")
sys.path.insert(0, r"E:\reproduction\001_base")
import base
sys.path.insert(0, r"E:\reproduction\014_CSA")
from CSA import CSAConfig, CSAModel

base.NaiveTransformerModel = CSAModel
base.train(
    data_path=r"E:\reproduction\data\tokens_for_pretrain.bin",
    cfg=CSAConfig(),
    log_path=r"E:\reproduction\014_CSA\014_csa.log",
    ckpt_path=r"E:\reproduction\014_CSA\checkpoints\pretrain.ckpt",
    resume=True,
)
