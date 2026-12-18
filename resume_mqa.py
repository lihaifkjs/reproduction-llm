"""从 MQA checkpoint 第 800 步续训到 2107 步（cfg 与 MQA.py 入口一致，默认 ModelConfig）。"""
import sys

sys.path.insert(0, r"E:\reproduction")

import base
from MQA.MQA import MQAModel

base.NaiveTransformerModel = MQAModel
base.train(
    data_path=r"E:\reproduction\data\tokens_for_pretrain.bin",
    log_path=r"E:\reproduction\MQA\006_mqa.log",
    ckpt_path=r"E:\reproduction\MQA\checkpoints\pretrain.ckpt",
    resume=True,
)
