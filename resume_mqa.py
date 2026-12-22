"""从 MQA checkpoint 第 300 步续训到 2107 步（cfg 与 007_MQA/MQA.py 入口一致）。"""
import sys

sys.path.insert(0, r"E:\reproduction")
sys.path.insert(0, r"E:\reproduction\001_base")
import base
sys.path.insert(0, r"E:\reproduction\007_MQA")
from MQA import MQAModel

base.NaiveTransformerModel = MQAModel
base.train(
    data_path=r"E:\reproduction\data\tokens_for_pretrain.bin",
    log_path=r"E:\reproduction\007_MQA\007_mqa.log",
    ckpt_path=r"E:\reproduction\007_MQA\checkpoints\pretrain.ckpt",
    resume=True,
)
