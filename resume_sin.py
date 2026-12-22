"""从 SinPositionEncoding checkpoint 第 1500 步续训到 2107 步（cfg 与 SinusoidalPositionEncoding.py 入口一致）。"""
import sys

sys.path.insert(0, r"E:\reproduction")
sys.path.insert(0, r"E:\reproduction\001_base")
import base
sys.path.insert(0, r"E:\reproduction\003_SinPositionEncoding")
from SinusoidalPositionEncoding import SinusoidalModel

base.NaiveTransformerModel = SinusoidalModel
base.train(
    data_path=r"E:\reproduction\data\tokens_for_pretrain.bin",
    log_path=r"E:\reproduction\003_SinPositionEncoding\003_sinPositionEncoding.log",
    ckpt_path=r"E:\reproduction\003_SinPositionEncoding\checkpoints\pretrain.ckpt",
    resume=True,
)
