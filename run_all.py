"""夜间顺序训练驱动：base 续训 -> SinPositionEncoding -> RoPE -> GQA -> MQA。

每个模型一个独立子进程，一个失败就停止后续（避免把时间浪费在状态不明的训练上）。
"""
import datetime
import os
import subprocess
import sys
import time

ROOT = r"E:\reproduction"
os.chdir(ROOT)
PY = sys.executable


def log(msg):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


JOBS = [
    ("001_base_resume", [PY, "-u", "-c", "import sys; sys.path.insert(0, '001_base'); import base; base.train(resume=True)"]),
    ("002_sin", [PY, "-u", r"002_SinPositionEncoding\SinusoidalPositionEncoding.py"]),
    ("003_rope", [PY, "-u", r"003_RoPE\RoPE.py"]),
    ("005_gqa", [PY, "-u", r"005_GQA\GQA.py"]),
    ("006_mqa", [PY, "-u", r"006_MQA\MQA.py"]),
]

results = []
log(f"python={PY}")
for name, cmd in JOBS:
    log(f"START {name}")
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    dt = time.time() - t0
    log(f"EXIT {name} rc={rc} elapsed={dt:.0f}s")
    results.append((name, rc, round(dt)))
    if rc != 0:
        log(f"STOP: {name} failed (rc={rc})")
        break

log("ALL DONE " + repr(results))
sys.exit(0 if all(r[1] == 0 for r in results) else 1)
