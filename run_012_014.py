"""顺序训练驱动：007_MQA 续训 -> 002_NoPositionEncoding。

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
    ("007_mqa_resume", [PY, "-u", os.path.join(ROOT, "resume_mqa.py")]),
    ("002_nopos", [PY, "-u", os.path.join(ROOT, r"002_NoPositionEncoding\NoPositionEncoding.py")]),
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
