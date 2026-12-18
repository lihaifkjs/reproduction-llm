"""恢复训练驱动：GQA 从 1400 续训 -> MQA 全新训练。"""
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
    ("005_gqa_resume", [PY, "-u", os.path.join(ROOT, "resume_gqa.py")]),
    ("006_mqa", [PY, "-u", os.path.join(ROOT, r"006_MQA\MQA.py")]),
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
