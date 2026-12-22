"""Plot training metrics from 001_base and 003_sin logs (x axis = step)."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots" / "compare_001_base_vs_003_sin"
PLOTS.mkdir(parents=True, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False

LOGS = {
    "001_base": ROOT / "001_base" / "001_base_NaiveTransformerModel.log",
    "003_sin": ROOT / "003_SinPositionEncoding" / "003_sinPositionEncoding.log",
}

STEP_RE = re.compile(r"step (\d+)/\d+")
METRIC_PATTERNS = {
    "loss": re.compile(r"\bloss ([0-9.]+)"),
    "val_loss": re.compile(r"\bval_loss ([0-9.]+)"),
    "ppl": re.compile(r"\bppl ([0-9.]+)"),
    "acc": re.compile(r"\bacc ([0-9.]+)"),
    "val_acc": re.compile(r"\bval_acc ([0-9.]+)"),
    "tflops": re.compile(r"\bTFLOPs ([0-9.]+)"),
}


def parse_log(path):
    # 003_sin 中途从 step 1500 resume，同一 step 会出现多次；
    # 按 step 去重并保留最后一条（即最终有效的那次运行）。
    data = {key: {} for key in METRIC_PATTERNS}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        step_match = STEP_RE.search(line)
        if not step_match:
            continue
        step = int(step_match.group(1))
        for key, pattern in METRIC_PATTERNS.items():
            match = pattern.search(line)
            if match:
                data[key][step] = float(match.group(1))
    return data


def points(d):
    steps = sorted(d)
    return steps, [d[s] for s in steps]


def draw_metric(ax, name, ylabel, title):
    colors = {"001_base": "#1f77b4", "003_sin": "#d62728"}
    labels = {"001_base": "001_base", "003_sin": "003_sin"}

    for key, color in colors.items():
        d = DATA[key]
        if name in ("loss", "acc") and d[name]:
            ax.plot(*points(d[name]), color=color, linewidth=1.0, alpha=0.55,
                    label=f"{labels[key]} train {name}")
        val_key = f"val_{name}" if name in ("loss", "acc") else name
        if d[val_key]:
            ax.plot(*points(d[val_key]), color=color, linewidth=1.8, linestyle="--",
                    marker="o", markersize=3,
                    label=f"{labels[key]} val {name}" if name in ("loss", "acc") else labels[key])

    if name == "ppl":
        ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_metric(name, ylabel, title):
    fig, ax = plt.subplots(figsize=(9, 5))
    draw_metric(ax, name, ylabel, title)
    fig.tight_layout()
    out = PLOTS / f"{name}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def plot_combined():
    metrics = [
        ("loss", "loss", "loss"),
        ("ppl", "perplexity (log scale)", "PPL"),
        ("acc", "accuracy", "accuracy"),
        ("tflops", "TFLOPs", "TFLOPS"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (name, ylabel, title) in zip(axes.flat, metrics):
        draw_metric(ax, name, ylabel, title)
    fig.suptitle("001_base vs 003_sin", fontsize=16)
    fig.tight_layout()
    out = PLOTS / "combined.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


DATA = {key: parse_log(path) for key, path in LOGS.items()}
if __name__ == "__main__":
    plot_metric("loss", "loss", "001_base vs 003_sin — loss")
    plot_metric("ppl", "perplexity (log scale)", "001_base vs 003_sin — PPL")
    plot_metric("acc", "accuracy", "001_base vs 003_sin — accuracy")
    plot_metric("tflops", "TFLOPs", "001_base vs 003_sin — TFLOPS")
    plot_combined()
