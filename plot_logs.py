"""Plot training metrics from 001_base and 004_RoPE logs."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots" / "compare_001_base_vs_004_rope"
PLOTS.mkdir(exist_ok=True)

FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"
if Path(FONT_PATH).exists():
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

LOGS = {
    "001_base": ROOT / "001_base" / "001_base_NaiveTransformerModel.log",
    "004_rope": ROOT / "004_RoPE" / "004_rope.log",
}

STEP_RE = re.compile(r"step (\d+)/\d+")
# Each pattern captures one metric value; train and val lines are parsed separately.
METRIC_PATTERNS = {
    "loss": re.compile(r"\bloss ([0-9.]+)"),
    "val_loss": re.compile(r"\bval_loss ([0-9.]+)"),
    "ppl": re.compile(r"\bppl ([0-9.]+)"),
    "acc": re.compile(r"\bacc ([0-9.]+)"),
    "val_acc": re.compile(r"\bval_acc ([0-9.]+)"),
    "tflops": re.compile(r"\bTFLOPs ([0-9.]+)"),
    "tok_s": re.compile(r"\btok/s ([0-9.]+)"),
}


def parse_log(path):
    data = {key: [] for key in METRIC_PATTERNS}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        step_match = STEP_RE.search(line)
        if not step_match:
            continue
        step = int(step_match.group(1))
        for key, pattern in METRIC_PATTERNS.items():
            match = pattern.search(line)
            if match:
                data[key].append((step, float(match.group(1))))
    return data


def draw_metric(ax, name, ylabel, title):
    colors = {"001_base": "#1f77b4", "004_rope": "#d62728"}
    labels = {"001_base": "001_base", "004_rope": "004_RoPE"}

    for key, color in colors.items():
        d = DATA[key]
        # Train loss / acc use solid lines; validation uses dashed lines with markers.
        if name in ("loss", "acc") and d[name]:
            x, y = zip(*d[name])
            ax.plot(x, y, color=color, linewidth=1.0, alpha=0.55,
                    label=f"{labels[key]} train {name}")
        val_key = f"val_{name}" if name in ("loss", "acc") else name
        if val_key in d and d[val_key]:
            x, y = zip(*d[val_key])
            ax.plot(x, y, color=color, linewidth=1.8, linestyle="--", marker="o",
                    markersize=3, label=f"{labels[key]} val {name}" if name in ("loss", "acc") else labels[key])

    if name == "ppl":
        ax.set_yscale("log")
    if name == "tflops":
        missing = [labels[k] for k in DATA if not DATA[k]["tflops"]]
        if missing:
            ax.text(0.02, 0.95, f"{', '.join(missing)} log 中无 tok/s、TFLOPs 字段",
                    transform=ax.transAxes, va="top", fontsize=10,
                    bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))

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
    fig.suptitle("001_base vs 004_RoPE", fontsize=16)
    fig.tight_layout()
    out = PLOTS / "combined.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


DATA = {key: parse_log(path) for key, path in LOGS.items()}
if __name__ == "__main__":
    plot_metric("loss", "loss", "001_base vs 004_RoPE — loss")
    plot_metric("ppl", "perplexity (log scale)", "001_base vs 004_RoPE — PPL")
    plot_metric("acc", "accuracy", "001_base vs 004_RoPE — accuracy")
    plot_metric("tflops", "TFLOPs", "001_base vs 004_RoPE — TFLOPS")
    plot_combined()
