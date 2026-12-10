"""Phase 11: the figures for REPORT.md, drawn from saved run logs (never typed-in numbers).

    python -m src.report_figures   ->  report/figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "report/figures"
BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1-2 (validated default palette)
INK, MUTED, GRID = "#1d1d1b", "#6b6a66", "#e6e4df"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def read(path):
    return [json.loads(l) for l in open(path)]


def smooth(y, k=25):
    y = np.asarray(y, float)
    return np.convolve(y, np.ones(k) / k, mode="valid"), k // 2


def pretrain():
    rows = read("runs/train/main/log.jsonl")
    tps = json.load(open("runs/train/main/info.json"))["tokens_per_step"]
    tr = [r for r in rows if "loss" in r]
    va = [r for r in rows if "val_loss" in r]
    va = list({r["step"]: r for r in va}.values())       # the last step is logged twice
    y, off = smooth([r["loss"] for r in tr])
    x = np.array([r["step"] for r in tr])[off:off + len(y)] * tps / 1e9
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(x, y, color=BLUE, lw=1.6, label="train (25-step average)")
    ax.plot([r["step"] * tps / 1e9 for r in va], [r["val_loss"] for r in va], color=ORANGE, lw=2,
            marker="o", ms=4, label="validation")
    ax.set_ylim(2.9, 6.0)
    f = va[-1]
    ax.annotate(f"final val {f['val_loss']:.4f}", (f["step"] * tps / 1e9, f["val_loss"]),
                xytext=(-95, 28), textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    style(ax, "Vehem pretraining loss, 110M params, 1x H100", "tokens seen (billions)", "loss (nats/token)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "y-axis starts at 2.9; step-0 loss was 10.54 (off the chart)", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/pretrain_loss.png", dpi=150)


def sft():
    rows = read("runs/sft/sft/log.jsonl")
    tr = [r for r in rows if "loss" in r]
    va = list({r["step"]: r for r in rows if "val_loss" in r}.values())
    y, off = smooth([r["loss"] for r in tr], 51)
    x = np.array([r["step"] for r in tr])[off:off + len(y)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(x, y, color=BLUE, lw=1.6, label="train (51-step average)")
    ax.plot([r["step"] for r in va], [r["val_loss"] for r in va], color=ORANGE, lw=2, marker="o", ms=4,
            label="validation")
    ax.axvline(3190, color=MUTED, lw=0.8, ls="--")
    ax.text(3215, ax.get_ylim()[1] * 0.98, "epoch 2", fontsize=8, color=MUTED, va="top")
    style(ax, "Vehem SFT loss on assistant tokens only", "optimizer step (32 chats each)", "loss (nats/token)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/sft_loss.png", dpi=150)


def scaling():
    d = json.load(open("runs/phase6_scaling.json"))
    pts, fit, main = d["points"], d["fit"], d["main"]
    actual = [r for r in read("runs/train/main/log.jsonl") if "val_loss" in r][-1]["val_loss"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    c = np.logspace(np.log10(min(p["C"] for p in pts)) - 0.2, np.log10(main["C"]) + 0.2, 100)
    ax.plot(c, fit["a"] * c ** -fit["b"], color=MUTED, lw=1.2, ls="--", label="power-law fit (3 points)")
    ax.scatter([p["C"] for p in pts], [p["val_loss"] for p in pts], color=BLUE, s=40, zorder=3,
               label="scaling runs (xs, s, m)")
    ax.scatter([main["C"]], [main["predicted_val_loss"]], facecolor="white", edgecolor=BLUE, s=50, zorder=3,
               label=f"predicted for main: {main['predicted_val_loss']:.3f}")
    ax.scatter([main["C"]], [actual], color=ORANGE, s=50, zorder=3, label=f"actual main: {actual:.4f}")
    for p in pts:
        ax.annotate(p["config"], (p["C"], p["val_loss"]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_yticks([2.5, 3, 4, 5]); ax.set_yticklabels(["2.5", "3", "4", "5"])
    style(ax, "Scaling-law prediction vs the real main run", "training compute C = 6·N·D (FLOPs)", "final val loss")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/scaling.png", dpi=150)


def kvcache():
    d = json.load(open("runs/phase10_kvcache_times.json"))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key, color, name in (("no_cache", ORANGE, "no cache"), ("cache", BLUE, "KV cache")):
        y, off = smooth([1000 * t for t in d[key]], 11)
        ax.plot(np.arange(1, len(d[key]) + 1)[off:off + len(y)], y, color=color, lw=1.6, label=name)
    ax.set_yscale("log")
    style(ax, "Time per generated token, laptop CPU (i7-1255U)", "token number", "ms per token (log scale)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, f"1,000 tokens: KV cache {sum(d['cache']):.0f} s, no cache {sum(d['no_cache']):.0f} s",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/kvcache.png", dpi=150)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (pretrain, sft, scaling, kvcache):
        f()
        print("ok", f.__name__)
