"""Generate publication-grade benchmark summary charts and before/after repair strips."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from brepbench.harness import load_episodes, summarize_episodes  # noqa: E402


def plot_ablation_bar(summary: dict[str, object], out_path: Path) -> None:
    groups = summary["groups"]
    assert isinstance(groups, list)
    cond_order = ["one_shot", "kernel_loop", "diagnostic_loop", "vision_loop"]
    cond_labels = {
        "one_shot": "1-shot",
        "kernel_loop": "Kernel loop\n(4 turns)",
        "diagnostic_loop": "Diagnostic loop\n(4 turns)",
        "vision_loop": "Vision + diag\n(4 turns)",
    }

    models = sorted({g["model"] for g in groups})
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.0), facecolor="#ffffff", sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models, strict=True):
        mg = {g["condition"]: g for g in groups if g["model"] == model}
        conds = [c for c in cond_order if c in mg]
        x = np.arange(len(conds))
        w = 0.34
        valid_pcts = [mg[c]["final_valid_pct"] for c in conds]
        pass_pcts = [mg[c]["final_pass_pct"] for c in conds]

        b1 = ax.bar(x - w / 2, valid_pcts, width=w, label="Hard B-Rep + mesh valid (%)", color="#94a3b8", edgecolor="#334155", linewidth=0.6)
        b2 = ax.bar(x + w / 2, pass_pcts, width=w, label="All engineering checks pass (%)", color="#1e3a5f", edgecolor="#0f172a", linewidth=0.6)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

        ax.set_xticks(x)
        ax.set_xticklabels([cond_labels[c] for c in conds], fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_title(model, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Tasks (%)", fontsize=9.5, fontweight="bold", color="#0f172a")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def stitch_repair_pair(before_png: Path, after_png: Path, out_path: Path) -> None:
    im1 = Image.open(before_png).convert("RGB")
    im2 = Image.open(after_png).convert("RGB")
    h = min(im1.height, im2.height)
    im1 = im1.resize((int(im1.width * h / im1.height), h), Image.Resampling.LANCZOS)
    im2 = im2.resize((int(im2.width * h / im2.height), h), Image.Resampling.LANCZOS)
    pad = 24
    canvas = Image.new("RGB", (im1.width + im2.width + pad, h), (255, 255, 255))
    canvas.paste(im1, (0, 0))
    canvas.paste(im2, (im1.width + pad, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    all_eps = []
    for p in paths:
        all_eps.extend(load_episodes(p))
    summary = summarize_episodes(all_eps)
    out_dir = Path("benchmarks/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation_bar(summary, out_dir / "ablation_results.png")
    (out_dir / "combined_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
