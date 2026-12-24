"""Generate 3-panel empirical audit figure over the 857-part Hugging Face BRepGround STEP shard."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    pq = Path("benchmarks/results/brepground_real_audit.parquet")
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT failure_bucket, cnc_top_accessible_pct, cnc_dual_setup_accessible_pct,
               overhang_area_pct, genus
        FROM read_parquet(?)
        """,
        [str(pq)],
    ).fetchall()
    con.close()

    buckets = [r[0] for r in rows]
    cnc_top = [r[1] for r in rows if r[1] is not None]
    cnc_dual = [r[2] for r in rows if r[2] is not None]
    genus_vals = [r[4] for r in rows if r[4] is not None and 0 <= r[4] <= 25]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), facecolor="#ffffff")

    # Panel 1: Geometry hygiene waterfall
    labels = ["Clean single\nsolid", "Non-manifold /\nopen mesh", "Multi-solid /\ndisconnected", "BRepCheck\ninvalid"]
    keys = ["none", "non_manifold_or_open_mesh", "disconnected_solids", "invalid_brep_topology"]
    counts = [sum(1 for b in buckets if b == k) for k in keys]
    colors = ["#1e3a5f", "#c2410c", "#d97706", "#991b1b"]
    x = np.arange(len(labels))
    bars = axes[0].bar(x, counts, color=colors, width=0.58, edgecolor="#0f172a", linewidth=0.5)
    for bar, c in zip(bars, counts, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            c + 12,
            f"{c}\n({100.0 * c / len(buckets):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.8)
    axes[0].set_ylim(0, max(counts) * 1.18)
    axes[0].set_ylabel("STEP Parts (n = 857)", fontsize=8.8, fontweight="bold")
    axes[0].set_title("BRepGround STEP Hygiene Breakdown", fontsize=9.8, fontweight="bold", pad=8)

    # Panel 2: 3-axis CNC accessibility (single vs dual flip setup)
    bins = np.linspace(0, 100, 21)
    axes[1].hist(cnc_top, bins=bins, alpha=0.65, color="#64748b", label=f"Top setup (+Z, mean {np.mean(cnc_top):.1f}%)", edgecolor="#1e293b", linewidth=0.4)
    axes[1].hist(cnc_dual, bins=bins, alpha=0.72, color="#1e3a5f", label=f"Dual setup (±Z, mean {np.mean(cnc_dual):.1f}%)", edgecolor="#0f172a", linewidth=0.4)
    axes[1].set_xlabel("Surface Area Accessible to 3-Axis Mill (%)", fontsize=8.5)
    axes[1].set_ylabel("Part Count", fontsize=8.8, fontweight="bold")
    axes[1].set_title("3-Axis CNC Tool Accessibility", fontsize=9.8, fontweight="bold", pad=8)
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel 3: Topological genus distribution
    g_bins = np.arange(0, 13) - 0.5
    clipped_g = [min(g, 11) for g in genus_vals]
    axes[2].hist(clipped_g, bins=g_bins, color="#0f766e", edgecolor="#0f172a", linewidth=0.45, width=0.72)
    axes[2].set_xticks(range(0, 12))
    axes[2].set_xticklabels([str(i) if i < 11 else "11+" for i in range(0, 12)], fontsize=8.0)
    axes[2].set_xlabel("Topological Genus g = 1 - χ/2 (max g = 25)", fontsize=8.5)
    axes[2].set_ylabel("Watertight Parts", fontsize=8.8, fontweight="bold")
    axes[2].set_title("Topological Complexity (Genus)", fontsize=9.8, fontweight="bold", pad=8)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Empirical Audit of 857 Real Industrial STEP Models (Hugging Face: jhlee11/BRepGround)",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path("benchmarks/figures/brepground_audit.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
