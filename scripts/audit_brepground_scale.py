"""Large-scale deterministic validity & DFM audit of ~10,000 real industrial STEP files (jhlee11/BRepGround).

Downloads 12 shards (test-00000..00001 + train-00000..00009, CC BY 4.0), audits every STEP file
in isolated OS worker processes with periodic worker recycling and per-file timeouts, checkpoints
each shard to Parquet, generates summary statistics + publication figure, and saves the combined
zstd Parquet dataset ready for Hugging Face publication.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_SHARDS = [
    "assets/test-00000-of-00002.zip",
    "assets/test-00001-of-00002.zip",
    "assets/train-00000-of-00026.zip",
    "assets/train-00001-of-00026.zip",
    "assets/train-00002-of-00026.zip",
    "assets/train-00003-of-00026.zip",
    "assets/train-00004-of-00026.zip",
    "assets/train-00005-of-00026.zip",
    "assets/train-00006-of-00026.zip",
    "assets/train-00007-of-00026.zip",
    "assets/train-00008-of-00026.zip",
    "assets/train-00009-of-00026.zip",
]
BASE_URL = "https://huggingface.co/datasets/jhlee11/BRepGround/resolve/main/"


def _audit_worker(args: tuple[str, str, str]) -> dict[str, object]:
    """Audit a single STEP file in an isolated process worker."""
    step_str, shard_name, split_name = args
    p = Path(step_str)
    t0 = time.perf_counter()
    size_kb = round(p.stat().st_size / 1024.0, 2) if p.exists() else 0.0
    try:
        from brepbench.verifier import verify_step_file

        r = verify_step_file(p)
        bbox = r.bbox_size_mm or (None, None, None)
        return {
            "shard": shard_name,
            "split": split_name,
            "part_id": p.stem,
            "file": p.name,
            "size_kb": size_kb,
            "exec_ok": bool(r.exec_ok),
            "brep_valid": bool(r.brep_valid),
            "num_solids": int(r.num_solids),
            "step_roundtrip_ok": bool(r.step_roundtrip_ok),
            "mesh_watertight": bool(r.mesh_watertight),
            "mesh_manifold": bool(r.mesh_manifold),
            "mesh_nonmanifold_edges": int(r.mesh_nonmanifold_edges),
            "mesh_winding_consistent": bool(r.mesh_winding_consistent),
            "hard_valid": bool(r.hard_valid),
            "volume_mm3": float(r.volume_mm3) if r.volume_mm3 is not None else None,
            "surface_area_mm2": float(r.surface_area_mm2) if r.surface_area_mm2 is not None else None,
            "bbox_x_mm": float(bbox[0]) if bbox[0] is not None else None,
            "bbox_y_mm": float(bbox[1]) if bbox[1] is not None else None,
            "bbox_z_mm": float(bbox[2]) if bbox[2] is not None else None,
            "euler_characteristic": int(r.euler_characteristic) if r.euler_characteristic is not None else None,
            "genus": int(r.genus) if r.genus is not None else None,
            "degenerate_triangles": int(r.degenerate_triangles) if r.degenerate_triangles is not None else None,
            "wall_thickness_p05_mm": float(r.wall_thickness_p05_mm) if r.wall_thickness_p05_mm is not None else None,
            "overhang_area_pct": float(r.overhang_area_pct) if r.overhang_area_pct is not None else None,
            "cnc_top_accessible_pct": float(r.cnc_top_accessible_pct) if r.cnc_top_accessible_pct is not None else None,
            "cnc_dual_setup_accessible_pct": (
                float(r.cnc_dual_setup_accessible_pct) if r.cnc_dual_setup_accessible_pct is not None else None
            ),
            "failure_bucket": str(r.failure_bucket),
            "audit_time_s": round(time.perf_counter() - t0, 3),
        }
    except Exception:
        return {
            "shard": shard_name,
            "split": split_name,
            "part_id": p.stem,
            "file": p.name,
            "size_kb": size_kb,
            "exec_ok": False,
            "brep_valid": False,
            "num_solids": 0,
            "step_roundtrip_ok": False,
            "mesh_watertight": False,
            "mesh_manifold": False,
            "mesh_nonmanifold_edges": 0,
            "mesh_winding_consistent": False,
            "hard_valid": False,
            "volume_mm3": None,
            "surface_area_mm2": None,
            "bbox_x_mm": None,
            "bbox_y_mm": None,
            "bbox_z_mm": None,
            "euler_characteristic": None,
            "genus": None,
            "degenerate_triangles": None,
            "wall_thickness_p05_mm": None,
            "overhang_area_pct": None,
            "cnc_top_accessible_pct": None,
            "cnc_dual_setup_accessible_pct": None,
            "failure_bucket": "kernel_runtime_error",
            "audit_time_s": round(time.perf_counter() - t0, 3),
        }


def _audit_shard(shard_rel: str, cache_root: Path, workers: int) -> Path:
    shard_name = Path(shard_rel).name
    shard_stem = Path(shard_rel).stem
    split_name = "test" if shard_stem.startswith("test") else "train"
    shard_pq = cache_root / "shards" / f"{shard_stem}.parquet"
    shard_pq.parent.mkdir(parents=True, exist_ok=True)
    if shard_pq.exists():
        tbl = pq.read_table(shard_pq)
        print(f"[SKIP] {shard_name}: already cached ({tbl.num_rows} rows)", flush=True)
        return shard_pq

    zip_path = cache_root / "zips" / shard_name
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        # Reuse existing cached test-00001 zip if present
        alt = Path(".cache/brepground") / shard_name
        if alt.exists():
            shutil.copy2(alt, zip_path)
        else:
            url = BASE_URL + shard_rel
            print(f"[DL] {shard_name} ...", flush=True)
            urllib.request.urlretrieve(url, zip_path)

    work_dir = cache_root / "tmp_extract" / shard_stem
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".step", ".stp"))]
        for m in members:
            zf.extract(m, work_dir)

    step_files = sorted(
        p for p in work_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".step", ".stp"}
    )
    t0 = time.perf_counter()
    jobs = [(str(p), shard_name, split_name) for p in step_files]
    rows: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=120) as pool:
        futs = [(pool.submit(_audit_worker, j), j) for j in jobs]
        for fut, j in futs:
            try:
                rows.append(fut.result(timeout=30.0))
            except TimeoutError:
                p = Path(j[0])
                rows.append(
                    {
                        "shard": shard_name,
                        "split": split_name,
                        "part_id": p.stem,
                        "file": p.name,
                        "size_kb": round(p.stat().st_size / 1024.0, 2) if p.exists() else 0.0,
                        "exec_ok": False,
                        "brep_valid": False,
                        "num_solids": 0,
                        "step_roundtrip_ok": False,
                        "mesh_watertight": False,
                        "mesh_manifold": False,
                        "mesh_nonmanifold_edges": 0,
                        "mesh_winding_consistent": False,
                        "hard_valid": False,
                        "volume_mm3": None,
                        "surface_area_mm2": None,
                        "bbox_x_mm": None,
                        "bbox_y_mm": None,
                        "bbox_z_mm": None,
                        "euler_characteristic": None,
                        "genus": None,
                        "degenerate_triangles": None,
                        "wall_thickness_p05_mm": None,
                        "overhang_area_pct": None,
                        "cnc_top_accessible_pct": None,
                        "cnc_dual_setup_accessible_pct": None,
                        "failure_bucket": "timeout",
                        "audit_time_s": 30.0,
                    }
                )

    elapsed = time.perf_counter() - t0
    pq.write_table(pa.Table.from_pylist(rows), shard_pq, compression="zstd")
    shutil.rmtree(work_dir, ignore_errors=True)
    # Remove zip after successful audit to keep disk tidy
    try:
        zip_path.unlink(missing_ok=True)
    except OSError:
        pass

    clean_n = sum(1 for r in rows if r["hard_valid"])
    rate_hr = len(rows) / max(elapsed, 1e-6) * 3600.0
    print(
        f"[DONE] {shard_name}: {len(rows)} parts in {elapsed:.1f}s ({rate_hr:,.0f} parts/hr) | "
        f"clean={clean_n}/{len(rows)} ({100.0 * clean_n / max(len(rows), 1):.1f}%)",
        flush=True,
    )
    return shard_pq


def _make_figure(pq_path: Path, summary: dict[str, object], fig_path: Path) -> None:
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT failure_bucket, genus, wall_thickness_p05_mm,
               cnc_top_accessible_pct, cnc_dual_setup_accessible_pct, overhang_area_pct
        FROM read_parquet(?)
        """,
        [str(pq_path)],
    ).fetchall()
    con.close()

    buckets = Counter(r[0] for r in rows)
    n = len(rows)
    genera = [r[1] for r in rows if r[1] is not None and r[1] >= 0]
    walls = [r[2] for r in rows if r[2] is not None and 0.05 <= r[2] <= 100.0]
    cnc_top = np.sort([r[3] for r in rows if r[3] is not None])
    cnc_dual = np.sort([r[4] for r in rows if r[4] is not None])

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), facecolor="#ffffff")

    # (a) Failure taxonomy
    ax = axes[0, 0]
    labels_map = {
        "none": "Clean single-solid\nwatertight B-Rep",
        "non_manifold_or_open_mesh": "Non-manifold /\nopen mesh",
        "disconnected_solids": "Multi-solid /\ndisconnected",
        "invalid_brep_topology": "Invalid B-Rep\ntopology",
        "kernel_runtime_error": "Import / kernel\nerror",
        "timeout": "Timeout (>30s)",
    }
    ordered = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)
    y_lbls = [labels_map.get(k, k) for k, _ in ordered]
    pcts = [100.0 * v / n for _, v in ordered]
    colors = ["#1e3a5f" if k == "none" else "#b45309" if k == "non_manifold_or_open_mesh" else "#64748b" for k, _ in ordered]
    y = np.arange(len(ordered))
    bars = ax.barh(y, pcts, color=colors, edgecolor="#0f172a", linewidth=0.5)
    ax.invert_yaxis()
    for bar, (_, cnt), pct in zip(bars, ordered, pcts, strict=True):
        ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}% ({cnt:,})", va="center", fontsize=8.2, color="#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels(y_lbls, fontsize=8.2)
    ax.set_xlim(0, max(pcts) * 1.28)
    ax.set_xlabel("Share of Audited Industrial Parts (%)", fontsize=8.5)
    ax.set_title(f"(a) Validity & Defect Breakdown (n = {n:,} STEP parts)", fontsize=9.6, fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Topological genus
    ax = axes[0, 1]
    g_bins = ["0", "1", "2", "3–5", "6–10", "11+"]
    g_counts = [
        sum(1 for g in genera if g == 0),
        sum(1 for g in genera if g == 1),
        sum(1 for g in genera if g == 2),
        sum(1 for g in genera if 3 <= g <= 5),
        sum(1 for g in genera if 6 <= g <= 10),
        sum(1 for g in genera if g >= 11),
    ]
    g_pcts = [100.0 * c / max(len(genera), 1) for c in g_counts]
    gx = np.arange(len(g_bins))
    gbars = ax.bar(gx, g_pcts, color="#3b6d8c", edgecolor="#0f172a", linewidth=0.5)
    for bar, p in zip(gbars, g_pcts, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 1.0, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(gx)
    ax.set_xticklabels(g_bins, fontsize=8.3)
    ax.set_ylim(0, max(g_pcts) * 1.18)
    ax.set_xlabel("Topological Genus g (closed watertight parts)", fontsize=8.5)
    ax.set_ylabel("Parts (%)", fontsize=8.5)
    ax.set_title(f"(b) Topological Complexity (max genus = {summary['max_genus']})", fontsize=9.6, fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Wall thickness p05 distribution
    ax = axes[1, 0]
    bins = np.logspace(np.log10(0.1), np.log10(80.0), 34)
    ax.hist(walls, bins=bins, color="#0f766e", alpha=0.82, edgecolor="#0f172a", linewidth=0.35)
    med_w = float(np.median(walls))
    ax.axvline(med_w, color="#b91c1c", linestyle="--", linewidth=1.6, label=f"Median p05 = {med_w:.2f} mm")
    ax.axvline(1.0, color="#475569", linestyle=":", linewidth=1.3, label="1.0 mm thin-wall threshold")
    ax.set_xscale("log")
    ax.set_xlabel("5th-Percentile Ray-Cast Wall Thickness (mm, log scale)", fontsize=8.5)
    ax.set_ylabel("Part Count", fontsize=8.5)
    ax.set_title("(c) Minimum Wall-Thickness Distribution", fontsize=9.6, fontweight="bold", pad=6)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) 3-axis CNC accessibility CDF
    ax = axes[1, 1]
    cdf_top = np.linspace(0, 100, len(cnc_top))
    cdf_dual = np.linspace(0, 100, len(cnc_dual))
    ax.plot(cnc_top, cdf_top, color="#64748b", linewidth=2.0, label=f"Single-setup +Z (mean {summary['mean_cnc_top_accessible_pct']:.1f}%)")
    ax.plot(cnc_dual, cdf_dual, color="#1e3a5f", linewidth=2.2, label=f"Dual-setup ±Z (mean {summary['mean_cnc_dual_setup_accessible_pct']:.1f}%)")
    ax.set_xlabel("Surface Area Accessible to 3-Axis Mill (%)", fontsize=8.5)
    ax.set_ylabel("Cumulative Parts (%)", fontsize=8.5)
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 101)
    ax.set_title("(d) 3-Axis CNC Tool Accessibility CDF", fontsize=9.6, fontweight="bold", pad=6)
    ax.legend(frameon=False, fontsize=8.1, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Large-Scale OpenCASCADE B-Rep & DFM Audit of {n:,} Real Industrial STEP Parts (jhlee11/BRepGround)",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=12, help="Number of BRepGround shards to audit")
    parser.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 8) - 4)))
    args = parser.parse_args()

    cache_root = Path(".cache/brepground_10k")
    shards = DEFAULT_SHARDS[: args.shards]
    t_total = time.perf_counter()
    print(f"Starting {len(shards)}-shard BRepGround STEP audit on {args.workers} processes ...", flush=True)

    pq_files = [_audit_shard(s, cache_root, workers=args.workers) for s in shards]

    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_pq = out_dir / "brepground_10k_audit.parquet"
    tables = [pq.read_table(p) for p in pq_files]
    combined = pa.concat_tables(tables, promote_options="default")
    pq.write_table(combined, combined_pq, compression="zstd")

    elapsed_total = time.perf_counter() - t_total
    con = duckdb.connect()
    stats = con.execute(
        """
        SELECT
            COUNT(*) AS n,
            SUM(CASE WHEN exec_ok THEN 1 ELSE 0 END) AS import_ok,
            SUM(CASE WHEN brep_valid THEN 1 ELSE 0 END) AS brep_valid,
            SUM(CASE WHEN num_solids = 1 THEN 1 ELSE 0 END) AS single_solid,
            SUM(CASE WHEN num_solids > 1 THEN 1 ELSE 0 END) AS multi_solid,
            SUM(CASE WHEN step_roundtrip_ok THEN 1 ELSE 0 END) AS step_rt_ok,
            SUM(CASE WHEN mesh_watertight AND mesh_manifold THEN 1 ELSE 0 END) AS mesh_clean,
            SUM(CASE WHEN hard_valid THEN 1 ELSE 0 END) AS hard_valid,
            ROUND(MEDIAN(wall_thickness_p05_mm), 2) AS med_wall_p05,
            ROUND(AVG(overhang_area_pct), 1) AS mean_overhang_pct,
            ROUND(AVG(cnc_top_accessible_pct), 1) AS mean_cnc_top_pct,
            ROUND(AVG(cnc_dual_setup_accessible_pct), 1) AS mean_cnc_dual_pct,
            ROUND(MEDIAN(genus), 1) AS med_genus,
            MAX(genus) AS max_genus,
            SUM(CASE WHEN wall_thickness_p05_mm IS NOT NULL AND wall_thickness_p05_mm < 1.0 THEN 1 ELSE 0 END) AS thin_wall_lt_1mm,
            ROUND(AVG(audit_time_s), 3) AS mean_audit_s
        FROM read_parquet(?)
        """,
        [str(combined_pq)],
    ).fetchone()
    buckets_rows = con.execute(
        "SELECT failure_bucket, COUNT(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC",
        [str(combined_pq)],
    ).fetchall()
    con.close()

    n = int(stats[0])
    summary = {
        "source_dataset": "huggingface:jhlee11/BRepGround (CC BY 4.0)",
        "shards_audited": len(shards),
        "audited_parts": n,
        "workers": args.workers,
        "total_wall_s": round(elapsed_total, 2),
        "throughput_parts_per_hour": round(n / max(elapsed_total, 1e-6) * 3600.0, 0),
        "mean_per_part_cpu_s": stats[15],
        "step_import_ok_pct": round(100.0 * stats[1] / n, 2),
        "brep_valid_pct": round(100.0 * stats[2] / n, 2),
        "single_solid_pct": round(100.0 * stats[3] / n, 2),
        "multi_solid_assembly_pct": round(100.0 * stats[4] / n, 2),
        "step_roundtrip_ok_pct": round(100.0 * stats[5] / n, 2),
        "watertight_manifold_mesh_pct": round(100.0 * stats[6] / n, 2),
        "hard_valid_single_solid_pct": round(100.0 * stats[7] / n, 2),
        "defect_rate_pct": round(100.0 * (1.0 - stats[7] / n), 2),
        "thin_wall_lt_1mm_pct": round(100.0 * stats[14] / max(stats[1], 1), 2),
        "median_wall_p05_mm": stats[8],
        "mean_45deg_overhang_pct": stats[9],
        "mean_cnc_top_accessible_pct": stats[10],
        "mean_cnc_dual_setup_accessible_pct": stats[11],
        "median_genus": stats[12],
        "max_genus": int(stats[13]) if stats[13] is not None else 0,
        "failure_buckets": {str(k): int(v) for k, v in buckets_rows},
    }
    (out_dir / "brepground_10k_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _make_figure(combined_pq, summary, Path("benchmarks/figures/brepground_10k_audit.png"))
    print("=== 10K BREPGROUND AUDIT COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
