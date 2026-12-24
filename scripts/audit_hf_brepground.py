"""Download and audit real-world industrial STEP files from Hugging Face (jhlee11/BRepGround)."""

from __future__ import annotations

import json
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from brepbench.verifier import verify_step_file

HF_URL = "https://huggingface.co/datasets/jhlee11/BRepGround/resolve/main/assets/test-00001-of-00002.zip"


def download_and_audit(max_parts: int = 1000, workers: int = 6) -> dict[str, object]:
    cache_dir = Path(".cache/brepground")
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "test-00001-of-00002.zip"
    extract_dir = cache_dir / "extracted"

    if not zip_path.exists():
        print(f"Downloading {HF_URL} ...", flush=True)
        urllib.request.urlretrieve(HF_URL, zip_path)

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        step_members = [m for m in zf.namelist() if m.lower().endswith((".step", ".stp"))][:max_parts]
        existing = {p.name for p in extract_dir.rglob("*") if p.is_file()}
        for m in step_members:
            if Path(m).name not in existing:
                zf.extract(m, extract_dir)

    step_files = sorted(
        [p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".step", ".stp"}]
    )[:max_parts]
    print(f"Auditing {len(step_files)} real industrial STEP files on {workers} workers ...", flush=True)

    t0 = time.perf_counter()

    def _audit_one(p: Path) -> dict[str, object]:
        r = verify_step_file(p)
        return {
            "file": p.name,
            "size_kb": round(p.stat().st_size / 1024.0, 2),
            "exec_ok": r.exec_ok,
            "brep_valid": r.brep_valid,
            "num_solids": r.num_solids,
            "step_roundtrip_ok": r.step_roundtrip_ok,
            "mesh_watertight": r.mesh_watertight,
            "mesh_manifold": r.mesh_manifold,
            "mesh_nonmanifold_edges": r.mesh_nonmanifold_edges,
            "mesh_winding_consistent": r.mesh_winding_consistent,
            "hard_valid": r.hard_valid,
            "volume_mm3": r.volume_mm3,
            "surface_area_mm2": r.surface_area_mm2,
            "euler_characteristic": r.euler_characteristic,
            "genus": r.genus,
            "degenerate_triangles": r.degenerate_triangles,
            "wall_thickness_p05_mm": r.wall_thickness_p05_mm,
            "overhang_area_pct": r.overhang_area_pct,
            "cnc_top_accessible_pct": r.cnc_top_accessible_pct,
            "cnc_dual_setup_accessible_pct": r.cnc_dual_setup_accessible_pct,
            "failure_bucket": r.failure_bucket,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_audit_one, step_files))

    elapsed = time.perf_counter() - t0
    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "brepground_real_audit.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path, compression="zstd")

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
            MAX(genus) AS max_genus
        FROM read_parquet(?)
        """,
        [str(pq_path)],
    ).fetchone()
    con.close()

    n = int(stats[0])
    summary = {
        "source_dataset": "huggingface:jhlee11/BRepGround (test-00001-of-00002.zip)",
        "audited_parts": n,
        "workers": workers,
        "elapsed_s": round(elapsed, 2),
        "throughput_parts_per_sec": round(n / max(elapsed, 1e-6), 2),
        "throughput_parts_per_hour": round(n / max(elapsed, 1e-6) * 3600.0, 0),
        "step_import_ok_pct": round(100.0 * stats[1] / n, 1),
        "brep_valid_pct": round(100.0 * stats[2] / n, 1),
        "single_solid_pct": round(100.0 * stats[3] / n, 1),
        "multi_solid_assembly_pct": round(100.0 * stats[4] / n, 1),
        "step_roundtrip_ok_pct": round(100.0 * stats[5] / n, 1),
        "watertight_manifold_mesh_pct": round(100.0 * stats[6] / n, 1),
        "hard_valid_single_solid_pct": round(100.0 * stats[7] / n, 1),
        "median_wall_p05_mm": stats[8],
        "mean_45deg_overhang_pct": stats[9],
        "mean_cnc_top_accessible_pct": stats[10],
        "mean_cnc_dual_setup_accessible_pct": stats[11],
        "median_genus": stats[12],
        "max_genus": stats[13],
        "failure_buckets": dict(Counter(r["failure_bucket"] for r in rows)),
    }
    (out_dir / "brepground_real_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    download_and_audit()
