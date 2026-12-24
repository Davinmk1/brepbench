"""Hardened Docker & isolated subprocess execution sandboxes with content-addressed SQLite caching."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from brepbench.schemas import CheckFinding, TaskSpec, VerifyResult
from brepbench.verifier import VERIFIER_VERSION

BackendMode = Literal["auto", "docker", "subprocess"]


class ResultCache:
    """Thread-safe content-addressed SQLite cache for deterministic verification runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verify_cache (
                    cache_key TEXT PRIMARY KEY,
                    verifier_version TEXT NOT NULL,
                    task_id TEXT,
                    code_sha256 TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_ts REAL NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=15.0)

    @staticmethod
    def make_key(code_sha256: str, task_id: str | None, compute_ref: bool) -> str:
        raw = f"{VERIFIER_VERSION}|{task_id or 'freeform'}|{int(compute_ref)}|{code_sha256}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> VerifyResult | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM verify_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        res = VerifyResult.model_validate_json(row[0])
        res.cached = True
        return res

    def put(self, key: str, res: VerifyResult) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO verify_cache
                (cache_key, verifier_version, task_id, code_sha256, result_json, created_ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    VERIFIER_VERSION,
                    res.task_id,
                    res.code_sha256,
                    res.model_dump_json(),
                    time.time(),
                ),
            )


def docker_available(image: str = "brepbench-sandbox:latest") -> bool:
    """Check whether Docker daemon is reachable and sandbox image exists."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


class CADSandbox:
    """Execute and verify untrusted CAD Python code inside hardened Docker or isolated subprocesses."""

    def __init__(
        self,
        *,
        backend: BackendMode = "auto",
        docker_image: str = "brepbench-sandbox:latest",
        timeout_s: float = 45.0,
        memory_mb: int = 1536,
        cache_path: Path | None = None,
    ) -> None:
        self.docker_image = docker_image
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        if backend == "auto":
            self.backend: Literal["docker", "subprocess"] = (
                "docker" if docker_available(docker_image) else "subprocess"
            )
        else:
            self.backend = backend
        self.cache = ResultCache(cache_path) if cache_path is not None else None

    def evaluate(
        self,
        code: str,
        *,
        spec: TaskSpec | None = None,
        step_out: Path | None = None,
        render_out: Path | None = None,
        compute_ref_similarity: bool = True,
        use_cache: bool = True,
    ) -> VerifyResult:
        """Run code in an isolated worker and return deterministic VerifyResult."""
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        cache_key = ResultCache.make_key(
            code_sha, spec.task_id if spec else None, compute_ref_similarity
        )

        # Skip cache if caller needs fresh STEP/PNG artifacts written to disk
        needs_files = step_out is not None or render_out is not None
        if use_cache and not needs_files and self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        if self.backend == "docker":
            res = self._run_docker(code, spec, step_out, render_out, compute_ref_similarity)
        else:
            res = self._run_subprocess(code, spec, step_out, render_out, compute_ref_similarity)

        if self.cache is not None and use_cache:
            self.cache.put(cache_key, res)
        return res

    def evaluate_batch(
        self,
        items: list[tuple[str, TaskSpec | None]],
        *,
        max_workers: int = 4,
        compute_ref_similarity: bool = True,
    ) -> list[VerifyResult]:
        """Evaluate a batch of CAD scripts concurrently across isolated sandbox workers."""
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    self.evaluate,
                    code,
                    spec=spec,
                    compute_ref_similarity=compute_ref_similarity,
                )
                for code, spec in items
            ]
            return [f.result() for f in futs]

    def _run_subprocess(
        self,
        code: str,
        spec: TaskSpec | None,
        step_out: Path | None,
        render_out: Path | None,
        compute_ref_similarity: bool,
    ) -> VerifyResult:
        payload = {
            "code": code,
            "spec": spec.model_dump() if spec else None,
            "step_out": str(step_out) if step_out else None,
            "render_out": str(render_out) if render_out else None,
            "compute_ref_similarity": compute_ref_similarity,
        }
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PYTHONPATH", "HOME", "USERPROFILE"}
        }
        src_dir = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MPLBACKEND"] = "Agg"

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "brepbench.sandbox_worker"],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                task_id=spec.task_id if spec else None,
                code_sha256=code_sha,
                exec_ok=False,
                exec_error=f"Sandbox timeout after {self.timeout_s:.1f}s",
                exec_time_s=round(time.perf_counter() - t0, 3),
                findings=[
                    CheckFinding(
                        category="execution",
                        name="timeout",
                        passed=False,
                        detail=f"Execution exceeded {self.timeout_s:.1f}s timeout",
                    )
                ],
                failure_bucket="kernel_runtime_error",
            )

        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or f"Worker exited with code {proc.returncode}").strip()
            return VerifyResult(
                task_id=spec.task_id if spec else None,
                code_sha256=code_sha,
                exec_ok=False,
                exec_error=err[:2000],
                exec_time_s=round(time.perf_counter() - t0, 3),
                findings=[
                    CheckFinding(category="execution", name="worker_crash", passed=False, detail=err[:500])
                ],
                failure_bucket="kernel_runtime_error",
            )

        raw_out = proc.stdout.strip()
        try:
            return VerifyResult.model_validate_json(raw_out)
        except Exception:
            for line in reversed(raw_out.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        return VerifyResult.model_validate_json(line)
                    except Exception:
                        continue
            return VerifyResult(
                task_id=spec.task_id if spec else None,
                code_sha256=code_sha,
                exec_ok=False,
                exec_error=f"Invalid worker JSON output: {raw_out[:500]}",
                exec_time_s=round(time.perf_counter() - t0, 3),
                findings=[
                    CheckFinding(
                        category="execution",
                        name="worker_protocol",
                        passed=False,
                        detail=f"Invalid worker JSON output: {raw_out[:240]}",
                    )
                ],
                failure_bucket="kernel_runtime_error",
            )

    def _run_docker(
        self,
        code: str,
        spec: TaskSpec | None,
        step_out: Path | None,
        render_out: Path | None,
        compute_ref_similarity: bool,
    ) -> VerifyResult:
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            container_step = "/out/part.step" if step_out else None
            container_render = "/out/render.png" if render_out else None
            payload = {
                "code": code,
                "spec": spec.model_dump() if spec else None,
                "step_out": container_step,
                "render_out": container_render,
                "compute_ref_similarity": compute_ref_similarity,
            }
            cmd = [
                "docker",
                "run",
                "--rm",
                "-i",
                "--network",
                "none",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges:true",
                "--pids-limit",
                "64",
                "--memory",
                f"{self.memory_mb}m",
                "--cpus",
                "2",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=256m",
                "-v",
                f"{out_dir}:/out:rw",
                self.docker_image,
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    input=json.dumps(payload),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return VerifyResult(
                    task_id=spec.task_id if spec else None,
                    code_sha256=code_sha,
                    exec_ok=False,
                    exec_error=f"Docker sandbox timeout after {self.timeout_s:.1f}s",
                    exec_time_s=round(time.perf_counter() - t0, 3),
                    findings=[
                        CheckFinding(
                            category="execution",
                            name="timeout",
                            passed=False,
                            detail=f"Docker container exceeded {self.timeout_s:.1f}s timeout",
                        )
                    ],
                    failure_bucket="kernel_runtime_error",
                )

            if proc.returncode != 0 or not proc.stdout.strip():
                err = (proc.stderr or f"Docker worker exited with code {proc.returncode}").strip()
                return VerifyResult(
                    task_id=spec.task_id if spec else None,
                    code_sha256=code_sha,
                    exec_ok=False,
                    exec_error=err[-2000:],
                    exec_time_s=round(time.perf_counter() - t0, 3),
                    findings=[
                        CheckFinding(category="execution", name="docker_crash", passed=False, detail=err[-1000:])
                    ],
                    failure_bucket="kernel_runtime_error",
                )

            if step_out is not None and (out_dir / "part.step").exists():
                step_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_dir / "part.step", step_out)
            if render_out is not None and (out_dir / "render.png").exists():
                render_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_dir / "render.png", render_out)

            raw_out = proc.stdout.strip()
            try:
                return VerifyResult.model_validate_json(raw_out)
            except Exception:
                for line in reversed(raw_out.splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            return VerifyResult.model_validate_json(line)
                        except Exception:
                            continue
                return VerifyResult(
                    task_id=spec.task_id if spec else None,
                    code_sha256=code_sha,
                    exec_ok=False,
                    exec_error=f"Invalid worker JSON output: {raw_out[:500]}",
                    exec_time_s=round(time.perf_counter() - t0, 3),
                    findings=[
                        CheckFinding(
                            category="execution",
                            name="worker_protocol",
                            passed=False,
                            detail=f"Invalid worker JSON output: {raw_out[:240]}",
                        )
                    ],
                    failure_bucket="kernel_runtime_error",
                )
