"""Tests for AST static sandbox guards, timeouts, batch execution, and SQLite caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from brepbench.sandbox import CADSandbox
from brepbench.sandbox_worker import check_ast_safety
from brepbench.tasks import TASKS_BY_ID


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\nresult = None",
        "import subprocess\nresult = None",
        "from pathlib import Path\nresult = None",
        "open('/etc/passwd')",
        "x = ().__class__.__mro__",
        "eval('1+1')",
    ],
)
def test_ast_guard_blocks_unsafe_code(bad_code: str) -> None:
    err = check_ast_safety(bad_code)
    assert err is not None


def test_sandbox_cache_and_batch(tmp_path: Path) -> None:
    spec = TASKS_BY_ID["t1_mounting_plate"]
    sandbox = CADSandbox(backend="subprocess", cache_path=tmp_path / "cache.sqlite")

    r1 = sandbox.evaluate(spec.reference_code, spec=spec, compute_ref_similarity=False)
    assert r1.functional_passed is True
    assert r1.cached is False

    r2 = sandbox.evaluate(spec.reference_code, spec=spec, compute_ref_similarity=False)
    assert r2.functional_passed is True
    assert r2.cached is True
    assert r2.step_sha256 == r1.step_sha256

    batch = sandbox.evaluate_batch(
        [(spec.reference_code, spec), (TASKS_BY_ID["t1_flanged_spacer"].reference_code, TASKS_BY_ID["t1_flanged_spacer"])],
        max_workers=2,
        compute_ref_similarity=False,
    )
    assert all(r.functional_passed for r in batch)


def test_sandbox_enforces_timeout() -> None:
    sandbox = CADSandbox(backend="subprocess", timeout_s=1.5)
    res = sandbox.evaluate("while True:\n    pass\n", use_cache=False)
    assert res.exec_ok is False
    assert res.exec_error is not None and "timeout" in res.exec_error.lower()


def test_candidate_print_does_not_corrupt_rpc() -> None:
    sandbox = CADSandbox(backend="subprocess", timeout_s=15.0)
    code = (
        "import build123d as b3d\n"
        "result = b3d.Box(20.0, 15.0, 10.0)\n"
        "print(result)\n"
        "print('{\"not_a_verify_result\": true}')\n"
    )
    res = sandbox.evaluate(code, compute_ref_similarity=False, use_cache=False)
    assert res.exec_ok is True
    assert res.hard_valid is True
    assert abs(res.volume_mm3 - 3000.0) < 1e-3
