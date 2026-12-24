"""Isolated worker entrypoint executed inside Docker or subprocess sandboxes."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

from brepbench.schemas import CheckFinding, TaskSpec, VerifyResult
from brepbench.verifier import verify_shape

ALLOWED_IMPORTS = frozenset(
    {
        "build123d",
        "math",
        "numpy",
        "itertools",
        "functools",
        "dataclasses",
        "typing",
        "enum",
    }
)

BLOCKED_BUILTINS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
    }
)


def check_ast_safety(code: str) -> str | None:
    """Reject unsafe imports, dunder escapes, or filesystem/network builtins prior to exec."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return f"Blocked import: '{alias.name}' (allowed: {sorted(ALLOWED_IMPORTS)})"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                return f"Blocked import from '{node.module}' (allowed: {sorted(ALLOWED_IMPORTS)})"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"Blocked dunder attribute access: '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_BUILTINS:
                return f"Blocked builtin reference: '{node.id}'"
    return None


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Blocked import: '{name}'")
    return __import__(name, globals, locals, fromlist, level)


def _exec_cad_script(code: str) -> object:
    """Execute validated build123d script in a restricted namespace and return `result`."""
    import builtins

    import build123d as b3d

    safe_builtins = {
        k: v
        for k, v in builtins.__dict__.items()
        if k not in BLOCKED_BUILTINS
    }
    safe_builtins["__import__"] = _safe_import

    namespace: dict[str, object] = {
        "__builtins__": safe_builtins,
        "b3d": b3d,
    }
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        exec(compile(code, "<cad_submission>", "exec"), namespace, namespace)  # noqa: S102

    for key in ("result", "part", "model", "solid", "shape"):
        if key in namespace and isinstance(namespace[key], (b3d.Shape, b3d.BuildPart)):
            return namespace[key]
    raise RuntimeError(
        "Script finished without assigning a build123d Part/Solid/Shape to `result`."
    )


def run_worker(payload: dict[str, object]) -> dict[str, object]:
    """Execute candidate script, run deterministic verifier, and optionally write STEP/PNG."""
    code = str(payload["code"])
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    spec_data = payload.get("spec")
    spec = TaskSpec.model_validate(spec_data) if isinstance(spec_data, dict) else None
    step_out = Path(str(payload["step_out"])) if payload.get("step_out") else None
    render_out = Path(str(payload["render_out"])) if payload.get("render_out") else None
    compute_ref = bool(payload.get("compute_ref_similarity", True))

    t0 = time.perf_counter()
    safety_err = check_ast_safety(code)
    if safety_err is not None:
        res = VerifyResult(
            task_id=spec.task_id if spec else None,
            code_sha256=code_sha,
            exec_ok=False,
            exec_error=safety_err,
            exec_time_s=round(time.perf_counter() - t0, 3),
            findings=[CheckFinding(category="execution", name="ast_guard", passed=False, detail=safety_err)],
            failure_bucket="syntax_or_import_error",
        )
        return res.model_dump()

    try:
        shape_obj = _exec_cad_script(code)
    except Exception as exc:
        tb = traceback.format_exc(limit=4)
        err_msg = f"{type(exc).__name__}: {exc}\n{tb}"
        res = VerifyResult(
            task_id=spec.task_id if spec else None,
            code_sha256=code_sha,
            exec_ok=False,
            exec_error=err_msg,
            exec_time_s=round(time.perf_counter() - t0, 3),
            findings=[CheckFinding(category="execution", name="cad_exec", passed=False, detail=f"{type(exc).__name__}: {exc}")],
            failure_bucket="syntax_or_import_error" if isinstance(exc, (SyntaxError, ImportError)) else "kernel_runtime_error",
        )
        return res.model_dump()

    ref_shape = None
    if compute_ref and spec is not None and spec.reference_code:
        try:
            ref_obj = _exec_cad_script(spec.reference_code)
            import build123d as b3d

            ref_shape = ref_obj.part if isinstance(ref_obj, b3d.BuildPart) else ref_obj
        except Exception:
            ref_shape = None

    exec_time = time.perf_counter() - t0
    res = verify_shape(
        shape_obj,
        code_sha256=code_sha,
        spec=spec,
        reference_shape=ref_shape,
        step_out_path=step_out,
        exec_time_s=exec_time,
    )

    if render_out is not None and res.exec_ok:
        try:
            from brepbench.renderer import render_multiview

            badge = (
                f"PASS ({res.passed_checks}/{res.total_checks}) | IoU={res.brep_iou} | Vol={res.volume_mm3:.0f} mm^3"
                if res.functional_passed
                else f"FAIL ({res.passed_checks}/{res.total_checks}) | {res.failure_bucket} | Vol={res.volume_mm3:.0f} mm^3"
            )
            render_multiview(
                shape_obj,  # type: ignore[arg-type]
                render_out,
                header=f"{spec.task_id}: {spec.title}" if spec else "CAD Verification",
                status_badge=badge,
                passed=res.functional_passed,
            )
        except Exception:
            pass

    return res.model_dump()


def main() -> None:
    raw = sys.stdin.read()
    payload = json.loads(raw)
    real_stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        out = run_worker(payload)
    real_stdout.write(json.dumps(out) + "\n")
    real_stdout.flush()


if __name__ == "__main__":
    main()
