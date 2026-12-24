"""Persistent batch verifier bridge for online GRPO / RLVR training.

Reads JSON lines of `{"items": [{"code": ..., "spec": ...}, ...]}` from stdin and writes
JSON lines of `{"results": [...]}` to stdout, executing untrusted RL candidate code in
isolated CADSandbox subprocesses concurrently.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from brepbench.sandbox import CADSandbox
from brepbench.schemas import TaskSpec


def main() -> None:
    sandbox = CADSandbox(backend="subprocess", timeout_s=20.0)
    pool = ThreadPoolExecutor(max_workers=4)

    def _eval_one(item: dict) -> dict:
        try:
            code = str(item.get("code", ""))
            spec = TaskSpec.model_validate(item["spec"])
            if not code.strip():
                return {
                    "reward": 0.0,
                    "raw_verifier_reward": 0.0,
                    "hard_valid": False,
                    "functional_passed": False,
                    "brep_iou": None,
                    "chamfer_mm": None,
                    "failure_bucket": "empty_completion",
                    "anti_cheat_triggered": False,
                }
            res = sandbox.evaluate(
                code,
                spec=spec,
                compute_ref_similarity=True,
                use_cache=False,
            )
            anti_cheat = any(
                (not f.passed)
                and (
                    "support_ring" in f.name
                    or "keepout" in f.name
                    or "ast" in f.name
                    or "disconnected" in res.failure_bucket
                )
                for f in res.findings
            )
            # Shaped smooth verifier reward for GRPO group variance while keeping hard validity strictly gated:
            # - Invalid code/B-Rep: 0.0 (or 0.05 only if syntactically valid Python that ran build123d without syntax error)
            # - Hard-valid single-solid watertight B-Rep: 0.25 + 0.75 * res.reward (up to 1.0 when all engineering checks pass)
            if res.hard_valid:
                shaped = round(0.25 + 0.75 * float(res.reward), 4)
            elif res.exec_ok:
                shaped = 0.05
            else:
                shaped = 0.0
            return {
                "reward": shaped,
                "raw_verifier_reward": float(res.reward),
                "hard_valid": bool(res.hard_valid),
                "functional_passed": bool(res.functional_passed),
                "brep_iou": res.brep_iou,
                "chamfer_mm": res.chamfer_mm,
                "failure_bucket": str(res.failure_bucket),
                "anti_cheat_triggered": bool(anti_cheat),
            }
        except Exception as exc:
            return {
                "reward": 0.0,
                "raw_verifier_reward": 0.0,
                "hard_valid": False,
                "functional_passed": False,
                "brep_iou": None,
                "chamfer_mm": None,
                "failure_bucket": f"verifier_exception:{type(exc).__name__}",
                "anti_cheat_triggered": False,
            }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        items = req.get("items", [])
        out = list(pool.map(_eval_one, items))
        sys.stdout.write(json.dumps({"results": out}) + "\n")
        sys.stdout.flush()

    pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
