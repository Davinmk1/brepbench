"""Tests for JSON-RPC MCP server endpoints and Parquet RLVR trajectory export."""

from __future__ import annotations

import json
from pathlib import Path

from brepbench.harness import export_rlvr_parquet, query_parquet_stats
from brepbench.mcp_server import BrepBenchMCPServer
from brepbench.sandbox import CADSandbox
from brepbench.schemas import EpisodeRecord, TurnTrace
from brepbench.tasks import TASKS_BY_ID


def test_mcp_initialize_list_and_verify(tmp_path: Path) -> None:
    srv = BrepBenchMCPServer(sandbox=CADSandbox(backend="subprocess"))

    init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "brepbench"

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"list_tasks", "get_task", "execute_and_verify", "validate_step"} <= names

    spec = TASKS_BY_ID["t1_flanged_spacer"]
    step_path = tmp_path / "spacer.step"
    call_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "execute_and_verify",
                "arguments": {
                    "code": spec.reference_code,
                    "task_id": spec.task_id,
                    "step_out": str(step_path),
                },
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["result"]["functional_passed"] is True
    assert step_path.exists()

    val_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "validate_step",
                "arguments": {"step_path": str(step_path), "task_id": spec.task_id},
            },
        }
    )
    assert val_resp is not None
    val_payload = json.loads(val_resp["result"]["content"][0]["text"])
    assert val_payload["result"]["functional_passed"] is True


def test_parquet_rlvr_export_and_duckdb_query(tmp_path: Path) -> None:
    spec = TASKS_BY_ID["t1_mounting_plate"]
    sandbox = CADSandbox(backend="subprocess")
    res = sandbox.evaluate(spec.reference_code, spec=spec, compute_ref_similarity=False, use_cache=False)

    ep = EpisodeRecord(
        run_id="unit_test",
        timestamp_utc="2026-12-24T00:00:00Z",
        model="test-model",
        condition="diagnostic_loop",
        task_id=spec.task_id,
        tier=spec.tier,
        max_turns=4,
        turns_used=1,
        solved=res.functional_passed,
        hard_valid_final=res.hard_valid,
        first_attempt_valid=res.hard_valid,
        first_attempt_solved=res.functional_passed,
        final_reward=res.reward,
        turns=[
            TurnTrace(
                turn=1,
                raw_response=f"```python\n{spec.reference_code}\n```",
                extracted_code=spec.reference_code,
                verify=res,
            )
        ],
    )
    pq_path = export_rlvr_parquet([ep], tmp_path / "traj.parquet")
    assert pq_path.exists()
    stats = query_parquet_stats(pq_path)
    assert len(stats) == 1
    assert stats[0]["passed_turns"] == 1
    assert stats[0]["avg_reward"] >= 0.99
