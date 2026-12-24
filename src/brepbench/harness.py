"""Benchmark runner, DuckDB summary analytics, and Hugging Face Parquet RLVR trajectory exporter."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from brepbench.agent import Condition, OpenAICompatClient, run_episode
from brepbench.sandbox import CADSandbox
from brepbench.schemas import EpisodeRecord, TaskSpec
from brepbench.tasks import TASKS_BY_ID


def run_benchmark(
    *,
    run_id: str,
    tasks: list[TaskSpec],
    client: OpenAICompatClient,
    sandbox: CADSandbox,
    conditions: list[Condition],
    max_turns: int = 4,
    out_dir: Path,
) -> list[EpisodeRecord]:
    """Run all tasks across requested conditions, writing incremental JSONL + Parquet dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{run_id}_episodes.jsonl"
    artifacts_dir = out_dir / "artifacts"
    episodes: list[EpisodeRecord] = []

    for cond in conditions:
        for task in tasks:
            ep = run_episode(
                run_id=run_id,
                task=task,
                client=client,
                sandbox=sandbox,
                condition=cond,
                max_turns=max_turns,
                artifacts_dir=artifacts_dir,
            )
            episodes.append(ep)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(ep.model_dump_json() + "\n")
            status = "PASS" if ep.solved else f"FAIL({ep.final_failure_bucket})"
            print(
                f"[{cond:15s}] {task.task_id:24s} | {status:28s} | "
                f"turns={ep.turns_used} | valid={int(ep.hard_valid_final)} | "
                f"iou={ep.final_brep_iou} | reward={ep.final_reward:.2f} | {ep.total_wall_s:.1f}s",
                flush=True,
            )

    export_rlvr_parquet(episodes, out_dir / f"{run_id}_trajectories.parquet")
    summary = summarize_episodes(episodes)
    (out_dir / f"{run_id}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return episodes


def export_rlvr_parquet(episodes: list[EpisodeRecord], out_path: Path) -> Path:
    """Export turn-level and episode-level verifiable-reward trajectories to Parquet (HF datasets ready)."""
    rows: list[dict[str, object]] = []
    for ep in episodes:
        spec = TASKS_BY_ID.get(ep.task_id)
        prompt_text = spec.prompt if spec else ""
        for idx, t in enumerate(ep.turns):
            prev_feedback = ep.turns[idx - 1].feedback_sent if idx > 0 else ""
            prev_code = ep.turns[idx - 1].extracted_code if idx > 0 else ""
            rows.append(
                {
                    "run_id": ep.run_id,
                    "model": ep.model,
                    "condition": ep.condition,
                    "task_id": ep.task_id,
                    "tier": ep.tier,
                    "prompt": prompt_text,
                    "turn": t.turn,
                    "max_turns": ep.max_turns,
                    "prev_code": prev_code,
                    "prev_verifier_feedback": prev_feedback or "",
                    "code": t.extracted_code,
                    "exec_ok": t.verify.exec_ok,
                    "hard_valid": t.verify.hard_valid,
                    "functional_passed": t.verify.functional_passed,
                    "passed_checks": t.verify.passed_checks,
                    "total_checks": t.verify.total_checks,
                    "reward": float(t.verify.reward),
                    "brep_iou": t.verify.brep_iou,
                    "chamfer_mm": t.verify.chamfer_mm,
                    "volume_mm3": float(t.verify.volume_mm3),
                    "step_sha256": t.verify.step_sha256 or "",
                    "failure_bucket": t.verify.failure_bucket,
                    "prompt_tokens": t.prompt_tokens,
                    "completion_tokens": t.completion_tokens,
                    "llm_latency_s": t.llm_latency_s,
                    "exec_time_s": t.verify.exec_time_s,
                    "episode_solved": ep.solved,
                }
            )

    table = pa.Table.from_pylist(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def load_episodes(jsonl_path: Path) -> list[EpisodeRecord]:
    """Load saved EpisodeRecord rows from JSONL."""
    records: list[EpisodeRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(EpisodeRecord.model_validate_json(line))
    return records


def summarize_episodes(episodes: list[EpisodeRecord]) -> dict[str, object]:
    """Aggregate metrics per (model, condition) and failure taxonomy using DuckDB."""
    by_group: dict[str, list[EpisodeRecord]] = {}
    for ep in episodes:
        key = f"{ep.model}::{ep.condition}"
        by_group.setdefault(key, []).append(ep)

    groups: list[dict[str, object]] = []
    for key, eps in sorted(by_group.items()):
        model, cond = key.split("::", 1)
        n = len(eps)
        solved = sum(1 for e in eps if e.solved)
        first_valid = sum(1 for e in eps if e.first_attempt_valid)
        final_valid = sum(1 for e in eps if e.hard_valid_final)
        first_solved = sum(1 for e in eps if e.first_attempt_solved)
        ious = [e.final_brep_iou for e in eps if e.final_brep_iou is not None]
        chamfers = [e.final_chamfer_mm for e in eps if e.final_chamfer_mm is not None]
        init_buckets = Counter(e.initial_failure_bucket for e in eps if e.initial_failure_bucket != "none")
        final_buckets = Counter(e.final_failure_bucket for e in eps if e.final_failure_bucket != "none")
        tier_pass = {}
        for tier in sorted({e.tier for e in eps}):
            te = [e for e in eps if e.tier == tier]
            tier_pass[f"tier_{tier}"] = f"{sum(1 for x in te if x.solved)}/{len(te)}"
        groups.append(
            {
                "model": model,
                "condition": cond,
                "tasks": n,
                "first_attempt_valid_pct": round(100.0 * first_valid / n, 1) if n else 0.0,
                "final_valid_pct": round(100.0 * final_valid / n, 1) if n else 0.0,
                "first_attempt_pass_pct": round(100.0 * first_solved / n, 1) if n else 0.0,
                "final_pass_pct": round(100.0 * solved / n, 1) if n else 0.0,
                "mean_turns": round(sum(e.turns_used for e in eps) / n, 2) if n else 0.0,
                "mean_reward": round(sum(e.final_reward for e in eps) / n, 3) if n else 0.0,
                "mean_brep_iou_valid": round(sum(ious) / len(ious), 3) if ious else None,
                "mean_chamfer_mm_valid": round(sum(chamfers) / len(chamfers), 3) if chamfers else None,
                "mean_completion_tokens": round(sum(e.total_completion_tokens for e in eps) / n, 1) if n else 0.0,
                "mean_wall_s": round(sum(e.total_wall_s for e in eps) / n, 2) if n else 0.0,
                "tier_breakdown": tier_pass,
                "initial_failures": dict(init_buckets),
                "final_failures": dict(final_buckets),
            }
        )
    return {"groups": groups, "total_episodes": len(episodes)}


def query_parquet_stats(parquet_path: Path) -> list[dict[str, object]]:
    """Run a quick DuckDB SQL aggregation over an exported RLVR trajectory Parquet file."""
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT
            model,
            condition,
            COUNT(*) AS total_turns,
            SUM(CASE WHEN hard_valid THEN 1 ELSE 0 END) AS valid_turns,
            SUM(CASE WHEN functional_passed THEN 1 ELSE 0 END) AS passed_turns,
            ROUND(AVG(reward), 3) AS avg_reward
        FROM read_parquet(?)
        GROUP BY model, condition
        ORDER BY model, condition
        """,
        [str(parquet_path)],
    ).fetchall()
    con.close()
    return [
        {
            "model": r[0],
            "condition": r[1],
            "total_turns": int(r[2]),
            "valid_turns": int(r[3]),
            "passed_turns": int(r[4]),
            "avg_reward": float(r[5]),
        }
        for r in rows
    ]
