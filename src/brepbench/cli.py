"""Command-line interface for brepbench verification, benchmarking, STEP auditing, and MCP."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from brepbench.agent import Condition, OpenAICompatClient
from brepbench.harness import export_rlvr_parquet, load_episodes, run_benchmark, summarize_episodes
from brepbench.mcp_server import main as mcp_main
from brepbench.sandbox import CADSandbox
from brepbench.tasks import TASKS, TASKS_BY_ID
from brepbench.verifier import verify_step_file


def _cmd_verify_refs(args: argparse.Namespace) -> int:
    sandbox = CADSandbox(backend=args.backend, cache_path=Path(args.cache) if args.cache else None)
    tasks = [TASKS_BY_ID[t] for t in args.tasks] if args.tasks else TASKS
    render_dir = Path(args.render_dir) if args.render_dir else None
    step_dir = Path(args.step_dir) if args.step_dir else None

    failed = 0
    t0 = time.perf_counter()
    for t in tasks:
        r_out = (render_dir / f"{t.task_id}.png") if render_dir else None
        s_out = (step_dir / f"{t.task_id}.step") if step_dir else None
        res = sandbox.evaluate(
            t.reference_code,
            spec=t,
            step_out=s_out,
            render_out=r_out,
            compute_ref_similarity=False,
            use_cache=(r_out is None and s_out is None),
        )
        ok_str = "PASS" if res.functional_passed else f"FAIL ({res.failure_bucket})"
        print(
            f"[T{t.tier}] {t.task_id:24s} | {ok_str:24s} | checks={res.passed_checks:2d}/{res.total_checks:2d} | "
            f"vol={res.volume_mm3:8.1f} mm^3 | wall_p05={str(res.wall_thickness_p05_mm):>5s} | euler={res.euler_characteristic}"
        )
        if not res.functional_passed:
            failed += 1
            for f in res.findings:
                if not f.passed:
                    print(f"    -> {f.name}: {f.detail}")

    print(f"Verified {len(tasks) - failed}/{len(tasks)} reference parts in {time.perf_counter() - t0:.2f}s (backend={sandbox.backend})")
    return 1 if failed else 0


def _cmd_validate_step(args: argparse.Namespace) -> int:
    target = Path(args.path)
    spec = TASKS_BY_ID[args.task] if args.task else None
    files = sorted(target.rglob("*.step")) + sorted(target.rglob("*.stp")) if target.is_dir() else [target]
    if not files:
        print(f"No STEP files found at {target}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda p: (p, verify_step_file(p, spec=spec)), files))

    valid_n = sum(1 for _, r in results if r.hard_valid)
    for p, r in results:
        print(
            f"{p.name:32s} | hard_valid={int(r.hard_valid)} | solids={r.num_solids} | "
            f"watertight={int(r.mesh_watertight)} | nonmanifold={r.mesh_nonmanifold_edges} | vol={r.volume_mm3:.1f} mm^3"
        )
    elapsed = time.perf_counter() - t0
    rate = len(files) / max(elapsed, 1e-6)
    print(f"Audited {len(files)} STEP files in {elapsed:.2f}s ({rate:.1f} parts/s) | hard_valid={valid_n}/{len(files)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    tasks = [TASKS_BY_ID[t] for t in args.tasks] if args.tasks else TASKS
    if args.tier:
        tasks = [t for t in tasks if t.tier in args.tier]
    conditions: list[Condition] = args.conditions or ["one_shot", "kernel_loop", "diagnostic_loop"]
    sandbox = CADSandbox(backend=args.backend, cache_path=Path(args.out_dir) / "verify_cache.sqlite")
    client = OpenAICompatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        disable_thinking=not args.enable_thinking,
    )
    run_benchmark(
        run_id=args.run_id,
        tasks=tasks,
        client=client,
        sandbox=sandbox,
        conditions=conditions,
        max_turns=args.max_turns,
        out_dir=Path(args.out_dir),
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    eps = load_episodes(Path(args.episodes))
    summary = summarize_episodes(eps)
    print(json.dumps(summary, indent=2))
    if args.parquet_out:
        export_rlvr_parquet(eps, Path(args.parquet_out))
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="brepbench", description="Deterministic B-Rep CAD validator & agent eval harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("verify-refs", help="Verify all built-in reference CAD tasks.")
    p_ref.add_argument("--backend", choices=["auto", "docker", "subprocess"], default="auto")
    p_ref.add_argument("--tasks", nargs="*")
    p_ref.add_argument("--render-dir")
    p_ref.add_argument("--step-dir")
    p_ref.add_argument("--cache")

    p_step = sub.add_parser("validate-step", help="Audit a STEP file or directory of STEP files.")
    p_step.add_argument("path")
    p_step.add_argument("--task")
    p_step.add_argument("--workers", type=int, default=4)

    p_run = sub.add_parser("run", help="Run closed-loop CAD benchmark against an OpenAI-compatible model endpoint.")
    p_run.add_argument("--run-id", required=True)
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--api-key", default="local")
    p_run.add_argument("--conditions", nargs="+", choices=["one_shot", "kernel_loop", "diagnostic_loop", "vision_loop"])
    p_run.add_argument("--tasks", nargs="*")
    p_run.add_argument("--tier", nargs="*", type=int)
    p_run.add_argument("--max-turns", type=int, default=4)
    p_run.add_argument("--temperature", type=float, default=0.2)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--enable-thinking", action="store_true")
    p_run.add_argument("--backend", choices=["auto", "docker", "subprocess"], default="auto")
    p_run.add_argument("--out-dir", default="benchmarks/runs")

    p_rep = sub.add_parser("report", help="Summarize JSONL episode logs and optionally export Parquet.")
    p_rep.add_argument("episodes")
    p_rep.add_argument("--parquet-out")

    sub.add_parser("mcp", help="Run JSON-RPC stdio MCP server.")

    args = parser.parse_args(argv)
    if args.cmd == "verify-refs":
        raise SystemExit(_cmd_verify_refs(args))
    if args.cmd == "validate-step":
        raise SystemExit(_cmd_validate_step(args))
    if args.cmd == "run":
        raise SystemExit(_cmd_run(args))
    if args.cmd == "report":
        raise SystemExit(_cmd_report(args))
    if args.cmd == "mcp":
        mcp_main()


if __name__ == "__main__":
    main()
