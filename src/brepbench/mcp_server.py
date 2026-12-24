"""Dependency-free JSON-RPC 2.0 stdio MCP server exposing OpenCASCADE execution, verification, and rendering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from brepbench import __version__
from brepbench.sandbox import CADSandbox
from brepbench.tasks import TASKS, TASKS_BY_ID
from brepbench.verifier import format_diagnostics, verify_step_file

TOOLS = [
    {
        "name": "list_tasks",
        "description": "List available parametric CAD benchmark tasks with tier and bounding-box specs.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_task",
        "description": "Return the full engineering specification and verification constraints for a task_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "execute_and_verify",
        "description": "Execute build123d Python code inside a sandbox and run deterministic B-Rep, mesh, and clearance verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "task_id": {"type": "string"},
                "step_out": {"type": "string"},
                "render_out": {"type": "string"},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_step",
        "description": "Validate an existing STEP file on disk for OCCT B-Rep validity, manifoldness, watertightness, and optional task checks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step_path": {"type": "string"},
                "task_id": {"type": "string"},
            },
            "required": ["step_path"],
            "additionalProperties": False,
        },
    },
]


class BrepBenchMCPServer:
    """Stateless JSON-RPC handler for brepbench MCP tools."""

    def __init__(self, sandbox: CADSandbox | None = None) -> None:
        self.sandbox = sandbox or CADSandbox(backend="auto")

    def handle_request(self, req: dict[str, object]) -> dict[str, object] | None:
        method = str(req.get("method", ""))
        req_id = req.get("id")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "brepbench", "version": __version__},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                args = {}
            try:
                result_obj = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result_obj, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, object]) -> dict[str, object]:
        if name == "list_tasks":
            return {
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "tier": t.tier,
                        "title": t.title,
                        "bbox_size_mm": t.bbox_size_mm,
                        "checks": len(t.clearance_cylinders) + len(t.keep_out_boxes) + 4,
                    }
                    for t in TASKS
                ]
            }

        if name == "get_task":
            tid = str(args["task_id"])
            if tid not in TASKS_BY_ID:
                raise KeyError(f"Unknown task_id: {tid}")
            spec = TASKS_BY_ID[tid]
            data = spec.model_dump(exclude={"reference_code"})
            return data

        if name == "execute_and_verify":
            code = str(args["code"])
            tid = str(args["task_id"]) if args.get("task_id") else None
            spec = TASKS_BY_ID[tid] if tid else None
            step_out = Path(str(args["step_out"])) if args.get("step_out") else None
            render_out = Path(str(args["render_out"])) if args.get("render_out") else None
            res = self.sandbox.evaluate(code, spec=spec, step_out=step_out, render_out=render_out)
            return {
                "diagnostics": format_diagnostics(res, mode="full"),
                "result": res.model_dump(),
            }

        if name == "validate_step":
            step_path = Path(str(args["step_path"]))
            tid = str(args["task_id"]) if args.get("task_id") else None
            spec = TASKS_BY_ID[tid] if tid else None
            res = verify_step_file(step_path, spec=spec)
            return {
                "diagnostics": format_diagnostics(res, mode="full"),
                "result": res.model_dump(),
            }

        raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    server = BrepBenchMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = server.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
