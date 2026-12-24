"""Closed-loop CAD generation and repair agent over OpenAI-compatible local or remote endpoints."""

from __future__ import annotations

import base64
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx

from brepbench.sandbox import CADSandbox
from brepbench.schemas import EpisodeRecord, TaskSpec, TurnTrace
from brepbench.verifier import format_diagnostics

Condition = Literal["one_shot", "kernel_loop", "diagnostic_loop", "vision_loop"]

SYSTEM_PROMPT = """You are a mechanical CAD engineer writing parametric build123d Python code.
Rules:
1. Return ONLY a single ```python ... ``` code block with no extra prose.
2. Import only `build123d as b3d` (and `math` if needed). Do not access files, OS, or network.
3. All units are millimeters. Center the part in X and Y around (0, 0) with the bottom resting on Z = 0.
4. Assign the final valid single solid to a variable named `result`.
5. build123d API reminders:
   - `b3d.Box(length, width, height, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))`
   - `b3d.Cylinder(radius, height, align=...)` takes RADIUS (diameter / 2), NOT diameter.
   - Rotate with `.rotate(b3d.Axis.X, 90)` or `.rotate(b3d.Axis.Y, 90)` before `.moved(b3d.Location((x, y, z)))`.
   - Combine solids directly with `+` (union) and `-` (cut). Do NOT chain `.moved()` on an already-moved cutter.
Example:
```python
import build123d as b3d

base = b3d.Box(50, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
for sx in (-1, 1):
    base = base - b3d.Cylinder(2.2, 20).moved(b3d.Location((sx * 15, 0, 3)))
result = base
```"""

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract the last Python code fence (or raw text if unfenced)."""
    matches = CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


class OpenAICompatClient:
    """Minimal OpenAI-compatible chat completions client (supports llama-server, vLLM, OpenRouter, OpenAI)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "local",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 180.0,
        disable_thinking: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.disable_thinking = disable_thinking

    def chat(self, messages: list[dict[str, object]]) -> tuple[str, int, int, float]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed = time.perf_counter() - t0
        content = str(data["choices"][0]["message"].get("content") or "")
        usage = data.get("usage") or {}
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            round(elapsed, 3),
        )


def _encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_episode(
    *,
    run_id: str,
    task: TaskSpec,
    client: OpenAICompatClient,
    sandbox: CADSandbox,
    condition: Condition,
    max_turns: int = 4,
    artifacts_dir: Path | None = None,
) -> EpisodeRecord:
    """Execute one generation/repair episode under the requested ablation condition."""
    effective_turns = 1 if condition == "one_shot" else max(1, max_turns)
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Task: {task.title}\n\nSpecification:\n{task.prompt}\n\nWrite the build123d Python script now.",
        },
    ]

    turns: list[TurnTrace] = []
    t_episode = time.perf_counter()
    total_prompt = 0
    total_comp = 0

    for turn_idx in range(1, effective_turns + 1):
        raw_reply, p_tok, c_tok, llm_s = client.chat(messages)
        total_prompt += p_tok
        total_comp += c_tok
        code = extract_python_code(raw_reply)

        step_path: Path | None = None
        render_path: Path | None = None
        need_render = condition == "vision_loop" or (condition == "diagnostic_loop" and turn_idx in (1, effective_turns))
        if artifacts_dir is not None:
            ep_dir = artifacts_dir / f"{condition}_{task.task_id}"
            if turn_idx == effective_turns or condition in ("one_shot", "diagnostic_loop", "vision_loop"):
                step_path = ep_dir / f"turn_{turn_idx}.step"
            if need_render:
                render_path = ep_dir / f"turn_{turn_idx}.png"

        verify = sandbox.evaluate(
            code,
            spec=task,
            step_out=step_path,
            render_out=render_path,
            compute_ref_similarity=(turn_idx == effective_turns or condition == "one_shot"),
            use_cache=(step_path is None and render_path is None),
        )

        # Compute reference IoU/Chamfer and final render on early-exit solved turns
        if verify.functional_passed and verify.brep_iou is None:
            if artifacts_dir is not None and render_path is None and condition in ("diagnostic_loop", "vision_loop"):
                ep_dir = artifacts_dir / f"{condition}_{task.task_id}"
                render_path = ep_dir / f"turn_{turn_idx}.png"
            verify = sandbox.evaluate(
                code,
                spec=task,
                step_out=step_path,
                render_out=render_path,
                compute_ref_similarity=True,
                use_cache=False,
            )

        feedback: str | None = None
        if not verify.functional_passed and turn_idx < effective_turns:
            diag_mode = "kernel_only" if condition == "kernel_loop" else "full"
            feedback = format_diagnostics(verify, mode=diag_mode)
            messages.append({"role": "assistant", "content": raw_reply})
            if condition == "vision_loop" and render_path is not None and render_path.exists():
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"{feedback}\nInspect the attached 4-view render and return the corrected build123d script."},
                            {"type": "image_url", "image_url": {"url": _encode_image_data_url(render_path)}},
                        ],
                    }
                )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": f"{feedback}\nReturn the full corrected build123d Python script in a ```python``` block.",
                    }
                )

        turns.append(
            TurnTrace(
                turn=turn_idx,
                raw_response=raw_reply,
                extracted_code=code,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                llm_latency_s=llm_s,
                verify=verify,
                feedback_sent=feedback,
                render_path=str(render_path) if render_path and render_path.exists() else None,
            )
        )

        if verify.functional_passed:
            break

    first = turns[0].verify
    final = turns[-1].verify
    return EpisodeRecord(
        run_id=run_id,
        timestamp_utc=datetime.now(UTC).isoformat(),
        model=client.model,
        condition=condition,
        task_id=task.task_id,
        tier=task.tier,
        max_turns=effective_turns,
        turns_used=len(turns),
        solved=final.functional_passed,
        hard_valid_final=final.hard_valid,
        first_attempt_valid=first.hard_valid,
        first_attempt_solved=first.functional_passed,
        final_reward=final.reward,
        final_brep_iou=final.brep_iou,
        final_chamfer_mm=final.chamfer_mm,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_wall_s=round(time.perf_counter() - t_episode, 2),
        initial_failure_bucket=first.failure_bucket,
        final_failure_bucket=final.failure_bucket,
        turns=turns,
    )
