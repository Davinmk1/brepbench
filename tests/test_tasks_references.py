"""Verify all 20 benchmark reference solutions pass every deterministic OCCT/mesh/engineering check."""

from __future__ import annotations

import pytest

from brepbench.sandbox import CADSandbox
from brepbench.tasks import TASKS


def test_task_ids_and_tiers_balanced() -> None:
    ids = [t.task_id for t in TASKS]
    assert len(ids) == 20
    assert len(set(ids)) == 20
    for tier in (1, 2, 3, 4):
        assert sum(1 for t in TASKS if t.tier == tier) == 5


@pytest.mark.parametrize("task", TASKS, ids=[t.task_id for t in TASKS])
def test_reference_solution_passes(task) -> None:
    sandbox = CADSandbox(backend="subprocess")
    res = sandbox.evaluate(task.reference_code, spec=task, compute_ref_similarity=False, use_cache=False)
    failed = [f"{f.name}: {f.detail}" for f in res.findings if not f.passed]
    assert res.exec_ok, res.exec_error
    assert res.hard_valid, f"hard_valid failed: {failed}"
    assert res.functional_passed, f"functional checks failed: {failed}"
    assert res.mesh_nonmanifold_edges == 0
    assert res.step_roundtrip_ok is True
