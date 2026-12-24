"""Strict Pydantic schemas for CAD tasks, verification checks, sandbox runs, and RLVR trajectories."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from brepbench.fea import FEALoadCase, FEAResult

Vec3 = tuple[float, float, float]


class ClearanceCylinder(BaseModel):
    """3D fastener/bore clearance probe verified via exact OCCT B-Rep boolean intersection."""

    name: str
    center: Vec3 = Field(description="Cylinder center in mm (x, y, z)")
    axis: Vec3 = Field(description="Unit direction vector of bore axis")
    diameter_mm: float = Field(gt=0.0)
    length_mm: float = Field(gt=0.0)
    clearance_tol_mm: float = Field(default=0.15, ge=0.0)
    require_support_ring: bool = Field(
        default=True,
        description="Require real solid material around the bore so empty space cannot pass",
    )
    support_ring_outer_offset_mm: float = Field(default=2.0, gt=0.0)
    min_support_fraction: float = Field(default=0.15, ge=0.0, le=1.0)


class KeepOutBox(BaseModel):
    """Axis-aligned keep-out cavity (e.g., PCB cavity, port cutout, shaft clearance)."""

    name: str
    min_corner: Vec3
    max_corner: Vec3
    max_intrusion_mm3: float = Field(default=1.0, ge=0.0)


class KeepInBox(BaseModel):
    """Maximum outer spatial envelope the part must not protrude outside."""

    min_corner: Vec3
    max_corner: Vec3
    max_protrusion_mm3: float = Field(default=1.0, ge=0.0)


class TaskSpec(BaseModel):
    """Parametric hardware engineering specification and deterministic verification contract."""

    task_id: str
    tier: Literal[1, 2, 3, 4]
    title: str
    prompt: str
    material_name: str = "Aluminum 6061-T6"
    material_density_g_cm3: float = 2.70
    expected_solids: int = 1
    bbox_size_mm: Vec3 = Field(description="Expected (dx, dy, dz) bounding-box dimensions in mm")
    bbox_tol_mm: float = 0.75
    align_origin_centered_xy_z0: bool = Field(
        default=True,
        description="Prompt convention: part centered in X/Y with bottom face resting on Z=0",
    )
    min_volume_mm3: float = Field(gt=0.0)
    max_volume_mm3: float = Field(gt=0.0)
    min_wall_mm: float | None = Field(default=None, gt=0.0)
    clearance_cylinders: list[ClearanceCylinder] = Field(default_factory=list)
    keep_out_boxes: list[KeepOutBox] = Field(default_factory=list)
    keep_in_box: KeepInBox | None = None
    fea_load_case: FEALoadCase | None = None
    reference_code: str = Field(description="Verified reference build123d script producing `result`")


class CheckFinding(BaseModel):
    """Single deterministic verification check outcome."""

    category: Literal[
        "execution",
        "topology",
        "step_roundtrip",
        "mesh",
        "bbox",
        "volume",
        "clearance",
        "keep_out",
        "keep_in",
        "wall_thickness",
        "fea_stress",
        "fea_deflection",
    ]
    name: str
    passed: bool
    detail: str
    measured: float | None = None
    expected: float | None = None


class VerifyResult(BaseModel):
    """Complete verification output with hard validity gate before graded similarity metrics."""

    task_id: str | None = None
    code_sha256: str
    exec_ok: bool
    exec_error: str | None = None
    exec_time_s: float = 0.0

    # Hard Validity Gate (must all be True for hard_valid == True)
    brep_valid: bool = False
    num_solids: int = 0
    step_roundtrip_ok: bool = False
    step_sha256: str | None = None
    mesh_watertight: bool = False
    mesh_manifold: bool = False
    mesh_nonmanifold_edges: int = -1
    mesh_winding_consistent: bool = False
    euler_characteristic: int | None = None
    hard_valid: bool = False

    # Geometric measurements
    bbox_min_mm: Vec3 | None = None
    bbox_max_mm: Vec3 | None = None
    bbox_size_mm: Vec3 | None = None
    volume_mm3: float = 0.0
    surface_area_mm2: float = 0.0
    mass_g: float = 0.0
    wall_thickness_p05_mm: float | None = None
    wall_thickness_min_mm: float | None = None
    genus: int | None = None
    degenerate_triangles: int = 0
    overhang_area_pct: float | None = None
    cnc_top_accessible_pct: float | None = None
    cnc_dual_setup_accessible_pct: float | None = None
    fea: FEAResult | None = None

    # Functional engineering checks
    functional_passed: bool = False
    passed_checks: int = 0
    total_checks: int = 0
    findings: list[CheckFinding] = Field(default_factory=list)

    # Graded similarity vs reference (strictly gated on hard_valid == True)
    brep_iou: float | None = None
    chamfer_mm: float | None = None
    hausdorff95_mm: float | None = None

    # Composite deterministic reward in [0.0, 1.0] (0.0 if hard_valid is False)
    reward: float = 0.0
    failure_bucket: str = "none"
    cached: bool = False


class TurnTrace(BaseModel):
    """One attempt inside a closed-loop generation/repair episode."""

    turn: int
    raw_response: str
    extracted_code: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_s: float = 0.0
    verify: VerifyResult
    feedback_sent: str | None = None
    render_path: str | None = None


class EpisodeRecord(BaseModel):
    """Full benchmark episode for one task under one model and experimental condition."""

    run_id: str
    timestamp_utc: str
    model: str
    condition: Literal["one_shot", "kernel_loop", "diagnostic_loop", "vision_loop"]
    task_id: str
    tier: int
    max_turns: int
    turns_used: int
    solved: bool
    hard_valid_final: bool
    first_attempt_valid: bool
    first_attempt_solved: bool
    final_reward: float
    final_brep_iou: float | None = None
    final_chamfer_mm: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_wall_s: float = 0.0
    initial_failure_bucket: str = "none"
    final_failure_bucket: str = "none"
    turns: list[TurnTrace] = Field(default_factory=list)
