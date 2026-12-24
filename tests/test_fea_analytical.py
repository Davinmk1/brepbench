"""Analytical continuum-mechanics validation of the 3D C3D10 quadratic FEA solver."""

from __future__ import annotations

from pathlib import Path

import build123d as b3d

from brepbench.fea import FEALoadCase, solve_fea_step


def test_cantilever_beam_matches_euler_bernoulli_theory(tmp_path: Path) -> None:
    """Validate 3D C3D10 solver within tight error bounds against analytical cantilever beam theory."""
    L, b, h = 100.0, 10.0, 10.0
    E, nu = 69000.0, 0.33
    F = 100.0  # N downward (-Z) at x = L

    beam = b3d.Box(L, b, h, align=(b3d.Align.MIN, b3d.Align.CENTER, b3d.Align.CENTER))
    step_path = tmp_path / "cantilever.step"
    b3d.export_step(beam, str(step_path))

    lc = FEALoadCase(
        name="cantilever_100N",
        fixed_min=(-0.5, -b, -h),
        fixed_max=(0.5, b, h),
        load_min=(L - 0.5, -b, -h),
        load_max=(L + 0.5, b, h),
        force_n=(0.0, 0.0, -F),
        youngs_modulus_mpa=E,
        poissons_ratio=nu,
        yield_strength_mpa=276.0,
        min_safety_factor=2.0,
        max_displacement_mm=1.0,
    )
    res = solve_fea_step(step_path, lc, mesh_size_mm=3.5)
    assert res.ok, res.error

    I = b * (h**3) / 12.0  # noqa: E741
    G = E / (2.0 * (1.0 + nu))
    delta_analytical = (F * L**3) / (3.0 * E * I) + (F * L) / ((5.0 / 6.0) * G * b * h)
    sigma_max_analytical = (F * L * (h / 2.0)) / I  # 60.0 MPa outer fiber at root
    # Exact 99th volume percentile of |(1 - x/L) * (2z/h)| over [0,1]^2 is alpha where 1 - alpha + alpha*ln(alpha) = 0.01 (~0.863)
    sigma_p99_analytical = 0.863 * sigma_max_analytical

    assert abs(res.max_displacement_mm - delta_analytical) / delta_analytical < 0.05, (
        f"disp {res.max_displacement_mm} vs analytical {delta_analytical:.4f}"
    )
    assert abs(res.p99_von_mises_mpa - sigma_p99_analytical) / sigma_p99_analytical < 0.12, (
        f"p99_vm {res.p99_von_mises_mpa} vs analytical p99 {sigma_p99_analytical:.1f}"
    )


def test_gusseting_l_bracket_drops_stress_and_deflection(tmp_path: Path) -> None:
    """Adding side stiffening gussets to a loaded L-bracket must cut von Mises stress >50% and flip FAIL -> PASS."""
    base = b3d.Box(60, 50, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    wall = b3d.Box(60, 6, 55, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 22, 0)))
    plain = base + wall

    with b3d.BuildPart() as gp:
        with b3d.BuildSketch(b3d.Plane.YZ):
            with b3d.BuildLine():
                b3d.Polyline((-20, 6), (19, 6), (19, 50), (-20, 6))
            b3d.make_face()
        b3d.extrude(amount=5.0)
    gusseted = plain + gp.part.moved(b3d.Location((-30, 0, 0))) + gp.part.moved(b3d.Location((25, 0, 0)))

    p_plain = tmp_path / "plain_l.step"
    p_gusset = tmp_path / "gusset_l.step"
    b3d.export_step(plain, str(p_plain))
    b3d.export_step(gusseted, str(p_gusset))

    lc = FEALoadCase(
        name="bracket_1800N_bending",
        fixed_min=(-31, -26, -0.5),
        fixed_max=(31, 26, 0.5),
        load_min=(-31, 18, 44),
        load_max=(31, 26, 56),
        force_n=(0.0, -1800.0, 0.0),
        min_safety_factor=2.5,
        max_displacement_mm=0.25,
    )
    r_plain = solve_fea_step(p_plain, lc, mesh_size_mm=6.0, render_out=tmp_path / "plain_fea.png")
    r_gusset = solve_fea_step(p_gusset, lc, mesh_size_mm=6.0, render_out=tmp_path / "gusset_fea.png")

    assert r_plain.ok and r_gusset.ok
    assert r_gusset.p99_von_mises_mpa < 0.45 * r_plain.p99_von_mises_mpa
    assert r_gusset.max_displacement_mm < 0.25 * r_plain.max_displacement_mm
    assert r_plain.passed is False
    assert r_gusset.passed is True
    assert (tmp_path / "plain_fea.png").exists()
    assert (tmp_path / "gusset_fea.png").exists()
