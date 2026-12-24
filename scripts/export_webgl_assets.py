"""Export real verified 3D C3D10 FEA stress meshes for the interactive GitHub Pages WebGL viewer."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import build123d as b3d
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from brepbench.fea import (
    _GAUSS_PTS,
    _GAUSS_W,
    _c3d10_dN_dxi,
    _elasticity_matrix,
    _extract_boundary_faces,
    _mesh_step_c3d10,
    solve_fea_step,
)
from brepbench.tasks import TASKS_BY_ID


def export_fea_webgl_json(step_path: Path, load_case, out_json: Path, mesh_size_mm: float = 5.0) -> dict:
    """Solve C3D10 FEA and export boundary triangles + per-triangle von Mises stress & displacement."""
    res = solve_fea_step(step_path, load_case, mesh_size_mm=mesh_size_mm)
    assert res.ok, res.error

    nodes, tets = _mesh_step_c3d10(step_path, mesh_size_mm=mesh_size_mm)
    n_nodes, n_tets = len(nodes), len(tets)
    fmin, fmax = np.asarray(load_case.fixed_min), np.asarray(load_case.fixed_max)
    lmin, lmax = np.asarray(load_case.load_min), np.asarray(load_case.load_max)
    fixed_nodes = np.nonzero(np.all((nodes >= fmin) & (nodes <= fmax), axis=1))[0]
    loaded_nodes = np.nonzero(np.all((nodes >= lmin) & (nodes <= lmax), axis=1) & (~np.all((nodes >= fmin) & (nodes <= fmax), axis=1)))[0]

    coords_e = nodes[tets]
    D = _elasticity_matrix(load_case.youngs_modulus_mpa, load_case.poissons_ratio)
    Ke = np.zeros((n_tets, 30, 30), dtype=np.float64)
    DB_list = []
    for gp in _GAUSS_PTS:
        dN_xi = _c3d10_dN_dxi(float(gp[0]), float(gp[1]), float(gp[2]))
        J = np.einsum("mkb,ka->mab", coords_e, dN_xi)
        detJ = np.abs(np.linalg.det(J))
        dN_x = np.einsum("mba,ka->mkb", np.linalg.inv(J), dN_xi)
        B = np.zeros((n_tets, 6, 30), dtype=np.float64)
        for k in range(10):
            bx, by, bz = dN_x[:, k, 0], dN_x[:, k, 1], dN_x[:, k, 2]
            c0 = 3 * k
            B[:, 0, c0] = bx
            B[:, 1, c0 + 1] = by
            B[:, 2, c0 + 2] = bz
            B[:, 3, c0] = by
            B[:, 3, c0 + 1] = bx
            B[:, 4, c0 + 1] = bz
            B[:, 4, c0 + 2] = by
            B[:, 5, c0] = bz
            B[:, 5, c0 + 2] = bx
        DB = np.einsum("ij,mjk->mik", D, B)
        DB_list.append(DB)
        Ke += np.einsum("mji,mjk,m->mik", B, DB, _GAUSS_W * detJ)

    elem_dofs = np.empty((n_tets, 30), dtype=np.int64)
    for k in range(10):
        elem_dofs[:, 3 * k] = 3 * tets[:, k]
        elem_dofs[:, 3 * k + 1] = 3 * tets[:, k] + 1
        elem_dofs[:, 3 * k + 2] = 3 * tets[:, k] + 2

    rows = np.repeat(elem_dofs, 30, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 30)).ravel()
    K = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(3 * n_nodes, 3 * n_nodes)).tocsc()
    f = np.zeros(3 * n_nodes, dtype=np.float64)
    fx, fy, fz = load_case.force_n
    f[3 * loaded_nodes] = fx / len(loaded_nodes)
    f[3 * loaded_nodes + 1] = fy / len(loaded_nodes)
    f[3 * loaded_nodes + 2] = fz / len(loaded_nodes)

    fixed_dofs = np.concatenate([3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2])
    free_mask = np.ones(3 * n_nodes, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.nonzero(free_mask)[0]
    u = np.zeros(3 * n_nodes, dtype=np.float64)
    u[free_dofs] = spsolve(K[free_dofs][:, free_dofs], f[free_dofs])

    u_elem = u[elem_dofs]
    gp_vm = np.empty((len(DB_list), n_tets), dtype=np.float64)
    for g_idx, DB in enumerate(DB_list):
        sigma = np.einsum("mij,mj->mi", DB, u_elem)
        sxx, syy, szz, sxy, syz, sxz = sigma.T
        gp_vm[g_idx] = np.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + syz**2 + sxz**2)
        )
    vm = np.max(gp_vm, axis=0)

    bnd_faces, parent_tet = _extract_boundary_faces(tets[:, :4])
    # Compact only used vertices
    used = np.unique(bnd_faces)
    remap = np.full(n_nodes, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    compact_faces = remap[bnd_faces]
    compact_verts = nodes[used]
    compact_disp = u.reshape(-1, 3)[used]

    payload = {
        "vertices": np.round(compact_verts, 3).tolist(),
        "displacements": np.round(compact_disp, 5).tolist(),
        "faces": compact_faces.astype(int).tolist(),
        "face_stress_mpa": np.round(vm[parent_tet], 2).tolist(),
        "meta": res.model_dump(),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    return res.model_dump()


def main() -> None:
    spec = TASKS_BY_ID["t3_gusseted_l_bracket"]
    assert spec.fea_load_case is not None

    base = b3d.Box(60, 50, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    wall = b3d.Box(60, 6, 55, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 22, 0)))
    plain = base + wall
    for sx in (-1, 1):
        plain = plain - b3d.Cylinder(2.7, 14.0).moved(b3d.Location((sx * 12, -8, 3)))
        plain = plain - b3d.Cylinder(2.7, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * 12, 22, 34)))

    ns: dict[str, object] = {"b3d": b3d}
    exec(spec.reference_code, ns, ns)  # noqa: S102
    gusseted = ns["result"]

    out_dir = Path("docs/data")
    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "plain.step", Path(tmp) / "gusseted.step"
        b3d.export_step(plain, str(p1))
        b3d.export_step(gusseted, str(p2))  # type: ignore[arg-type]
        m1 = export_fea_webgl_json(p1, spec.fea_load_case, out_dir / "fea_plain_fail.json", mesh_size_mm=5.5)
        m2 = export_fea_webgl_json(p2, spec.fea_load_case, out_dir / "fea_gusseted_pass.json", mesh_size_mm=5.5)
        print("Exported FEA WebGL assets:", m1["p99_von_mises_mpa"], "MPa ->", m2["p99_von_mises_mpa"], "MPa")


if __name__ == "__main__":
    main()
