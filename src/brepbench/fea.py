"""First-principles 3D linear elasticity Finite Element Analysis (C3D10 quadratic tetrahedra).

Meshes exact OpenCASCADE STEP B-Rep solids with Gmsh into 10-node quadratic tetrahedra (C3D10)
to eliminate linear-tet shear locking in bending, assembles the global sparse stiffness matrix
K u = f via vectorized 4-point Gauss quadrature, solves with SciPy SuperLU, computes element
Cauchy & von Mises stress fields, and renders 3D deformed stress heatmaps.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import gmsh
import matplotlib
import numpy as np
from pydantic import BaseModel, Field
from scipy import sparse
from scipy.sparse.linalg import spsolve

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

Vec3 = tuple[float, float, float]
_GMSH_LOCK = threading.Lock()

# 4-point symmetric Gauss quadrature on the unit reference tetrahedron (exact for quadratic integrands)
_GAUSS_A = 0.5854101966249685  # (5 + 3*sqrt(5)) / 20
_GAUSS_B = 0.1381966011250105  # (5 - sqrt(5)) / 20
_GAUSS_PTS = np.array(
    [
        [_GAUSS_A, _GAUSS_B, _GAUSS_B],
        [_GAUSS_B, _GAUSS_A, _GAUSS_B],
        [_GAUSS_B, _GAUSS_B, _GAUSS_A],
        [_GAUSS_B, _GAUSS_B, _GAUSS_B],
    ],
    dtype=np.float64,
)
_GAUSS_W = 1.0 / 24.0  # each of 4 points has weight (1/4) * vol_ref(=1/6) = 1/24


class FEALoadCase(BaseModel):
    """Dirichlet fixed clamp region + Neumann traction force load case."""

    name: str
    fixed_min: Vec3 = Field(description="Min corner (mm) of fixed/clamped boundary nodes")
    fixed_max: Vec3 = Field(description="Max corner (mm) of fixed/clamped boundary nodes")
    load_min: Vec3 = Field(description="Min corner (mm) of loaded boundary nodes")
    load_max: Vec3 = Field(description="Max corner (mm) of loaded boundary nodes")
    force_n: Vec3 = Field(description="Total applied force vector (Fx, Fy, Fz) in Newtons")
    youngs_modulus_mpa: float = 69000.0  # Aluminum 6061-T6 (69 GPa)
    poissons_ratio: float = 0.33
    yield_strength_mpa: float = 276.0  # Aluminum 6061-T6
    min_safety_factor: float = 2.0
    max_displacement_mm: float = 0.50


class FEAResult(BaseModel):
    """Deterministic continuum-mechanics FEA outputs."""

    ok: bool
    error: str | None = None
    element_type: str = "C3D10"
    num_nodes: int = 0
    num_tets: int = 0
    num_fixed_nodes: int = 0
    num_loaded_nodes: int = 0
    max_displacement_mm: float = 0.0
    max_von_mises_mpa: float = 0.0
    p99_von_mises_mpa: float = 0.0
    safety_factor: float = 0.0
    strain_energy_mj: float = 0.0
    hotspot_xyz_mm: Vec3 | None = None
    passed_stress: bool = False
    passed_deflection: bool = False
    passed: bool = False
    solve_time_s: float = 0.0


def _elasticity_matrix(E: float, nu: float) -> np.ndarray:
    """6x6 isotropic linear elasticity tensor D in Voigt order [xx, yy, zz, xy, yz, xz]."""
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    lam = c * nu
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6), dtype=np.float64)
    D[0, 0] = D[1, 1] = D[2, 2] = c * (1.0 - nu)
    D[0, 1] = D[1, 0] = D[0, 2] = D[2, 0] = D[1, 2] = D[2, 1] = lam
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def _c3d10_dN_dxi(r: float, s: float, t: float) -> np.ndarray:
    """Shape-function gradients dN/d(r,s,t) (10x3) for Gmsh 10-node tetrahedron (etype=11).

    Gmsh C3D10 node ordering:
      Corners: 0=(0,0,0), 1=(1,0,0), 2=(0,1,0), 3=(0,0,1)
      Mid-edges: 4=(0-1), 5=(1-2), 6=(2-0), 7=(0-3), 8=(2-3), 9=(1-3)
    """
    L0 = 1.0 - r - s - t
    L1, L2, L3 = r, s, t
    dL = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    L = [L0, L1, L2, L3]
    out = np.zeros((10, 3), dtype=np.float64)
    # Corner nodes: N_i = L_i (2 L_i - 1) -> dN_i = (4 L_i - 1) dL_i
    for i in range(4):
        out[i] = (4.0 * L[i] - 1.0) * dL[i]
    # Mid-edge nodes (Gmsh etype 11 exact edge pairs):
    edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)]
    for k, (a, b) in enumerate(edge_pairs, start=4):
        out[k] = 4.0 * (L[a] * dL[b] + L[b] * dL[a])
    return out


def _mesh_step_c3d10(step_path: Path, mesh_size_mm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 3D 10-node quadratic tetrahedral mesh (nodes Nx3, tets Mx10) directly from STEP."""
    with _GMSH_LOCK:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("fea_c3d10")
            gmsh.model.occ.importShapes(str(step_path))
            gmsh.model.occ.synchronize()

            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
            spans = [xmax - xmin, ymax - ymin, zmax - zmin]
            max_span = max(spans)
            min_span = max(min(spans), 1.0)
            lc = mesh_size_mm if mesh_size_mm is not None else max(min_span / 2.2, max_span / 10.0, 3.0)

            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc * 0.6)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc * 1.15)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)

            node_tags, coords, _ = gmsh.model.mesh.getNodes()
            nodes = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
            tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

            elem_types, _elem_tags, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
            tet_conn: list[int] = []
            for etype, conn in zip(elem_types, elem_node_tags, strict=True):
                if int(etype) == 11:  # 10-node second-order tetrahedron
                    tet_conn.extend(int(t) for t in conn)
            if not tet_conn:
                raise RuntimeError("Gmsh produced zero C3D10 tetrahedral elements")

            tets = np.array([tag_to_idx[t] for t in tet_conn], dtype=np.int64).reshape(-1, 10)
            return nodes, tets
        finally:
            gmsh.finalize()


def _extract_boundary_faces(tets_corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract exterior boundary triangles from corner connectivity (Mx4) and parent tet indices."""
    f0 = tets_corners[:, [0, 2, 1]]
    f1 = tets_corners[:, [0, 1, 3]]
    f2 = tets_corners[:, [1, 2, 3]]
    f3 = tets_corners[:, [2, 0, 3]]
    all_faces = np.vstack([f0, f1, f2, f3])
    parent_tet = np.tile(np.arange(len(tets_corners), dtype=np.int64), 4)

    sorted_faces = np.sort(all_faces, axis=1)
    _, first_idx, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    bnd = first_idx[counts == 1]
    return all_faces[bnd], parent_tet[bnd]


def _render_stress_heatmap(
    nodes: np.ndarray,
    tets: np.ndarray,
    disp: np.ndarray,
    vm_mpa: np.ndarray,
    res: FEAResult,
    load_case: FEALoadCase,
    out_path: Path,
    vmax_override: float | None = None,
) -> None:
    """Render a 2-view 3D von Mises stress heatmap with amplified elastic deformation."""
    bnd_faces, parent_tet = _extract_boundary_faces(tets[:, :4])
    face_stress = vm_mpa[parent_tet]

    span = float(np.max(nodes.max(axis=0) - nodes.min(axis=0)))
    scale = min(18.0, (0.045 * span) / max(res.max_displacement_mm, 1e-6)) if res.max_displacement_mm > 1e-6 else 0.0
    def_nodes = nodes + scale * disp.reshape(-1, 3)

    vmax = vmax_override if vmax_override is not None else max(res.p99_von_mises_mpa * 1.1, 1.0)
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    cmap = matplotlib.colormaps["turbo"]
    rgba = cmap(norm(face_stress))

    tris = def_nodes[bnd_faces]
    v0 = tris[:, 1] - tris[:, 0]
    v1 = tris[:, 2] - tris[:, 0]
    normals = np.cross(v0, v1)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([0.5, 0.45, 0.74])
    light /= np.linalg.norm(light)
    shade = np.clip(0.48 + 0.52 * np.abs(normals @ light), 0.38, 1.0)
    rgba[:, :3] = np.clip(rgba[:, :3] * shade[:, None], 0.0, 1.0)

    fig = plt.figure(figsize=(9.2, 4.6), facecolor="#ffffff")
    center = 0.5 * (def_nodes.min(axis=0) + def_nodes.max(axis=0))
    half = float(np.max(def_nodes.max(axis=0) - def_nodes.min(axis=0))) * 0.58

    for idx, (elev, azim, title) in enumerate([(26, -52, "Isometric (von Mises MPa)"), (12, 18, "Side View")], start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d", facecolor="#f8fafc")
        poly = Poly3DCollection(tris, facecolors=rgba, edgecolors=(0.08, 0.1, 0.14, 0.07), linewidths=0.12)
        ax.add_collection3d(poly)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.90, 0.16, 0.02, 0.68])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("von Mises Stress (MPa)", fontsize=8.5, color="#0f172a")

    status = "PASS" if res.passed else "FAIL"
    color = "#166534" if res.passed else "#991b1b"
    fig.suptitle(
        f"3D C3D10 Linear Elasticity FEA — {load_case.name} ({res.num_tets:,} tets | {res.num_nodes:,} nodes | def. {scale:.1f}x)",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    fig.text(
        0.46,
        0.03,
        f"{status} | p99 σ_vM={res.p99_von_mises_mpa:.1f} MPa | SF={res.safety_factor:.2f} (req >= {load_case.min_safety_factor:.1f}) | "
        f"max δ={res.max_displacement_mm:.3f} mm (req <= {load_case.max_displacement_mm:.2f})",
        ha="center",
        fontsize=8.3,
        color=color,
        family="monospace",
    )
    fig.subplots_adjust(left=0.02, right=0.88, top=0.88, bottom=0.10, wspace=0.04)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def solve_fea_step(
    step_path: Path,
    load_case: FEALoadCase,
    *,
    mesh_size_mm: float | None = None,
    render_out: Path | None = None,
    render_vmax_mpa: float | None = None,
) -> FEAResult:
    """Solve 3D linear elasticity (C3D10 quadratic tets) on an OCCT STEP solid."""
    t0 = time.perf_counter()
    try:
        nodes, tets = _mesh_step_c3d10(step_path, mesh_size_mm=mesh_size_mm)
    except Exception as exc:
        return FEAResult(ok=False, error=f"Gmsh 3D meshing failed: {exc}", solve_time_s=round(time.perf_counter() - t0, 3))

    n_nodes = len(nodes)
    n_tets = len(tets)

    fmin = np.asarray(load_case.fixed_min, dtype=np.float64)
    fmax = np.asarray(load_case.fixed_max, dtype=np.float64)
    lmin = np.asarray(load_case.load_min, dtype=np.float64)
    lmax = np.asarray(load_case.load_max, dtype=np.float64)

    fixed_mask = np.all((nodes >= fmin) & (nodes <= fmax), axis=1)
    load_mask = np.all((nodes >= lmin) & (nodes <= lmax), axis=1) & (~fixed_mask)
    fixed_nodes = np.nonzero(fixed_mask)[0]
    loaded_nodes = np.nonzero(load_mask)[0]

    if len(fixed_nodes) < 3:
        return FEAResult(
            ok=False,
            error=f"Insufficient clamped nodes ({len(fixed_nodes)}) inside fixed box {load_case.fixed_min}..{load_case.fixed_max}",
            num_nodes=n_nodes,
            num_tets=n_tets,
            num_fixed_nodes=int(len(fixed_nodes)),
            num_loaded_nodes=int(len(loaded_nodes)),
            solve_time_s=round(time.perf_counter() - t0, 3),
        )
    if len(loaded_nodes) < 1:
        return FEAResult(
            ok=False,
            error=f"No nodes found inside load box {load_case.load_min}..{load_case.load_max}",
            num_nodes=n_nodes,
            num_tets=n_tets,
            num_fixed_nodes=int(len(fixed_nodes)),
            num_loaded_nodes=0,
            solve_time_s=round(time.perf_counter() - t0, 3),
        )

    coords_e = nodes[tets]  # (M, 10, 3)
    D = _elasticity_matrix(load_case.youngs_modulus_mpa, load_case.poissons_ratio)
    Ke = np.zeros((n_tets, 30, 30), dtype=np.float64)
    vols = np.zeros(n_tets, dtype=np.float64)
    DB_list: list[np.ndarray] = []

    # Vectorized 4-point Gauss integration across all M C3D10 elements simultaneously
    for gp in _GAUSS_PTS:
        dN_xi = _c3d10_dN_dxi(float(gp[0]), float(gp[1]), float(gp[2]))  # (10, 3)
        # Jacobian J[m, a, b] = sum_k coords_e[m, k, b] * dN_xi[k, a] -> (M, 3, 3)
        J = np.einsum("mkb,ka->mab", coords_e, dN_xi)
        detJ = np.abs(np.linalg.det(J))
        J_inv = np.linalg.inv(J)
        # Physical gradients dN_x[m, k, b] = sum_a J_inv[m, b, a] * dN_xi[k, a] -> (M, 10, 3)
        dN_x = np.einsum("mba,ka->mkb", J_inv, dN_xi)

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

        DB = np.einsum("ij,mjk->mik", D, B)  # (M, 6, 30)
        DB_list.append(DB)
        Ke += np.einsum("mji,mjk,m->mik", B, DB, _GAUSS_W * detJ)
        vols += _GAUSS_W * detJ

    # Sparse global stiffness assembly
    elem_dofs = np.empty((n_tets, 30), dtype=np.int64)
    for k in range(10):
        elem_dofs[:, 3 * k] = 3 * tets[:, k]
        elem_dofs[:, 3 * k + 1] = 3 * tets[:, k] + 1
        elem_dofs[:, 3 * k + 2] = 3 * tets[:, k] + 2

    rows = np.repeat(elem_dofs, 30, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 30)).ravel()
    K = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(3 * n_nodes, 3 * n_nodes)).tocsc()

    # Load vector
    f = np.zeros(3 * n_nodes, dtype=np.float64)
    fx, fy, fz = load_case.force_n
    n_load = float(len(loaded_nodes))
    f[3 * loaded_nodes] = fx / n_load
    f[3 * loaded_nodes + 1] = fy / n_load
    f[3 * loaded_nodes + 2] = fz / n_load

    fixed_dofs = np.concatenate([3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2])
    free_mask = np.ones(3 * n_nodes, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.nonzero(free_mask)[0]

    try:
        u_free = spsolve(K[free_dofs][:, free_dofs], f[free_dofs])
    except Exception as exc:
        return FEAResult(
            ok=False,
            error=f"Sparse C3D10 solve failed (unconstrained or singular solid): {exc}",
            num_nodes=n_nodes,
            num_tets=n_tets,
            num_fixed_nodes=int(len(fixed_nodes)),
            num_loaded_nodes=int(len(loaded_nodes)),
            solve_time_s=round(time.perf_counter() - t0, 3),
        )

    u = np.zeros(3 * n_nodes, dtype=np.float64)
    u[free_dofs] = u_free
    if not np.all(np.isfinite(u)):
        return FEAResult(
            ok=False,
            error="Non-finite displacement (disconnected component or rigid-body mode)",
            num_nodes=n_nodes,
            num_tets=n_tets,
            solve_time_s=round(time.perf_counter() - t0, 3),
        )

    disp_mag = np.linalg.norm(u.reshape(-1, 3), axis=1)
    max_disp = float(np.max(disp_mag))
    strain_energy = 0.5 * float(np.dot(u, f))

    # Gauss-point von Mises stress -> take peak/mean across the 4 Gauss points per element
    u_elem = u[elem_dofs]  # (M, 30)
    gp_vm = np.empty((len(DB_list), n_tets), dtype=np.float64)
    for g_idx, DB in enumerate(DB_list):
        sigma = np.einsum("mij,mj->mi", DB, u_elem)  # (M, 6)
        sxx, syy, szz, sxy, syz, sxz = sigma.T
        gp_vm[g_idx] = np.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + syz**2 + sxz**2)
        )
    vm = np.max(gp_vm, axis=0)

    order = np.argsort(vm)
    cum_vol = np.cumsum(vols[order])
    p99_idx = int(np.searchsorted(cum_vol, 0.99 * cum_vol[-1]))
    p99_vm = float(vm[order[min(p99_idx, len(vm) - 1)]])
    max_vm = float(np.max(vm))

    top_mask = vm >= p99_vm
    centroids = coords_e[:, :4, :].mean(axis=1)
    hot = centroids[top_mask].mean(axis=0)
    hotspot = (round(float(hot[0]), 1), round(float(hot[1]), 1), round(float(hot[2]), 1))

    sf = load_case.yield_strength_mpa / max(p99_vm, 1e-6)
    passed_stress = sf >= load_case.min_safety_factor
    passed_deflection = max_disp <= load_case.max_displacement_mm

    res = FEAResult(
        ok=True,
        element_type="C3D10",
        num_nodes=n_nodes,
        num_tets=n_tets,
        num_fixed_nodes=int(len(fixed_nodes)),
        num_loaded_nodes=int(len(loaded_nodes)),
        max_displacement_mm=round(max_disp, 4),
        max_von_mises_mpa=round(max_vm, 2),
        p99_von_mises_mpa=round(p99_vm, 2),
        safety_factor=round(sf, 2),
        strain_energy_mj=round(strain_energy, 3),
        hotspot_xyz_mm=hotspot,
        passed_stress=passed_stress,
        passed_deflection=passed_deflection,
        passed=passed_stress and passed_deflection,
        solve_time_s=round(time.perf_counter() - t0, 3),
    )

    if render_out is not None:
        _render_stress_heatmap(nodes, tets, u, vm, res, load_case, render_out, vmax_override=render_vmax_mpa)

    return res
