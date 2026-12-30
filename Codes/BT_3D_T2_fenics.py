"""Standalone 3D scalar Brownstein-Tarr T2 FEM solver (legacy FEniCS / dolfin).

Solves the 3D transverse magnetization diffusion-relaxation PDE with Robin
surface relaxation and optional bulk relaxation sink T2B using Backward Euler
and pre-assembled PETSc operators on a dimensionlessly scaled O(1) domain:

    dm/dt - div(D grad(m)) + m / T2B = 0    in Omega (3D)
    n . (D grad(m)) + rho_k m = 0           on Gamma_k (pore-solid walls)
    n . (D grad(m)) = 0                     on symmetry / unmarked facets

External 3D mesh formats supported via ``load_external_mesh_3d``:
- XDMF/HDF5 (``.xdmf``): single-file or separate facet tags file
- Gmsh (``.msh``): converted through ``meshio`` (v2/v4 tetra + triangle tags)
- Legacy DOLFIN XML (``.xml`` / ``.xml.gz``): auto-discovers
  ``<stem>_facet_region.xml[.gz]`` and ``<stem>_physical_region.xml[.gz]``

Designed to remain flat-importable for standalone Google Colab usage while
keeping XML/XDMF inspection helpers pure Python (no FEniCS/NumPy required at
module import time).
"""

from __future__ import annotations

import gzip
import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

__author__ = "Dr. Sinai Morales Chávez"
__version__ = "1.0"
__all__ = [
    "BT_3D_T2_fenics",
    "load_external_mesh_3d",
    "_inspect_xdmf_file",
]

# Fluid properties for built-in Curie-law fallback (using reduced Planck constant hbar)
_AVOGADRO = 6.02214076e23
_H_BAR = 6.62607015e-34 / (2.0 * math.pi)
_K_BOLTZMANN = 1.380649e-23
_GAMMA_H1 = 267.52218744e6
_FLUID_PROPERTIES = {
    "water": {"number_hydrogen": 2.0, "mol_weight": 18.0153e-3, "density": 9.97e2},
    "oil": {"number_hydrogen": 12.0, "mol_weight": 72.151e-3, "density": 6.26e2},
    "gas": {"number_hydrogen": 4.0, "mol_weight": 16.04e-3, "density": 6.56e-1},
}

try:
    from Functions_NMR import mag_sat as _external_mag_sat
except Exception:
    try:
        from .Functions_NMR import mag_sat as _external_mag_sat
    except Exception:
        _external_mag_sat = None

_VOLUME_TOPOLOGIES = {
    "tetrahedron",
    "hexahedron",
    "wedge",
    "pyramid",
    "polyhedron",
    "mixed",
}
_FACET_TOPOLOGIES = {
    "triangle",
    "quadrilateral",
}

_DOLFIN_CACHE = None


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "BT_3D_T2_fenics requires 'numpy' to run simulations."
        ) from exc
    return np


def _require_dolfin():
    global _DOLFIN_CACHE
    if _DOLFIN_CACHE is not None:
        return _DOLFIN_CACHE
    try:
        import dolfin
        from petsc4py import PETSc
    except ImportError as exc:
        raise ImportError(
            "BT_3D_T2_fenics requires legacy FEniCS ('dolfin') and 'petsc4py'."
        ) from exc

    dolfin.set_log_level(dolfin.LogLevel.ERROR)
    dolfin.parameters["linear_algebra_backend"] = "PETSc"
    dolfin.parameters["form_compiler"]["representation"] = "uflacs"
    dolfin.parameters["form_compiler"]["cpp_optimize"] = True
    _DOLFIN_CACHE = (dolfin, PETSc)
    return _DOLFIN_CACHE


def _strip_ns(tag: str) -> str:
    """Strip XML namespace prefix if present."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _open_xml_maybe_gzip(path: str | os.PathLike[str]):
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "rb")
    return open(p, "rb")


def _inspect_xdmf_file(xdmf_path: str | os.PathLike[str]) -> dict:
    """Inspect an XDMF file and classify its grids and cell attributes.

    Pure-Python helper using only the standard library so it can be unit-tested
    without FEniCS or NumPy installed.

    Returns
    -------
    dict
        Keys:
        - ``grids``: ordered list of dicts with ``name``, ``topology_type``,
          ``grid_type``, ``attributes``
        - ``mesh_grids``: grid names whose topology is a 3D volume cell type
        - ``facet_grids``: grid names whose topology is a 2D surface facet type
        - ``cell_grids``: alias for volume grids carrying cell attributes
        - ``attributes``: mapping ``grid_name -> list[attribute_name]``
    """
    p = Path(xdmf_path)
    if not p.is_file():
        raise FileNotFoundError(f"XDMF file not found: {p}")

    tree = ET.parse(p)
    root = tree.getroot()

    grids = []
    mesh_grids = []
    facet_grids = []
    cell_grids = []
    attributes_map = {}

    def _visit(elem):
        for child in elem:
            tag = _strip_ns(child.tag)
            if tag == "Domain":
                _visit(child)
            elif tag == "Grid":
                grid_type = (child.attrib.get("GridType") or "Uniform").strip()
                name = (child.attrib.get("Name") or "").strip()
                if grid_type.lower() == "collection":
                    _visit(child)
                    continue

                topo_type = ""
                attrs = []
                for sub in child:
                    stag = _strip_ns(sub.tag)
                    if stag == "Topology":
                        topo_type = (sub.attrib.get("TopologyType") or "").strip().lower()
                    elif stag == "Attribute":
                        aname = (sub.attrib.get("Name") or "").strip()
                        if aname:
                            attrs.append(aname)

                entry = {
                    "name": name,
                    "grid_type": grid_type,
                    "topology_type": topo_type,
                    "attributes": attrs,
                }
                grids.append(entry)
                if name:
                    attributes_map[name] = attrs

                if topo_type in _VOLUME_TOPOLOGIES:
                    if name and name not in mesh_grids:
                        mesh_grids.append(name)
                    if attrs and name and name not in cell_grids:
                        cell_grids.append(name)
                elif topo_type in _FACET_TOPOLOGIES:
                    if name and name not in facet_grids:
                        facet_grids.append(name)

    _visit(root)
    return {
        "grids": grids,
        "mesh_grids": mesh_grids,
        "facet_grids": facet_grids,
        "cell_grids": cell_grids,
        "attributes": attributes_map,
    }


def _curie_mag_sat(B_0, Temp, fluid):
    """Compute equilibrium magnetization m0 [A/m] via Curie's law using hbar."""
    if _external_mag_sat is not None:
        return float(_external_mag_sat(B_0, Temp, fluid))
    if B_0 is None or Temp is None or fluid is None:
        return 1.0
    if fluid not in _FLUID_PROPERTIES:
        raise ValueError(f"Unsupported fluid '{fluid}'. Use 'water', 'oil', or 'gas'.")
    props = _FLUID_PROPERTIES[fluid]
    proton_density = (
        props["number_hydrogen"] * _AVOGADRO * props["density"]
    ) / props["mol_weight"]
    return (
        proton_density * float(B_0) * (_GAMMA_H1**2) * (_H_BAR**2)
    ) / (4.0 * _K_BOLTZMANN * float(Temp))


def _resolve_m0(m0, B_0, Temp, fluid):
    if m0 is not None:
        val = float(m0)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("`m0` must be finite and > 0.")
        return val
    return _curie_mag_sat(B_0, Temp, fluid)


def _strip_xml_suffixes(path: Path) -> tuple[Path, str]:
    """Return (parent, base_stem) stripping .xml or .xml.gz."""
    name = path.name
    lower = name.lower()
    if lower.endswith(".xml.gz"):
        return path.parent, name[:-7]
    if lower.endswith(".xml"):
        return path.parent, name[:-4]
    return path.parent, path.stem


def _find_companion_xml(mesh_path: Path, suffix: str) -> Path | None:
    parent, base = _strip_xml_suffixes(mesh_path)
    for ext in (".xml", ".xml.gz"):
        candidate = parent / f"{base}_{suffix}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _normalize_mf_sentinel(mf, np):
    """Replace UINT_MAX sentinel from MeshValueCollection conversion with 0."""
    arr = mf.array()
    if arr.size > 0 and np.issubdtype(arr.dtype, np.unsignedinteger):
        sentinel = np.iinfo(arr.dtype).max
        arr[arr == sentinel] = 0
    return mf


def _read_xdmf_mesh_function(dolfin, np, comm, xdmf_path: Path, mesh, dim: int, name: str | None):
    """Read a MeshFunctionSizet from an XDMF file using MVC (with fallback)."""
    mvc = dolfin.MeshValueCollection("size_t", mesh, dim)
    read_ok = False
    with dolfin.XDMFFile(comm, str(xdmf_path)) as xdmf:
        candidates = [name] if name else []
        if not candidates:
            info = _inspect_xdmf_file(xdmf_path)
            target_grids = info["facet_grids"] if dim == 2 else info["cell_grids"]
            for gname in target_grids:
                for aname in info["attributes"].get(gname, []):
                    if aname not in candidates:
                        candidates.append(aname)
            # Common defaults from meshio/dolfin workflows
            for fallback in ("name_to_read", "f", "facet_tags", "cell_tags", "gmsh:physical"):
                if fallback not in candidates:
                    candidates.append(fallback)

        for cname in candidates:
            try:
                if cname:
                    xdmf.read(mvc, cname)
                else:
                    xdmf.read(mvc)
                read_ok = True
                break
            except Exception:
                continue

        if not read_ok:
            mf = dolfin.MeshFunction("size_t", mesh, dim, 0)
            for cname in candidates:
                try:
                    if cname:
                        xdmf.read(mf, cname)
                    else:
                        xdmf.read(mf)
                    return _normalize_mf_sentinel(mf, np)
                except Exception:
                    continue
            raise ValueError(
                f"Could not read dim={dim} tags from '{xdmf_path}' "
                f"(tried attribute names: {candidates})."
            )

    mf = dolfin.cpp.mesh.MeshFunctionSizet(mesh, mvc)
    return _normalize_mf_sentinel(mf, np)


def _read_xml_mesh_function(dolfin, np, mesh, xml_path: Path, dim: int):
    """Read legacy DOLFIN XML MeshFunction (or MeshValueCollection fallback)."""
    try:
        mf = dolfin.MeshFunction("size_t", mesh, str(xml_path))
        return _normalize_mf_sentinel(mf, np)
    except Exception:
        mvc = dolfin.MeshValueCollection("size_t", mesh, str(xml_path))
        mf = dolfin.cpp.mesh.MeshFunctionSizet(mesh, mvc)
        return _normalize_mf_sentinel(mf, np)


def _mpi_bcast_obj(dolfin, comm, obj, root=0):
    """Broadcast a Python object over a legacy DOLFIN MPI communicator."""
    if dolfin.MPI.size(comm) == 1:
        return obj
    try:
        from mpi4py import MPI as Mpi4pyMPI
    except ImportError as exc:
        raise ImportError(
            "Parallel .msh loading with legacy FEniCS requires 'mpi4py'."
        ) from exc
    if isinstance(comm, Mpi4pyMPI.Comm):
        return comm.bcast(obj, root=root)
    return Mpi4pyMPI.COMM_WORLD.bcast(obj, root=root)


def load_external_mesh_3d(
    mesh_path: str | os.PathLike[str],
    facet_file: str | os.PathLike[str] | None = None,
    facet_name: str | None = None,
    cell_file: str | os.PathLike[str] | None = None,
    cell_name: str | None = None,
    comm=None,
):
    """Load an external 3D mesh and optional facet/cell tags for legacy FEniCS.

    Supported formats
    -----------------
    - ``.xdmf`` (single-file or paired with ``facet_file`` / ``cell_file``)
    - ``.msh`` (Gmsh v2/v4 via ``meshio``; extracts ``tetra`` and ``triangle``)
    - ``.xml`` / ``.xml.gz`` (auto-discovers ``<stem>_facet_region.xml[.gz]``
      and ``<stem>_physical_region.xml[.gz]`` when not explicitly provided)

    Returns
    -------
    tuple : ``(mesh, facet_markers, cell_markers)``
        ``facet_markers`` and ``cell_markers`` are ``MeshFunctionSizet`` objects
        (with ``UINT_MAX`` sentinels normalized to ``0``) or ``None``.
    """
    dolfin, _ = _require_dolfin()
    np = _require_numpy()

    if comm is None:
        comm = dolfin.MPI.comm_self

    mpath = Path(mesh_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Mesh file not found: {mpath}")

    lower = mpath.name.lower()
    if lower.endswith(".xml") or lower.endswith(".xml.gz"):
        mesh = dolfin.Mesh(comm, str(mpath))
        f_path = Path(facet_file) if facet_file is not None else _find_companion_xml(mpath, "facet_region")
        c_path = Path(cell_file) if cell_file is not None else _find_companion_xml(mpath, "physical_region")
        facet_markers = _read_xml_mesh_function(dolfin, np, mesh, f_path, 2) if f_path is not None else None
        cell_markers = _read_xml_mesh_function(dolfin, np, mesh, c_path, 3) if c_path is not None else None
    elif lower.endswith(".xdmf"):
        mesh = dolfin.Mesh(comm)
        with dolfin.XDMFFile(comm, str(mpath)) as xdmf:
            xdmf.read(mesh)

        info = _inspect_xdmf_file(mpath)
        facet_markers = None
        if facet_file is not None:
            facet_markers = _read_xdmf_mesh_function(
                dolfin, np, comm, Path(facet_file), mesh, 2, facet_name
            )
        elif info["facet_grids"] or facet_name is not None:
            facet_markers = _read_xdmf_mesh_function(
                dolfin, np, comm, mpath, mesh, 2, facet_name
            )

        cell_markers = None
        if cell_file is not None:
            cell_markers = _read_xdmf_mesh_function(
                dolfin, np, comm, Path(cell_file), mesh, 3, cell_name
            )
        elif cell_name is not None:
            cell_markers = _read_xdmf_mesh_function(
                dolfin, np, comm, mpath, mesh, 3, cell_name
            )
    elif lower.endswith(".msh"):
        try:
            import meshio
        except ImportError as exc:
            raise ImportError(
                "Loading Gmsh '.msh' files in legacy FEniCS requires 'meshio' and 'h5py'."
            ) from exc

        rank = dolfin.MPI.rank(comm)
        tmp_dir = None
        meta = None
        if rank == 0:
            tmp_dir = tempfile.mkdtemp(prefix="nmr_fem_msh_")
            try:
                msh = meshio.read(str(mpath))
                if "tetra" not in msh.cells_dict:
                    raise ValueError(
                        f"Gmsh file '{mpath}' does not contain 3D 'tetra' cells "
                        f"(found: {list(msh.cells_dict.keys())})."
                    )
                pts = np.asarray(msh.points, dtype=np.float64)
                if pts.ndim != 2 or pts.shape[1] < 3:
                    raise ValueError(f"Expected 3D point coordinates in '{mpath}', got shape {pts.shape}.")
                pts = pts[:, :3]

                tet_cells = msh.cells_dict["tetra"]
                tet_data = {}
                if "gmsh:physical" in msh.cell_data_dict and "tetra" in msh.cell_data_dict["gmsh:physical"]:
                    tet_data[cell_name or "cell_tags"] = [
                        np.asarray(msh.cell_data_dict["gmsh:physical"]["tetra"], dtype=np.int64)
                    ]

                vol_xdmf = Path(tmp_dir) / "mesh_vol.xdmf"
                meshio.write(
                    str(vol_xdmf),
                    meshio.Mesh(
                        points=pts,
                        cells=[("tetra", tet_cells)],
                        cell_data=tet_data if tet_data else None,
                    ),
                )

                has_facets = (
                    "triangle" in msh.cells_dict
                    and "gmsh:physical" in msh.cell_data_dict
                    and "triangle" in msh.cell_data_dict["gmsh:physical"]
                )
                fac_xdmf = None
                if has_facets:
                    fac_xdmf = Path(tmp_dir) / "mesh_facets.xdmf"
                    tri_cells = msh.cells_dict["triangle"]
                    tri_tags = np.asarray(
                        msh.cell_data_dict["gmsh:physical"]["triangle"], dtype=np.int64
                    )
                    meshio.write(
                        str(fac_xdmf),
                        meshio.Mesh(
                            points=pts,
                            cells=[("triangle", tri_cells)],
                            cell_data={facet_name or "facet_tags": [tri_tags]},
                        ),
                    )
                meta = {
                    "tmp_dir": tmp_dir,
                    "vol_xdmf": str(vol_xdmf),
                    "fac_xdmf": str(fac_xdmf) if fac_xdmf is not None else None,
                    "has_cells": bool(tet_data),
                }
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

        meta = _mpi_bcast_obj(dolfin, comm, meta, root=0)
        try:
            mesh = dolfin.Mesh(comm)
            with dolfin.XDMFFile(comm, meta["vol_xdmf"]) as xdmf:
                xdmf.read(mesh)
            facet_markers = None
            if meta["fac_xdmf"] is not None:
                facet_markers = _read_xdmf_mesh_function(
                    dolfin, np, comm, Path(meta["fac_xdmf"]), mesh, 2, facet_name or "facet_tags"
                )
            cell_markers = None
            if meta["has_cells"]:
                cell_markers = _read_xdmf_mesh_function(
                    dolfin, np, comm, Path(meta["vol_xdmf"]), mesh, 3, cell_name or "cell_tags"
                )
        finally:
            dolfin.MPI.barrier(comm)
            if rank == 0 and tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        raise ValueError(
            f"Unsupported mesh format '{mpath.name}'. Expected '.xdmf', '.msh', '.xml', or '.xml.gz'."
        )

    if mesh.geometric_dimension() != 3 or mesh.topology().dim() != 3:
        raise ValueError(
            f"Expected a 3D volumetric mesh (gdim=3, tdim=3), got "
            f"gdim={mesh.geometric_dimension()}, tdim={mesh.topology().dim()}."
        )

    return mesh, facet_markers, cell_markers


def _resolve_mesh_source(mesh_source, facet_file, facet_name, comm):
    """Return (mesh, facet_markers, is_file_loaded)."""
    dolfin, _ = _require_dolfin()
    if isinstance(mesh_source, (str, os.PathLike)):
        mesh, facet_markers, _ = load_external_mesh_3d(
            mesh_source, facet_file=facet_file, facet_name=facet_name, comm=comm
        )
        return mesh, facet_markers, True
    if isinstance(mesh_source, tuple):
        if len(mesh_source) not in (2, 3):
            raise ValueError(
                "Tuple `mesh_source` must be `(mesh, facet_markers)` or `(mesh, facet_markers, cell_markers)`."
            )
        mesh, facet_markers = mesh_source[0], mesh_source[1]
        if not isinstance(mesh, dolfin.Mesh):
            raise TypeError("First element of `mesh_source` tuple must be a dolfin.Mesh.")
        return mesh, facet_markers, False
    if isinstance(mesh_source, dolfin.Mesh):
        return mesh_source, None, False
    raise TypeError(
        "`mesh_source` must be a file path, a dolfin.Mesh, or a "
        "`(mesh, facet_markers[, cell_markers])` tuple."
    )


def _validate_diffusion(diffusion, np):
    """Validate and return a 3x3 symmetric positive semi-definite diffusion matrix [m^2/s]."""
    arr = np.asarray(diffusion, dtype=np.float64)
    if arr.ndim == 0:
        d_val = float(arr)
        if not math.isfinite(d_val) or d_val < 0.0:
            raise ValueError("Scalar `diffusion` must be finite and >= 0.")
        return np.diag([d_val, d_val, d_val])
    if arr.shape == (3,):
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("Diagonal `diffusion` vector must have 3 finite entries >= 0.")
        return np.diag(arr)
    if arr.shape == (3, 3):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Diffusion tensor entries must be finite.")
        if not np.allclose(arr, arr.T, rtol=1e-10, atol=1e-18):
            raise ValueError("Diffusion tensor must be symmetric.")
        sym = 0.5 * (arr + arr.T)
        eigs = np.linalg.eigvalsh(sym)
        scale = max(float(np.max(np.abs(eigs))), 1.0)
        if np.any(eigs < -1e-12 * scale):
            raise ValueError("Diffusion tensor must be positive semi-definite.")
        return sym
    raise ValueError("`diffusion` must be a scalar, a 3-element vector, or a 3x3 matrix.")


def _validate_rho_value(rho_val, name="rho"):
    val = float(rho_val)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"`{name}` must be finite and >= 0.")
    return val


def _global_unique_positive_tags(dolfin, np, comm, facet_markers):
    """Collect sorted unique positive facet tags across all MPI ranks."""
    local_arr = facet_markers.array()
    local_pos = sorted({int(v) for v in np.unique(local_arr) if int(v) > 0})
    if dolfin.MPI.size(comm) == 1:
        return local_pos
    try:
        from mpi4py import MPI as Mpi4pyMPI
    except ImportError as exc:
        raise ImportError("Parallel tag discovery requires 'mpi4py'.") from exc
    mpi_comm = comm if isinstance(comm, Mpi4pyMPI.Comm) else Mpi4pyMPI.COMM_WORLD
    gathered = mpi_comm.allgather(local_pos)
    return sorted({tag for sub in gathered for tag in sub})


def _resolve_wall_tags(dolfin, np, comm, facet_markers, wall_tags, rho):
    """Resolve active Robin boundary tags -> rho_k [m/s] mapping.

    Returns ``(use_all_exterior, tag_rho_map, available_tags)``.
    """
    if wall_tags is None:
        rho_val = _validate_rho_value(rho, "rho")
        if facet_markers is None:
            return True, {}, []
        avail = _global_unique_positive_tags(dolfin, np, comm, facet_markers)
        if not avail:
            return True, {}, []
        return False, {int(t): rho_val for t in avail}, avail

    if facet_markers is None:
        raise ValueError(
            "`wall_tags` was specified, but no facet markers were found on the mesh."
        )
    avail = _global_unique_positive_tags(dolfin, np, comm, facet_markers)

    if isinstance(wall_tags, Mapping):
        tag_rho_map = {}
        for k, v in wall_tags.items():
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                raise ValueError(f"Wall tag key must be an integer, got {k!r}.")
            tag_rho_map[int(k)] = _validate_rho_value(v, f"wall_tags[{k}]")
        return False, tag_rho_map, avail

    rho_val = _validate_rho_value(rho, "rho")
    if isinstance(wall_tags, bool):
        raise ValueError("`wall_tags` cannot be a boolean.")
    if isinstance(wall_tags, (int, np.integer)):
        return False, {int(wall_tags): rho_val}, avail
    if isinstance(wall_tags, Sequence) and not isinstance(wall_tags, (str, bytes)):
        tag_rho_map = {}
        for k in wall_tags:
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                raise ValueError(f"Wall tag entry must be an integer, got {k!r}.")
            tag_rho_map[int(k)] = rho_val
        return False, tag_rho_map, avail
    raise TypeError("`wall_tags` must be None, an int, a sequence of ints, or a dict[int, float].")


def _compute_global_bbox(dolfin, np, comm, coords):
    """Compute global axis-aligned bounding box (xmin, xmax) across MPI."""
    if coords.shape[0] > 0:
        local_min = np.min(coords, axis=0)
        local_max = np.max(coords, axis=0)
    else:
        local_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        local_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

    gmin = np.array([dolfin.MPI.min(comm, float(local_min[i])) for i in range(3)], dtype=np.float64)
    gmax = np.array([dolfin.MPI.max(comm, float(local_max[i])) for i in range(3)], dtype=np.float64)
    return gmin, gmax


def _configure_petsc_ksp(PETSc, comm, mat_A, linear_solver, preconditioner, rtol, atol, max_iter):
    """Create and set up a persistent PETSc KSP solver.

    Returns ``(ksp, is_iterative, selected_pc)``.
    """
    solver_key = str(linear_solver).lower()
    if solver_key == "cg":
        pc_order = []
        raw_pc = str(preconditioner).lower()
        for cand in (raw_pc, "hypre_amg", "gamg", "ilu", "jacobi"):
            norm = "hypre" if cand == "hypre_amg" else cand
            if norm not in pc_order:
                pc_order.append(norm)

        last_err = None
        for pc_name in pc_order:
            ksp = PETSc.KSP().create(comm=comm)
            try:
                ksp.setOperators(mat_A)
                ksp.setType(PETSc.KSP.Type.CG)
                ksp.setTolerances(rtol=float(rtol), atol=float(atol), max_it=int(max_iter))
                ksp.setInitialGuessNonzero(True)
                pc = ksp.getPC()
                pc.setType(pc_name)
                if pc_name == "hypre":
                    pc.setHYPREType("boomeramg")
                ksp.setFromOptions()
                ksp.setUp()
                label = "hypre_amg" if pc_name == "hypre" else pc_name
                return ksp, True, label
            except PETSc.Error as exc:
                last_err = exc
                ksp.destroy()
        raise RuntimeError(
            f"Failed to configure PETSc CG solver with preconditioners {pc_order}: {last_err}"
        )

    direct_aliases = {
        "mumps": "mumps",
        "superlu_dist": "superlu_dist",
        "superlu": "superlu_dist",
        "umfpack": "umfpack",
        "lu": None,
        "default": None,
    }
    if solver_key not in direct_aliases:
        raise ValueError(
            f"Unsupported `linear_solver`='{linear_solver}'. "
            "Use 'cg', 'mumps', 'superlu_dist', 'umfpack', 'lu', or 'default'."
        )

    ksp = PETSc.KSP().create(comm=comm)
    try:
        ksp.setOperators(mat_A)
        ksp.setType(PETSc.KSP.Type.PREONLY)
        pc = ksp.getPC()
        pc.setType(PETSc.PC.Type.LU)
        factor_pkg = direct_aliases[solver_key]
        used_pkg = "petsc_lu"
        if factor_pkg is not None:
            try:
                pc.setFactorSolverType(factor_pkg)
                used_pkg = factor_pkg
            except PETSc.Error:
                used_pkg = "petsc_lu"
        ksp.setFromOptions()
        ksp.setUp()
        return ksp, False, used_pkg
    except Exception:
        ksp.destroy()
        raise


def BT_3D_T2_fenics(
    mesh_source,
    *,
    facet_file=None,
    facet_name=None,
    mesh_scale=1.0,
    L_char=None,
    wall_tags=None,
    diffusion=2.3e-9,
    rho=30.0e-6,
    T2B=2.0,
    B_0=0.05,
    Temp=303.15,
    fluid="water",
    m0=None,
    m_init=None,
    t_0=0.0,
    t_f=1.0,
    dt=1.0e-3,
    degree=1,
    linear_solver="cg",
    preconditioner="hypre_amg",
    rtol=1e-10,
    atol=1e-14,
    max_iter=2000,
    volume_=False,
    normalize=True,
    return_data="dict",
    export_xdmf=None,
    snapshot_every=None,
    comm=None,
    verbose=False,
):
    """Solve 3D scalar Brownstein-Tarr T2 relaxation via Backward Euler (legacy FEniCS).

    Parameters
    ----------
    mesh_source : path-like, dolfin.Mesh, or tuple
        External 3D mesh path (``.xdmf``, ``.msh``, ``.xml``, ``.xml.gz``) or
        an in-memory mesh (optionally ``(mesh, facet_markers)`` or the 3-tuple
        ``(mesh, facet_markers, cell_markers)`` returned by ``load_external_mesh_3d``).
    facet_file, facet_name : optional
        Companion facet tags file and attribute name (XDMF/Gmsh).
    mesh_scale : float, default=1.0
        Multiplicative factor converting mesh file units to meters (e.g. ``1e-6``
        for meshes stored in micrometers).
    L_char : float or None, default=None
        Optional characteristic length [m] for O(1) internal scaling. Defaults
        to the maximum global bounding-box span of the physical mesh.
    wall_tags : None, int, sequence of int, or dict[int, float]
        Controls which boundary tags carry Robin surface relaxation:
        - ``None``: all positive tags if markers exist, else full ``ds``.
        - ``int`` / sequence: apply uniform ``rho`` to those tags only.
        - ``dict``: heterogeneous ``{tag: rho_tag}`` mapping.
    diffusion : float, length-3 sequence, or 3x3 array, default=2.3e-9
        Self-diffusion coefficient/tensor [m^2/s] (isotropic, diagonal, or SPD 3x3).
    rho : float, default=30e-6
        Uniform surface relaxivity [m/s] (ignored when ``wall_tags`` is a dict).
    T2B : float or None, default=2.0
        Bulk transverse relaxation time [s]. Set ``<= 0`` or ``None`` to disable.
    B_0, Temp, fluid, m0 : optional
        Equilibrium magnetization parameters. Explicit ``m0`` overrides Curie's law.
    m_init : float, dolfin.Function, dolfin.Expression, or None
        Initial dimensionless magnetization ``m(x, t_0) / m0`` (defaults to ``1.0``).
    t_0, t_f, dt : floats
        Time window ``[t_0, t_f]`` and uniform Backward Euler step ``dt > 0`` [s].
    degree : int, default=1
        Lagrange polynomial degree (CG1 recommended for large 3D digital-rock meshes).
    linear_solver : str, default='cg'
        ``'cg'`` (iterative with AMG fallback) or direct LU (``'mumps'``,
        ``'superlu_dist'``, ``'umfpack'``, ``'lu'``, ``'default'``).
    preconditioner : str, default='hypre_amg'
        Preferred PETSc preconditioner for CG (fallback: hypre_amg -> gamg -> ilu -> jacobi).
    volume_ : bool, default=False
        When ``normalize=False``, returns total magnetic moment ``M(t) = m0 * V * <m_tilde>``
        if True, else volume-averaged magnetization ``m0 * <m_tilde>``.
    normalize : bool, default=True
        If True, ``signal`` in the returned output equals ``signal_norm = M(t) / M0``.
    return_data : {'dict', 'time-mag', 'mag_amounts'}, default='dict'
        Controls output format.
    export_xdmf : path-like or None
        Optional XDMF path to write physical-coordinate magnetization snapshots.
    snapshot_every : int or None
        Write snapshot every N steps (plus t_0 and t_f). If ``None`` and
        ``export_xdmf`` is given, writes t_0 and t_f.
    comm : MPI communicator, optional
        Defaults to ``MPI.comm_self``.
    verbose : bool, default=False
        Print mesh statistics, dimensionless scales, and runtime on rank 0.
    """
    dolfin, PETSc = _require_dolfin()
    np = _require_numpy()

    # Input validation
    mesh_scale_val = float(mesh_scale)
    if not math.isfinite(mesh_scale_val) or mesh_scale_val <= 0.0:
        raise ValueError("`mesh_scale` must be finite and > 0.")
    D_phys = _validate_diffusion(diffusion, np)
    t_0_val = float(t_0)
    t_f_val = float(t_f)
    dt_val = float(dt)
    if not (math.isfinite(t_0_val) and math.isfinite(t_f_val) and math.isfinite(dt_val)):
        raise ValueError("`t_0`, `t_f`, and `dt` must be finite.")
    if dt_val <= 0.0:
        raise ValueError("`dt` must be > 0.")
    if t_f_val <= t_0_val:
        raise ValueError("Require `t_f` > `t_0`.")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) < 1:
        raise ValueError("`degree` must be an integer >= 1.")
    degree_val = int(degree)
    if return_data not in ("dict", "time-mag", "mag_amounts"):
        raise ValueError("`return_data` must be 'dict', 'time-mag', or 'mag_amounts'.")
    if snapshot_every is not None:
        if (
            isinstance(snapshot_every, bool)
            or not isinstance(snapshot_every, (int, np.integer))
            or int(snapshot_every) < 1
        ):
            raise ValueError("`snapshot_every` must be a positive integer or None.")
        snapshot_every = int(snapshot_every)

    if T2B is None or (isinstance(T2B, (int, float, np.floating)) and (math.isinf(float(T2B)) or float(T2B) <= 0.0)):
        c_bulk_val = 0.0
        inv_T2B = 0.0
    else:
        T2B_val = float(T2B)
        if not math.isfinite(T2B_val):
            raise ValueError("`T2B` must be finite, <= 0, inf, or None.")
        inv_T2B = 1.0 / T2B_val
        c_bulk_val = dt_val * inv_T2B

    m0_val = _resolve_m0(m0, B_0, Temp, fluid)

    if comm is None:
        comm = dolfin.MPI.comm_self

    mesh, facet_markers, is_file_loaded = _resolve_mesh_source(
        mesh_source, facet_file=facet_file, facet_name=facet_name, comm=comm
    )
    use_all_exterior, tag_rho_map, avail_tags = _resolve_wall_tags(
        dolfin, np, comm, facet_markers, wall_tags, rho
    )

    # Coordinate scaling to O(1) dimensionless box with guaranteed restoration
    coords = mesh.coordinates()
    orig_coords = coords.copy()
    phys_coords = orig_coords * mesh_scale_val
    restore_coords = phys_coords if is_file_loaded else orig_coords

    gmin, gmax = _compute_global_bbox(dolfin, np, comm, phys_coords)
    spans = gmax - gmin
    max_span = float(np.max(spans))
    if not math.isfinite(max_span) or max_span <= 0.0:
        raise ValueError("Degenerate 3D mesh bounding box (zero span).")

    if L_char is not None:
        L_c = float(L_char)
        if not math.isfinite(L_c) or L_c <= 0.0:
            raise ValueError("`L_char` must be finite and > 0.")
    else:
        L_c = max_span

    D_dt_nd = (dt_val / (L_c * L_c)) * D_phys

    steps = max(1, int(round((t_f_val - t_0_val) / dt_val)))
    time_array = t_0_val + np.arange(steps + 1, dtype=np.float64) * dt_val

    rank = dolfin.MPI.rank(comm)
    t_wall_start = time.perf_counter()

    ksp = None
    extra_vecs = []
    xdmf_out = None

    try:
        # Temporarily shift and scale mesh to dimensionless O(1) coordinates for assembly
        coords[:] = (phys_coords - gmin) / L_c
        mesh.bounding_box_tree().build(mesh)

        V = dolfin.FunctionSpace(mesh, "CG", degree_val)
        u = dolfin.TrialFunction(V)
        v = dolfin.TestFunction(V)

        dx = dolfin.Measure("dx", domain=mesh)
        if facet_markers is not None:
            ds = dolfin.Measure("ds", domain=mesh, subdomain_data=facet_markers)
        else:
            ds = dolfin.Measure("ds", domain=mesh)

        D_ufl = dolfin.as_matrix(
            tuple(
                tuple(dolfin.Constant(float(D_dt_nd[i, j])) for j in range(3))
                for i in range(3)
            )
        )

        a = (
            dolfin.Constant(1.0 + c_bulk_val) * u * v * dx
            + dolfin.inner(dolfin.dot(D_ufl, dolfin.grad(u)), dolfin.grad(v)) * dx
        )
        m_form = u * v * dx
        w_form = v * dx

        surf_nd = 0.0
        active_surf_nd = 0.0
        rho_area_sum = 0.0
        if use_all_exterior:
            rho_val = _validate_rho_value(rho, "rho")
            c_surf = dt_val * rho_val / L_c
            if c_surf > 0.0:
                a += dolfin.Constant(c_surf) * u * v * ds
            surf_nd = float(dolfin.assemble(dolfin.Constant(1.0) * ds))
            if rho_val > 0.0:
                active_surf_nd = surf_nd
            rho_area_sum = rho_val * surf_nd
        else:
            for tag, rho_val in tag_rho_map.items():
                c_surf = dt_val * rho_val / L_c
                if c_surf > 0.0:
                    a += dolfin.Constant(c_surf) * u * v * ds(tag)
                area_k = float(dolfin.assemble(dolfin.Constant(1.0) * ds(tag)))
                surf_nd += area_k
                if rho_val > 0.0:
                    active_surf_nd += area_k
                rho_area_sum += rho_val * area_k

        has_positive_rho = (
            (_validate_rho_value(rho, "rho") > 0.0)
            if use_all_exterior
            else any(rv > 0.0 for rv in tag_rho_map.values())
        )
        if has_positive_rho and active_surf_nd <= 0.0:
            raise ValueError(
                f"Active Robin wall tags {list(tag_rho_map.keys()) if not use_all_exterior else 'exterior'} "
                f"matched zero boundary area (available positive facet tags: {avail_tags})."
            )

        # Assemble matrices and integration weight vector on O(1) domain
        A_dolfin = dolfin.assemble(a)
        M_dolfin = dolfin.assemble(m_form)
        w_dolfin = dolfin.assemble(w_form)

        # Initial condition (dimensionless m / m0)
        m_prev = dolfin.Function(V, name="m_tilde")
        m_curr = dolfin.Function(V, name="m_tilde")
        if m_init is None:
            m_prev.interpolate(dolfin.Constant(1.0))
        elif isinstance(m_init, (int, float, np.floating)):
            m_prev.interpolate(dolfin.Constant(float(m_init)))
        else:
            m_prev.interpolate(m_init)
        m_curr.assign(m_prev)

        # Volume computed consistently via pre-assembled weight vector
        vec_w = dolfin.as_backend_type(w_dolfin).vec()
        vec_ones = dolfin.as_backend_type(A_dolfin).mat().createVecRight()
        extra_vecs.append(vec_ones)
        vec_ones.set(1.0)
        vol_nd = float(vec_w.dot(vec_ones))
        if vol_nd <= 0.0:
            raise ValueError("Computed mesh volume is non-positive.")
    finally:
        # Restore exact physical (or original in-memory) coordinates immediately
        coords[:] = restore_coords
        mesh.bounding_box_tree().build(mesh)

    vol_phys = (L_c**3) * vol_nd
    surf_phys = (L_c**2) * surf_nd
    sv_ratio = surf_phys / vol_phys
    rho_eff = (rho_area_sum / surf_nd) if surf_nd > 0.0 else 0.0
    inv_T2star = inv_T2B + rho_eff * sv_ratio
    T2star_fast = math.inf if inv_T2star <= 0.0 else 1.0 / inv_T2star

    mesh_stats = {
        "num_cells": int(dolfin.MPI.sum(comm, mesh.num_cells())),
        "num_vertices": int(dolfin.MPI.sum(comm, mesh.num_vertices())),
        "num_dofs": int(V.dim()),
        "L_char": float(L_c),
        "bbox_min": gmin.tolist(),
        "bbox_max": gmax.tolist(),
        "vol_phys": float(vol_phys),
        "surf_phys": float(surf_phys),
        "sv_ratio": float(sv_ratio),
        "rho_eff": float(rho_eff),
        "T2star_fast": float(T2star_fast),
        "wall_tags": "all_exterior" if use_all_exterior else dict(tag_rho_map),
        "available_facet_tags": avail_tags,
    }

    mat_A = dolfin.as_backend_type(A_dolfin).mat()
    mat_M = dolfin.as_backend_type(M_dolfin).mat()
    vec_b = mat_A.createVecLeft()
    extra_vecs.append(vec_b)

    try:
        ksp, is_iterative, selected_pc = _configure_petsc_ksp(
            PETSc, comm, mat_A, linear_solver, preconditioner, rtol, atol, max_iter
        )

        if export_xdmf is not None:
            xdmf_path = Path(export_xdmf)
            if xdmf_path.parent:
                xdmf_path.parent.mkdir(parents=True, exist_ok=True)
            xdmf_out = dolfin.XDMFFile(comm, str(xdmf_path))
            xdmf_out.parameters["flush_output"] = True
            xdmf_out.parameters["functions_share_mesh"] = True
            m_prev.rename("m_tilde", "m_tilde")
            xdmf_out.write(m_prev, float(time_array[0]))

        signal_norm = np.zeros(steps + 1, dtype=np.float64)
        vec_u_prev = dolfin.as_backend_type(m_prev.vector()).vec()
        vec_u_curr = dolfin.as_backend_type(m_curr.vector()).vec()
        signal_norm[0] = float(vec_w.dot(vec_u_prev)) / vol_nd

        ksp_solve = ksp.solve
        M_mult = mat_M.mult
        w_dot = vec_w.dot
        inv_vol_nd = 1.0 / vol_nd

        if verbose and rank == 0:
            print(
                f"[BT_3D_T2_fenics] DOFs={mesh_stats['num_dofs']}, "
                f"steps={steps}, solver={linear_solver}/{selected_pc}, "
                f"L_char={L_c:.3e} m, S/V={sv_ratio:.3e} m^-1"
            )

        t_loop_start = time.perf_counter()
        for step in range(steps):
            M_mult(vec_u_prev, vec_b)
            if is_iterative:
                vec_u_prev.copy(result=vec_u_curr)
            ksp_solve(vec_b, vec_u_curr)
            reason = ksp.getConvergedReason()
            if reason < 0:
                raise RuntimeError(
                    f"PETSc KSP failed to converge at step {step + 1}/{steps} "
                    f"(converged reason={reason})."
                )
            signal_norm[step + 1] = float(w_dot(vec_u_curr)) * inv_vol_nd

            # Swap PETSc vector references together with their owning Functions
            vec_u_prev, vec_u_curr = vec_u_curr, vec_u_prev
            m_prev, m_curr = m_curr, m_prev

            if xdmf_out is not None:
                is_last = (step + 1) == steps
                is_snap = (snapshot_every is not None) and ((step + 1) % snapshot_every == 0)
                if is_last or is_snap:
                    m_prev.rename("m_tilde", "m_tilde")
                    xdmf_out.write(m_prev, float(time_array[step + 1]))

        t_loop_end = time.perf_counter()
        if verbose and rank == 0:
            print(
                f"[BT_3D_T2_fenics] Completed in {t_loop_end - t_loop_start:.4f} s "
                f"(total {t_loop_end - t_wall_start:.4f} s)"
            )
    finally:
        if xdmf_out is not None:
            xdmf_out.close()
        if ksp is not None:
            ksp.destroy()
        for vec in extra_vecs:
            vec.destroy()

    if normalize:
        signal = signal_norm.copy()
    else:
        scale = (m0_val * vol_phys) if volume_ else m0_val
        signal = scale * signal_norm

    if return_data == "time-mag":
        return time_array, signal
    if return_data == "mag_amounts":
        return signal

    return {
        "time": time_array,
        "signal": signal,
        "signal_norm": signal_norm,
        "m_final": m_prev,
        "mesh": mesh,
        "facet_markers": facet_markers,
        "mesh_stats": mesh_stats,
        "params": {
            "model": "T2",
            "scheme": "backward_euler",
            "backend": "dolfin",
            "m0": float(m0_val),
            "T2B": None if T2B is None else float(T2B),
            "rho": float(rho) if use_all_exterior else dict(tag_rho_map),
            "diffusion": D_phys.tolist(),
            "mesh_scale": float(mesh_scale_val),
            "L_char": float(L_c),
            "t_0": float(t_0_val),
            "t_f": float(t_f_val),
            "dt": float(dt_val),
            "steps": int(steps),
            "degree": int(degree_val),
            "linear_solver": str(linear_solver),
            "preconditioner": selected_pc,
        },
    }


BT_3D_T2_fenics.__version__ = __version__
