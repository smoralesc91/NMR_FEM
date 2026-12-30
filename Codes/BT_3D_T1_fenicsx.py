"""Standalone 3D scalar Brownstein-Tarr T1 FEM solver (FEniCSx / dolfinx).

Solves the 3D longitudinal magnetization diffusion-recovery PDE with bulk
recovery source ``m0 / T1B`` and inhomogeneous Robin surface recovery
``n . (D grad(m_z)) + rho_k (m_z - m0) = 0`` using Backward Euler and
pre-assembled PETSc operators on a dimensionlessly scaled O(1) domain:

    dm_z/dt - div(D grad(m_z)) + (m_z - m0) / T1B = 0    in Omega (3D)
    n . (D grad(m_z)) + rho_k (m_z - m0) = 0             on Gamma_k (walls)
    n . (D grad(m_z)) = 0                                on symmetry / unmarked

In dimensionless variables ``m_tilde = m_z / m0``, each Backward Euler step is:

    A u^n = M u^{n-1} + f_eq

where ``f_eq`` is assembled once from the bulk and surface equilibrium sources.

Supported initial sequences:
- ``sequence="inversion_recovery"`` (default): ``m_z(x, t_0) = -m0``
- ``sequence="saturation_recovery"``: ``m_z(x, t_0) = 0``
- ``m_init_ratio``: overrides ``sequence`` with a float ratio or callable/field

External 3D mesh formats supported via ``load_external_mesh_3d``:
- XDMF/HDF5 (``.xdmf``)
- Gmsh (``.msh``, compatible with ``dolfinx.io.gmsh`` and ``dolfinx.io.gmshio``)
- Legacy DOLFIN XML (``.xml`` / ``.xml.gz``)

Designed to remain flat-importable for standalone Google Colab usage while
keeping XML/XDMF parsing helpers pure Python (no FEniCSx/NumPy required at
module import time).
"""

from __future__ import annotations

import gzip
import inspect
import math
import os
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

__author__ = "Dr. Sinai Morales Chávez"
__version__ = "1.0"
__all__ = [
    "BT_3D_T1_fenicsx",
    "load_external_mesh_3d",
    "_inspect_xdmf_file",
    "_parse_dolfin_xml_mesh",
    "_parse_dolfin_xml_facets",
    "_orient_tetrahedra_positive",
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

_UINT64_SENTINEL = (1 << 64) - 1
_DOLFINX_CACHE = None


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "BT_3D_T1_fenicsx requires 'numpy' to run simulations."
        ) from exc
    return np


def _require_dolfinx():
    global _DOLFINX_CACHE
    if _DOLFINX_CACHE is not None:
        return _DOLFINX_CACHE
    try:
        import basix.ufl
        import dolfinx
        import ufl
        from dolfinx import fem, graph, io, mesh
        from dolfinx.fem.petsc import assemble_matrix, assemble_vector
        from mpi4py import MPI
        from petsc4py import PETSc
    except ImportError as exc:
        raise ImportError(
            "BT_3D_T1_fenicsx requires FEniCSx ('dolfinx', 'basix', 'ufl'), 'mpi4py', and 'petsc4py'."
        ) from exc
    _DOLFINX_CACHE = (
        dolfinx,
        fem,
        graph,
        io,
        mesh,
        assemble_matrix,
        assemble_vector,
        ufl,
        basix.ufl,
        MPI,
        PETSc,
    )
    return _DOLFINX_CACHE


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _open_xml_maybe_gzip(path: str | os.PathLike[str]):
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "rb")
    return open(p, "rb")


def _inspect_xdmf_file(xdmf_path: str | os.PathLike[str]) -> dict:
    """Inspect an XDMF file and classify its grids and cell attributes (pure Python)."""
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


def _parse_dolfin_xml_mesh(xml_path: str | os.PathLike[str]) -> tuple[str, list[list[float]], list[list[int]]]:
    """Parse a 3D legacy DOLFIN XML (or ``.xml.gz``) mesh into pure-Python lists."""
    p = Path(xml_path)
    if not p.is_file():
        raise FileNotFoundError(f"XML mesh file not found: {p}")

    with _open_xml_maybe_gzip(p) as fh:
        tree = ET.parse(fh)
    root = tree.getroot()

    mesh_elem = None
    if _strip_ns(root.tag) == "mesh":
        mesh_elem = root
    else:
        for elem in root.iter():
            if _strip_ns(elem.tag) == "mesh":
                mesh_elem = elem
                break
    if mesh_elem is None:
        raise ValueError(f"No <mesh> element found in '{p}'.")

    cell_type = (mesh_elem.attrib.get("celltype") or "").strip().lower()
    dim = int(mesh_elem.attrib.get("dim", "0"))
    if dim != 3:
        raise ValueError(f"Expected 3D XML mesh (dim=3), got dim={dim} in '{p}'.")
    if cell_type not in ("tetrahedron", "hexahedron"):
        raise ValueError(
            f"Unsupported legacy XML celltype '{cell_type}'. "
            "Expected 'tetrahedron' or 'hexahedron'."
        )
    n_verts_per_cell = 4 if cell_type == "tetrahedron" else 8

    vertices_elem = None
    cells_elem = None
    for child in mesh_elem:
        ctag = _strip_ns(child.tag)
        if ctag == "vertices":
            vertices_elem = child
        elif ctag == "cells":
            cells_elem = child

    if vertices_elem is None or cells_elem is None:
        raise ValueError(f"XML mesh '{p}' must contain both <vertices> and <cells>.")

    num_verts = int(vertices_elem.attrib.get("size", len(vertices_elem)))
    points: list[list[float] | None] = [None] * num_verts
    for v in vertices_elem:
        if _strip_ns(v.tag) != "vertex":
            continue
        idx = int(v.attrib["index"])
        points[idx] = [float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
    if any(pt is None for pt in points):
        raise ValueError(f"Missing vertex indices in XML mesh '{p}'.")

    num_cells = int(cells_elem.attrib.get("size", len(cells_elem)))
    cells: list[list[int] | None] = [None] * num_cells
    for c in cells_elem:
        if _strip_ns(c.tag) != cell_type:
            continue
        idx = int(c.attrib["index"])
        cells[idx] = [int(c.attrib[f"v{k}"]) for k in range(n_verts_per_cell)]
    if any(cl is None for cl in cells):
        raise ValueError(f"Missing cell indices in XML mesh '{p}'.")

    return cell_type, points, cells  # type: ignore[return-value]


def _orient_tetrahedra_positive(
    points_list: list[list[float]],
    cells_list: list[list[int]],
) -> list[list[int]]:
    """Return tetrahedra oriented with non-negative signed volume (pure Python)."""
    oriented: list[list[int]] = []
    for cell in cells_list:
        i0, i1, i2, i3 = cell
        p0 = points_list[i0]
        p1 = points_list[i1]
        p2 = points_list[i2]
        p3 = points_list[i3]
        ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx, cy, cz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        det = (
            ax * (by * cz - bz * cy)
            - ay * (bx * cz - bz * cx)
            + az * (bx * cy - by * cx)
        )
        if det < 0.0:
            oriented.append([i0, i1, i3, i2])
        else:
            oriented.append([i0, i1, i2, i3])
    return oriented


def _parse_dolfin_xml_facets(
    facet_xml_path: str | os.PathLike[str],
    cells_list: list[list[int]],
    cell_type: str = "tetrahedron",
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Parse legacy DOLFIN XML facet tags (``mesh_value_collection`` or ``mesh_function``)."""
    if cell_type != "tetrahedron":
        raise ValueError(
            f"Legacy XML facet parsing currently supports 'tetrahedron' cells, got '{cell_type}'. "
            "Convert hexahedral meshes with facet tags to '.xdmf'."
        )

    p = Path(facet_xml_path)
    if not p.is_file():
        raise FileNotFoundError(f"XML facet file not found: {p}")

    with _open_xml_maybe_gzip(p) as fh:
        tree = ET.parse(fh)
    root = tree.getroot()

    def _local_tet_facet(cell: list[int], local_entity: int) -> tuple[int, ...]:
        if local_entity == 0:
            return tuple(sorted((cell[1], cell[2], cell[3])))
        if local_entity == 1:
            return tuple(sorted((cell[0], cell[2], cell[3])))
        if local_entity == 2:
            return tuple(sorted((cell[0], cell[1], cell[3])))
        if local_entity == 3:
            return tuple(sorted((cell[0], cell[1], cell[2])))
        raise ValueError(f"Invalid tetrahedron local facet index: {local_entity}")

    mvc_elem = None
    mf_elem = None
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag == "mesh_value_collection" and int(elem.attrib.get("dim", "-1")) == 2:
            mvc_elem = elem
            break
        if tag == "mesh_function" and int(elem.attrib.get("dim", "-1")) == 2:
            mf_elem = elem
            break

    facet_map: dict[tuple[int, ...], int] = {}

    if mvc_elem is not None:
        for val_elem in mvc_elem:
            if _strip_ns(val_elem.tag) != "value":
                continue
            raw_val = int(val_elem.attrib["value"])
            if raw_val <= 0 or raw_val >= _UINT64_SENTINEL:
                continue
            cell_idx = int(val_elem.attrib["cell_index"])
            local_ent = int(val_elem.attrib["local_entity"])
            key = _local_tet_facet(cells_list[cell_idx], local_ent)
            facet_map[key] = raw_val
    elif mf_elem is not None:
        unique_facets: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for cell in cells_list:
            for lf in range(4):
                key = _local_tet_facet(cell, lf)
                if key not in seen:
                    seen.add(key)
                    unique_facets.append(key)

        mf_values: dict[int, int] = {}
        for child in mf_elem:
            if _strip_ns(child.tag) == "entity":
                idx = int(child.attrib["index"])
                mf_values[idx] = int(child.attrib["value"])
        if not mf_values and mf_elem.text and mf_elem.text.strip():
            for idx, tok in enumerate(mf_elem.text.split()):
                mf_values[idx] = int(tok)

        for idx, raw_val in mf_values.items():
            if raw_val <= 0 or raw_val >= _UINT64_SENTINEL:
                continue
            if idx < 0 or idx >= len(unique_facets):
                raise ValueError(
                    f"Facet index {idx} out of range [0, {len(unique_facets) - 1}] in '{p}'."
                )
            facet_map[unique_facets[idx]] = raw_val
    else:
        raise ValueError(
            f"No dim=2 <mesh_value_collection> or <mesh_function> found in '{p}'."
        )

    entities = list(facet_map.keys())
    values = [facet_map[k] for k in entities]
    return entities, values


def _curie_mag_sat(B_0, Temp, fluid):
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


def _create_dolfinx_mesh_compat(dmesh, ufl, basix_ufl, comm, cells_arr, pts_arr, cell_type: str):
    """Call ``dolfinx.mesh.create_mesh`` across 0.7/0.8/0.9/0.10/0.11 signatures."""
    coord_el = basix_ufl.element("Lagrange", cell_type, 1, shape=(3,))
    coord_domain = ufl.Mesh(coord_el)
    sig = inspect.signature(dmesh.create_mesh)
    params = sig.parameters
    if "e" in params:
        return dmesh.create_mesh(comm=comm, cells=cells_arr, e=coord_domain, x=pts_arr)
    if "domain" in params:
        return dmesh.create_mesh(comm=comm, cells=cells_arr, x=pts_arr, domain=coord_domain)
    return dmesh.create_mesh(comm, cells_arr, coord_domain, pts_arr)


def load_external_mesh_3d(
    mesh_path: str | os.PathLike[str],
    facet_file: str | os.PathLike[str] | None = None,
    mesh_name: str | None = None,
    facet_name: str | None = None,
    cell_name: str | None = None,
    comm=None,
):
    """Load an external 3D mesh and optional facet/cell tags for FEniCSx.

    Supported formats: ``.xdmf``, ``.msh``, and ``.xml`` / ``.xml.gz``.
    Returns ``(domain, facet_tags, cell_tags)``.
    """
    (_, _, dgraph, dio, dmesh, _, _, ufl, basix_ufl, MPI, _) = _require_dolfinx()
    np = _require_numpy()

    if comm is None:
        comm = MPI.COMM_SELF

    mpath = Path(mesh_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Mesh file not found: {mpath}")

    lower = mpath.name.lower()
    if lower.endswith(".xdmf"):
        info = _inspect_xdmf_file(mpath)
        m_name = mesh_name or (info["mesh_grids"][0] if info["mesh_grids"] else None)

        with dio.XDMFFile(comm, str(mpath), "r") as xdmf:
            if m_name is not None:
                domain = xdmf.read_mesh(name=m_name)
            else:
                domain = xdmf.read_mesh()

            tdim = domain.topology.dim
            fdim = tdim - 1
            domain.topology.create_entities(fdim)
            domain.topology.create_connectivity(fdim, tdim)

            cell_tags = None
            if cell_name is not None:
                cell_tags = xdmf.read_meshtags(domain, name=cell_name)

            facet_tags = None
            if facet_file is None and (info["facet_grids"] or facet_name is not None):
                f_name = facet_name
                if f_name is None and info["facet_grids"]:
                    f_name = info["facet_grids"][0]
                if f_name is not None:
                    facet_tags = xdmf.read_meshtags(domain, name=f_name)
                else:
                    facet_tags = xdmf.read_meshtags(domain)

        if facet_file is not None:
            fpath = Path(facet_file)
            finfo = _inspect_xdmf_file(fpath)
            f_name = facet_name or (finfo["facet_grids"][0] if finfo["facet_grids"] else None)
            with dio.XDMFFile(comm, str(fpath), "r") as fxdmf:
                if f_name is not None:
                    facet_tags = fxdmf.read_meshtags(domain, name=f_name)
                else:
                    facet_tags = fxdmf.read_meshtags(domain)

    elif lower.endswith(".msh"):
        gmsh_mod = None
        try:
            from dolfinx.io import gmsh as gmsh_mod  # dolfinx >= 0.10
        except ImportError:
            try:
                from dolfinx.io import gmshio as gmsh_mod  # dolfinx 0.8 - 0.9
            except ImportError as exc:
                raise ImportError(
                    "Loading Gmsh '.msh' files requires 'gmsh' and 'dolfinx.io.gmsh'/'gmshio'."
                ) from exc

        res = gmsh_mod.read_from_msh(str(mpath), comm, rank=0, gdim=3)
        if hasattr(res, "mesh"):
            domain = res.mesh
            cell_tags = getattr(res, "cell_tags", None)
            facet_tags = getattr(res, "facet_tags", None)
        else:
            domain, cell_tags, facet_tags = res

        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_entities(fdim)
        domain.topology.create_connectivity(fdim, tdim)

    elif lower.endswith(".xml") or lower.endswith(".xml.gz"):
        f_path = Path(facet_file) if facet_file is not None else _find_companion_xml(mpath, "facet_region")
        if comm.rank == 0:
            cell_type, pts_list, cells_orig = _parse_dolfin_xml_mesh(mpath)
            if f_path is not None:
                ent_list, val_list = _parse_dolfin_xml_facets(f_path, cells_orig, cell_type=cell_type)
            else:
                ent_list, val_list = [], []
            cells_oriented = (
                _orient_tetrahedra_positive(pts_list, cells_orig)
                if cell_type == "tetrahedron"
                else cells_orig
            )
            pts_arr = np.asarray(pts_list, dtype=np.float64)
            cells_arr = np.asarray(cells_oriented, dtype=np.int64)
            n_fverts = 3 if cell_type == "tetrahedron" else 4
            if ent_list:
                fac_ent_arr = np.asarray(ent_list, dtype=np.int64)
                fac_val_arr = np.asarray(val_list, dtype=np.int32)
            else:
                fac_ent_arr = np.empty((0, n_fverts), dtype=np.int64)
                fac_val_arr = np.empty((0,), dtype=np.int32)
            has_facet_file = f_path is not None
        else:
            cell_type = None
            has_facet_file = False
            pts_arr = np.empty((0, 3), dtype=np.float64)
            cells_arr = None
            fac_ent_arr = None
            fac_val_arr = None

        cell_type, has_facet_file = comm.bcast((cell_type, has_facet_file), root=0)
        n_cverts = 4 if cell_type == "tetrahedron" else 8
        n_fverts = 3 if cell_type == "tetrahedron" else 4
        if comm.rank != 0:
            cells_arr = np.empty((0, n_cverts), dtype=np.int64)
            fac_ent_arr = np.empty((0, n_fverts), dtype=np.int64)
            fac_val_arr = np.empty((0,), dtype=np.int32)

        domain = _create_dolfinx_mesh_compat(dmesh, ufl, basix_ufl, comm, cells_arr, pts_arr, cell_type)
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_entities(fdim)
        domain.topology.create_connectivity(fdim, 0)
        domain.topology.create_connectivity(fdim, tdim)

        facet_tags = None
        if has_facet_file:
            local_entities, local_values = dio.distribute_entity_data(
                domain, fdim, fac_ent_arr, fac_val_arr
            )
            facet_tags = dmesh.meshtags_from_entities(
                domain, fdim, dgraph.adjacencylist(local_entities), local_values
            )
        cell_tags = None
    else:
        raise ValueError(
            f"Unsupported mesh format '{mpath.name}'. Expected '.xdmf', '.msh', '.xml', or '.xml.gz'."
        )

    if domain.geometry.dim != 3 or domain.topology.dim != 3:
        raise ValueError(
            f"Expected a 3D volumetric mesh (gdim=3, tdim=3), got "
            f"gdim={domain.geometry.dim}, tdim={domain.topology.dim}."
        )

    return domain, facet_tags, cell_tags


def _resolve_mesh_source(mesh_source, facet_file, mesh_name, facet_name, comm):
    (_, _, _, _, dmesh, _, _, _, _, _, _) = _require_dolfinx()
    if isinstance(mesh_source, (str, os.PathLike)):
        domain, facet_tags, _ = load_external_mesh_3d(
            mesh_source,
            facet_file=facet_file,
            mesh_name=mesh_name,
            facet_name=facet_name,
            comm=comm,
        )
        return domain, facet_tags, True
    if isinstance(mesh_source, tuple):
        if len(mesh_source) not in (2, 3):
            raise ValueError(
                "Tuple `mesh_source` must be `(domain, facet_tags)` or `(domain, facet_tags, cell_tags)`."
            )
        domain, facet_tags = mesh_source[0], mesh_source[1]
        if not isinstance(domain, dmesh.Mesh):
            raise TypeError("First element of `mesh_source` tuple must be a dolfinx.mesh.Mesh.")
        return domain, facet_tags, False
    if isinstance(mesh_source, dmesh.Mesh):
        return mesh_source, None, False
    raise TypeError(
        "`mesh_source` must be a file path, a dolfinx.mesh.Mesh, or a "
        "`(domain, facet_tags[, cell_tags])` tuple."
    )


def _validate_diffusion(diffusion, np):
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


def _global_unique_positive_tags(np, comm, facet_tags):
    local_pos = sorted({int(v) for v in np.unique(facet_tags.values) if int(v) > 0})
    gathered = comm.allgather(local_pos)
    return sorted({tag for sub in gathered for tag in sub})


def _resolve_wall_tags(np, comm, facet_tags, wall_tags, rho):
    if wall_tags is None:
        rho_val = _validate_rho_value(rho, "rho")
        if facet_tags is None:
            return True, {}, []
        avail = _global_unique_positive_tags(np, comm, facet_tags)
        if not avail:
            return True, {}, []
        return False, {int(t): rho_val for t in avail}, avail

    if facet_tags is None:
        raise ValueError(
            "`wall_tags` was specified, but no facet tags were found on the mesh."
        )
    avail = _global_unique_positive_tags(np, comm, facet_tags)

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


def _compute_global_bbox(np, MPI, comm, coords):
    if coords.shape[0] > 0:
        local_min = np.min(coords, axis=0)
        local_max = np.max(coords, axis=0)
    else:
        local_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        local_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

    gmin = np.empty(3, dtype=np.float64)
    gmax = np.empty(3, dtype=np.float64)
    comm.Allreduce(local_min, gmin, op=MPI.MIN)
    comm.Allreduce(local_max, gmax, op=MPI.MAX)
    return gmin, gmax


def _configure_petsc_ksp(PETSc, comm, mat_A, linear_solver, preconditioner, rtol, atol, max_iter):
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


def _open_snapshot_writer(dio, fem, comm, export_path: Path, domain, degree_val: int):
    if export_path.parent:
        export_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = export_path.suffix.lower()
    if suffix == ".xdmf":
        writer = dio.XDMFFile(comm, str(export_path), "w")
        writer.write_mesh(domain)
        if degree_val > 1:
            V_out = fem.functionspace(domain, ("Lagrange", 1))
            u_out = fem.Function(V_out, name="mz_tilde")
        else:
            u_out = None
        return ("xdmf", writer, u_out)
    if suffix == ".pvd":
        writer = dio.VTKFile(comm, str(export_path), "w")
        return ("pvd", writer, None)
    raise ValueError(
        f"Unsupported `export_xdmf` extension '{export_path.suffix}'. Use '.xdmf' or '.pvd'."
    )


def _write_snapshot(writer_state, u_func, t_val: float):
    kind, writer, u_out = writer_state
    u_func.x.scatter_forward()
    if kind == "xdmf":
        if u_out is not None:
            u_out.interpolate(u_func)
            u_out.name = u_func.name
            u_out.x.scatter_forward()
            writer.write_function(u_out, float(t_val))
        else:
            writer.write_function(u_func, float(t_val))
    else:
        writer.write_function(u_func, float(t_val))


def _resolve_t1_initial_value(sequence, m_init_ratio, np):
    if m_init_ratio is not None:
        if isinstance(m_init_ratio, (int, float, np.floating)):
            val = float(m_init_ratio)
            if not math.isfinite(val):
                raise ValueError("`m_init_ratio` must be finite.")
            return val
        return m_init_ratio

    seq_key = str(sequence).lower()
    if seq_key in ("inversion_recovery", "ir"):
        return -1.0
    if seq_key in ("saturation_recovery", "sr"):
        return 0.0
    raise ValueError(
        f"Unsupported `sequence`='{sequence}'. Use 'inversion_recovery' or 'saturation_recovery' "
        "(or provide `m_init_ratio`)."
    )


def BT_3D_T1_fenicsx(
    mesh_source,
    *,
    facet_file=None,
    mesh_name=None,
    facet_name=None,
    mesh_scale=1.0,
    L_char=None,
    wall_tags=None,
    diffusion=2.3e-9,
    rho=30.0e-6,
    T1B=2.0,
    sequence="inversion_recovery",
    m_init_ratio=None,
    B_0=0.05,
    Temp=303.15,
    fluid="water",
    m0=None,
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
    """Solve 3D scalar Brownstein-Tarr T1 longitudinal recovery via Backward Euler (FEniCSx).

    Note that ``normalize=True`` returns ``M_z(t) / M0`` (never dividing by
    ``M_z(t_0)``, which is 0 for Saturation Recovery and negative for Inversion
    Recovery).
    """
    (_, fem, _, dio, _, assemble_matrix, assemble_vector, ufl, _, MPI, PETSc) = _require_dolfinx()
    np = _require_numpy()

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

    if T1B is None or (isinstance(T1B, (int, float, np.floating)) and (math.isinf(float(T1B)) or float(T1B) <= 0.0)):
        c_bulk_val = 0.0
        inv_T1B = 0.0
    else:
        T1B_val = float(T1B)
        if not math.isfinite(T1B_val):
            raise ValueError("`T1B` must be finite, <= 0, inf, or None.")
        inv_T1B = 1.0 / T1B_val
        c_bulk_val = dt_val * inv_T1B

    init_spec = _resolve_t1_initial_value(sequence, m_init_ratio, np)
    m0_val = _resolve_m0(m0, B_0, Temp, fluid)

    if comm is None:
        comm = MPI.COMM_SELF

    domain, facet_tags, is_file_loaded = _resolve_mesh_source(
        mesh_source, facet_file=facet_file, mesh_name=mesh_name, facet_name=facet_name, comm=comm
    )
    use_all_exterior, tag_rho_map, avail_tags = _resolve_wall_tags(
        np, comm, facet_tags, wall_tags, rho
    )

    coords = domain.geometry.x
    orig_coords = coords.copy()
    phys_coords = orig_coords * mesh_scale_val
    restore_coords = phys_coords if is_file_loaded else orig_coords

    gmin, gmax = _compute_global_bbox(np, MPI, comm, phys_coords)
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

    rank = comm.rank
    t_wall_start = time.perf_counter()

    A = None
    M = None
    weight_vec = None
    f_eq_vec = None
    ones_vec = None
    b = None
    ksp = None
    writer_state = None

    try:
        coords[:] = (phys_coords - gmin) / L_c

        V = fem.functionspace(domain, ("Lagrange", degree_val))
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)

        dx = ufl.Measure("dx", domain=domain)
        if facet_tags is not None:
            ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
        else:
            ds = ufl.Measure("ds", domain=domain)

        D_ufl = ufl.as_matrix(D_dt_nd.tolist())
        c_lhs = fem.Constant(domain, PETSc.ScalarType(1.0 + c_bulk_val))

        a = (
            c_lhs * u * v * dx
            + ufl.inner(ufl.dot(D_ufl, ufl.grad(u)), ufl.grad(v)) * dx
        )
        m_form = u * v * dx
        w_form = v * dx
        f_eq_form = fem.Constant(domain, PETSc.ScalarType(c_bulk_val)) * v * dx

        surf_nd = 0.0
        active_surf_nd = 0.0
        rho_area_sum = 0.0
        one_c = fem.Constant(domain, PETSc.ScalarType(1.0))

        if use_all_exterior:
            rho_val = _validate_rho_value(rho, "rho")
            c_surf = dt_val * rho_val / L_c
            if c_surf > 0.0:
                c_surf_c = fem.Constant(domain, PETSc.ScalarType(c_surf))
                a += c_surf_c * u * v * ds
                f_eq_form += c_surf_c * v * ds
            local_area = float(np.real(fem.assemble_scalar(fem.form(one_c * ds))))
            surf_nd = float(comm.allreduce(local_area, op=MPI.SUM))
            if rho_val > 0.0:
                active_surf_nd = surf_nd
            rho_area_sum = rho_val * surf_nd
        else:
            for tag, rho_val in tag_rho_map.items():
                c_surf = dt_val * rho_val / L_c
                if c_surf > 0.0:
                    c_surf_c = fem.Constant(domain, PETSc.ScalarType(c_surf))
                    a += c_surf_c * u * v * ds(tag)
                    f_eq_form += c_surf_c * v * ds(tag)
                local_area = float(np.real(fem.assemble_scalar(fem.form(one_c * ds(tag)))))
                area_k = float(comm.allreduce(local_area, op=MPI.SUM))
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

        A = assemble_matrix(fem.form(a))
        A.assemble()

        M = assemble_matrix(fem.form(m_form))
        M.assemble()

        weight_vec = assemble_vector(fem.form(w_form))
        weight_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        f_eq_vec = assemble_vector(fem.form(f_eq_form))
        f_eq_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        ones_vec = A.createVecRight()
        ones_vec.set(1.0)
        vol_nd = float(np.real(weight_vec.dot(ones_vec)))
        if vol_nd <= 0.0:
            raise ValueError("Computed mesh volume is non-positive.")

        u_prev = fem.Function(V, name="mz_tilde")
        u_curr = fem.Function(V, name="mz_tilde")
        if isinstance(init_spec, (int, float, np.floating)):
            val = PETSc.ScalarType(float(init_spec))
            u_prev.interpolate(lambda x, _v=val: np.full(x.shape[1], _v, dtype=PETSc.ScalarType))
        else:
            u_prev.interpolate(init_spec)
        u_prev.x.scatter_forward()
        u_curr.x.array[:] = u_prev.x.array
        u_curr.x.scatter_forward()
    finally:
        coords[:] = restore_coords

    vol_phys = (L_c**3) * vol_nd
    surf_phys = (L_c**2) * surf_nd
    sv_ratio = surf_phys / vol_phys
    rho_eff = (rho_area_sum / surf_nd) if surf_nd > 0.0 else 0.0
    inv_T1star = inv_T1B + rho_eff * sv_ratio
    T1star_fast = math.inf if inv_T1star <= 0.0 else 1.0 / inv_T1star

    tdim = domain.topology.dim
    n_cells_local = domain.topology.index_map(tdim).size_local
    n_verts_local = domain.topology.index_map(0).size_local
    mesh_stats = {
        "num_cells": int(comm.allreduce(n_cells_local, op=MPI.SUM)),
        "num_vertices": int(comm.allreduce(n_verts_local, op=MPI.SUM)),
        "num_dofs": int(V.dofmap.index_map.size_global * V.dofmap.index_map_bs),
        "L_char": float(L_c),
        "bbox_min": gmin.tolist(),
        "bbox_max": gmax.tolist(),
        "vol_phys": float(vol_phys),
        "surf_phys": float(surf_phys),
        "sv_ratio": float(sv_ratio),
        "rho_eff": float(rho_eff),
        "T1star_fast": float(T1star_fast),
        "wall_tags": "all_exterior" if use_all_exterior else dict(tag_rho_map),
        "available_facet_tags": avail_tags,
    }

    try:
        b = A.createVecLeft()
        ksp, is_iterative, selected_pc = _configure_petsc_ksp(
            PETSc, comm, A, linear_solver, preconditioner, rtol, atol, max_iter
        )

        if export_xdmf is not None:
            writer_state = _open_snapshot_writer(
                dio, fem, comm, Path(export_xdmf), domain, degree_val
            )
            _write_snapshot(writer_state, u_prev, float(time_array[0]))

        signal_norm = np.zeros(steps + 1, dtype=np.float64)
        u_prev_vec = u_prev.x.petsc_vec
        u_curr_vec = u_curr.x.petsc_vec
        signal_norm[0] = float(np.real(weight_vec.dot(u_prev_vec))) / vol_nd

        ksp_solve = ksp.solve
        M_mult = M.mult
        b_axpy = b.axpy
        w_dot = weight_vec.dot
        inv_vol_nd = 1.0 / vol_nd

        if verbose and rank == 0:
            print(
                f"[BT_3D_T1_fenicsx] DOFs={mesh_stats['num_dofs']}, "
                f"steps={steps}, sequence={sequence}, solver={linear_solver}/{selected_pc}, "
                f"L_char={L_c:.3e} m, S/V={sv_ratio:.3e} m^-1"
            )

        t_loop_start = time.perf_counter()
        for step in range(steps):
            M_mult(u_prev_vec, b)
            b_axpy(1.0, f_eq_vec)
            if is_iterative:
                u_prev_vec.copy(result=u_curr_vec)
            ksp_solve(b, u_curr_vec)
            reason = ksp.getConvergedReason()
            if reason < 0:
                raise RuntimeError(
                    f"PETSc KSP failed to converge at step {step + 1}/{steps} "
                    f"(converged reason={reason})."
                )
            signal_norm[step + 1] = float(np.real(w_dot(u_curr_vec))) * inv_vol_nd

            u_prev_vec, u_curr_vec = u_curr_vec, u_prev_vec
            u_prev, u_curr = u_curr, u_prev

            if writer_state is not None:
                is_last = (step + 1) == steps
                is_snap = (snapshot_every is not None) and ((step + 1) % snapshot_every == 0)
                if is_last or is_snap:
                    _write_snapshot(writer_state, u_prev, float(time_array[step + 1]))

        u_prev.x.scatter_forward()
        t_loop_end = time.perf_counter()
        if verbose and rank == 0:
            print(
                f"[BT_3D_T1_fenicsx] Completed in {t_loop_end - t_loop_start:.4f} s "
                f"(total {t_loop_end - t_wall_start:.4f} s)"
            )
    finally:
        if writer_state is not None:
            writer_state[1].close()
        if ksp is not None:
            ksp.destroy()
        for obj in (b, ones_vec, f_eq_vec, weight_vec, M, A):
            if obj is not None:
                obj.destroy()

    recovery_residual = 1.0 - signal_norm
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
        "recovery_residual": recovery_residual,
        "m_final": u_prev,
        "mesh": domain,
        "facet_tags": facet_tags,
        "mesh_stats": mesh_stats,
        "params": {
            "model": "T1",
            "scheme": "backward_euler",
            "backend": "dolfinx",
            "sequence": str(sequence) if m_init_ratio is None else "custom",
            "m_init_ratio": float(init_spec) if isinstance(init_spec, (int, float, np.floating)) else "custom_field",
            "m0": float(m0_val),
            "T1B": None if T1B is None else float(T1B),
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


BT_3D_T1_fenicsx.__version__ = __version__
