"""Unit and optional validation tests for 3D T2/T1 Brownstein-Tarr FEM modules.

Pure-Python XML/XDMF parser tests and package export tests run unconditionally
without FEniCS or NumPy. Legacy ``dolfin`` and FEniCSx ``dolfinx`` 3D solver
tests run automatically when the corresponding backend is installed.
"""

from __future__ import annotations

import gzip
import importlib
import importlib.util
from pathlib import Path

import pytest

import BT_3D_T1_fenics as t1_legacy
import BT_3D_T1_fenicsx as t1_x
import BT_3D_T2_fenics as t2_legacy
import BT_3D_T2_fenicsx as t2_x


# ---------------------------------------------------------------------------
# Pure-Python helpers (no NumPy / FEniCS required)
# ---------------------------------------------------------------------------

_SINGLE_TET_XML = """<?xml version="1.0"?>
<dolfin xmlns:dolfin="http://fenicsproject.org">
  <mesh celltype="tetrahedron" dim="3">
    <vertices size="4">
      <vertex index="0" x="0.0" y="0.0" z="0.0" />
      <vertex index="1" x="1.0" y="0.0" z="0.0" />
      <vertex index="2" x="0.0" y="0.0" z="1.0" />
      <vertex index="3" x="0.0" y="1.0" z="0.0" />
    </vertices>
    <cells size="1">
      <tetrahedron index="0" v0="0" v1="1" v2="2" v3="3" />
    </cells>
  </mesh>
</dolfin>
"""

_SINGLE_TET_MVC_XML = """<?xml version="1.0"?>
<dolfin xmlns:dolfin="http://fenicsproject.org">
  <mesh_value_collection type="uint" dim="2" size="2">
    <value cell_index="0" local_entity="0" value="1" />
    <value cell_index="0" local_entity="3" value="0" />
    <value cell_index="0" local_entity="2" value="2" />
    <value cell_index="0" local_entity="1" value="18446744073709551615" />
  </mesh_value_collection>
</dolfin>
"""

_SINGLE_TET_MF_XML = """<?xml version="1.0"?>
<dolfin xmlns:dolfin="http://fenicsproject.org">
  <mesh_function type="uint" dim="2" size="4">
    <entity index="0" value="1" />
    <entity index="1" value="0" />
    <entity index="2" value="3" />
    <entity index="3" value="18446744073709551615" />
  </mesh_function>
</dolfin>
"""

_SINGLE_FILE_XDMF = """<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="pore_mesh" GridType="Uniform">
      <Topology TopologyType="Tetrahedron" NumberOfElements="6" />
      <Geometry GeometryType="XYZ" />
      <Attribute Name="cell_tags" AttributeType="Scalar" Center="Cell" />
    </Grid>
    <Grid Name="pore_facets" GridType="Uniform">
      <Topology TopologyType="Triangle" NumberOfElements="12" />
      <Geometry GeometryType="XYZ" />
      <Attribute Name="facet_tags" AttributeType="Scalar" Center="Cell" />
    </Grid>
  </Domain>
</Xdmf>
"""

_TWO_FILE_MESH_XDMF = """<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="CollectionGrid" GridType="Collection" CollectionType="Spatial">
      <Grid Name="Grid" GridType="Uniform">
        <Topology TopologyType="Tetrahedron" NumberOfElements="6" />
        <Geometry GeometryType="XYZ" />
      </Grid>
    </Grid>
  </Domain>
</Xdmf>
"""

_TWO_FILE_FACET_XDMF = """<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="Grid" GridType="Uniform">
      <Topology TopologyType="Triangle" NumberOfElements="12" />
      <Geometry GeometryType="XYZ" />
      <Attribute Name="name_to_read" AttributeType="Scalar" Center="Cell" />
    </Grid>
  </Domain>
</Xdmf>
"""


def _signed_tet_volume_6x(pts, cell):
    p0, p1, p2, p3 = (pts[i] for i in cell)
    ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    cx, cy, cz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
    return (
        ax * (by * cz - bz * cy)
        - ay * (bx * cz - bz * cx)
        + az * (bx * cy - by * cx)
    )


def test_codes_init_exports_3d_modules():
    init_path = Path(__file__).resolve().parent.parent / "Codes" / "__init__.py"
    spec = importlib.util.spec_from_file_location("Codes", init_path)
    assert spec is not None and spec.loader is not None
    codes_pkg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codes_pkg)

    expected = {
        "BT_3D_T1_fenics",
        "BT_3D_T1_fenicsx",
        "BT_3D_T2_fenics",
        "BT_3D_T2_fenicsx",
    }
    assert expected.issubset(set(codes_pkg.__all__))
    for name in expected:
        mod = importlib.import_module(name)
        assert hasattr(mod, name)


@pytest.mark.parametrize("mod", [t2_x, t1_x])
def test_parse_dolfin_xml_mesh_and_orientation(tmp_path: Path, mod):
    xml_path = tmp_path / "tet.xml"
    xml_gz_path = tmp_path / "tet.xml.gz"
    xml_path.write_text(_SINGLE_TET_XML, encoding="utf-8")
    with gzip.open(xml_gz_path, "wt", encoding="utf-8") as fh:
        fh.write(_SINGLE_TET_XML)

    for path in (xml_path, xml_gz_path):
        cell_type, pts, cells = mod._parse_dolfin_xml_mesh(path)
        assert cell_type == "tetrahedron"
        assert len(pts) == 4
        assert len(cells) == 1
        # Raw tet in fixture has negative signed volume
        assert _signed_tet_volume_6x(pts, cells[0]) < 0.0
        oriented = mod._orient_tetrahedra_positive(pts, cells)
        assert _signed_tet_volume_6x(pts, oriented[0]) > 0.0
        assert set(oriented[0]) == set(cells[0])


@pytest.mark.parametrize("mod", [t2_x, t1_x])
def test_parse_dolfin_xml_facets_mvc_and_mf(tmp_path: Path, mod):
    xml_path = tmp_path / "tet.xml"
    mvc_path = tmp_path / "tet_facet_region.xml"
    mf_path = tmp_path / "tet_mf.xml"
    xml_path.write_text(_SINGLE_TET_XML, encoding="utf-8")
    mvc_path.write_text(_SINGLE_TET_MVC_XML, encoding="utf-8")
    mf_path.write_text(_SINGLE_TET_MF_XML, encoding="utf-8")

    cell_type, _, cells = mod._parse_dolfin_xml_mesh(xml_path)

    # MVC skips 0 and UINT64_MAX sentinel; keeps local facets 0 -> (1,2,3) and 2 -> (0,1,3)
    ent_mvc, val_mvc = mod._parse_dolfin_xml_facets(mvc_path, cells, cell_type=cell_type)
    assert dict(zip(ent_mvc, val_mvc)) == {(1, 2, 3): 1, (0, 1, 3): 2}

    # MeshFunction skips 0 and UINT64_MAX sentinel; keeps indices 0 -> (1,2,3) and 2 -> (0,1,3)
    ent_mf, val_mf = mod._parse_dolfin_xml_facets(mf_path, cells, cell_type=cell_type)
    assert dict(zip(ent_mf, val_mf)) == {(1, 2, 3): 1, (0, 1, 3): 3}


@pytest.mark.parametrize("mod", [t2_legacy, t1_legacy, t2_x, t1_x])
def test_inspect_xdmf_file_single_and_two_file(tmp_path: Path, mod):
    single = tmp_path / "single.xdmf"
    mesh_only = tmp_path / "mesh_only.xdmf"
    facet_only = tmp_path / "facet_only.xdmf"
    single.write_text(_SINGLE_FILE_XDMF, encoding="utf-8")
    mesh_only.write_text(_TWO_FILE_MESH_XDMF, encoding="utf-8")
    facet_only.write_text(_TWO_FILE_FACET_XDMF, encoding="utf-8")

    info_s = mod._inspect_xdmf_file(single)
    assert info_s["mesh_grids"] == ["pore_mesh"]
    assert info_s["facet_grids"] == ["pore_facets"]
    assert info_s["cell_grids"] == ["pore_mesh"]
    assert info_s["attributes"]["pore_mesh"] == ["cell_tags"]
    assert info_s["attributes"]["pore_facets"] == ["facet_tags"]

    info_m = mod._inspect_xdmf_file(mesh_only)
    assert info_m["mesh_grids"] == ["Grid"]
    assert info_m["facet_grids"] == []

    info_f = mod._inspect_xdmf_file(facet_only)
    assert info_f["facet_grids"] == ["Grid"]
    assert info_f["attributes"]["Grid"] == ["name_to_read"]


# ---------------------------------------------------------------------------
# Optional legacy FEniCS (dolfin) 3D validation against SemiA_Cube_NMR
# ---------------------------------------------------------------------------

def _write_legacy_cube_xml_and_xdmf(dolfin, tmp_path: Path, side_length: float, n: int = 8):
    mesh = dolfin.BoxMesh(
        dolfin.MPI.comm_self,
        dolfin.Point(0.0, 0.0, 0.0),
        dolfin.Point(side_length, side_length, side_length),
        n,
        n,
        n,
    )
    facets = dolfin.MeshFunction("size_t", mesh, 2, 0)

    class OuterCube(dolfin.SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary

    OuterCube().mark(facets, 1)

    xml_mesh = tmp_path / "cube.xml"
    xml_facets = tmp_path / "cube_facet_region.xml"
    dolfin.File(dolfin.MPI.comm_self, str(xml_mesh)) << mesh
    dolfin.File(dolfin.MPI.comm_self, str(xml_facets)) << facets

    xdmf_mesh = tmp_path / "cube.xdmf"
    xdmf_facets = tmp_path / "cube_facets.xdmf"
    with dolfin.XDMFFile(dolfin.MPI.comm_self, str(xdmf_mesh)) as xf:
        xf.write(mesh)
    with dolfin.XDMFFile(dolfin.MPI.comm_self, str(xdmf_facets)) as xf:
        xf.write(facets)

    return xml_mesh, xdmf_mesh, xdmf_facets


def test_legacy_fenics_3d_t2_and_t1_against_semianalytic_cube(tmp_path: Path):
    dolfin = pytest.importorskip("dolfin")
    import numpy as np
    from SemiA_Cube_NMR import NMR_SemiA_cube

    side = 100.0e-6
    half_side = 0.5 * side
    D, rho, TB = 2.3e-9, 25.0e-6, 0.5
    t_f, dt = 0.15, 2.0e-3

    t_ref, s_cube = NMR_SemiA_cube(
        half_side=half_side,
        T2B=TB,
        diffusion=D,
        rho=rho,
        n_terms=80,
        t_0=0.0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        normalize=True,
        return_data="time-mag",
    )

    xml_mesh, xdmf_mesh, xdmf_facets = _write_legacy_cube_xml_and_xdmf(
        dolfin, tmp_path, side_length=side, n=8
    )

    # T2 from auto-discovered XML + _facet_region.xml
    res_t2_xml = t2_legacy.BT_3D_T2_fenics(
        xml_mesh, diffusion=D, rho=rho, T2B=TB, t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.allclose(res_t2_xml["time"], t_ref, atol=1e-12)
    assert np.max(np.abs(res_t2_xml["signal_norm"] - s_cube)) < 1e-2

    # T2 from XDMF + separate facet file
    res_t2_xdmf = t2_legacy.BT_3D_T2_fenics(
        xdmf_mesh, facet_file=xdmf_facets, diffusion=D, rho=rho, T2B=TB,
        t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t2_xdmf["signal_norm"] - s_cube)) < 1e-2

    # T1 Inversion Recovery: Mz/M0 = 1 - 2 * S_cube(t)
    res_t1_ir = t1_legacy.BT_3D_T1_fenics(
        xml_mesh, diffusion=D, rho=rho, T1B=TB, sequence="inversion_recovery",
        t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_ir["signal_norm"] - (1.0 - 2.0 * s_cube))) < 1e-2

    # T1 Saturation Recovery: Mz/M0 = 1 - S_cube(t)
    res_t1_sr = t1_legacy.BT_3D_T1_fenics(
        xdmf_mesh, facet_file=xdmf_facets, diffusion=D, rho=rho, T1B=TB,
        sequence="saturation_recovery", t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_sr["signal_norm"] - (1.0 - s_cube))) < 1e-2

    # Equilibrium invariance: m_init_ratio=1.0 must remain identically 1.0
    res_t1_eq = t1_legacy.BT_3D_T1_fenics(
        xml_mesh, diffusion=D, rho=rho, T1B=TB, m_init_ratio=1.0,
        t_0=0.0, t_f=0.02, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_eq["signal_norm"] - 1.0)) < 1e-12

    # Octant symmetry check ([0, half_side]^3 with outer 3 faces tagged 1)
    oct_mesh = dolfin.BoxMesh(
        dolfin.MPI.comm_self,
        dolfin.Point(0.0, 0.0, 0.0),
        dolfin.Point(half_side, half_side, half_side),
        6,
        6,
        6,
    )
    oct_facets = dolfin.MeshFunction("size_t", oct_mesh, 2, 0)

    class OctantOuter(dolfin.SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and (
                dolfin.near(x[0], half_side, 1e-12)
                or dolfin.near(x[1], half_side, 1e-12)
                or dolfin.near(x[2], half_side, 1e-12)
            )

    OctantOuter().mark(oct_facets, 1)
    res_oct = t2_legacy.BT_3D_T2_fenics(
        (oct_mesh, oct_facets), wall_tags=1, diffusion=D, rho=rho, T2B=TB,
        t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_oct["signal_norm"] - s_cube)) < 1e-2

    # Limits: pure bulk (rho=0) and pure surface (T2B=0 / T1B=0)
    res_bulk = t2_legacy.BT_3D_T2_fenics(
        xml_mesh, diffusion=D, rho=0.0, T2B=TB, t_0=0.0, t_f=0.05, dt=dt
    )
    be_bulk = (1.0 + dt / TB) ** (-np.arange(len(res_bulk["time"])))
    assert np.max(np.abs(res_bulk["signal_norm"] - be_bulk)) < 1e-11

    _, s_surf_only = NMR_SemiA_cube(
        half_side=half_side, T2B=0.0, diffusion=D, rho=rho, n_terms=80,
        t_0=0.0, t_f=t_f, dt=dt, volume_=False, normalize=True, return_data="time-mag"
    )
    res_surf_t2 = t2_legacy.BT_3D_T2_fenics(
        xml_mesh, diffusion=D, rho=rho, T2B=0.0, t_0=0.0, t_f=t_f, dt=dt
    )
    res_surf_t1 = t1_legacy.BT_3D_T1_fenics(
        xml_mesh, diffusion=D, rho=rho, T1B=0.0, sequence="saturation_recovery",
        t_0=0.0, t_f=t_f, dt=dt
    )
    assert np.max(np.abs(res_surf_t2["signal_norm"] - s_surf_only)) < 1e-2
    assert np.max(np.abs(res_surf_t1["signal_norm"] - (1.0 - s_surf_only))) < 1e-2

    # Heterogeneous wall_tags dict and missing-tag ValueError
    with pytest.raises(ValueError, match="zero boundary area"):
        t2_legacy.BT_3D_T2_fenics(xml_mesh, wall_tags={99: rho}, diffusion=D, T2B=TB, dt=dt, t_f=0.01)

    res_het = t2_legacy.BT_3D_T2_fenics(
        (oct_mesh, oct_facets), wall_tags={1: rho, 2: 2.0 * rho},
        diffusion=D, T2B=TB, t_0=0.0, t_f=0.02, dt=dt
    )
    assert res_het["signal_norm"][-1] < res_het["signal_norm"][0]

    # 3-tuple from load_external_mesh_3d + mesh_scale honored without mutating coordinates
    loaded_3 = t2_legacy.load_external_mesh_3d(xml_mesh)
    assert len(loaded_3) == 3
    coords_before = loaded_3[0].coordinates().copy()
    res_scaled = t2_legacy.BT_3D_T2_fenics(
        loaded_3, mesh_scale=2.0, diffusion=D, rho=rho, T2B=TB, t_0=0.0, t_f=0.01, dt=dt
    )
    assert np.allclose(loaded_3[0].coordinates(), coords_before, atol=0.0)
    assert np.isclose(res_scaled["mesh_stats"]["L_char"], 2.0 * side, rtol=1e-12)


# ---------------------------------------------------------------------------
# Pure-Python validation of the Kuhn porous-REV XML generator in the notebook
# ---------------------------------------------------------------------------

def test_kuhn_porous_rev_xml_roundtrip(tmp_path: Path):
    import ast
    import json

    nb_path = (
        Path(__file__).resolve().parent.parent
        / "notebooks"
        / "forward_fem"
        / "BT_3D_T1_T2_Validation_Geometries.ipynb"
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_src = "".join(nb["cells"][9]["source"])
    tree = ast.parse(cell_src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_porous_rev_xml"
    )
    ns = {"Path": Path}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(nb_path), "exec"), ns)
    gen_fn = ns["generate_porous_rev_xml"]

    nx, ny, nz, voxel_um = 6, 6, 6, 10.0
    grains = [(30.0, 30.0, 30.0, 18.0)]
    mesh_xml, facet_xml, porosity = gen_fn(
        tmp_path, stem="mini_rev", nx=nx, ny=ny, nz=nz, voxel_um=voxel_um, grains_um=grains
    )
    assert 0.0 < porosity < 1.0
    assert mesh_xml.is_file() and facet_xml.is_file()

    cell_type, pts, cells = t2_x._parse_dolfin_xml_mesh(mesh_xml)
    assert cell_type == "tetrahedron"
    assert len(cells) % 6 == 0
    assert len(cells) // 6 == round(porosity * nx * ny * nz)

    # Every tetrahedron must be non-degenerate and orient positively with exact volume voxel_um^3
    oriented = t2_x._orient_tetrahedra_positive(pts, cells)
    expected_6vol = voxel_um**3
    for tet in oriented:
        v6 = _signed_tet_volume_6x(pts, tet)
        assert abs(v6 - expected_6vol) < 1e-6 * expected_6vol

    # Check conformity: every face is shared by at most 2 tets (1 = boundary, 2 = interior)
    face_count: dict[tuple[int, int, int], int] = {}
    for c in cells:
        for fk in (
            tuple(sorted((c[1], c[2], c[3]))),
            tuple(sorted((c[0], c[2], c[3]))),
            tuple(sorted((c[0], c[1], c[3]))),
            tuple(sorted((c[0], c[1], c[2]))),
        ):
            face_count[fk] = face_count.get(fk, 0) + 1
    assert set(face_count.values()) <= {1, 2}

    # Verify facet tags match internal pore-solid boundary facets exclusively (no REV outer faces)
    entities, values = t2_x._parse_dolfin_xml_facets(facet_xml, cells, cell_type=cell_type)
    assert len(entities) > 0
    assert set(values) == {1}

    Lx, Ly, Lz = nx * voxel_um, ny * voxel_um, nz * voxel_um
    tol = 1e-6 * voxel_um
    for fkey in entities:
        assert face_count[tuple(fkey)] == 1
        tri = (pts[fkey[0]], pts[fkey[1]], pts[fkey[2]])
        on_outer = (
            all(abs(p[0]) < tol for p in tri)
            or all(abs(p[0] - Lx) < tol for p in tri)
            or all(abs(p[1]) < tol for p in tri)
            or all(abs(p[1] - Ly) < tol for p in tri)
            or all(abs(p[2]) < tol for p in tri)
            or all(abs(p[2] - Lz) < tol for p in tri)
        )
        assert not on_outer


# ---------------------------------------------------------------------------
# Optional FEniCSx (dolfinx) 3D validation against SemiA_Cube_NMR
# ---------------------------------------------------------------------------

def _write_fenicsx_cube_xdmf(tmp_path: Path, side_length: float, n: int = 8):
    from dolfinx import io, mesh
    from mpi4py import MPI
    import numpy as np

    domain = mesh.create_box(
        MPI.COMM_SELF,
        [np.array([0.0, 0.0, 0.0]), np.array([side_length, side_length, side_length])],
        [n, n, n],
        mesh.CellType.tetrahedron,
    )
    fdim = domain.topology.dim - 1
    domain.topology.create_entities(fdim)
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    bfacets = mesh.exterior_facet_indices(domain.topology)
    ftags = mesh.meshtags(domain, fdim, bfacets, np.full_like(bfacets, 1, dtype=np.int32))
    ftags.name = "facet_tags"

    xdmf_path = tmp_path / "cube_x.xdmf"
    with io.XDMFFile(MPI.COMM_SELF, str(xdmf_path), "w") as xf:
        xf.write_mesh(domain)
        xf.write_meshtags(ftags, domain.geometry)
    return xdmf_path


def test_fenicsx_3d_t2_and_t1_against_semianalytic_cube(tmp_path: Path):
    pytest.importorskip("dolfinx")
    import numpy as np
    from SemiA_Cube_NMR import NMR_SemiA_cube

    side = 100.0e-6
    half_side = 0.5 * side
    D, rho, TB = 2.3e-9, 25.0e-6, 0.5
    t_f, dt = 0.15, 2.0e-3

    t_ref, s_cube = NMR_SemiA_cube(
        half_side=half_side,
        T2B=TB,
        diffusion=D,
        rho=rho,
        n_terms=80,
        t_0=0.0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        normalize=True,
        return_data="time-mag",
    )

    xdmf_path = _write_fenicsx_cube_xdmf(tmp_path, side_length=side, n=8)

    res_t2 = t2_x.BT_3D_T2_fenicsx(
        xdmf_path, diffusion=D, rho=rho, T2B=TB, t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.allclose(res_t2["time"], t_ref, atol=1e-12)
    assert np.max(np.abs(res_t2["signal_norm"] - s_cube)) < 1e-2

    res_t1_ir = t1_x.BT_3D_T1_fenicsx(
        xdmf_path, diffusion=D, rho=rho, T1B=TB, sequence="inversion_recovery",
        t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_ir["signal_norm"] - (1.0 - 2.0 * s_cube))) < 1e-2

    res_t1_sr = t1_x.BT_3D_T1_fenicsx(
        xdmf_path, diffusion=D, rho=rho, T1B=TB, sequence="saturation_recovery",
        t_0=0.0, t_f=t_f, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_sr["signal_norm"] - (1.0 - s_cube))) < 1e-2

    res_t1_eq = t1_x.BT_3D_T1_fenicsx(
        xdmf_path, diffusion=D, rho=rho, T1B=TB, m_init_ratio=1.0,
        t_0=0.0, t_f=0.02, dt=dt, degree=1
    )
    assert np.max(np.abs(res_t1_eq["signal_norm"] - 1.0)) < 1e-12

    # Export XDMF with degree=2 (triggers internal P1 interpolation)
    out_xdmf = tmp_path / "out_t2.xdmf"
    t2_x.BT_3D_T2_fenicsx(
        xdmf_path, diffusion=D, rho=rho, T2B=TB, t_0=0.0, t_f=0.01, dt=dt,
        degree=2, export_xdmf=out_xdmf, snapshot_every=2
    )
    assert out_xdmf.is_file()

    # Legacy XML + _facet_region.xml loader path in FEniCSx
    xml_mesh = tmp_path / "tet.xml"
    xml_facets = tmp_path / "tet_facet_region.xml"
    xml_mesh.write_text(_SINGLE_TET_XML, encoding="utf-8")
    xml_facets.write_text(_SINGLE_TET_MVC_XML, encoding="utf-8")
    domain_xml, ftags_xml, _ = t2_x.load_external_mesh_3d(xml_mesh)
    assert domain_xml.topology.dim == 3
    assert ftags_xml is not None
    assert set(int(v) for v in ftags_xml.values) == {1, 2}

    # 3-tuple from load_external_mesh_3d + mesh_scale honored without mutating coordinates
    loaded_3 = t2_x.load_external_mesh_3d(xdmf_path)
    assert len(loaded_3) == 3
    coords_before = loaded_3[0].geometry.x.copy()
    res_scaled = t2_x.BT_3D_T2_fenicsx(
        loaded_3, mesh_scale=2.0, diffusion=D, rho=rho, T2B=TB, t_0=0.0, t_f=0.01, dt=dt
    )
    assert np.allclose(loaded_3[0].geometry.x, coords_before, atol=0.0)
    assert np.isclose(res_scaled["mesh_stats"]["L_char"], 2.0 * side, rtol=1e-12)

    with pytest.raises(ValueError, match="zero boundary area"):
        t2_x.BT_3D_T2_fenicsx(xdmf_path, wall_tags=99, diffusion=D, rho=rho, T2B=TB, dt=dt, t_f=0.01)
