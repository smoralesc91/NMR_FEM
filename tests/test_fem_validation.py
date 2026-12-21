"""Optional FEM validation tests (auto-skipped when dolfin / dolfinx are absent)."""

import numpy as np
import pytest

from SemiA_Sphere_NMR_dimensionless import NMR_SemiA_sphere_dimless


def _reference_decay(R, rho, D, T2B, t_array):
    _, s_ref = NMR_SemiA_sphere_dimless(
        radius=R,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        tau_array=t_array / T2B,
        return_data="time-mag",
    )
    return s_ref


def test_legacy_fenics_solvers_match_semianalytic():
    dolfin = pytest.importorskip("dolfin")
    from FEM_NMR import FEM_NMR
    from ND_FEM_NMR import BT_fenics_decay
    from Spectral_FEM_NMR import BT_fenics_decay_spectral

    R, rho, D, T2B = 50.0e-6, 20.0e-6, 2.3e-9, 2.0
    t_f, dt = 0.2, 2.0e-3
    t_ref = np.linspace(0.0, t_f, int(round(t_f / dt)) + 1)
    s_ref = _reference_decay(R, rho, D, T2B, t_ref)

    t1, s1 = FEM_NMR(
        radius=R,
        mesh_res=60,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        t_0=0.0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        normalize=True,
        return_data="time-mag",
        comm=dolfin.MPI.comm_self,
    )
    assert np.allclose(t1, t_ref, atol=1e-12)
    assert np.max(np.abs(s1 - s_ref)) < 1e-2

    t2, s2 = BT_fenics_decay(
        R_phys=R,
        rho_phys=rho,
        D_phys=D,
        T2B_phys=T2B,
        t_start=0.0,
        t_final=t_f,
        dt_phys=dt,
        NUM_ELEMS=60,
        comm=dolfin.MPI.comm_self,
    )
    assert np.allclose(t2, t_ref, atol=1e-12)
    assert np.max(np.abs(s2 - s_ref)) < 1e-2

    # Normalized spectral solver should be accurate even for micron-scale pores
    R_small, rho_small = 1.0e-6, 5.0e-6
    s_small_ref = _reference_decay(R_small, rho_small, D, T2B, t_ref)
    t3, s3 = BT_fenics_decay_spectral(
        R_phys=R_small,
        rho_phys=rho_small,
        D_phys=D,
        T2B_phys=T2B,
        t_array=t_ref,
        NUM_ELEMS=60,
    )
    assert np.allclose(t3, t_ref, atol=1e-12)
    assert np.max(np.abs(s3 - s_small_ref)) < 1e-4


def test_fenicsx_solvers_match_semianalytic():
    pytest.importorskip("dolfinx")
    from mpi4py import MPI
    from ND_BT_FENICSX import BT_fenicsx_decay
    from ND_BT_FENICSX_ALL import BT_fenicsx_decay_profile

    R, rho, D, T2B = 50.0e-6, 20.0e-6, 2.3e-9, 2.0
    t_f, dt = 0.2, 2.0e-3
    t_ref = np.linspace(0.0, t_f, int(round(t_f / dt)) + 1)
    s_ref = _reference_decay(R, rho, D, T2B, t_ref)

    t1, s1 = BT_fenicsx_decay(
        R_phys=R,
        rho_phys=rho,
        D_phys=D,
        T2B_phys=T2B,
        t_start=0.0,
        t_final=t_f,
        dt_phys=dt,
        NUM_ELEMS=60,
        comm=MPI.COMM_SELF,
    )
    assert np.allclose(t1, t_ref, atol=1e-12)
    assert np.max(np.abs(s1 - s_ref)) < 1e-2

    res = BT_fenicsx_decay_profile(
        R_phys=R,
        rho_phys=rho,
        D_phys=D,
        T2B_phys=T2B,
        t_start=0.0,
        t_final=t_f,
        dt_phys=dt,
        PROFILE_SAVE_INTERVAL=50,
        NUM_ELEMS=60,
        comm=MPI.COMM_SELF,
        verbose=False,
        export_files=False,
    )
    assert np.allclose(res["time"], t_ref, atol=1e-12)
    assert np.max(np.abs(res["signal"] - s_ref)) < 1e-2
    assert len(res["profiles"]) >= 2
