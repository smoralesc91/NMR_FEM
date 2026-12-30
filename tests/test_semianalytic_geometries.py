"""Tests for dimensional Brownstein-Tarr semi-analytical solvers across geometries."""

import importlib
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.special import jn_zeros

from Functions_NMR import mag_sat
from SemiA_Cube_NMR import (
    NMR_SemiA_cube,
    calculate_spatial_profile as cube_spatial_profile,
    cj_cube_1d,
)
from SemiA_Cylinder_NMR import (
    NMR_SemiA_cylinder,
    calculate_spatial_profile as cyl_spatial_profile,
)
from SemiA_Plane_NMR import (
    NMR_SemiA_plane,
    calculate_spatial_profile as plane_spatial_profile,
)
from SemiA_Sphere_NMR import NMR_SemiA_sphere


_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")


def test_ogren_2019_reference_values():
    """Validate first 10 eigenvalues and coefficients for kappa=1 against Ögren et al. (2019)."""
    ref_eps2_sphere = np.array(
        [2.4674, 22.207, 61.685, 120.90, 199.86, 298.56, 416.99, 555.17, 713.08, 890.73]
    )
    ref_In_sphere = np.array(
        [0.98553, 0.012167, 1.5769e-3, 4.1047e-4, 1.5021e-4, 6.7313e-5, 3.4506e-5, 1.9467e-5, 1.1800e-5, 7.5624e-6]
    )
    ref_eps2_cube = np.array(
        [0.74017, 11.735, 41.439, 90.808, 159.90, 248.73, 357.30, 485.61, 633.65, 801.44]
    )
    ref_cj_cube = np.array(
        [0.49305, 6.2044e-3, 5.5554e-4, 1.1866e-4, 3.8627e-5, 1.6034e-5, 7.7895e-6, 4.2232e-6, 2.4827e-6, 1.5530e-6]
    )

    _, _, eps_s, _, An_s, _ = NMR_SemiA_sphere(
        radius=1.0, T2B=None, diffusion=1.0, rho=1.0, n_terms=10, normalize=True
    )
    _, _, eps_p, _, An_p, _ = NMR_SemiA_plane(
        half_width=1.0, T2B=None, diffusion=1.0, rho=1.0, n_terms=10, normalize=True
    )
    _, _, eps_c, _, An_c, _ = NMR_SemiA_cube(
        half_side=1.0, T2B=None, diffusion=1.0, rho=1.0, n_terms=10, normalize=True
    )

    assert np.allclose(eps_s**2, ref_eps2_sphere, rtol=5e-5)
    assert np.allclose(An_s, ref_In_sphere, rtol=5e-5)

    assert np.allclose(eps_p**2, ref_eps2_cube, rtol=5e-5)
    assert np.allclose(0.5 * An_p, ref_cj_cube, rtol=5e-5)

    assert np.allclose(eps_c, eps_p, rtol=1e-14, atol=0.0)
    assert np.allclose(An_c, An_p, rtol=1e-14, atol=0.0)
    assert np.allclose(0.5 * An_c, ref_cj_cube, rtol=5e-5)
    assert np.allclose(cj_cube_1d(eps_c), ref_cj_cube, rtol=5e-5)
    assert np.allclose(cj_cube_1d(eps_c, kappa=1.0), ref_cj_cube, rtol=5e-5)
    assert np.allclose(cj_cube_1d([0.0]), [0.5], atol=1e-15)


def test_asymptotic_limits_all_geometries():
    # Fast diffusion limit: eps_1^2 / kappa -> S*R/V and A_1 -> 1
    for kappa in (1e-4, 1e-12, 1e-16):
        rtol_sr = 1e-3 if kappa == 1e-4 else 1e-10
        _, _, eps_s, _, An_s, _ = NMR_SemiA_sphere(
            radius=1.0, T2B=10.0, diffusion=1.0, rho=kappa, n_terms=10, normalize=True
        )
        _, _, eps_p, _, An_p, _ = NMR_SemiA_plane(
            half_width=1.0, T2B=10.0, diffusion=1.0, rho=kappa, n_terms=10, normalize=True
        )
        _, _, eps_c, _, An_c, _ = NMR_SemiA_cube(
            half_side=1.0, T2B=10.0, diffusion=1.0, rho=kappa, n_terms=10, normalize=True
        )
        _, _, eps_cy, _, An_cy, _ = NMR_SemiA_cylinder(
            radius=1.0, T2B=10.0, diffusion=1.0, rho=kappa, n_terms=10, normalize=True
        )

        assert np.isclose(eps_s[0] ** 2 / kappa, 3.0, rtol=rtol_sr)
        assert np.isclose(eps_cy[0] ** 2 / kappa, 2.0, rtol=rtol_sr)
        assert np.isclose(eps_p[0] ** 2 / kappa, 1.0, rtol=rtol_sr)
        assert np.isclose(eps_c[0] ** 2 / kappa, 1.0, rtol=rtol_sr)

        assert np.isclose(An_s[0], 1.0, atol=1e-12)
        assert np.isclose(An_cy[0], 1.0, atol=1e-12)
        assert np.isclose(An_p[0], 1.0, atol=1e-12)
        assert np.isclose(An_c[0], 1.0, atol=1e-12)

        if kappa == 1e-16:
            assert np.all(eps_p >= np.arange(10) * np.pi)
            assert np.all(eps_p <= (np.arange(10) + 0.5) * np.pi)

    # Fast-diffusion full decay matches mono-exponential exp(-t * (1/T2B + rho*S/V))
    R, D, T2B, rho = 10e-6, 2.3e-9, 2.0, 1e-7
    t_grid = np.linspace(0.0, 2.0, 50)
    _, m_p = NMR_SemiA_plane(R, T2B, D, rho, n_terms=20, t_array=t_grid, normalize=True, return_data="time-mag")
    _, m_cy = NMR_SemiA_cylinder(R, T2B, D, rho, n_terms=20, t_array=t_grid, normalize=True, return_data="time-mag")
    _, m_c = NMR_SemiA_cube(R, T2B, D, rho, n_terms=20, t_array=t_grid, normalize=True, return_data="time-mag")
    _, m_s = NMR_SemiA_sphere(R, T2B, D, rho, n_terms=20, t_array=t_grid, normalize=True, return_data="time-mag")
    assert np.max(np.abs(m_p - np.exp(-t_grid * (1.0 / T2B + rho / R)))) < 1e-4
    assert np.max(np.abs(m_cy - np.exp(-t_grid * (1.0 / T2B + 2.0 * rho / R)))) < 1e-4
    assert np.max(np.abs(m_c - np.exp(-t_grid * (1.0 / T2B + 3.0 * rho / R)))) < 1e-4
    assert np.max(np.abs(m_s - np.exp(-t_grid * (1.0 / T2B + 3.0 * rho / R)))) < 1e-4

    # Slow diffusion limit: fundamental intensity I_1
    j01 = jn_zeros(0, 1)[0]
    i1_plane_exact = 8.0 / (np.pi**2)
    i1_cube_exact = i1_plane_exact**3
    i1_cyl_exact = 4.0 / (j01**2)

    for kappa, rtol in ((1e5, 1e-4), (1e14, 1e-10)):
        _, _, eps_p, _, An_p, _ = NMR_SemiA_plane(1.0, None, 1.0, kappa, n_terms=20, normalize=True)
        _, _, eps_c, _, An_c, _ = NMR_SemiA_cube(1.0, None, 1.0, kappa, n_terms=20, normalize=True)
        _, _, eps_cy, _, An_cy, _ = NMR_SemiA_cylinder(1.0, None, 1.0, kappa, n_terms=20, normalize=True)

        assert np.isclose(An_p[0], i1_plane_exact, rtol=rtol)
        assert np.isclose(An_c[0] ** 3, i1_cube_exact, rtol=rtol)
        assert np.isclose(An_cy[0], i1_cyl_exact, rtol=rtol)

        idx = np.arange(20, dtype=float)
        assert np.all((eps_p > idx * np.pi) & (eps_p <= (idx + 0.5) * np.pi))
        assert np.all((eps_c > idx * np.pi) & (eps_c <= (idx + 0.5) * np.pi))
        zj0 = jn_zeros(0, 20)
        lbs = np.concatenate(([0.0], zj0[:-1]))
        assert np.all((eps_cy > lbs) & (eps_cy <= zj0))


def test_cube_exact_3d_factorization_and_volumes():
    R = 30e-6
    D = 2.3e-9
    rho = 25e-6
    T2B = 1.5
    t_0 = 0.2
    t_grid = np.linspace(t_0, 1.2, 41)

    _, m_cube = NMR_SemiA_cube(
        half_side=R, T2B=T2B, diffusion=D, rho=rho, n_terms=100, t_0=t_0, t_array=t_grid, normalize=True, return_data="time-mag"
    )
    _, m_plane_nb = NMR_SemiA_plane(
        half_width=R, T2B=None, diffusion=D, rho=rho, n_terms=100, t_0=t_0, t_array=t_grid, normalize=True, return_data="time-mag"
    )
    expected_cube = np.exp(-(t_grid - t_0) / T2B) * (m_plane_nb**3)
    assert np.allclose(m_cube, expected_cube, rtol=1e-14, atol=1e-14)

    # Volume scaling check at t = t_0 (using rho=0 for exact analytical initial amplitude)
    M0 = mag_sat(0.05, 303.15, "water")
    area = 3.5e-6
    length = 4.2e-3
    _, m_p_vol = NMR_SemiA_plane(
        half_width=R, T2B=T2B, diffusion=D, rho=0.0, area=area, t_array=[0.0], volume_=True, normalize=False, return_data="time-mag"
    )
    _, m_c_vol = NMR_SemiA_cube(
        half_side=R, T2B=T2B, diffusion=D, rho=0.0, t_array=[0.0], volume_=True, normalize=False, return_data="time-mag"
    )
    _, m_cy_vol = NMR_SemiA_cylinder(
        radius=R, T2B=T2B, diffusion=D, rho=0.0, length=length, t_array=[0.0], volume_=True, normalize=False, return_data="time-mag"
    )
    assert np.allclose(m_p_vol, [2.0 * R * area * M0], rtol=1e-14, atol=0.0)
    assert np.allclose(m_c_vol, [8.0 * (R**3) * M0], rtol=1e-14, atol=0.0)
    assert np.allclose(m_cy_vol, [np.pi * (R**2) * length * M0], rtol=1e-14, atol=0.0)


def test_pure_bulk_decay_and_spatial_profiles_rho_zero():
    R, D = 50e-6, 2.3e-9
    t_vis = [0.0, 0.4, 1.0]
    m0 = mag_sat(0.05, 303.15, "water")

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        for T2B in (2.0, None):
            expected_norm = [1.0 if T2B is None else np.exp(-tv / T2B) for tv in t_vis]

            # Plane
            _, m_p, eps_p, Tn_p, An_p, _ = NMR_SemiA_plane(
                R, T2B, D, 0.0, t_array=t_vis, normalize=True, return_data="all"
            )
            assert np.array_equal(eps_p, [0.0]) and np.array_equal(An_p, [1.0])
            assert np.allclose(m_p, expected_norm, atol=1e-14)
            _, prof_p = plane_spatial_profile(eps_p, Tn_p, R, 0.0, 20, t_vis, B_0=0.05, Temp=303.15, fluid="water")
            for tv, en in zip(t_vis, expected_norm):
                assert np.allclose(prof_p[tv], m0 * en, rtol=1e-13, atol=0.0)

            # Cube (all modes)
            _, m_c, eps_c, Tn_c, An_c, _ = NMR_SemiA_cube(
                R, T2B, D, 0.0, t_array=t_vis, normalize=True, return_data="all"
            )
            assert np.array_equal(eps_c, [0.0]) and np.isinf(Tn_c[0]) and np.array_equal(An_c, [1.0])
            assert np.allclose(m_c, expected_norm, atol=1e-14)
            for mode in ("centerline", "diagonal", "1d_factor", "3d"):
                _, prof_c = cube_spatial_profile(
                    eps_c, Tn_c, R, 0.0, 8, t_vis, T2B=T2B, normalize=True, mode=mode
                )
                for tv, en in zip(t_vis, expected_norm):
                    exp_val = 1.0 if mode == "1d_factor" else en
                    assert np.allclose(prof_c[tv], exp_val, atol=1e-14)

            # Cylinder
            _, m_cy, eps_cy, Tn_cy, An_cy, _ = NMR_SemiA_cylinder(
                R, T2B, D, 0.0, t_array=t_vis, normalize=True, return_data="all"
            )
            assert np.array_equal(eps_cy, [0.0]) and np.array_equal(An_cy, [1.0])
            assert np.allclose(m_cy, expected_norm, atol=1e-14)
            _, prof_cy = cyl_spatial_profile(eps_cy, Tn_cy, R, 0.0, 20, t_vis, normalize=True)
            for tv, en in zip(t_vis, expected_norm):
                assert np.allclose(prof_cy[tv], en, atol=1e-14)


def test_spatial_profiles_and_volume_integrals():
    R = 150e-6
    D = 2.3e-9
    rho = 60e-6
    T2B = 2.0
    t_vis = [0.05, 0.2, 0.5]

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Plane: half-domain [0, R] and symmetric [-R, R] integrals
        _, m_p, eps_p, Tn_p, _, _ = NMR_SemiA_plane(
            R, T2B, D, rho, n_terms=200, t_array=t_vis, normalize=True, return_data="all"
        )
        x_half, prof_p_half = plane_spatial_profile(eps_p, Tn_p, R, 0.0, 401, t_vis, normalize=True, symmetric=False)
        x_sym, prof_p_sym = plane_spatial_profile(eps_p, Tn_p, R, 0.0, 801, t_vis, normalize=True, symmetric=True)
        for idx, tv in enumerate(t_vis):
            avg_half = _TRAPZ(prof_p_half[tv], x_half) / R
            avg_sym = _TRAPZ(prof_p_sym[tv], x_sym) / (2.0 * R)
            assert np.isclose(avg_half, m_p[idx], atol=1e-4)
            assert np.isclose(avg_sym, m_p[idx], atol=1e-4)
            assert np.allclose(prof_p_sym[tv], prof_p_sym[tv][::-1], atol=1e-13)

        # Cube: consistency across modes and 3D volume integral over [0, R]^3
        _, m_c, eps_c, Tn_c, _, _ = NMR_SemiA_cube(
            R, T2B, D, rho, n_terms=200, t_array=t_vis, normalize=True, return_data="all"
        )
        xc, prof_cl = cube_spatial_profile(eps_c, Tn_c, R, 0.0, 121, t_vis, T2B=T2B, normalize=True, mode="centerline")
        _, prof_dg = cube_spatial_profile(eps_c, Tn_c, R, 0.0, 121, t_vis, T2B=T2B, normalize=True, mode="diagonal")
        _, prof_1d = cube_spatial_profile(eps_c, Tn_c, R, 0.0, 121, t_vis, T2B=T2B, normalize=True, mode="1d_factor")
        _, prof_3d = cube_spatial_profile(eps_c, Tn_c, R, 0.0, 121, t_vis, T2B=T2B, normalize=True, mode="3d")
        for idx, tv in enumerate(t_vis):
            assert prof_3d[tv].shape == (121, 121, 121)
            assert np.allclose(prof_3d[tv][:, 0, 0], prof_cl[tv], atol=1e-14)
            assert np.allclose(np.array([prof_3d[tv][k, k, k] for k in range(121)]), prof_dg[tv], atol=1e-14)
            assert np.allclose(prof_dg[tv], np.exp(-tv / T2B) * (prof_1d[tv] ** 3), atol=1e-14)
            vol_avg_3d = _TRAPZ(_TRAPZ(_TRAPZ(prof_3d[tv], xc, axis=2), xc, axis=1), xc, axis=0) / (R**3)
            assert np.isclose(vol_avg_3d, m_c[idx], atol=1e-4)

        # Cylinder: radial volume integral (2/R^2) * integral_0^R M(r,t)/M0 * r dr
        _, m_cy, eps_cy, Tn_cy, _, _ = NMR_SemiA_cylinder(
            R, T2B, D, rho, n_terms=200, t_array=t_vis, normalize=True, return_data="all"
        )
        r_g, prof_cy = cyl_spatial_profile(eps_cy, Tn_cy, R, 0.0, 401, t_vis, normalize=True)
        for idx, tv in enumerate(t_vis):
            vol_avg_cy = (2.0 / R**2) * _TRAPZ(prof_cy[tv] * r_g, r_g)
            assert np.isclose(vol_avg_cy, m_cy[idx], atol=1e-4)


def test_adaptive_tol_all_new_geometries():
    D = 2.3e-9
    T2B = 2.0
    t_grid = np.linspace(0.0, 1.0, 101)
    regimes = [
        (2.25e-6, 1.0e-6),   # fast
        (25.0e-6, 35.0e-6),  # intermediate
        (500.0e-6, 60.0e-6), # slow
    ]
    solvers = [
        ("plane", NMR_SemiA_plane),
        ("cube", NMR_SemiA_cube),
        ("cylinder", NMR_SemiA_cylinder),
    ]

    for name, fn in solvers:
        for tol in (1e-8, 1e-12):
            for R, rho in regimes:
                _, m_ref = fn(R, T2B, D, rho, n_terms=1500, t_array=t_grid, normalize=True, return_data="time-mag")
                m_ref[0] = 1.0
                _, m_ad, eps_ad, _, _, _ = fn(
                    R, T2B, D, rho, t_array=t_grid, normalize=True, tol=tol, return_data="all"
                )
                assert m_ad[0] == 1.0
                assert np.max(np.abs(m_ad - m_ref)) <= tol, f"{name} R={R} tol={tol}"
                if R == 2.25e-6 and tol == 1e-12:
                    assert len(eps_ad) <= 5
                if R == 500.0e-6 and tol == 1e-12:
                    assert len(eps_ad) > 50

        # n_terms=None matches explicit tol=1e-12
        _, m_none, eps_none, _, _, _ = fn(50e-6, T2B, D, 20e-6, n_terms=None, normalize=True, return_data="all")
        _, m_exp, eps_exp, _, _, _ = fn(50e-6, T2B, D, 20e-6, tol=1e-12, normalize=True, return_data="all")
        assert np.array_equal(eps_none, eps_exp)
        assert np.array_equal(m_none, m_exp)

        # All-zero elapsed grid returns exact 1.0 with 1 mode
        _, m_z, eps_z, _, _, _ = fn(50e-6, T2B, D, 20e-6, t_array=[0.0], normalize=True, tol=1e-12, return_data="all")
        assert len(eps_z) == 1
        assert np.array_equal(m_z, [1.0])

        # Nonzero t_0 works in adaptive mode
        t_sh, m_sh = fn(50e-6, T2B, D, 20e-6, t_0=0.3, t_f=1.0, dt=0.05, normalize=True, tol=1e-12, return_data="time-mag")
        assert t_sh[0] == 0.3 and m_sh[0] == 1.0

        # Exhausting max_terms emits RuntimeWarning
        with pytest.warns(RuntimeWarning):
            _, _, eps_cap, _, _, _ = fn(10.0, 1.0, 1.0, 100.0, t_array=[0.0, 0.005], tol=1e-12, max_terms=5)
        assert len(eps_cap) == 5


def test_validation_standalone_and_package_imports():
    for fn, geom_kw in (
        (NMR_SemiA_plane, "half_width"),
        (NMR_SemiA_cube, "half_side"),
        (NMR_SemiA_cylinder, "radius"),
    ):
        with pytest.raises(ValueError):
            fn(**{geom_kw: 0.0})
        with pytest.raises(ValueError):
            fn(diffusion=0.0)
        with pytest.raises(ValueError):
            fn(rho=-1.0)
        for bad_n in (0, -2, 3.5, True):
            with pytest.raises(ValueError):
                fn(n_terms=bad_n)
        for bad_tol in (0.0, -1e-6, np.nan, np.inf):
            with pytest.raises(ValueError):
                fn(tol=bad_tol)
        for bad_max in (0, -5, 2.5, True):
            with pytest.raises(ValueError):
                fn(tol=1e-8, max_terms=bad_max)
        with pytest.raises(ValueError):
            fn(dt=0.0)
        with pytest.raises(ValueError):
            fn(t_0=1.0, t_f=1.0)
        for bad_arr in ([], np.zeros((2, 2)), [-0.1, 0.1], [0.0, np.nan]):
            with pytest.raises(ValueError):
                fn(t_array=bad_arr)
        with pytest.raises(ValueError):
            fn(return_data="invalid")
        with pytest.raises(AssertionError):
            fn(fluid="invalid_fluid")

    with pytest.raises(ValueError):
        NMR_SemiA_plane(area=0.0)
    with pytest.raises(ValueError):
        NMR_SemiA_cylinder(length=0.0)
    with pytest.raises(ValueError):
        cube_spatial_profile([1.0], [1.0], 1.0, 0.0, 5, [0.1], mode="bad_mode")

    # Standalone imports (no mpmath, no cross-imports between SemiA_* modules)
    repo_root = Path(__file__).resolve().parent.parent
    codes_dir = str(repo_root / "Codes")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    mod_names = ["SemiA_Plane_NMR", "SemiA_Cube_NMR", "SemiA_Cylinder_NMR"]
    for mod in mod_names:
        others = [m for m in mod_names + ["SemiA_Sphere_NMR", "SemiA_Sphere_NMR_dimensionless"] if m != mod]
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import sys; sys.path.insert(0, {codes_dir!r}); "
                    f"import {mod}; "
                    "assert 'mpmath' not in sys.modules; "
                    f"assert all(m not in sys.modules for m in {others!r})"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{mod}: {check.stderr}"

        pkg_mod = importlib.import_module(f"Codes.{mod}")
        assert pkg_mod.mag_sat is not None
