"""Tests for semi-analytical Brownstein-Tarr and conventional NMR models."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

from Conv_NMR import NMR_Conventional
from Functions_NMR import SV_ratio_analytical, T2star_conventional, mag_sat
from SemiA_Sphere_NMR import NMR_SemiA_sphere, calculate_spatial_profile
from SemiA_Sphere_NMR_dimensionless import (
    NMR_SemiA_sphere_dimless,
    calculate_spatial_profile_dimless,
)


_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")


@pytest.mark.parametrize(
    "radius,rho",
    [
        (2.25e-6, 1.0e-6),   # Fast diffusion
        (25.0e-6, 35.0e-6),  # Intermediate diffusion
        (500.0e-6, 60.0e-6), # Slow diffusion
    ],
)
def test_dim_and_dimless_semianalytic_match(radius, rho):
    D = 2.3e-9
    T2B = 2.0
    t_f = 1.0
    dt = 0.01

    t_dim, m_dim = NMR_SemiA_sphere(
        radius=radius,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        t_0=0.0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        normalize=True,
        return_data="time-mag",
    )
    tau, s_dimless, _, _, intensities, _ = NMR_SemiA_sphere_dimless(
        radius=radius,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        tau_array=t_dim / T2B,
        return_data="all",
    )

    assert np.allclose(tau * T2B, t_dim)
    assert 0.0 < np.sum(intensities) <= 1.0
    assert np.isclose(np.sum(intensities), 1.0, atol=1e-6)
    assert np.isclose(s_dimless[0], np.sum(intensities), atol=1e-14)
    assert np.max(np.abs(m_dim - s_dimless)) < 1e-12

    # Non-uniform explicit time grids must match identically
    t_nonunif = np.concatenate(([0.0], np.geomspace(1e-4, 1.0, 30)))
    t_d2, m_d2 = NMR_SemiA_sphere(
        radius=radius,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        t_array=t_nonunif,
        volume_=False,
        normalize=True,
        return_data="time-mag",
    )
    tau2, s_dl2 = NMR_SemiA_sphere_dimless(
        radius=radius,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        tau_array=t_nonunif / T2B,
        return_data="time-mag",
    )
    assert np.allclose(t_d2, t_nonunif)
    assert np.allclose(tau2 * T2B, t_nonunif)
    assert np.max(np.abs(m_d2 - s_dl2)) < 1e-12


def test_fast_and_slow_asymptotic_limits():
    D = 1.0
    T2B = 10.0

    # Fast diffusion limit: eps_1^2 / kappa -> S*R/V = 3 for a sphere
    _, _, eps_fast, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=1.0, T2B=T2B, diffusion=D, rho=1e-4, n_terms=50, t_0=0.0, t_f=1.0, dt=0.1
    )
    assert np.isclose(eps_fast[0] ** 2 / 1e-4, 3.0, rtol=1e-4)

    # Extreme fast diffusion: cancellation-free roots and intensities
    for kappa_tiny in (1e-12, 1e-16):
        _, _, eps_dl, _, I_dl, _ = NMR_SemiA_sphere_dimless(
            phi_R=1.0, kappa=kappa_tiny, n_terms=20, t_0=0.0, t_f=1.0, dt=0.1
        )
        _, _, eps_dim, _, A_dim, _ = NMR_SemiA_sphere(
            radius=1.0, T2B=1.0, diffusion=1.0, rho=kappa_tiny, n_terms=20, normalize=True
        )
        assert np.isclose(eps_dl[0], np.sqrt(3.0 * kappa_tiny), rtol=1e-10)
        assert np.isclose(I_dl[0], 1.0, atol=1e-12)
        assert np.allclose(eps_dim, eps_dl, rtol=1e-14, atol=0.0)
        assert np.isclose(A_dim[0], 1.0, atol=1e-12)

    # Exact closed-form case kappa = 1: eps_i = (i - 0.5) * pi, I_i = 6 / eps_i^4
    n_k1 = 30
    _, _, eps_k1, _, I_k1, _ = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=1.0, n_terms=n_k1, t_0=0.0, t_f=1.0, dt=0.1
    )
    expected_eps_k1 = (np.arange(1, n_k1 + 1, dtype=float) - 0.5) * np.pi
    expected_I_k1 = 6.0 / (expected_eps_k1**4)
    assert np.allclose(eps_k1, expected_eps_k1, rtol=1e-14, atol=0.0)
    assert np.allclose(I_k1, expected_I_k1, rtol=1e-14, atol=0.0)

    # Continuity around kappa = 1 (including float64 atan saturation region)
    for k_near in (1.0 - 1e-12, 1.0 + 1e-12):
        _, _, eps_near, _, I_near, _ = NMR_SemiA_sphere_dimless(
            phi_R=1.0, kappa=k_near, n_terms=20, t_0=0.0, t_f=1.0, dt=0.1
        )
        assert np.allclose(eps_near, expected_eps_k1[:20], rtol=1e-11)
        assert np.allclose(I_near, expected_I_k1[:20], rtol=1e-11)

    # Slow diffusion limit: fundamental mode intensity I_1 -> 6 / pi^2 ~ 0.60793
    _, _, _, _, I_slow, _ = NMR_SemiA_sphere_dimless(
        radius=1.0, T2B=T2B, diffusion=D, rho=1e5, n_terms=300, t_0=0.0, t_f=1.0, dt=0.1
    )
    assert np.isclose(I_slow[0], 6.0 / (np.pi**2), rtol=1e-4)

    # Extreme slow diffusion (previously broke pole-offset bracketing)
    n_ext = 50
    _, _, eps_ext, _, I_ext, _ = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=1e14, n_terms=n_ext, t_0=0.0, t_f=1.0, dt=0.1
    )
    idx = np.arange(1, n_ext + 1, dtype=float)
    assert np.all((eps_ext > (idx - 1.0) * np.pi) & (eps_ext <= idx * np.pi))
    assert np.isclose(I_ext[0], 6.0 / (np.pi**2), rtol=1e-10)


def test_unbiased_slow_diffusion_truncation_and_renormalization():
    tau_tail = np.array([0.005, 0.05, 0.2, 0.5])
    _, s_ref, _, _, _, _ = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=100.0, n_terms=1000, tau_array=tau_tail, return_data="all"
    )
    _, s_50, _, _, I_50, _ = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=100.0, n_terms=50, tau_array=tau_tail, return_data="all"
    )
    assert np.sum(I_50) < 1.0
    assert np.max(np.abs(s_50 - s_ref)) < 1e-12

    tau_with_zero = np.concatenate(([0.0], tau_tail))
    _, s_ren, _, _, I_ren, _ = NMR_SemiA_sphere_dimless(
        phi_R=1.0,
        kappa=100.0,
        n_terms=50,
        tau_array=tau_with_zero,
        renormalize_intensities=True,
        return_data="all",
    )
    assert np.isclose(np.sum(I_ren), 1.0, atol=1e-14)
    assert np.isclose(s_ren[0], 1.0, atol=1e-14)
    # Renormalizing truncated modes redistributes missing fast mass into slow modes
    assert np.all(s_ren[1:] > s_ref)


def test_nonzero_t0_and_echo_tau_array():
    T2B = 2.0
    R = 50e-6
    rho = 20e-6
    D = 2.3e-9

    t_dim, m_dim = NMR_SemiA_sphere(
        radius=R,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        t_0=0.4,
        t_f=1.4,
        dt=0.05,
        volume_=False,
        normalize=True,
        return_data="time-mag",
    )
    tau_dl, s_dl = NMR_SemiA_sphere_dimless(
        radius=R,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        t_0=0.2,
        t_f=0.7,
        dt=0.025,
        return_data="time-mag",
    )
    assert np.allclose(t_dim, tau_dl * T2B, atol=1e-14)
    assert np.max(np.abs(m_dim - s_dl)) < 1e-12

    # Default t_0=0.0 with tau_array starting at >0 evaluates from origin 0.0
    _, s_sub = NMR_SemiA_sphere_dimless(
        radius=R,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        tau_array=np.array([0.1, 0.2, 0.5]),
        return_data="time-mag",
    )
    _, s_full = NMR_SemiA_sphere_dimless(
        radius=R,
        T2B=T2B,
        diffusion=D,
        rho=rho,
        n_terms=200,
        tau_array=np.array([0.0, 0.1, 0.2, 0.5]),
        return_data="time-mag",
    )
    assert np.allclose(s_sub, s_full[1:], atol=1e-14)


def test_dimless_direct_phiR_alpha_and_kappa_inputs():
    R = 50e-6
    rho = 20e-6
    D = 2.3e-9
    T2B = 2.0
    phi_R = R / np.sqrt(D * T2B)
    alpha = rho * np.sqrt(T2B / D)
    kappa = R * rho / D
    tau_grid = np.linspace(0.0, 0.5, 25)

    _, s_phys, eps_phys, tm_phys, I_phys, _ = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=rho, n_terms=100, tau_array=tau_grid
    )
    _, s_alpha, eps_alpha, tm_alpha, I_alpha, _ = NMR_SemiA_sphere_dimless(
        phi_R=phi_R, alpha=alpha, n_terms=100, tau_array=tau_grid
    )
    _, s_kappa, eps_kappa, tm_kappa, I_kappa, _ = NMR_SemiA_sphere_dimless(
        phi_R=phi_R, kappa=kappa, n_terms=100, tau_array=tau_grid
    )

    assert np.allclose(s_alpha, s_phys, atol=1e-14)
    assert np.allclose(s_kappa, s_phys, atol=1e-14)
    assert np.allclose(eps_alpha, eps_phys, atol=1e-14)
    assert np.allclose(eps_kappa, eps_phys, atol=1e-14)
    assert np.allclose(tm_alpha, tm_phys, atol=1e-14)
    assert np.allclose(tm_kappa, tm_phys, atol=1e-14)
    assert np.allclose(I_alpha, I_phys, atol=1e-14)
    assert np.allclose(I_kappa, I_phys, atol=1e-14)

    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(phi_R=phi_R, alpha=alpha, kappa=kappa)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(phi_R=phi_R)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(alpha=alpha)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(kappa=kappa)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(phi_R=-1.0, kappa=kappa)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(phi_R=phi_R, alpha=-0.1)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(phi_R=phi_R, kappa=-0.1)


def test_spatial_profiles_dim_and_dimless():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Pure bulk relaxation (rho = 0) with finite T2B
        T2B = 2.0
        R = 50e-6
        D = 2.3e-9
        t_vis = [0.0, 0.5, 1.0]
        _, _, eps0, Tn0, _, _ = NMR_SemiA_sphere(
            radius=R, T2B=T2B, diffusion=D, rho=0.0, n_terms=10, t_0=0.0, t_f=1.0, dt=0.1
        )
        m0_water = mag_sat(0.05, 303.15, "water")
        r_grid0, prof0 = calculate_spatial_profile(
            eps0, Tn0, R, t0=0.0, n_points_r=40, t_vis_list=t_vis, B_0=0.05, Temp=303.15, fluid="water"
        )
        assert r_grid0.shape == (40,)
        for t_v in t_vis:
            expected = m0_water * np.exp(-t_v / T2B)
            assert np.allclose(prof0[t_v], expected, rtol=1e-13, atol=0.0)

        # Pure bulk relaxation (rho = 0) with T2B = None (infinite bulk time)
        _, _, eps_inf, Tn_inf, _, _ = NMR_SemiA_sphere(
            radius=R, T2B=None, diffusion=D, rho=0.0, n_terms=10, t_0=0.0, t_f=1.0, dt=0.1
        )
        _, prof_inf = calculate_spatial_profile(
            eps_inf, Tn_inf, R, t0=0.0, n_points_r=20, t_vis_list=t_vis, normalize=True
        )
        for t_v in t_vis:
            assert np.allclose(prof_inf[t_v], 1.0, atol=1e-14)

        # Intermediate/slow diffusion: dimensional normalized profile matches dimensionless
        rho = 60e-6
        R_slow = 200e-6
        phi_R = R_slow / np.sqrt(D * T2B)
        t_vis_s = [0.05, 0.2, 0.5]
        tau_vis_s = [tv / T2B for tv in t_vis_s]

        _, _, eps_d, Tn_d, _, _ = NMR_SemiA_sphere(
            radius=R_slow, T2B=T2B, diffusion=D, rho=rho, n_terms=200, t_0=0.0, t_f=0.5, dt=0.05
        )
        tau_s, s_vals, eps_dl, tm_dl, _, _ = NMR_SemiA_sphere_dimless(
            radius=R_slow, T2B=T2B, diffusion=D, rho=rho, n_terms=200, tau_array=tau_vis_s
        )
        r_g, prof_d = calculate_spatial_profile(
            eps_d, Tn_d, R_slow, t0=0.0, n_points_r=401, t_vis_list=t_vis_s, normalize=True
        )
        phi_g, prof_dl = calculate_spatial_profile_dimless(
            eps_dl, tm_dl, phi_R, n_points_phi=401, tau_vis_list=tau_vis_s, tau_0=0.0
        )
        assert np.allclose(r_g / np.sqrt(D * T2B), phi_g, atol=1e-14)
        for idx, (tv, tauv) in enumerate(zip(t_vis_s, tau_vis_s)):
            assert np.allclose(prof_d[tv], prof_dl[tauv], atol=1e-13)
            vol_avg = (3.0 / phi_R**3) * _TRAPZ(prof_dl[tauv] * phi_g**2, phi_g)
            assert np.isclose(vol_avg, s_vals[idx], atol=1e-4)

        # Tiny kappa = 1e-10: spatial profile near t = t0 is finite and ~1.0 everywhere
        _, _, eps_tiny, tm_tiny, _, _ = NMR_SemiA_sphere_dimless(
            phi_R=1.0, kappa=1e-10, n_terms=20, tau_array=[0.0, 1e-6]
        )
        _, prof_tiny = calculate_spatial_profile_dimless(
            eps_tiny, tm_tiny, phi_R=1.0, n_points_phi=50, tau_vis_list=[0.0, 1e-6]
        )
        assert np.all(np.isfinite(prof_tiny[0.0]))
        assert np.allclose(prof_tiny[0.0], 1.0, atol=1e-9)
        assert np.allclose(prof_tiny[1e-6], np.exp(-1e-6), atol=1e-9)

        # Reject times earlier than t0 / tau_0
        with pytest.raises(ValueError):
            calculate_spatial_profile(eps0, Tn0, R, t0=0.5, n_points_r=10, t_vis_list=[0.4])
        with pytest.raises(ValueError):
            calculate_spatial_profile_dimless(eps_tiny, tm_tiny, phi_R=1.0, n_points_phi=10, tau_vis_list=[0.1], tau_0=0.2)


def test_input_validation_and_package_import():
    for bad_n in (0, -5, 10.5, True):
        with pytest.raises(ValueError):
            NMR_SemiA_sphere(n_terms=bad_n)
        with pytest.raises(ValueError):
            NMR_SemiA_sphere_dimless(n_terms=bad_n)

    for bad_dt in (0.0, -0.01):
        with pytest.raises(ValueError):
            NMR_SemiA_sphere(dt=bad_dt)
        with pytest.raises(ValueError):
            NMR_SemiA_sphere_dimless(dt=bad_dt)

    with pytest.raises(ValueError):
        NMR_SemiA_sphere(t_0=1.0, t_f=1.0)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere(t_0=2.0, t_f=1.0)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(t_0=1.0, t_f=1.0)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(t_0=2.0, t_f=1.0)

    with pytest.raises(ValueError):
        NMR_SemiA_sphere(return_data="invalid")
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(return_data="invalid")

    for bad_arr in ([], np.zeros((2, 2)), [-0.1, 0.1], [0.0, np.nan]):
        with pytest.raises(ValueError):
            NMR_SemiA_sphere_dimless(tau_array=bad_arr)
        with pytest.raises(ValueError):
            NMR_SemiA_sphere(t_array=bad_arr)

    with pytest.raises(AssertionError):
        NMR_SemiA_sphere(fluid="invalid_fluid")

    # Package import resolves mag_sat cleanly
    import importlib
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    pkg_sa = importlib.import_module("Codes.SemiA_Sphere_NMR")
    assert pkg_sa.mag_sat is not None

    # Neither semi-analytical module imports mpmath
    codes_dir = str(Path(repo_root) / "Codes")
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {codes_dir!r}); "
                "import SemiA_Sphere_NMR, SemiA_Sphere_NMR_dimensionless; "
                "assert 'mpmath' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr


def test_zero_surface_relaxivity_pure_bulk_decay():
    T2B = 2.0
    t_f = 1.0
    dt = 0.05

    t_dim, m_dim, eps_dim, _, An_dim, _ = NMR_SemiA_sphere(
        radius=50e-6,
        T2B=T2B,
        diffusion=2.3e-9,
        rho=0.0,
        n_terms=20,
        t_0=0.0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        normalize=True,
        return_data="all",
    )
    expected = np.exp(-t_dim / T2B)
    assert np.allclose(eps_dim, [0.0])
    assert np.allclose(An_dim, [1.0])
    assert np.allclose(m_dim, expected, atol=1e-12)

    tau, s_dimless, eps_dl, _, I_dl, _ = NMR_SemiA_sphere_dimless(
        radius=50e-6,
        T2B=T2B,
        diffusion=2.3e-9,
        rho=0.0,
        n_terms=20,
        tau_array=t_dim / T2B,
        return_data="all",
    )
    assert np.allclose(eps_dl, [0.0])
    assert np.allclose(I_dl, [1.0])
    assert np.allclose(s_dimless, np.exp(-tau), atol=1e-12)

    with pytest.raises(ValueError):
        NMR_SemiA_sphere(rho=-1.0)
    with pytest.raises(ValueError):
        NMR_SemiA_sphere_dimless(rho=-1.0)


def test_conventional_model_and_time_integral():
    radius = 10e-6
    T2B = 2.0
    rho = 5e-6
    B_0 = 0.05
    Temp = 303.15
    t_0 = 0.0
    t_f = 1.5
    dt = 0.01

    t_arr, mag, mag_integral = NMR_Conventional(
        radius=radius,
        aspect_ratio=1,
        T2B=T2B,
        rho=rho,
        B_0=B_0,
        Temp=Temp,
        fluid="water",
        t_0=t_0,
        t_f=t_f,
        dt=dt,
        volume_=False,
        return_data="all",
    )

    _, _, sv = SV_ratio_analytical(radius, 1)
    t2s = T2star_conventional(T2B, rho, sv)
    amp = mag_sat(B_0, Temp, "water")
    expected_signal = amp * np.exp(-t_arr / t2s)
    expected_integral = amp * t2s * (np.exp(-t_0 / t2s) - np.exp(-t_f / t2s))

    assert np.allclose(mag, expected_signal, rtol=1e-12)
    assert np.isclose(mag_integral, expected_integral, rtol=1e-10)


def test_adaptive_tol_accuracy_across_regimes():
    D = 2.3e-9
    T2B = 2.0
    dt = 0.01
    t_grid = np.linspace(0.0, 1.0, 101)
    tau_grid = t_grid / T2B

    physical_cases = [
        ("fast", 2.25e-6, 1.0e-6),
        ("intermediate", 25.0e-6, 35.0e-6),
        ("slow", 500.0e-6, 60.0e-6),
    ]
    dimless_cases = [
        ("strong_slow", 1.0, 100.0),
        ("extreme_slow", 10.0, 1000.0),
    ]

    for tol in (1e-8, 1e-12):
        for label, radius, rho in physical_cases:
            _, s_ref = NMR_SemiA_sphere_dimless(
                radius=radius,
                T2B=T2B,
                diffusion=D,
                rho=rho,
                n_terms=2000,
                tau_array=tau_grid,
                return_data="time-mag",
            )
            s_ref[0] = 1.0

            _, m_ad, eps_d, _, _, _ = NMR_SemiA_sphere(
                radius=radius,
                T2B=T2B,
                diffusion=D,
                rho=rho,
                t_0=0.0,
                t_f=1.0,
                dt=dt,
                volume_=False,
                normalize=True,
                tol=tol,
                return_data="all",
            )
            _, s_ad, eps_dl, _, _, _ = NMR_SemiA_sphere_dimless(
                radius=radius,
                T2B=T2B,
                diffusion=D,
                rho=rho,
                tau_array=tau_grid,
                tol=tol,
                return_data="all",
            )

            assert m_ad[0] == 1.0
            assert s_ad[0] == 1.0
            assert np.max(np.abs(s_ad - s_ref)) <= tol
            assert np.max(np.abs(m_ad - s_ref)) <= tol
            assert np.max(np.abs(m_ad - s_ad)) < 1e-12
            assert len(eps_d) == len(eps_dl)

            if label == "fast" and tol == 1e-12:
                assert len(eps_dl) <= 5
            if label == "slow" and tol == 1e-12:
                assert len(eps_dl) > 50

        for _, phi_R, kappa in dimless_cases:
            _, s_ref = NMR_SemiA_sphere_dimless(
                phi_R=phi_R,
                kappa=kappa,
                n_terms=2000,
                tau_array=tau_grid,
                return_data="time-mag",
            )
            s_ref[0] = 1.0

            _, s_ad, _, _, _, _ = NMR_SemiA_sphere_dimless(
                phi_R=phi_R,
                kappa=kappa,
                tau_array=tau_grid,
                tol=tol,
                return_data="all",
            )
            assert s_ad[0] == 1.0
            assert np.max(np.abs(s_ad - s_ref)) <= tol


def test_adaptive_n_terms_none_and_edge_cases():
    D = 2.3e-9
    T2B = 2.0
    R = 50.0e-6
    rho = 20.0e-6

    # n_terms=None uses default tol=1e-12 and matches explicit tol=1e-12
    _, m_none, eps_none, _, _, _ = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=rho, n_terms=None, normalize=True, return_data="all"
    )
    _, m_exp, eps_exp, _, _, _ = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=rho, tol=1e-12, normalize=True, return_data="all"
    )
    assert np.array_equal(eps_none, eps_exp)
    assert np.array_equal(m_none, m_exp)

    _, s_none, eps_dl_none, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=rho, n_terms=None, return_data="all"
    )
    _, s_exp, eps_dl_exp, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=rho, tol=1e-12, return_data="all"
    )
    assert np.array_equal(eps_dl_none, eps_dl_exp)
    assert np.array_equal(s_none, s_exp)

    # Pure bulk relaxation (rho = 0) with adaptive tol
    t_b, m_b, eps_b, _, _, _ = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=0.0, tol=1e-12, normalize=True, return_data="all"
    )
    tau_b, s_b, eps_dl_b, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=0.0, tol=1e-12, return_data="all"
    )
    assert np.array_equal(eps_b, [0.0])
    assert np.array_equal(eps_dl_b, [0.0])
    assert np.allclose(m_b, np.exp(-t_b / T2B), atol=1e-14)
    assert np.allclose(s_b, np.exp(-tau_b), atol=1e-14)

    # Exact kappa = 1.0 case converges accurately in adaptive mode
    tau_k1 = np.linspace(0.0, 0.5, 51)
    _, s_k1_ref = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=1.0, n_terms=1000, tau_array=tau_k1, return_data="time-mag"
    )
    s_k1_ref[0] = 1.0
    _, s_k1_ad = NMR_SemiA_sphere_dimless(
        phi_R=1.0, kappa=1.0, tau_array=tau_k1, tol=1e-12, return_data="time-mag"
    )
    assert np.max(np.abs(s_k1_ad - s_k1_ref)) <= 1e-12

    # All-zero elapsed time grid returns exact initial value with 1 mode
    _, m_zero_norm, eps_z1, _, _, _ = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=rho, t_array=[0.0], volume_=False, normalize=True, tol=1e-12
    )
    _, m_zero_abs, eps_z2, _, _, _ = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=rho, t_array=[0.0], volume_=True, normalize=False, tol=1e-12
    )
    _, s_zero, eps_z3, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=rho, tau_array=[0.0], tol=1e-12
    )
    V = (4.0 / 3.0) * np.pi * R**3
    M0 = mag_sat(0.05, 303.15, "water")
    assert len(eps_z1) == 1 and len(eps_z2) == 1 and len(eps_z3) == 1
    assert np.array_equal(m_zero_norm, [1.0])
    assert np.allclose(m_zero_abs, [V * M0], rtol=1e-14, atol=0.0)
    assert np.array_equal(s_zero, [1.0])

    # Nonzero t_0 / tau_0 with adaptive tol
    t_sh, m_sh = NMR_SemiA_sphere(
        radius=R, T2B=T2B, diffusion=D, rho=rho, t_0=0.4, t_f=1.4, dt=0.05, normalize=True, tol=1e-12, return_data="time-mag"
    )
    tau_sh, s_sh = NMR_SemiA_sphere_dimless(
        radius=R, T2B=T2B, diffusion=D, rho=rho, t_0=0.2, t_f=0.7, dt=0.025, tol=1e-12, return_data="time-mag"
    )
    assert m_sh[0] == 1.0
    assert s_sh[0] == 1.0
    assert np.allclose(t_sh, tau_sh * T2B, atol=1e-14)
    assert np.max(np.abs(m_sh - s_sh)) < 1e-12


def test_adaptive_max_terms_warning_and_validation():
    D = 1.0
    T2B = 1.0
    R = 10.0
    rho = 100.0  # phi_R = 10.0, kappa = 1000.0

    with pytest.warns(RuntimeWarning):
        _, _, eps_dl, _, _, _ = NMR_SemiA_sphere_dimless(
            phi_R=10.0, kappa=1000.0, tau_array=[0.0, 0.005], tol=1e-12, max_terms=5
        )
    assert len(eps_dl) == 5

    with pytest.warns(RuntimeWarning):
        _, _, eps_d, _, _, _ = NMR_SemiA_sphere(
            radius=R, T2B=T2B, diffusion=D, rho=rho, t_array=[0.0, 0.005], tol=1e-12, max_terms=5
        )
    assert len(eps_d) == 5

    for bad_tol in (0.0, -1e-6, np.nan, np.inf):
        with pytest.raises(ValueError):
            NMR_SemiA_sphere(tol=bad_tol)
        with pytest.raises(ValueError):
            NMR_SemiA_sphere_dimless(tol=bad_tol)

    for bad_max in (0, -10, 5.5, True):
        with pytest.raises(ValueError):
            NMR_SemiA_sphere(tol=1e-8, max_terms=bad_max)
        with pytest.raises(ValueError):
            NMR_SemiA_sphere_dimless(tol=1e-8, max_terms=bad_max)
