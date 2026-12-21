"""Tests for semi-analytical Brownstein-Tarr and conventional NMR models."""

import numpy as np
import pytest

from Conv_NMR import NMR_Conventional
from Functions_NMR import SV_ratio_analytical, T2star_conventional, mag_sat
from SemiA_Sphere_NMR import NMR_SemiA_sphere
from SemiA_Sphere_NMR_dimensionless import NMR_SemiA_sphere_dimless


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
    assert np.isclose(np.sum(intensities), 1.0, atol=1e-12)
    assert np.isclose(s_dimless[0], 1.0, atol=1e-12)
    assert np.max(np.abs(m_dim - s_dimless)) < 1e-6


def test_fast_and_slow_asymptotic_limits():
    D = 1.0
    T2B = 10.0

    # Fast diffusion limit: eps_1^2 / kappa -> S*R/V = 3 for a sphere
    _, _, eps_fast, _, _, _ = NMR_SemiA_sphere_dimless(
        radius=1.0, T2B=T2B, diffusion=D, rho=1e-4, n_terms=50, t_0=0.0, t_f=1.0, dt=0.1
    )
    assert np.isclose(eps_fast[0] ** 2 / 1e-4, 3.0, rtol=1e-4)

    # Slow diffusion limit: fundamental mode intensity I_1 -> 6 / pi^2 ~ 0.60793
    _, _, _, _, I_slow, _ = NMR_SemiA_sphere_dimless(
        radius=1.0, T2B=T2B, diffusion=D, rho=1e5, n_terms=300, t_0=0.0, t_f=1.0, dt=0.1
    )
    assert np.isclose(I_slow[0], 6.0 / (np.pi**2), rtol=5e-3)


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
