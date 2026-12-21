"""Tests for Functions_NMR utilities, ILT inversion, and pytwalk NumPy 2.x support."""

import numpy as np
import pytest

from Functions_NMR import (
    BrownsteinTarr_number,
    SV_ratio_analytical,
    T2star_conventional,
    compute_error_metrics,
    mag_sat,
)
from ILT import ilt, ldp
from pytwalk import pytwalk


def test_mag_sat_uses_hbar_and_handles_one_tesla():
    # At B0 = 1 T, T = 300 K for water, Curie's law gives ~3.25e-3 A/m (not 1.0!)
    m_1t = mag_sat(1.0, 300.0, "water")
    assert 3.0e-3 < m_1t < 3.5e-3

    # Linear scaling in B0
    m_2t = mag_sat(2.0, 300.0, "water")
    assert np.isclose(m_2t, 2.0 * m_1t, rtol=1e-12)

    # Sentinel None still returns 1.0
    assert mag_sat(None, 300.0, "water") == 1.0
    assert mag_sat(0.05, 300.0, None) == 1.0


def test_geometry_bt_and_error_metrics():
    R = 10e-6
    S, V, sv = SV_ratio_analytical(R, 1)
    assert np.isclose(S, 4.0 * np.pi * R**2)
    assert np.isclose(V, (4.0 / 3.0) * np.pi * R**3)
    assert np.isclose(sv, 3.0 / R)

    assert np.isclose(T2star_conventional(2.0, 0.0, sv), 2.0)
    assert np.isclose(T2star_conventional(0.0, 10e-6, sv), 1.0 / (10e-6 * sv))

    _, reg_fast = BrownsteinTarr_number(1e-6, 1e-6, 2.3e-9, text=False)
    _, reg_mid = BrownsteinTarr_number(100e-6, 40e-6, 2.3e-9, text=False)
    _, reg_slow = BrownsteinTarr_number(1e-3, 40e-6, 2.3e-9, text=False)
    assert reg_fast == "Fast diffusion"
    assert reg_mid == "Intermediate diffusion"
    assert reg_slow == "Slow diffusion"

    t = np.array([0.0, 0.1, 0.3, 0.7, 1.5])
    y = np.exp(-2.0 * t)
    metrics_zero = compute_error_metrics(y, y, t=t)
    assert metrics_zero["MAE"] == 0.0
    assert metrics_zero["RMSE"] == 0.0
    assert metrics_zero["Linf_norm"] == 0.0
    assert np.isclose(metrics_zero["R2"], 1.0)

    metrics_unif = compute_error_metrics(y, y + 0.01)
    assert np.isclose(metrics_unif["MAE"], 0.01)
    assert np.isclose(metrics_unif["Linf_norm"], 0.01)


def test_ilt_recovers_peak_and_validates_inputs():
    t = np.linspace(0.0, 2.0, 150)
    rate_true = 3.0
    signal = np.exp(-rate_true * t)

    z, f, _, _, fit = ilt(t, signal, bound=(0.1, 30.0), Nz=40, alpha=1e-2)
    peak_rate = z[np.argmax(f)]
    assert 0.5 * rate_true < peak_rate < 2.0 * rate_true
    assert np.sqrt(np.mean((fit - signal) ** 2)) < 0.05

    with pytest.raises(ValueError):
        ilt(t[:-1], signal, bound=(0.1, 30.0), Nz=20, alpha=1e-2)
    with pytest.raises(ValueError):
        ilt(t[:10], signal[:10], bound=(0.1, 30.0), Nz=20, alpha=1e-2)
    with pytest.raises(ValueError):
        ldp(np.eye(2), np.array([1.0]))
    with pytest.raises(ValueError):
        # G*x >= h is incompatible with 0*x >= 1
        ldp(np.zeros((1, 2)), np.array([1.0]))


def test_pytwalk_numpy2_and_iat():
    np.random.seed(42)

    def energy(x):
        return 0.5 * float(np.sum(x**2))

    def supp(x):
        return bool(np.all(np.isfinite(x)) and np.all(np.abs(x) < 20.0))

    tw = pytwalk(n=2, U=energy, Supp=supp)
    tw.Run(T=200, x0=np.array([0.5, -0.5]), xp0=np.array([-0.5, 0.5]))
    assert tw.Output.shape[1] == 3

    iat_vals = tw.IAT(start=50, end=200)
    assert iat_vals is not None
    assert np.all(np.asarray(iat_vals) > 0.0)
