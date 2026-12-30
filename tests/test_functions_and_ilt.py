"""Tests for Functions_NMR utilities, ILT inversion, and pytwalk NumPy 2.x support."""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import BT_3D_T1_fenics as bt3d_t1
import Functions_NMR as fnmr
from Functions_NMR import (
    BrownsteinTarr_number,
    NMR_Functions,
    SV_ratio_analytical,
    T2star_conventional,
    T2star_fit,
    compute_error_metrics,
    mag_sat,
    maxT2_ilt,
    maxT2_ilt_1peak,
    normalize_results,
    plot_dual_graphs,
    plot_single_graph,
    plot_triple_graphs,
    profile_to_csv,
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


def test_mag_sat_codata_2018_and_validation():
    assert NMR_Functions.__version__ == fnmr.__version__
    assert np.isclose(fnmr.AVOGADRO_NUMBER, bt3d_t1._AVOGADRO, rtol=0.0, atol=0.0)
    assert np.isclose(fnmr.H_BAR, bt3d_t1._H_BAR, rtol=1e-15, atol=0.0)
    assert np.isclose(fnmr.K_BOLTZMANN, bt3d_t1._K_BOLTZMANN, rtol=0.0, atol=0.0)
    assert np.isclose(fnmr.GAMMA, bt3d_t1._GAMMA_H1, rtol=0.0, atol=0.0)

    for fluid in ("water", "oil", "gas"):
        val = mag_sat(0.5, 298.15, fluid)
        props = bt3d_t1._FLUID_PROPERTIES[fluid]
        proton_density = (props["number_hydrogen"] * bt3d_t1._AVOGADRO * props["density"]) / props["mol_weight"]
        expected = (proton_density * 0.5 * bt3d_t1._GAMMA_H1**2 * bt3d_t1._H_BAR**2) / (
            4.0 * bt3d_t1._K_BOLTZMANN * 298.15
        )
        assert isinstance(val, float)
        assert np.isclose(val, expected, rtol=1e-15, atol=0.0)

    assert mag_sat(0.0, 300.0, "water") == 0.0

    with pytest.raises(ValueError):
        mag_sat(1.0, 300.0, "invalid_fluid")
    for bad_temp in (0.0, -10.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            mag_sat(1.0, bad_temp, "water")
    for bad_b0 in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            mag_sat(bad_b0, 300.0, "water")


def test_normalize_results_methods_and_validation():
    vec = np.array([2.0, 4.0, 6.0, 10.0])
    assert np.allclose(normalize_results(vec), [0.0, 0.25, 0.5, 1.0])
    assert np.allclose(normalize_results(vec, method="initial"), [1.0, 2.0, 3.0, 5.0])
    assert np.allclose(normalize_results(-vec, method="max"), [-0.2, -0.4, -0.6, -1.0])

    # Constant vector returns zeros instead of NaN for minmax
    const = np.full(5, 3.5)
    norm_const = normalize_results(const)
    assert np.all(np.isfinite(norm_const))
    assert np.array_equal(norm_const, np.zeros(5))
    assert np.array_equal(normalize_results(np.zeros(4), method="max"), np.zeros(4))

    with pytest.raises(ValueError):
        normalize_results([])
    with pytest.raises(ValueError):
        normalize_results([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        normalize_results([0.0, 1.0, 2.0], method="initial")
    with pytest.raises(ValueError):
        normalize_results(vec, method="unknown")


def test_t2star_fit_scales_and_validation():
    # Tiny Curie-scale amplitude and millisecond T2*
    t_ms = np.linspace(0.0, 0.02, 200)
    y_ms = 3.0e-15 * np.exp(-t_ms / 4.0e-3)
    fit_ms = T2star_fit(t_ms, y_ms)
    assert isinstance(fit_ms, float)
    assert np.isclose(fit_ms, 4.0e-3, rtol=1e-6)

    # Multi-second T2* and shifted time origin t_0 > 0
    t_s = np.linspace(1.5, 8.0, 150)
    y_s = 2.5 * np.exp(-(t_s - t_s[0]) / 2.2)
    assert np.isclose(T2star_fit(t_s, y_s), 2.2, rtol=1e-6)
    assert np.isclose(T2star_fit(t_s, y_s, p0=[2.0, 1.5]), 2.2, rtol=1e-6)

    with pytest.raises(ValueError):
        T2star_fit([0.0, 1.0], [1.0, 0.5, 0.25])
    with pytest.raises(ValueError):
        T2star_fit([0.0], [1.0])
    with pytest.raises(ValueError):
        T2star_fit([1.0, 1.0, 1.0], [1.0, 0.5, 0.25])
    with pytest.raises(ValueError):
        T2star_fit([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        T2star_fit([0.0, np.nan, 2.0], [1.0, 0.5, 0.25])
    with pytest.raises(ValueError):
        T2star_fit([0.0, 1.0, 2.0], [1.0, 0.5, 0.25], p0=[1.0, -0.5])


def test_geometry_bt_and_error_metrics():
    R = 10e-6
    S, V, sv = SV_ratio_analytical(R, 1)
    assert np.isclose(S, 4.0 * np.pi * R**2)
    assert np.isclose(V, (4.0 / 3.0) * np.pi * R**3)
    assert np.isclose(sv, 3.0 / R)

    # Exact prolate (aspect_ratio=0.5) and oblate (aspect_ratio=2.0) spheroids
    a_p, b_p = R, 0.5 * R
    e_p = math.sqrt(a_p**2 - b_p**2) / a_p
    S_p_ref = 2.0 * math.pi * b_p**2 * (1.0 + (a_p / (b_p * e_p)) * math.asin(e_p))
    V_p_ref = 4.0 * math.pi * a_p * b_p**2 / 3.0
    S_p, V_p, sv_p = SV_ratio_analytical(R, 0.5)
    assert np.isclose(S_p, S_p_ref, rtol=1e-14)
    assert np.isclose(V_p, V_p_ref, rtol=1e-14)
    assert np.isclose(sv_p, S_p_ref / V_p_ref, rtol=1e-14)

    a_o, b_o = R, 2.0 * R
    e_o = math.sqrt(b_o**2 - a_o**2) / b_o
    S_o_ref = 2.0 * math.pi * b_o**2 * (1.0 + ((a_o / b_o) ** 2 / e_o) * math.atanh(e_o))
    V_o_ref = 4.0 * math.pi * a_o * b_o**2 / 3.0
    S_o, V_o, sv_o = SV_ratio_analytical(R, 2.0)
    assert np.isclose(S_o, S_o_ref, rtol=1e-14)
    assert np.isclose(V_o, V_o_ref, rtol=1e-14)
    assert np.isclose(sv_o, S_o_ref / V_o_ref, rtol=1e-14)

    # Continuity near aspect_ratio = 1
    S_lo, V_lo, _ = SV_ratio_analytical(R, 1.0 - 1e-6)
    S_hi, V_hi, _ = SV_ratio_analytical(R, 1.0 + 1e-6)
    assert np.isclose(S_lo, S, rtol=1e-5)
    assert np.isclose(S_hi, S, rtol=1e-5)
    assert np.isclose(V_lo, V, rtol=1e-5)
    assert np.isclose(V_hi, V, rtol=1e-5)

    for bad_val in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            SV_ratio_analytical(bad_val, 1.0)
        with pytest.raises(ValueError):
            SV_ratio_analytical(R, bad_val)

    # T2star_conventional edge cases and validation
    assert np.isclose(T2star_conventional(2.0, 0.0, sv), 2.0)
    assert np.isclose(T2star_conventional(0.0, 10e-6, sv), 1.0 / (10e-6 * sv))
    assert np.isclose(T2star_conventional(None, 10e-6, sv), 1.0 / (10e-6 * sv))
    assert np.isclose(T2star_conventional(np.inf, 10e-6, sv), 1.0 / (10e-6 * sv))
    assert math.isinf(T2star_conventional(None, 0.0, sv))
    assert math.isinf(T2star_conventional(0.0, 0.0, sv))
    with pytest.raises(ValueError):
        T2star_conventional(np.nan, 1e-6, sv)
    with pytest.raises(ValueError):
        T2star_conventional(-np.inf, 1e-6, sv)
    with pytest.raises(ValueError):
        T2star_conventional(2.0, -1e-6, sv)
    with pytest.raises(ValueError):
        T2star_conventional(2.0, 1e-6, -1.0)

    _, reg_fast = BrownsteinTarr_number(1e-6, 1e-6, 2.3e-9, text=False)
    _, reg_mid = BrownsteinTarr_number(100e-6, 40e-6, 2.3e-9, text=False)
    _, reg_slow = BrownsteinTarr_number(1e-3, 40e-6, 2.3e-9, text=False)
    assert reg_fast == "Fast diffusion"
    assert reg_mid == "Intermediate diffusion"
    assert reg_slow == "Slow diffusion"

    with pytest.raises(ValueError):
        BrownsteinTarr_number(1e-6, 1e-6, 0.0, text=False)
    with pytest.raises(ValueError):
        BrownsteinTarr_number(-1e-6, 1e-6, 2.3e-9, text=False)
    with pytest.raises(ValueError):
        BrownsteinTarr_number(1e-6, -1e-6, 2.3e-9, text=False)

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


def test_compute_error_metrics_t_validation_nan_and_digits(capsys):
    y_true = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
    y_pred = y_true + 0.01
    t = np.array([0.0, 0.1, 0.2, 0.5, 1.0])

    # Length mismatch in t raises ValueError (not IndexError)
    with pytest.raises(ValueError):
        compute_error_metrics(y_true, y_pred, t=t[:-1])

    # NaN / inf in t is filtered cleanly
    t_bad = np.array([0.0, np.nan, 0.2, np.inf, 1.0])
    metrics_nan = compute_error_metrics(y_true, y_pred, t=t_bad)
    assert metrics_nan["count"] == 3
    for k, v in metrics_nan.items():
        expected_type = int if k == "count" else float
        assert type(v) is expected_type
        assert math.isfinite(v)

    # Non-increasing t raises ValueError
    with pytest.raises(ValueError):
        compute_error_metrics(y_true, y_pred, t=[0.0, 0.2, 0.2, 0.5, 1.0])

    # digits visibly controls table precision
    compute_error_metrics(y_true, y_pred, t=t, table=True, digits=2)
    out_2 = capsys.readouterr().out
    compute_error_metrics(y_true, y_pred, t=t, table=True, digits=8)
    out_8 = capsys.readouterr().out
    assert "1.00" in out_2 or "0.99" in out_2
    assert f"{metrics_nan['R2']:.8f}"[:8] != f"{metrics_nan['R2']:.2f}" or len(out_8.splitlines()[4]) == len(out_2.splitlines()[4])
    r2_val = compute_error_metrics(y_true, y_pred, t=t)["R2"]
    assert f"{r2_val:.2f}" in out_2
    assert f"{r2_val:.8f}" in out_8

    for bad_digits in (-1, 1.5, True):
        with pytest.raises(ValueError):
            compute_error_metrics(y_true, y_pred, digits=bad_digits)
    with pytest.raises(ValueError):
        compute_error_metrics(y_true, y_pred, tol=-1e-6)


def test_maxT2_ilt_peaks_precision_and_validation():
    x = np.linspace(0.0, 10.0, 11)

    # Single interior peak with taller boundary artifact at x[0]
    y_edge = np.array([10.0, 0.1, 0.2, 0.5, 3.0, 0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
    amps_m, pos_m = maxT2_ilt(x, y_edge)
    amp_1, pos_1 = maxT2_ilt_1peak(x, y_edge)
    assert amps_m == [3.0]
    assert pos_m == [4.0]
    assert amp_1 == 3.0
    assert pos_1 == 4.0

    # Trimodal spectrum returns all 3 peaks sorted descending, max_peaks caps output
    y_tri = np.array([0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    amps_3, pos_3 = maxT2_ilt(x, y_tri)
    assert amps_3 == [3.0, 2.0, 1.0]
    assert pos_3 == [3.0, 5.0, 1.0]
    amps_2, pos_2 = maxT2_ilt(x, y_tri, max_peaks=2)
    assert amps_2 == [3.0, 2.0]
    assert pos_2 == [3.0, 5.0]

    # Small physical amplitudes preserved without rounding unless decimals requested
    y_tiny = y_tri * 1e-12
    amps_tiny, _ = maxT2_ilt(x, y_tiny)
    assert np.isclose(amps_tiny[0], 3e-12, rtol=1e-15)
    amp_tiny_1, _ = maxT2_ilt_1peak(x, y_tiny)
    assert np.isclose(amp_tiny_1, 3e-12, rtol=1e-15)
    amps_rounded, _ = maxT2_ilt(x, y_tiny, decimals=8)
    assert amps_rounded[0] == 0.0

    # Monotonic curve with no interior peaks falls back to argmax
    y_mono = np.linspace(0.0, 5.0, 11)
    assert maxT2_ilt(x, y_mono) == ([5.0], [10.0])
    assert maxT2_ilt_1peak(x, y_mono) == (5.0, 10.0)

    # Validation errors
    with pytest.raises(ValueError):
        maxT2_ilt([], [])
    with pytest.raises(ValueError):
        maxT2_ilt(x[:-1], y_tri)
    with pytest.raises(ValueError):
        maxT2_ilt(x, y_tri, threshold=-0.1)
    with pytest.raises(ValueError):
        maxT2_ilt(x, y_tri, max_peaks=0)
    with pytest.raises(ValueError):
        maxT2_ilt_1peak(x, y_tri, decimals=True)


def test_plot_helpers_ndarray_limits_and_savefig(tmp_path):
    x = np.linspace(0.1, 10.0, 20)
    y = np.exp(-0.2 * x)
    xlim = np.array([0.1, 10.0])
    ylim = np.array([0.0, 1.1])

    p1 = tmp_path / "single.png"
    fig1, ax1 = plot_single_graph(x, y, xlim=xlim, ylim=ylim, savefig=str(p1), show=False)
    try:
        assert p1.is_file() and p1.stat().st_size > 0
        assert np.allclose(ax1.get_xlim(), xlim)
        assert np.allclose(ax1.get_ylim(), ylim)
    finally:
        plt.close(fig1)

    p2 = tmp_path / "dual.png"
    fig2, axs2 = plot_dual_graphs(
        x, y, xlim1=xlim, ylim1=ylim,
        xdata2=x, ydata2=y**2, xlim2=xlim, ylim2=ylim,
        savefig=str(p2), show=False,
    )
    try:
        assert p2.is_file() and p2.stat().st_size > 0
        assert len(axs2) == 2
    finally:
        plt.close(fig2)

    p3 = tmp_path / "triple.png"
    fig3, axs3 = plot_triple_graphs(
        x, y, xlim1=xlim, ylim1=ylim,
        xdata2=x, ydata2=y**2, xlim2=xlim, ylim2=ylim,
        xdata3=x, ydata3=y**3, xlim3=xlim, ylim3=ylim,
        savefig=str(p3), show=False,
    )
    try:
        assert p3.is_file() and p3.stat().st_size > 0
        assert len(axs3) == 3
    finally:
        plt.close(fig3)

    with pytest.raises(ValueError):
        plot_single_graph(None, y, show=False)
    with pytest.raises(ValueError):
        plot_single_graph(x, y, xscale="invalid", show=False)
    plt.close("all")


def test_profile_to_csv_defaults_customization_and_validation(tmp_path):
    r_grid = np.linspace(0.0, 1.0, 5)
    profiles = {0.5: r_grid * 0.5, 0.0: np.ones_like(r_grid), 1.0: r_grid * 0.1}

    out_default = tmp_path / "default.csv"
    profile_to_csv(profiles, r_grid, output_filename=str(out_default), verbose=False)
    df_def = pd.read_csv(out_default)
    assert list(df_def.columns) == ["r_grid", "0.0 s", "0.5 s", "1.0 s"]
    assert np.allclose(df_def["r_grid"], r_grid)
    assert np.allclose(df_def["0.5 s"], profiles[0.5])

    out_custom = tmp_path / "dimless.csv"
    profile_to_csv(
        profiles,
        r_grid,
        output_filename=str(out_custom),
        grid_col="phi_grid",
        time_unit="",
        sort_times=False,
        verbose=False,
    )
    df_cust = pd.read_csv(out_custom)
    assert list(df_cust.columns) == ["phi_grid", "0.5", "0.0", "1.0"]

    with pytest.raises(ValueError):
        profile_to_csv({}, r_grid, output_filename=str(tmp_path / "bad1.csv"), verbose=False)
    with pytest.raises(ValueError):
        profile_to_csv({0.0: r_grid[:-1]}, r_grid, output_filename=str(tmp_path / "bad2.csv"), verbose=False)
    with pytest.raises(ValueError):
        profile_to_csv(profiles, [], output_filename=str(tmp_path / "bad3.csv"), verbose=False)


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
