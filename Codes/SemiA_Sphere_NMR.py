from __future__ import annotations
import math
import warnings
import numpy as np
import scipy.optimize as opt

__version__ = "1.9-adaptive-tol"

try:
    # Flat import for standalone Google Colab downloads
    from Functions_NMR import mag_sat
except ImportError:
    try:
        # Relative import when loaded as part of the Codes package
        from .Functions_NMR import mag_sat
    except ImportError:
        mag_sat = None


def _g_eps(eps: float, kappa: float) -> float:
    """
    Singularity-free characteristic function for the spherical Brownstein–Tarr
    eigenvalue problem with Robin BC:

        h(ε) = (1 - κ) sin(ε) - ε cos(ε) = (sin(ε) - ε cos(ε)) - κ sin(ε)

    where κ = R ρ / D is the dimensionless surface relaxivity.
    Uses a Taylor series for sin(ε) - ε cos(ε) when |ε| < 1e-3 to avoid
    catastrophic cancellation in float64.
    """
    if abs(eps) < 1e-3:
        e2 = eps * eps
        s_minus_ec = (eps * e2 / 3.0) * (
            1.0 - e2 / 10.0 + (e2 * e2) / 280.0 - (e2 * e2 * e2) / 15120.0
        )
        return s_minus_ec - kappa * math.sin(eps)
    return (1.0 - kappa) * math.sin(eps) - eps * math.cos(eps)


def _find_root_i(
    kappa: float,
    i: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> float:
    """
    Compute the `i`-th (1-based) positive root of (1 - κ) sin(ε) - ε cos(ε) = 0
    in ((i-1)π, iπ) using singularity-free transformations and Brent's method.
    """
    if kappa == 1.0:
        return (i - 0.5) * math.pi

    finfo = np.finfo(float)
    rtol = max(tol, 4.0 * finfo.eps)
    half_pi = 0.5 * math.pi
    xtol = max(tol, 1e-15)

    if kappa > 1.0:
        km1 = kappa - 1.0
        ipi = i * math.pi

        def f_upper(d: float) -> float:
            return d - math.atan((ipi - d) / km1)

        if f_upper(half_pi) <= 0.0:
            d = half_pi
        else:
            d = opt.brentq(f_upper, 0.0, half_pi, xtol=xtol, rtol=rtol, maxiter=maxiter)
        return ipi - d

    # Case 0 < kappa < 1
    if i == 1:
        if kappa < 1e-15:
            # Asymptotic expansion exact to float64 precision for kappa < 1e-15
            return math.sqrt(3.0 * kappa) * (1.0 - 0.1 * kappa)
        s3k = math.sqrt(3.0 * kappa)
        a1 = 0.5 * s3k
        b1 = min(1.01 * s3k, half_pi)
        xtol1 = max(min(tol, 1e-14 * a1), finfo.tiny)
        return opt.brentq(
            lambda x: _g_eps(x, kappa),
            a1,
            b1,
            xtol=xtol1,
            rtol=rtol,
            maxiter=maxiter,
        )

    omk = 1.0 - kappa
    base = (i - 1) * math.pi

    def g_lower(u: float) -> float:
        return u - math.atan((base + u) / omk)

    if g_lower(half_pi) <= 0.0:
        u = half_pi
    else:
        u = opt.brentq(g_lower, 0.0, half_pi, xtol=xtol, rtol=rtol, maxiter=maxiter)
    return base + u


def _find_roots_bracketed(
    kappa: float,
    n_terms: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> np.ndarray:
    """
    Find the first `n_terms` positive roots of (1 - κ) sin(ε) - ε cos(ε) = 0
    within ((i-1)π, iπ), i=1..n_terms, using singularity-free transformations
    and Brent's method.
    """
    kappa = float(kappa)
    if kappa <= 0.0:
        raise ValueError("`kappa` must be > 0.")
    if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or int(n_terms) < 1:
        raise ValueError("`n_terms` must be an integer >= 1.")
    n_terms = int(n_terms)
    tol = float(tol)

    if kappa == 1.0:
        return (np.arange(1, n_terms + 1, dtype=float) - 0.5) * np.pi

    roots = np.empty(n_terms, dtype=float)
    for i in range(1, n_terms + 1):
        roots[i - 1] = _find_root_i(kappa, i, tol=tol, maxiter=maxiter)
    return roots


def _modal_intensity_scalar(eps_i: float, kappa: float) -> float:
    """
    Scalar cancellation-free algebraic Brownstein–Tarr spherical modal amplitude.
    """
    e2 = eps_i * eps_i
    if kappa > 1e4:
        return 6.0 / (e2 * ((eps_i / kappa) ** 2 + 1.0 - 1.0 / kappa))
    r_ke = kappa / eps_i
    return 6.0 * (r_ke * r_ke) / (e2 + kappa * (kappa - 1.0))


def _modal_intensities(eps: np.ndarray, kappa: float) -> np.ndarray:
    """
    Cancellation-free algebraic Brownstein–Tarr spherical modal amplitudes:

        A_n = 6 κ² / [ ε_n² (ε_n² + κ (κ - 1)) ]

    Switched to an overflow-safe equivalent form for κ > 1e4.
    """
    eps = np.asarray(eps, dtype=float)
    eps2 = eps**2
    if kappa > 1e4:
        return 6.0 / (eps2 * ((eps / kappa) ** 2 + 1.0 - 1.0 / kappa))
    return 6.0 * (kappa / eps) ** 2 / (eps2 + kappa * (kappa - 1.0))


def _find_modes_adaptive(
    kappa: float,
    R: float,
    D: float,
    invT2B: float,
    dt_min: float | None,
    tol: float,
    max_terms: int,
    root_tol: float = 1e-14,
    maxiter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Incrementally compute eigenmodes (ε_i, 1/T_i, A_i) until the rigorous
    tail upper bound at the smallest positive elapsed time `dt_min` satisfies:

        (max(0, 1 - Σ A_i) + 4 ε_mach) * exp(-dt_min * (D (i π / R)² + 1/T2B)) <= tol

    Emits a RuntimeWarning if `max_terms` is reached before meeting `tol`.
    """
    eps_mach = float(np.finfo(float).eps)
    inv_R2 = 1.0 / (R * R)

    eps_list: list[float] = []
    rates_list: list[float] = []
    I_list: list[float] = []

    sum_I = 0.0
    comp = 0.0  # Kahan summation compensation
    converged = False

    for i in range(1, max_terms + 1):
        eps_i = _find_root_i(kappa, i, tol=root_tol, maxiter=maxiter)
        I_i = _modal_intensity_scalar(eps_i, kappa)
        rate_i = D * (eps_i * eps_i) * inv_R2 + invT2B

        eps_list.append(eps_i)
        rates_list.append(rate_i)
        I_list.append(I_i)

        y = I_i - comp
        t_sum = sum_I + y
        comp = (t_sum - sum_I) - y
        sum_I = t_sum

        if dt_min is None:
            converged = True
            break

        next_eps_lb = i * math.pi
        rate_next_lb = D * (next_eps_lb * next_eps_lb) * inv_R2 + invT2B
        err_bound = (max(0.0, 1.0 - sum_I) + 4.0 * eps_mach) * math.exp(-dt_min * rate_next_lb)
        if err_bound <= tol:
            converged = True
            break

    if not converged:
        warnings.warn(
            f"Adaptive series truncation reached max_terms={max_terms} without meeting "
            f"tol={tol:.2e} (estimated error bound={err_bound:.2e}).",
            RuntimeWarning,
            stacklevel=3,
        )

    return (
        np.array(eps_list, dtype=float),
        np.array(rates_list, dtype=float),
        np.array(I_list, dtype=float),
    )


def _spatial_coeffs(eps: np.ndarray) -> np.ndarray:
    """
    Spatial amplitude coefficients for the spherical Brownstein–Tarr profile:

        C_n = 2 (sin ε_n - ε_n cos ε_n) / (ε_n - sin ε_n cos ε_n)

    Uses a Taylor ratio for |ε_n| < 5e-2 (yielding C_n = 1 identically at ε_n = 0).
    """
    eps = np.asarray(eps, dtype=float)
    out = np.empty_like(eps, dtype=float)
    small = np.abs(eps) < 5e-2
    if np.any(small):
        e = eps[small]
        e2 = e**2
        num_t = 1.0 - e2 / 10.0 + (e2**2) / 280.0 - (e2**3) / 15120.0
        den_t = 1.0 - e2 / 5.0 + 2.0 * (e2**2) / 105.0 - (e2**3) / 945.0
        out[small] = num_t / den_t
    if np.any(~small):
        e = eps[~small]
        sin_e = np.sin(e)
        cos_e = np.cos(e)
        out[~small] = 2.0 * (sin_e - e * cos_e) / (e - sin_e * cos_e)
    return out


def NMR_SemiA_sphere(
    radius=1.0,                      # [m] pore radius R > 0
    T2B=1.0,                         # [s] bulk transverse relaxation; set <=0 or None to disable
    diffusion=1.0,                   # [m^2/s] self/effective diffusion coefficient D > 0
    rho=1.0,                         # [m/s] surface relaxivity (transverse)
    B_0=0.05, Temp=303.15, fluid='water',  # used only if mag_sat() is available
    n_terms=50,                      # number of eigenmodes (or None for adaptive mode with default tol=1e-12)
    t_0=0.0, t_f=1.0, dt=1e-2,       # [s] time window and step (uniform)
    volume_=True,                    # if True: return M(t)=V⟨m⟩_V; else: volume-averaged ⟨m⟩_V
    normalize=False,                 # if True: normalize by analytical equilibrium scale (M0 or V*M0)
    return_data='all',               # 'all' | 'time-mag' | 'mag_amounts' | 'mag_assemble'
    progress=False,                  # use tqdm if available (cosmetic only)
    *,
    t_array=None,                    # optional 1D array of physical times [s] (overrides t_f, dt)
    renormalize_intensities=False,   # if True: rescale truncated A_n so Σ A_n = 1
    tol=None,                        # optional absolute truncation error tolerance (enables adaptive mode)
    max_terms=10_000,                # safety cap on eigenmodes in adaptive mode
):
    """
    Semi-analytic Brownstein–Tarr solution for a spherical pore with Robin boundary
    condition and optional bulk relaxation T2B. Closed-form eigen-expansion (no mesh).

    Physics
    -------
    - κ = R ρ / D
    - Eigenvalues ε_n solve: (1 - κ) sin(ε_n) - ε_n cos(ε_n) = 0, n=1..N
    - Modal decays: 1/T_n = D ε_n^2 / R^2 + 1/T2B  (with 1/T2B = 0 if T2B<=0 or None)
    - Spherical amplitudes (cancellation-free algebraic form):
        A_n = 6 κ² / [ ε_n² (ε_n² + κ (κ - 1)) ]
    - Volume-averaged magnetization (up to M0):
        ⟨m⟩_V(t) = Σ_n A_n exp( - (t - t_0) / T_n )

    Series Truncation (Option A — backward compatible)
    ---------------------------------------------------
    - Default (`tol=None`, integer `n_terms`): keeps exactly `n_terms` modes.
    - Adaptive mode (`tol` provided, or `n_terms=None` which defaults `tol=1e-12`):
      increments modes until the rigorous remainder bound at the smallest positive
      elapsed time satisfies <= `tol` (capped at `max_terms` with a RuntimeWarning),
      and sets the exact analytical value ⟨m⟩_V(t_0) / M0 = 1 at elapsed time 0.

    Scaling & Output
    ----------------
    - If mag_sat() is available: M0 = mag_sat(B_0, Temp, fluid); else M0 = 1.
    - If volume_=True, return absolute amount:  M(t) = V ⟨m⟩_V(t),  V = 4πR^3/3
      Otherwise, return volume-averaged ⟨m⟩_V(t).
    - If normalize=True, return the dimensionless normalized decay ⟨m⟩_V(t) / M0
      without dividing by the truncated initial sample (avoiding tail-inflation bias).
    - If renormalize_intensities=True, rescale truncated A_n so that Σ A_n = 1.

    Returns
    -------
    If return_data == 'all':
        (t, mag_amounts, eps, Tn, An, mag_assemble)
        - t : time samples [s]
        - mag_amounts : ⟨m⟩_V(t), M(t), or normalized decay depending on `volume_` and `normalize`
        - eps : eigenvalues ε_n
        - Tn : modal times T_n [s]
        - An : modal amplitudes (not renormalized unless `renormalize_intensities=True`)
        - mag_assemble : mag_amounts[-1]
    If return_data == 'time-mag': (t, mag_amounts)
    If return_data == 'mag_amounts': mag_amounts
    If return_data == 'mag_assemble': float
    """
    # --- Basic validation
    R = float(radius)
    if R <= 0.0:
        raise ValueError("`radius` must be > 0.")
    D = float(diffusion)
    if D <= 0.0:
        raise ValueError("`diffusion` must be > 0 for the BT spherical model.")
    rho_val = float(rho)
    if rho_val < 0.0:
        raise ValueError("`rho` must be >= 0.")

    adaptive = (tol is not None) or (n_terms is None)
    if adaptive:
        tol_val = 1e-12 if tol is None else float(tol)
        if not (math.isfinite(tol_val) and tol_val > 0.0):
            raise ValueError("`tol` must be finite and > 0.")
        if (
            isinstance(max_terms, bool)
            or not isinstance(max_terms, (int, np.integer))
            or int(max_terms) < 1
        ):
            raise ValueError("`max_terms` must be an integer >= 1.")
        max_terms_val = int(max_terms)
    else:
        if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or int(n_terms) < 1:
            raise ValueError("`n_terms` must be an integer >= 1.")
        n_terms = int(n_terms)

    invT2B = 0.0 if (T2B is None or T2B <= 0.0) else 1.0 / float(T2B)

    # --- Geometry and κ
    V = (4.0 / 3.0) * np.pi * R**3
    kappa = R * rho_val / D

    # --- Equilibrium magnetization M0 (propagate validation errors from mag_sat)
    M0 = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0

    # --- Time grid
    t_0_val = float(t_0)
    if t_array is not None:
        t = np.asarray(t_array, dtype=float)
        if t.ndim != 1 or t.size < 1:
            raise ValueError("`t_array` must be a non-empty 1D array.")
        if not np.all(np.isfinite(t)):
            raise ValueError("`t_array` must contain only finite values.")
        if np.any(t < t_0_val):
            raise ValueError("All times in `t_array` must be >= `t_0`.")
    else:
        dt_val = float(dt)
        t_f_val = float(t_f)
        if dt_val <= 0.0:
            raise ValueError("`dt` must be > 0.")
        if t_f_val <= t_0_val:
            raise ValueError("Require `t_f` > `t_0`.")
        nt = int(round((t_f_val - t_0_val) / dt_val)) + 1
        if nt < 2:
            raise ValueError("Time grid must contain at least 2 points. Check t_0, t_f, dt.")
        t = np.linspace(t_0_val, t_f_val, nt)

    nt = t.size
    elapsed = t - t_0_val

    # --- Eigenvalues ε_n, modal times T_n, modal amplitudes A_n, and normalized decay
    if kappa == 0.0:
        # Pure bulk relaxation (no surface sink): uniform single mode ε_1 = 0, A_1 = 1
        eps = np.array([0.0], dtype=float)
        Tn = np.array([np.inf if invT2B == 0.0 else 1.0 / invT2B], dtype=float)
        An = np.array([1.0], dtype=float)
        m_norm = np.exp(-elapsed * invT2B)
    else:
        if adaptive:
            pos = elapsed > 0.0
            dt_min = float(np.min(elapsed[pos])) if np.any(pos) else None
            eps, rates, An = _find_modes_adaptive(
                kappa, R, D, invT2B, dt_min, tol_val, max_terms_val
            )
        else:
            eps = _find_roots_bracketed(kappa, n_terms=n_terms)
            rates = D * (eps**2) / (R**2) + invT2B
            An = _modal_intensities(eps, kappa)

        Tn = 1.0 / rates

        if renormalize_intensities:
            sum_An = float(np.sum(An))
            if sum_An == 0.0:
                raise ZeroDivisionError(
                    "Sum of modal amplitudes is zero. Check physical parameters or n_terms."
                )
            An = An / sum_An

        # --- Time evaluation (with optional tqdm)
        use_tqdm = False
        if progress:
            try:
                from tqdm import tqdm
                use_tqdm = True
            except Exception:
                use_tqdm = False

        if use_tqdm:
            m_norm = np.empty(nt, dtype=float)
            iterator = tqdm(range(nt), desc="Semi-analytic", unit="step", total=nt)
            for i in iterator:
                m_norm[i] = float(np.sum(An * np.exp(-elapsed[i] * rates)))
        else:
            decay = np.exp(-np.outer(elapsed, rates))
            m_norm = decay @ An

        if adaptive:
            m_norm[elapsed == 0.0] = 1.0

    # --- Absolute scaling vs. analytical normalization
    scale = (V * M0) if volume_ else M0
    if normalize:
        if scale == 0.0:
            raise ZeroDivisionError("Equilibrium magnetization scale is zero; cannot normalize.")
        mag_amounts = m_norm
    else:
        mag_amounts = scale * m_norm

    # Convenience scalar
    mag_assemble = float(mag_amounts[-1])

    # --- Return selector
    if return_data == 'all':
        return t, mag_amounts, eps, Tn, An, mag_assemble
    elif return_data == 'time-mag':
        return t, mag_amounts
    elif return_data == 'mag_assemble':
        return mag_assemble
    elif return_data == 'mag_amounts':
        return mag_amounts
    else:
        raise ValueError("Invalid `return_data` option.")


def calculate_spatial_profile(
    eps,
    Tn,
    R,
    t0,
    n_points_r,
    t_vis_list,
    B_0=0.05,
    Temp=303.15,
    fluid='water',
    *,
    M0=None,
    normalize=False,
    verbose=False,
):
    """
    Calculates the spatially-resolved magnetization profile M(r, t) at specific times.

    This function assembles the full spatial solution from the pre-computed
    eigenmodes (eps, Tn) based on the Brownstein–Tarr model for a sphere:

        M(r, t) = M0 * Σ_n C_n * j0(ε_n * r / R) * exp(-(t - t0) / Tn)

    where C_n = 2 (sin ε_n - ε_n cos ε_n) / (ε_n - sin ε_n cos ε_n) with C_n = 1
    in the ε_n -> 0 limit (pure bulk relaxation).

    Parameters
    ----------
    eps : np.ndarray
        1D array of eigenvalues (ε_n) from the eigenvalue problem.
    Tn : np.ndarray
        1D array of corresponding modal relaxation times (T_n).
    R : float
        The radius of the sphere [m].
    t0 : float
        The initial time of the evolution (t_start) [s].
    n_points_r : int
        Number of points for the radial grid (from r=0 to r=R).
    t_vis_list : list or np.ndarray
        A list of specific time points [s] at which to compute the profile (each >= t0).
    B_0 : float, optional
        Magnetic field strength [T]. Used only by `mag_sat` when `M0` is None and `normalize` is False.
    Temp : float, optional
        Temperature [K]. Used only by `mag_sat` when `M0` is None and `normalize` is False.
    fluid : str, optional
        Fluid identifier string. Used only by `mag_sat` when `M0` is None and `normalize` is False.
    M0 : float, optional
        Explicit equilibrium magnetization override. Ignored if `normalize=True`.
    normalize : bool, optional
        If True, return the dimensionless profile M(r, t) / M0 (sets effective M0 = 1.0).
    verbose : bool, optional
        If True, print summary information before evaluating profiles.

    Returns
    -------
    tuple : (r_grid, profiles_dict)
        r_grid : np.ndarray
            1D array of radial coordinates [m], from 0 to R.
        profiles_dict : dict
            A dictionary where keys are the times from `t_vis_list` and
            values are the corresponding 1D np.ndarray (size `n_points_r`)
            of the magnetization profile M(r) at that time.
    """
    R_val = float(R)
    if R_val <= 0.0:
        raise ValueError("`R` must be > 0.")
    if isinstance(n_points_r, bool) or not isinstance(n_points_r, (int, np.integer)) or int(n_points_r) < 2:
        raise ValueError("`n_points_r` must be an integer >= 2.")
    n_r = int(n_points_r)

    eps_arr = np.asarray(eps, dtype=float)
    Tn_arr = np.asarray(Tn, dtype=float)
    if eps_arr.ndim != 1 or Tn_arr.ndim != 1 or eps_arr.size == 0 or eps_arr.shape != Tn_arr.shape:
        raise ValueError("`eps` and `Tn` must be non-empty 1D arrays with the same shape.")

    t0_val = float(t0)

    # --- Equilibrium magnetization M0
    if normalize:
        M0_eff = 1.0
    elif M0 is not None:
        M0_eff = float(M0)
    else:
        M0_eff = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0

    if verbose:
        print(f"Calculating spatial profile M(r, t) using {len(eps_arr)} modes (M0={M0_eff:.2e}).")

    # --- Spatial amplitude coefficients C_n (handles ε_n = 0 and small ε_n cleanly)
    Cn = _spatial_coeffs(eps_arr)

    # --- Radial grid and zeroth-order spherical Bessel matrix j_0(x) = sinc(x / π)
    r_grid = np.linspace(0.0, R_val, n_r)
    j0_args = np.outer(eps_arr / R_val, r_grid)
    j0_matrix = np.sinc(j0_args / np.pi)  # Shape: (n_terms, n_points_r)

    inv_Tn = np.divide(
        1.0,
        Tn_arr,
        out=np.zeros_like(Tn_arr, dtype=float),
        where=~np.isinf(Tn_arr),
    )

    profiles_dict = {}
    for t_fixed in t_vis_list:
        t_val = float(t_fixed)
        if t_val < t0_val:
            raise ValueError("All times in `t_vis_list` must be >= `t0`.")
        mode_amplitudes_at_t = Cn * np.exp(-(t_val - t0_val) * inv_Tn)
        profiles_dict[t_fixed] = M0_eff * (j0_matrix.T @ mode_amplitudes_at_t)

    return r_grid, profiles_dict


# Expose version for easy tracking
NMR_SemiA_sphere.__version__ = __version__