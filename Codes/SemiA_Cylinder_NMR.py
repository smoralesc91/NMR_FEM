from __future__ import annotations
import math
import warnings
import numpy as np
import scipy.optimize as opt
from scipy.special import j0, j1, jn_zeros

__version__ = "1.0-adaptive-tol"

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
    Singularity-free characteristic function for the cylindrical Brownstein–Tarr
    eigenvalue problem with Robin BC:

        h(ε) = ε J_1(ε) - κ J_0(ε)

    where κ = R ρ / D and R is the cylinder radius.
    """
    return eps * float(j1(eps)) - kappa * float(j0(eps))


def _find_root_i(
    kappa: float,
    i: int,
    zeros_j0: np.ndarray,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> float:
    """
    Compute the `i`-th (1-based) positive root of ε J_1(ε) - κ J_0(ε) = 0
    in (j_{0, i-1}, j_{0, i}) (with j_{0, 0} ≡ 0) using a bounded atan2
    transformation and Brent's method.
    """
    finfo = np.finfo(float)
    rtol = max(tol, 4.0 * finfo.eps)
    xtol = max(tol, 1e-15)

    sign = 1.0 if (i % 2 == 1) else -1.0
    atan_k = math.atan(kappa)

    def h_angle(x: float) -> float:
        return math.atan2(sign * x * float(j1(x)), sign * float(j0(x))) - atan_k

    b = float(zeros_j0[i - 1])
    if i == 1:
        if kappa < 1e-15:
            # Asymptotic expansion exact to float64 precision for kappa < 1e-15
            return math.sqrt(2.0 * kappa) * (1.0 - kappa / 8.0)
        s2k = math.sqrt(2.0 * kappa)
        a = min(0.5 * s2k, 1.0)
        b_use = min(1.01 * s2k, b)
        if h_angle(b_use) <= 0.0:
            return b_use
        xtol1 = max(min(tol, 1e-14 * a), finfo.tiny)
        return opt.brentq(h_angle, a, b_use, xtol=xtol1, rtol=rtol, maxiter=maxiter)

    a = float(zeros_j0[i - 2])
    if h_angle(b) <= 0.0:
        return b
    return opt.brentq(h_angle, a, b, xtol=xtol, rtol=rtol, maxiter=maxiter)


def _find_roots_bracketed(
    kappa: float,
    n_terms: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> np.ndarray:
    """
    Find the first `n_terms` positive roots of ε J_1(ε) - κ J_0(ε) = 0
    within (j_{0, i-1}, j_{0, i}), i=1..n_terms.
    """
    kappa = float(kappa)
    if kappa <= 0.0:
        raise ValueError("`kappa` must be > 0.")
    if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or int(n_terms) < 1:
        raise ValueError("`n_terms` must be an integer >= 1.")
    n_terms = int(n_terms)
    tol = float(tol)

    zeros_j0 = jn_zeros(0, n_terms)
    roots = np.empty(n_terms, dtype=float)
    for i in range(1, n_terms + 1):
        roots[i - 1] = _find_root_i(kappa, i, zeros_j0, tol=tol, maxiter=maxiter)
    return roots


def _modal_intensity_scalar(eps_i: float, kappa: float) -> float:
    """
    Scalar cancellation-free algebraic Brownstein–Tarr cylindrical modal amplitude:

        A_n = 4 κ² / [ ε_n² (ε_n² + κ²) ]
    """
    e2 = eps_i * eps_i
    if kappa > 1e4:
        return 4.0 / (e2 * ((eps_i / kappa) ** 2 + 1.0))
    r_ke = kappa / eps_i
    return 4.0 * (r_ke * r_ke) / (e2 + kappa * kappa)


def _modal_intensities(eps: np.ndarray, kappa: float) -> np.ndarray:
    """
    Cancellation-free algebraic Brownstein–Tarr cylindrical modal amplitudes:

        A_n = 4 κ² / [ ε_n² (ε_n² + κ²) ]

    Switched to an overflow-safe equivalent form for κ > 1e4.
    """
    eps = np.asarray(eps, dtype=float)
    eps2 = eps**2
    if kappa > 1e4:
        return 4.0 / (eps2 * ((eps / kappa) ** 2 + 1.0))
    return 4.0 * (kappa / eps) ** 2 / (eps2 + kappa * kappa)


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

        (max(0, 1 - Σ A_i) + 4 ε_mach) * exp(-dt_min * (D j_{0,i}² / R² + 1/T2B)) <= tol

    Grows the precomputed J_0 zeros array in doubling batches. Emits a
    RuntimeWarning if `max_terms` is reached before meeting `tol`.
    """
    eps_mach = float(np.finfo(float).eps)
    inv_R2 = 1.0 / (R * R)

    eps_list: list[float] = []
    rates_list: list[float] = []
    I_list: list[float] = []

    cap = min(32, max_terms)
    zeros_j0 = jn_zeros(0, cap)

    sum_I = 0.0
    comp = 0.0  # Kahan summation compensation
    converged = False

    for i in range(1, max_terms + 1):
        if i > cap:
            cap = min(2 * cap, max_terms)
            zeros_j0 = jn_zeros(0, cap)

        eps_i = _find_root_i(kappa, i, zeros_j0, tol=root_tol, maxiter=maxiter)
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

        next_eps_lb = float(zeros_j0[i - 1])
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
    Spatial amplitude coefficients for the cylindrical Brownstein–Tarr profile:

        C_n = 2 J_1(ε_n) / [ ε_n (J_0(ε_n)² + J_1(ε_n)²) ]

    Uses a Taylor expansion for J_1(ε)/ε when |ε_n| < 5e-2 (yielding C_n = 1
    identically at ε_n = 0).
    """
    eps = np.asarray(eps, dtype=float)
    out = np.empty_like(eps, dtype=float)
    small = np.abs(eps) < 5e-2
    if np.any(small):
        e = eps[small]
        e2 = e**2
        j1_over_e = 0.5 * (1.0 - e2 / 8.0 + (e2**2) / 192.0 - (e2**3) / 9216.0)
        den = j0(e) ** 2 + j1(e) ** 2
        out[small] = 2.0 * j1_over_e / den
    if np.any(~small):
        e = eps[~small]
        j0_e = j0(e)
        j1_e = j1(e)
        out[~small] = 2.0 * j1_e / (e * (j0_e**2 + j1_e**2))
    return out


def NMR_SemiA_cylinder(
    radius=1.0,                      # [m] cylinder radius R > 0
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
    length=1.0,                      # [m] cylinder axial length L (V = π R² L)
    t_array=None,                    # optional 1D array of physical times [s] (overrides t_f, dt)
    renormalize_intensities=False,   # if True: rescale truncated A_n so Σ A_n = 1
    tol=None,                        # optional absolute truncation error tolerance (enables adaptive mode)
    max_terms=10_000,                # safety cap on eigenmodes in adaptive mode
):
    """
    Semi-analytic Brownstein–Tarr solution for an infinitely long cylindrical
    pore of radius R (S/V = 2/R) with Robin boundary condition and optional
    bulk relaxation T2B. Closed-form eigen-expansion (no mesh).

    Physics
    -------
    - κ = R ρ / D
    - Eigenvalues ε_n solve: ε_n J_1(ε_n) - κ J_0(ε_n) = 0, ε_n ∈ (j_{0,n-1}, j_{0,n})
    - Modal decays: 1/T_n = D ε_n² / R² + 1/T2B  (with 1/T2B = 0 if T2B<=0 or None)
    - Cylindrical amplitudes (cancellation-free algebraic form):
        A_n = 4 κ² / [ ε_n² (ε_n² + κ²) ]
    - Volume-averaged magnetization (up to M0):
        ⟨m⟩_V(t) = Σ_n A_n exp( - (t - t_0) / T_n )

    Series Truncation (Option A — backward compatible)
    ---------------------------------------------------
    - Default (`tol=None`, integer `n_terms`): keeps exactly `n_terms` modes.
    - Adaptive mode (`tol` provided, or `n_terms=None` which defaults `tol=1e-12`):
      increments modes until the rigorous remainder bound at the smallest positive
      elapsed time satisfies <= `tol` (capped at `max_terms` with a RuntimeWarning),
      and sets the exact analytical value ⟨m⟩_V(t_0) / M0 = 1 at elapsed time 0.

    Returns
    -------
    If return_data == 'all':
        (t, mag_amounts, eps, Tn, An, mag_assemble)
    If return_data == 'time-mag': (t, mag_amounts)
    If return_data == 'mag_amounts': mag_amounts
    If return_data == 'mag_assemble': float
    """
    R = float(radius)
    if R <= 0.0:
        raise ValueError("`radius` must be > 0.")
    length_val = float(length)
    if length_val <= 0.0:
        raise ValueError("`length` must be > 0.")
    D = float(diffusion)
    if D <= 0.0:
        raise ValueError("`diffusion` must be > 0 for the BT cylindrical model.")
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

    V = np.pi * (R**2) * length_val
    kappa = R * rho_val / D

    M0 = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0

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

    if kappa == 0.0:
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

        use_tqdm = False
        if progress:
            try:
                from tqdm import tqdm
                use_tqdm = True
            except Exception:
                use_tqdm = False

        if use_tqdm:
            m_norm = np.empty(nt, dtype=float)
            iterator = tqdm(range(nt), desc="Semi-analytic (cylinder)", unit="step", total=nt)
            for i in iterator:
                m_norm[i] = float(np.sum(An * np.exp(-elapsed[i] * rates)))
        else:
            decay = np.exp(-np.outer(elapsed, rates))
            m_norm = decay @ An

        if adaptive:
            m_norm[elapsed == 0.0] = 1.0

    scale = (V * M0) if volume_ else M0
    if normalize:
        if scale == 0.0:
            raise ZeroDivisionError("Equilibrium magnetization scale is zero; cannot normalize.")
        mag_amounts = m_norm
    else:
        mag_amounts = scale * m_norm

    mag_assemble = float(mag_amounts[-1])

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
    Calculate the spatially-resolved radial magnetization profile M(r, t) for
    an infinitely long cylindrical pore of radius R:

        M(r, t) = M0 * Σ_n C_n * J_0(ε_n * r / R) * exp(-(t - t0) / Tn)

    where C_n = 2 J_1(ε_n) / [ ε_n (J_0(ε_n)² + J_1(ε_n)²) ], with C_n = 1 at ε_n = 0.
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

    if normalize:
        M0_eff = 1.0
    elif M0 is not None:
        M0_eff = float(M0)
    else:
        M0_eff = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0

    if verbose:
        print(
            f"Calculating cylindrical spatial profile M(r, t) using {len(eps_arr)} "
            f"modes (M0={M0_eff:.2e})."
        )

    Cn = _spatial_coeffs(eps_arr)
    r_grid = np.linspace(0.0, R_val, n_r)
    j0_matrix = j0(np.outer(eps_arr / R_val, r_grid))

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


NMR_SemiA_cylinder.__version__ = __version__
