from __future__ import annotations
import math
import warnings
import numpy as np
import scipy.optimize as opt

__version__ = "1.3-adaptive-tol"


def _g_eps_dimless(eps: float, kappa: float) -> float:
    """
    Singularity-free characteristic equation for the Brownstein–Tarr eigenvalue
    problem in spherical geometry:

        h(ε) = (1 - κ) sin(ε) - ε cos(ε) = (sin(ε) - ε cos(ε)) - κ sin(ε)

    where κ = R ρ / D = α φ_R is the classical dimensionless surface relaxivity.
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


def _find_root_i_dimless(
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
            lambda x: _g_eps_dimless(x, kappa),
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


def _find_roots_bracketed_dimless(
    kappa: float,
    n_terms: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> np.ndarray:
    """
    Computes the first `n_terms` positive roots of (1 - κ) sin(ε) - ε cos(ε) = 0
    on the intervals ((i-1)π, iπ), i = 1..n_terms, using singularity-free
    transformations and Brent's method.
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
        roots[i - 1] = _find_root_i_dimless(kappa, i, tol=tol, maxiter=maxiter)
    return roots


def _modal_intensity_scalar_dimless(eps_i: float, kappa: float) -> float:
    """
    Scalar cancellation-free algebraic Brownstein–Tarr spherical modal intensity.
    """
    e2 = eps_i * eps_i
    if kappa > 1e4:
        return 6.0 / (e2 * ((eps_i / kappa) ** 2 + 1.0 - 1.0 / kappa))
    r_ke = kappa / eps_i
    return 6.0 * (r_ke * r_ke) / (e2 + kappa * (kappa - 1.0))


def _modal_intensities_dimless(eps: np.ndarray, kappa: float) -> np.ndarray:
    """
    Cancellation-free algebraic Brownstein–Tarr spherical modal intensities:

        I_n = 6 κ² / [ ε_n² (ε_n² + κ (κ - 1)) ]

    Switched to an overflow-safe equivalent form for κ > 1e4.
    """
    eps = np.asarray(eps, dtype=float)
    eps2 = eps**2
    if kappa > 1e4:
        return 6.0 / (eps2 * ((eps / kappa) ** 2 + 1.0 - 1.0 / kappa))
    return 6.0 * (kappa / eps) ** 2 / (eps2 + kappa * (kappa - 1.0))


def _find_modes_adaptive_dimless(
    kappa: float,
    phi_R: float,
    dtau_min: float | None,
    tol: float,
    max_terms: int,
    root_tol: float = 1e-14,
    maxiter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Incrementally compute eigenmodes (ε_i, β_i, I_i) until the rigorous
    tail upper bound at the smallest positive elapsed dimensionless time
    `dtau_min` satisfies:

        (max(0, 1 - Σ I_i) + 4 ε_mach) * exp(-dtau_min * (1 + (i π / φ_R)²)) <= tol

    Emits a RuntimeWarning if `max_terms` is reached before meeting `tol`.
    """
    eps_mach = float(np.finfo(float).eps)
    inv_phi_R2 = 1.0 / (phi_R * phi_R)

    eps_list: list[float] = []
    beta_list: list[float] = []
    I_list: list[float] = []

    sum_I = 0.0
    comp = 0.0  # Kahan summation compensation
    converged = False

    for i in range(1, max_terms + 1):
        eps_i = _find_root_i_dimless(kappa, i, tol=root_tol, maxiter=maxiter)
        I_i = _modal_intensity_scalar_dimless(eps_i, kappa)
        beta_i = 1.0 + (eps_i * eps_i) * inv_phi_R2

        eps_list.append(eps_i)
        beta_list.append(beta_i)
        I_list.append(I_i)

        y = I_i - comp
        t_sum = sum_I + y
        comp = (t_sum - sum_I) - y
        sum_I = t_sum

        if dtau_min is None:
            converged = True
            break

        next_eps_lb = i * math.pi
        beta_next_lb = 1.0 + (next_eps_lb * next_eps_lb) * inv_phi_R2
        err_bound = (max(0.0, 1.0 - sum_I) + 4.0 * eps_mach) * math.exp(-dtau_min * beta_next_lb)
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
        np.array(beta_list, dtype=float),
        np.array(I_list, dtype=float),
    )


def _spatial_coeffs_dimless(eps: np.ndarray) -> np.ndarray:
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


def NMR_SemiA_sphere_dimless(
    radius=1.0,                      # [m] pore radius R > 0
    T2B=1.0,                         # [s] bulk relaxation time T2B > 0 (used for φ_R)
    diffusion=1.0,                   # [m^2/s] diffusion coefficient D > 0
    rho=1.0,                         # [m/s] surface relaxivity ρ
    B_0=0.05, Temp=303.15, fluid='water',  # kept for compatibility; not used here
    n_terms=50,                      # number of eigenmodes (or None for adaptive mode with default tol=1e-12)
    t_0=0.0, t_f=1.0, dt=1e-2,       # dimensionless time origin τ_0, end τ_f, step Δτ
    tau_array=None,                  # optional 1D array of dimensionless time points τ
    volume_=True,                    # compatibility argument; no effect
    normalize=False,                 # optional rescaling by initial sample S(τ[0])
    return_data='all',               # 'all' | 'time-mag' | 'mag_amounts' | 'mag_assemble'
    progress=False,                  # progress bar placeholder; unused
    *,
    phi_R=None,                      # optional direct dimensionless pore radius R / sqrt(D T2B)
    alpha=None,                      # optional direct dimensionless relaxivity ρ sqrt(T2B / D)
    kappa=None,                      # optional direct Magnetic Damköhler number R ρ / D
    renormalize_intensities=False,   # if True: rescale truncated I_i so Σ I_i = 1
    tol=None,                        # optional absolute truncation error tolerance (enables adaptive mode)
    max_terms=10_000,                # safety cap on eigenmodes in adaptive mode
):
    """
    Dimensionless semi-analytical Brownstein–Tarr solution for a spherical pore
    with Robin boundary condition.

    ------------------------
    Dimensionless formulation
    ------------------------
    All variables are non-dimensionalized as:

        τ = t / T2B
        φ = r / sqrt(D T2B)
        μ = m / m_s

    The dimensionless pore radius is:

        φ_R = R / sqrt(D T2B)

    Characteristic BT parameters:
        κ = R ρ / D = α * φ_R        (Magnetic Damköhler number)
        ε_i                          eigenvalues from (1 - κ) sin(ε_i) - ε_i cos(ε_i) = 0
        β_i = 1 + (ε_i / φ_R)²       modal decay rates

    Dimensionless signal (with origin τ_0 = t_0):
        S(τ) = Σ I_i exp[ − (τ − τ_0) β_i ]

    Modal intensities (cancellation-free algebraic form):
        I_i = 6 κ² / [ ε_i² (ε_i² + κ (κ − 1)) ]

    Intensities are NOT artificially renormalized by default so truncated
    high-frequency modes do not bias the slow-diffusion tail; set
    `renormalize_intensities=True` to force Σ I_i = 1.

    ------------------------
    Series Truncation (Option A — backward compatible)
    ------------------------
    - Default (`tol=None`, integer `n_terms`): keeps exactly `n_terms` modes.
    - Adaptive mode (`tol` provided, or `n_terms=None` which defaults `tol=1e-12`):
      increments modes until the rigorous remainder bound at the smallest positive
      elapsed dimensionless time satisfies <= `tol` (capped at `max_terms` with a
      RuntimeWarning), and sets the exact analytical value S(τ_0) = 1 at elapsed 0.

    ------------------------
    Inputs
    ------------------------
    tau_array : array-like, optional
        1D non-empty array of dimensionless times τ >= t_0. Overrides t_f and dt.
    phi_R, alpha, kappa : float, optional (keyword-only)
        Direct dimensionless parameterization. Provide `phi_R` together with
        either `alpha` or `kappa` (mutually exclusive) to bypass physical
        `radius`, `T2B`, `diffusion`, and `rho` inputs.
    normalize : bool, optional
        If True, rescales the returned time series by its first sample S(τ[0]).
        Note that for τ[0] > τ_0 this is not equivalent to shifting the origin.
    renormalize_intensities : bool, optional (keyword-only)
        If True, rescales the truncated modal intensities so that Σ I_i = 1.
    tol : float, optional (keyword-only)
        Absolute truncation error tolerance enabling adaptive mode.
    max_terms : int, optional (keyword-only)
        Maximum number of modes allowed in adaptive mode (default: 10_000).

    ------------------------
    Outputs
    ------------------------
    return_data='all':
        (tau, S_tau, eps, tau_modes, I, S_assemble)
    return_data='time-mag': (tau, S_tau)
    return_data='mag_amounts': S_tau
    return_data='mag_assemble': float
    """
    # --- Validate truncation mode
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

    # --- Resolve dimensionless parameters (φ_R, κ)
    if alpha is not None and kappa is not None:
        raise ValueError("Specify at most one of `alpha` or `kappa`, not both.")

    if phi_R is not None:
        phi_R_val = float(phi_R)
        if phi_R_val <= 0.0:
            raise ValueError("`phi_R` must be > 0.")
        if kappa is not None:
            kappa_val = float(kappa)
            if kappa_val < 0.0:
                raise ValueError("`kappa` must be >= 0.")
        elif alpha is not None:
            alpha_val = float(alpha)
            if alpha_val < 0.0:
                raise ValueError("`alpha` must be >= 0.")
            kappa_val = alpha_val * phi_R_val
        else:
            raise ValueError("When `phi_R` is provided, also provide `alpha` or `kappa`.")
    else:
        if alpha is not None or kappa is not None:
            raise ValueError("`alpha` and `kappa` require `phi_R` to be provided.")
        R = float(radius)
        if R <= 0.0:
            raise ValueError("`radius` must be > 0.")
        D = float(diffusion)
        if D <= 0.0:
            raise ValueError("`diffusion` must be > 0 for Brownstein–Tarr model.")
        if T2B is None or T2B <= 0.0:
            raise ValueError("`T2B` must be > 0 to define dimensionless variables.")
        T2B_val = float(T2B)
        rho_val = float(rho)
        if rho_val < 0.0:
            raise ValueError("`rho` must be >= 0.")

        # Matches Eq. 50: phi_R = R / sqrt(D*T2B)
        phi_R_val = R / np.sqrt(D * T2B_val)
        # Matches Eq. 55 RHS: alpha * phi_R = rho * R / D
        kappa_val = R * rho_val / D

    # --- Dimensionless time grid
    tau_0 = float(t_0)
    if tau_array is not None:
        tau = np.asarray(tau_array, dtype=float)
        if tau.ndim != 1 or tau.size < 1:
            raise ValueError("`tau_array` must be a non-empty 1D array.")
        if not np.all(np.isfinite(tau)):
            raise ValueError("`tau_array` must contain only finite values.")
        if np.any(tau < tau_0):
            raise ValueError("All times in `tau_array` must be >= `t_0`.")
    else:
        dt_val = float(dt)
        t_f_val = float(t_f)
        if dt_val <= 0.0:
            raise ValueError("`dt` must be > 0.")
        if t_f_val <= tau_0:
            raise ValueError("Require `t_f` > `t_0`.")
        nt = int(round((t_f_val - tau_0) / dt_val)) + 1
        if nt < 2:
            raise ValueError("Time grid must contain at least 2 points.")
        tau = np.linspace(tau_0, t_f_val, nt)

    elapsed_tau = tau - tau_0

    # --- Eigenvalues, modal intensities, decay rates, and signal S(τ)
    if kappa_val == 0.0:
        # Pure bulk relaxation (no surface sink): uniform single mode ε_1 = 0, I_1 = 1
        eps = np.array([0.0], dtype=float)
        I = np.array([1.0], dtype=float)
        beta = np.array([1.0], dtype=float)
        tau_modes = np.array([1.0], dtype=float)
        S_tau = np.exp(-elapsed_tau)
    else:
        if adaptive:
            pos = elapsed_tau > 0.0
            dtau_min = float(np.min(elapsed_tau[pos])) if np.any(pos) else None
            eps, beta, I = _find_modes_adaptive_dimless(
                kappa_val, phi_R_val, dtau_min, tol_val, max_terms_val
            )
        else:
            eps = _find_roots_bracketed_dimless(kappa_val, n_terms=n_terms)
            I = _modal_intensities_dimless(eps, kappa_val)
            # Matches Eq. 54 exponent factor: (epsilon^2 + phi_R^2) / phi_R^2
            beta = 1.0 + (eps / phi_R_val) ** 2

        if renormalize_intensities:
            sum_I = float(np.sum(I))
            if sum_I == 0.0:
                raise ZeroDivisionError(
                    "Sum of modal intensities is zero. Check physical parameters or n_terms."
                )
            I = I / sum_I

        tau_modes = 1.0 / beta

        decay = np.exp(-np.outer(elapsed_tau, beta))
        S_tau = decay @ I

        if adaptive:
            S_tau[elapsed_tau == 0.0] = 1.0

    # Optional rescaling by the first evaluated sample S(τ[0])
    if normalize:
        S0 = S_tau[0]
        if S0 == 0.0:
            raise ZeroDivisionError("S(τ_0) is zero; cannot normalize signal.")
        S_tau = S_tau / S0

    S_assemble = float(S_tau[-1])

    # --- Select output format
    if return_data == 'all':
        return tau, S_tau, eps, tau_modes, I, S_assemble
    elif return_data == 'time-mag':
        return tau, S_tau
    elif return_data == 'mag_amounts':
        return S_tau
    elif return_data == 'mag_assemble':
        return S_assemble
    else:
        raise ValueError("Invalid `return_data` option.")


def calculate_spatial_profile_dimless(
    eps,
    tau_modes,
    phi_R,
    n_points_phi,
    tau_vis_list,
    tau_0=0.0,
):
    """
    Calculates the dimensionless spatially-resolved magnetization profile μ(φ, τ)
    for a spherical pore from pre-computed eigenmodes (eps, tau_modes):

        μ(φ, τ) = Σ_n C_n * j0(ε_n * φ / φ_R) * exp(-(τ - τ_0) / τ_mode,n)

    Parameters
    ----------
    eps : array-like
        1D array of eigenvalues (ε_n).
    tau_modes : array-like
        1D array of dimensionless modal decay times (1 / β_n).
    phi_R : float
        Dimensionless pore radius R / sqrt(D T2B) > 0.
    n_points_phi : int
        Number of points for the radial grid on [0, φ_R] (>= 2).
    tau_vis_list : iterable of float
        Dimensionless times τ >= τ_0 at which to evaluate μ(φ, τ).
    tau_0 : float, optional
        Dimensionless initial time origin (default: 0.0).

    Returns
    -------
    tuple : (phi_grid, profiles_dict)
        phi_grid : np.ndarray
            1D array of dimensionless radial coordinates from 0 to φ_R.
        profiles_dict : dict
            Mapping from each τ in `tau_vis_list` to the 1D radial profile μ(φ, τ).
    """
    phi_R_val = float(phi_R)
    if phi_R_val <= 0.0:
        raise ValueError("`phi_R` must be > 0.")
    if isinstance(n_points_phi, bool) or not isinstance(n_points_phi, (int, np.integer)) or int(n_points_phi) < 2:
        raise ValueError("`n_points_phi` must be an integer >= 2.")
    n_phi = int(n_points_phi)

    eps_arr = np.asarray(eps, dtype=float)
    tau_modes_arr = np.asarray(tau_modes, dtype=float)
    if (
        eps_arr.ndim != 1
        or tau_modes_arr.ndim != 1
        or eps_arr.size == 0
        or eps_arr.shape != tau_modes_arr.shape
    ):
        raise ValueError("`eps` and `tau_modes` must be non-empty 1D arrays with the same shape.")

    tau_0_val = float(tau_0)
    Cn = _spatial_coeffs_dimless(eps_arr)
    phi_grid = np.linspace(0.0, phi_R_val, n_phi)
    j0_matrix = np.sinc(np.outer(eps_arr / phi_R_val, phi_grid) / np.pi)

    inv_tau_modes = np.divide(
        1.0,
        tau_modes_arr,
        out=np.zeros_like(tau_modes_arr, dtype=float),
        where=~np.isinf(tau_modes_arr),
    )

    profiles_dict = {}
    for tau_fixed in tau_vis_list:
        tau_val = float(tau_fixed)
        if tau_val < tau_0_val:
            raise ValueError("All times in `tau_vis_list` must be >= `tau_0`.")
        mode_amplitudes_at_tau = Cn * np.exp(-(tau_val - tau_0_val) * inv_tau_modes)
        profiles_dict[tau_fixed] = j0_matrix.T @ mode_amplitudes_at_tau

    return phi_grid, profiles_dict


NMR_SemiA_sphere_dimless.__version__ = __version__
