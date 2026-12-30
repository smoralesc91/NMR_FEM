from __future__ import annotations
import math
import warnings
import numpy as np
import scipy.optimize as opt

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
    Singularity-free characteristic function for the 1D factor of the cubic
    Brownstein–Tarr eigenvalue problem with Robin BC:

        h(ε) = ε sin(ε) - κ cos(ε)

    where κ = R ρ / D and R is the cube half-side (Ω = [-R, R]^3).
    """
    return eps * math.sin(eps) - kappa * math.cos(eps)


def _find_root_i(
    kappa: float,
    i: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> float:
    """
    Compute the `i`-th (1-based) positive root of ε sin(ε) - κ cos(ε) = 0
    in ((i-1)π, (i - 1/2)π) using singularity-free atan transformations
    and Brent's method.
    """
    finfo = np.finfo(float)
    rtol = max(tol, 4.0 * finfo.eps)
    xtol = max(tol, 1e-15)
    half_pi = 0.5 * math.pi

    if i == 1:
        if kappa < 1e-15:
            # Asymptotic expansion exact to float64 precision for kappa < 1e-15
            return math.sqrt(kappa) * (1.0 - kappa / 6.0)

        def f1(u: float) -> float:
            return u - math.atan(kappa / u)

        sk = math.sqrt(kappa)
        a1 = 0.5 * min(sk, half_pi)
        b1 = min(1.01 * sk, half_pi)
        if f1(b1) <= 0.0:
            return b1
        xtol1 = max(min(tol, 1e-14 * a1), finfo.tiny)
        return opt.brentq(f1, a1, b1, xtol=xtol1, rtol=rtol, maxiter=maxiter)

    base = (i - 1) * math.pi

    def fi(u: float) -> float:
        return u - math.atan(kappa / (base + u))

    if fi(half_pi) <= 0.0:
        u = half_pi
    else:
        u = opt.brentq(fi, 0.0, half_pi, xtol=xtol, rtol=rtol, maxiter=maxiter)
    return base + u


def _find_roots_bracketed(
    kappa: float,
    n_terms: int,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> np.ndarray:
    """
    Find the first `n_terms` positive roots of ε sin(ε) - κ cos(ε) = 0
    within ((i-1)π, (i - 1/2)π), i=1..n_terms.
    """
    kappa = float(kappa)
    if kappa <= 0.0:
        raise ValueError("`kappa` must be > 0.")
    if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or int(n_terms) < 1:
        raise ValueError("`n_terms` must be an integer >= 1.")
    n_terms = int(n_terms)
    tol = float(tol)

    roots = np.empty(n_terms, dtype=float)
    for i in range(1, n_terms + 1):
        roots[i - 1] = _find_root_i(kappa, i, tol=tol, maxiter=maxiter)
    return roots


def _modal_intensity_scalar(eps_i: float, kappa: float) -> float:
    """
    Scalar cancellation-free algebraic 1D planar modal intensity:

        I_n^(1D) = 2 κ² / [ ε_n² (ε_n² + κ (κ + 1)) ]
    """
    e2 = eps_i * eps_i
    if kappa > 1e4:
        return 2.0 / (e2 * ((eps_i / kappa) ** 2 + 1.0 + 1.0 / kappa))
    r_ke = kappa / eps_i
    return 2.0 * (r_ke * r_ke) / (e2 + kappa * (kappa + 1.0))


def _modal_intensities(eps: np.ndarray, kappa: float) -> np.ndarray:
    """
    Cancellation-free algebraic 1D planar modal intensities:

        I_n^(1D) = 2 κ² / [ ε_n² (ε_n² + κ (κ + 1)) ]

    Switched to an overflow-safe equivalent form for κ > 1e4.
    """
    eps = np.asarray(eps, dtype=float)
    eps2 = eps**2
    if kappa > 1e4:
        return 2.0 / (eps2 * ((eps / kappa) ** 2 + 1.0 + 1.0 / kappa))
    return 2.0 * (kappa / eps) ** 2 / (eps2 + kappa * (kappa + 1.0))


def cj_cube_1d(eps, kappa=None) -> np.ndarray:
    """
    Compute the 1D coefficients c_j = I_j^(1D) / 2 tabulated in Ögren et al. (2019).

    If `kappa` is provided, uses the cancellation-free algebraic formula for
    nonzero eigenvalues. For the full 3D cubic magnetization decay, use:

        M_cube(t) / M(0) = exp(-(t - t_0) / T2B) * [Σ_j 2 c_j exp(-(t - t_0) / T_j^(1D))]^3
    """
    eps_arr = np.asarray(eps, dtype=float)
    out = np.empty_like(eps_arr, dtype=float)
    zero_mask = eps_arr == 0.0
    out[zero_mask] = 0.5
    nz = ~zero_mask
    if np.any(nz):
        if kappa is not None:
            kappa_val = float(kappa)
            if kappa_val <= 0.0:
                raise ValueError("`kappa` must be > 0 when nonzero eigenvalues are provided.")
            out[nz] = 0.5 * _modal_intensities(eps_arr[nz], kappa_val)
        else:
            e = eps_arr[nz]
            out[nz] = (2.0 * np.sin(e) ** 2) / (e * (2.0 * e + np.sin(2.0 * e)))
    return out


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
    Incrementally compute 1D factor eigenmodes (ε_i, 1/T_i^(1D), I_i^(1D)) until
    the rigorous 3D remainder upper bound at `dt_min` satisfies:

        3 (max(0, 1 - Σ I_i^(1D)) + 4 ε_mach) * exp(-dt_min * (D (i π / R)² + 1/T2B)) <= tol

    Note that `rates_1d` excludes `invT2B` because bulk relaxation applies once
    to the cubed 3D product.
    """
    eps_mach = float(np.finfo(float).eps)
    inv_R2 = 1.0 / (R * R)

    eps_list: list[float] = []
    rates_1d_list: list[float] = []
    I_list: list[float] = []

    sum_I = 0.0
    comp = 0.0  # Kahan summation compensation
    converged = False

    for i in range(1, max_terms + 1):
        eps_i = _find_root_i(kappa, i, tol=root_tol, maxiter=maxiter)
        I_i = _modal_intensity_scalar(eps_i, kappa)
        rate_1d_i = D * (eps_i * eps_i) * inv_R2

        eps_list.append(eps_i)
        rates_1d_list.append(rate_1d_i)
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
        err_bound = (
            3.0 * (max(0.0, 1.0 - sum_I) + 4.0 * eps_mach) * math.exp(-dt_min * rate_next_lb)
        )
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
        np.array(rates_1d_list, dtype=float),
        np.array(I_list, dtype=float),
    )


def _spatial_coeffs(eps: np.ndarray) -> np.ndarray:
    """
    1D spatial amplitude coefficients for the cubic Brownstein–Tarr profile:

        C_n = 2 sin(ε_n) / (ε_n + sin(ε_n) cos(ε_n))

    Uses a Taylor ratio for |ε_n| < 5e-2 (yielding C_n = 1 identically at ε_n = 0).
    """
    eps = np.asarray(eps, dtype=float)
    out = np.empty_like(eps, dtype=float)
    small = np.abs(eps) < 5e-2
    if np.any(small):
        e = eps[small]
        e2 = e**2
        num_t = 1.0 - e2 / 6.0 + (e2**2) / 120.0 - (e2**3) / 5040.0
        den_t = 1.0 - e2 / 3.0 + (e2**2) / 15.0 - 2.0 * (e2**3) / 315.0
        out[small] = num_t / den_t
    if np.any(~small):
        e = eps[~small]
        out[~small] = 2.0 * np.sin(e) / (e + np.sin(e) * np.cos(e))
    return out


def NMR_SemiA_cube(
    half_side=1.0,                   # [m] cube half-side R > 0 (Ω = [-R, R]^3, side 2R)
    T2B=1.0,                         # [s] bulk transverse relaxation; set <=0 or None to disable
    diffusion=1.0,                   # [m^2/s] self/effective diffusion coefficient D > 0
    rho=1.0,                         # [m/s] surface relaxivity (transverse)
    B_0=0.05, Temp=303.15, fluid='water',  # used only if mag_sat() is available
    n_terms=50,                      # number of 1D eigenmodes (or None for adaptive mode with default tol=1e-12)
    t_0=0.0, t_f=1.0, dt=1e-2,       # [s] time window and step (uniform)
    volume_=True,                    # if True: return M(t)=V⟨m⟩_V; else: volume-averaged ⟨m⟩_V
    normalize=False,                 # if True: normalize by analytical equilibrium scale (M0 or V*M0)
    return_data='all',               # 'all' | 'time-mag' | 'mag_amounts' | 'mag_assemble'
    progress=False,                  # use tqdm if available (cosmetic only)
    *,
    t_array=None,                    # optional 1D array of physical times [s] (overrides t_f, dt)
    renormalize_intensities=False,   # if True: rescale truncated 1D A_n so Σ A_n = 1
    tol=None,                        # optional absolute truncation error tolerance (enables adaptive mode)
    max_terms=10_000,                # safety cap on 1D eigenmodes in adaptive mode
):
    """
    Semi-analytic Brownstein–Tarr solution for a 3D cubic pore Ω = [-R, R]^3
    (side 2R, V = 8 R^3, S/V = 3/R) with Robin boundary condition and optional
    bulk relaxation T2B.

    Physics
    -------
    By separation of variables in Cartesian coordinates:

        ⟨m⟩_V(t) / M0 = exp(-(t - t_0)/T2B) * [ Σ_n A_n exp(-(t - t_0)/T_n) ]^3

    where `eps`, `Tn`, and `An` returned by `return_data='all'` are the **1D
    factor** eigenvalues, surface-diffusion modal times, and modal intensities:
    - κ = R ρ / D
    - ε_n solve: ε_n sin(ε_n) - κ cos(ε_n) = 0, ε_n ∈ ((n-1)π, (n-1/2)π)
    - 1D modal times: T_n = R² / (D ε_n²)   (excludes T2B; np.inf when κ = 0)
    - 1D modal intensities: A_n = 2 c_n = 2 κ² / [ ε_n² (ε_n² + κ (κ + 1)) ]
      (for any 3D mode triplet (l, m, n), amplitude is A_l A_m A_n and decay rate
      is 1/T_l + 1/T_m + 1/T_n + 1/T2B; the fundamental 3D intensity is A_1^3).

    Series Truncation (Option A — backward compatible)
    ---------------------------------------------------
    - Default (`tol=None`, integer `n_terms`): keeps exactly `n_terms` 1D modes.
    - Adaptive mode (`tol` provided, or `n_terms=None` which defaults `tol=1e-12`):
      increments 1D modes until the rigorous 3D remainder bound at the smallest
      positive elapsed time satisfies <= `tol` (capped at `max_terms` with a
      RuntimeWarning), and sets the exact analytical value ⟨m⟩_V(t_0) / M0 = 1
      at elapsed time 0.

    Returns
    -------
    If return_data == 'all':
        (t, mag_amounts, eps, Tn, An, mag_assemble)
    If return_data == 'time-mag': (t, mag_amounts)
    If return_data == 'mag_amounts': mag_amounts
    If return_data == 'mag_assemble': float
    """
    R = float(half_side)
    if R <= 0.0:
        raise ValueError("`half_side` must be > 0.")
    D = float(diffusion)
    if D <= 0.0:
        raise ValueError("`diffusion` must be > 0 for the BT cubic model.")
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

    V = 8.0 * (R**3)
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
        Tn = np.array([np.inf], dtype=float)  # 1D surface-diffusion modal time
        An = np.array([1.0], dtype=float)
        m_norm = np.exp(-elapsed * invT2B)
    else:
        if adaptive:
            pos = elapsed > 0.0
            dt_min = float(np.min(elapsed[pos])) if np.any(pos) else None
            eps, rates_1d, An = _find_modes_adaptive(
                kappa, R, D, invT2B, dt_min, tol_val, max_terms_val
            )
        else:
            eps = _find_roots_bracketed(kappa, n_terms=n_terms)
            rates_1d = D * (eps**2) / (R**2)
            An = _modal_intensities(eps, kappa)

        Tn = 1.0 / rates_1d

        if renormalize_intensities:
            sum_An = float(np.sum(An))
            if sum_An == 0.0:
                raise ZeroDivisionError(
                    "Sum of 1D modal amplitudes is zero. Check physical parameters or n_terms."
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
            m_1d = np.empty(nt, dtype=float)
            iterator = tqdm(range(nt), desc="Semi-analytic (cube)", unit="step", total=nt)
            for i in iterator:
                m_1d[i] = float(np.sum(An * np.exp(-elapsed[i] * rates_1d)))
        else:
            decay_1d = np.exp(-np.outer(elapsed, rates_1d))
            m_1d = decay_1d @ An

        # Bulk relaxation applies ONCE to the 3D cubed product
        m_norm = np.exp(-elapsed * invT2B) * (m_1d**3)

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
    half_side,
    t0,
    n_points_x,
    t_vis_list,
    B_0=0.05,
    Temp=303.15,
    fluid='water',
    *,
    T2B=None,
    M0=None,
    normalize=False,
    mode='centerline',
    symmetric=False,
    verbose=False,
):
    """
    Calculate the spatially-resolved magnetization profile inside a cubic pore
    Ω = [-R, R]^3 from the 1D factor eigenmodes (`eps`, `Tn` from `NMR_SemiA_cube`):

        f(x, t) = Σ_n C_n * cos(ε_n * x / R) * exp(-(t - t0) / Tn)
        M(x, y, z, t) = M0 * exp(-(t - t0) / T2B) * f(x, t) * f(y, t) * f(z, t)

    Supported `mode` values:
    - 'centerline': M(x, 0, 0, t), 1D array of shape (n_points_x,)
    - 'diagonal'  : M(x, x, x, t), 1D array of shape (n_points_x,)
    - '1d_factor' : M0 * f(x, t), 1D array of shape (n_points_x,) (excludes T2B)
    - '3d'        : M(x, y, z, t), 3D array of shape (n_points_x, n_points_x, n_points_x)
    """
    if mode not in ('centerline', 'diagonal', '1d_factor', '3d'):
        raise ValueError("`mode` must be one of 'centerline', 'diagonal', '1d_factor', '3d'.")

    R_val = float(half_side)
    if R_val <= 0.0:
        raise ValueError("`half_side` must be > 0.")
    if isinstance(n_points_x, bool) or not isinstance(n_points_x, (int, np.integer)) or int(n_points_x) < 2:
        raise ValueError("`n_points_x` must be an integer >= 2.")
    n_x = int(n_points_x)

    eps_arr = np.asarray(eps, dtype=float)
    Tn_arr = np.asarray(Tn, dtype=float)
    if eps_arr.ndim != 1 or Tn_arr.ndim != 1 or eps_arr.size == 0 or eps_arr.shape != Tn_arr.shape:
        raise ValueError("`eps` and `Tn` must be non-empty 1D arrays with the same shape.")

    t0_val = float(t0)
    invT2B = 0.0 if (T2B is None or T2B <= 0.0) else 1.0 / float(T2B)

    if normalize:
        M0_eff = 1.0
    elif M0 is not None:
        M0_eff = float(M0)
    else:
        M0_eff = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0

    if verbose:
        print(
            f"Calculating cubic spatial profile (mode={mode!r}) using {len(eps_arr)} "
            f"1D modes (M0={M0_eff:.2e})."
        )

    Cn = _spatial_coeffs(eps_arr)
    x_grid = np.linspace(-R_val, R_val, n_x) if symmetric else np.linspace(0.0, R_val, n_x)
    cos_matrix = np.cos(np.outer(eps_arr / R_val, x_grid))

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
        elapsed_t = t_val - t0_val
        amp_t = Cn * np.exp(-elapsed_t * inv_Tn)
        f_x = cos_matrix.T @ amp_t
        if mode == '1d_factor':
            profiles_dict[t_fixed] = M0_eff * f_x
        else:
            bulk = math.exp(-elapsed_t * invT2B)
            if mode == 'centerline':
                f_0 = float(np.sum(amp_t))
                profiles_dict[t_fixed] = M0_eff * bulk * f_x * (f_0**2)
            elif mode == 'diagonal':
                profiles_dict[t_fixed] = M0_eff * bulk * (f_x**3)
            else:  # '3d'
                profiles_dict[t_fixed] = M0_eff * bulk * np.einsum('i,j,k->ijk', f_x, f_x, f_x)

    return x_grid, profiles_dict


NMR_SemiA_cube.__version__ = __version__
