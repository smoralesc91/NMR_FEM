from __future__ import annotations
import numpy as np
import mpmath
import scipy.optimize as opt

__version__ = "1.7-spatial-profile"

try:
    # Optional: user-provided equilibrium magnetization function
    from Functions_NMR import mag_sat
except Exception:
    mag_sat = None

def _g_eps(eps: float, kappa: float) -> float:
    """
    Root function for the spherical Brownstein–Tarr eigenvalue problem with Robin BC:

        g(ε) = 1 - ε cot(ε) - κ

    where κ = R ρ / D is the dimensionless surface relaxivity.
    """
    return 1.0 - eps * float(mpmath.cot(eps)) - kappa


def _find_roots_bracketed(kappa: float,
                          n_terms: int,
                          tol: float = 1e-10,
                          maxiter: int = 200) -> np.ndarray:
    """
    Find the first `n_terms` positive roots of g(ε)=0 within ((i-1)π, iπ), i=1..n_terms.
    Uses Brent's method with tiny endpoint shifts to avoid poles of cot(ε).
    Falls back to mpmath.findroot if initial bracketing fails.
    """
    roots = []
    for i in range(1, n_terms + 1):
        a = (i - 1) * np.pi + 1e-12   # avoid singularity at (i-1)π
        b = i * np.pi - 1e-12         # avoid singularity at iπ

        def g(x):  # lightweight local function using numpy trig
            return 1.0 - x / np.tan(x) - kappa

        fa, fb = g(a), g(b)
        if fa * fb > 0.0:
            # try the midpoint to re-bracket
            mid = 0.5 * (a + b)
            fm = g(mid)
            if fa * fm < 0:
                b, fb = mid, fm
            elif fm * fb < 0:
                a, fa = mid, fm
            else:
                # safeguarded Newton via mpmath
                r = float(mpmath.findroot(lambda x: _g_eps(x, kappa), (mid,)))
                roots.append(r)
                continue

        r = opt.brentq(lambda x: 1.0 - x / np.tan(x) - kappa, a, b, xtol=tol, maxiter=maxiter)
        roots.append(r)
    return np.array(roots, dtype=float)


def NMR_SemiA_sphere(
    radius=1.0,                      # [m] pore radius R > 0
    T2B=1.0,                         # [s] bulk transverse relaxation; set <=0 or None to disable
    diffusion=1.0,                   # [m^2/s] self/effective diffusion coefficient D > 0
    rho=1.0,                         # [m/s] surface relaxivity (transverse)
    B_0=0.05, Temp=303.15, fluid='water',  # used only if mag_sat() is available
    n_terms=50,                      # number of eigenmodes kept in the truncated series
    t_0=0.0, t_f=1.0, dt=1e-2,       # [s] time window and step (uniform)
    volume_=True,                    # if True: return M(t)=V⟨m⟩_V; else: volume-averaged ⟨m⟩_V
    normalize=False,                 # if True: scale output so that signal at t_0 equals 1
    return_data='all',               # 'all' | 'time-mag' | 'mag_amounts' | 'mag_assemble'
    progress=False                   # use tqdm if available (cosmetic only)
):
    """
    Semi-analytic Brownstein–Tarr solution for a spherical pore with Robin boundary
    condition and optional bulk relaxation T2B. Closed-form eigen-expansion (no mesh).

    Physics
    -------
    - κ = R ρ / D
    - Eigenvalues ε_n solve: 1 - ε_n cot(ε_n) - κ = 0, n=1..N
    - Modal decays: 1/T_n = D ε_n^2 / R^2 + 1/T2B  (with 1/T2B = 0 if T2B<=0 or None)
    - Spherical amplitudes:
        A_n = 6 * (sin ε_n - ε_n cos ε_n)^2 / [ ε_n^3 ( ε_n - sin ε_n cos ε_n ) ]
    - Volume-averaged magnetization (up to M0):
        ⟨m⟩_V(t) = Σ_n A_n exp( - (t - t_0) / T_n )

    Scaling & Output
    ----------------
    - If mag_sat() is available: M0 = mag_sat(B_0, Temp, fluid); else M0 = 1.
    - If volume_=True, return absolute amount:  M(t) = V ⟨m⟩_V(t),  V = 4πR^3/3
      Otherwise, return volume-averaged ⟨m⟩_V(t).
    - If normalize=True, rescale the computed time series so that m(t_0) = 1 (output in [0,1]).

    Returns
    -------
    If return_data == 'all':
        (t, mag_amounts, eps, Tn, An, mag_assemble)
        - t : time samples
        - mag_amounts : ⟨m⟩_V(t) or M(t) depending on `volume_` and `normalize`
        - eps : eigenvalues ε_n
        - Tn : modal times T_n
        - An : modal amplitudes (no ΣA_n renormalization)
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
    invT2B = 0.0 if (T2B is None or T2B <= 0.0) else 1.0 / float(T2B)

    # --- Geometry and κ
    V = (4.0 / 3.0) * np.pi * R**3
    kappa = R * rho_val / D

    # --- Equilibrium magnetization M0 (absolute scaling, optional)
    try:
        M0 = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0
    except Exception:
        M0 = 1.0

    # --- Time grid
    nt = int(round((t_f - t_0) / dt)) + 1
    if nt < 2:
        raise ValueError("Time grid must contain at least 2 points. Check t_0, t_f, dt.")
    t = np.linspace(t_0, t_f, nt)

    # --- Eigenvalues ε_n, modal times T_n, modal amplitudes A_n, and signal
    if kappa == 0.0:
        # Pure bulk relaxation (no surface sink): uniform single mode ε_1 = 0, A_1 = 1
        eps = np.array([0.0], dtype=float)
        Tn = np.array([np.inf if invT2B == 0.0 else 1.0 / invT2B], dtype=float)
        An = np.array([1.0], dtype=float)
        mag_amounts = M0 * np.exp(-(t - t_0) * invT2B)
    else:
        eps = _find_roots_bracketed(kappa, n_terms=n_terms)
        Tn = 1.0 / (D * (eps**2) / R**2 + invT2B)

        sin_eps, cos_eps = np.sin(eps), np.cos(eps)
        num = (sin_eps - eps * cos_eps) ** 2
        denom = eps**3 * (eps - sin_eps * cos_eps)
        An = 6.0 * num / denom

        # --- Time evaluation (with optional tqdm)
        use_tqdm = False
        if progress:
            try:
                from tqdm import tqdm
                use_tqdm = True
            except Exception:
                use_tqdm = False

        if use_tqdm:
            mag_amounts = np.empty(nt, dtype=float)
            iterator = tqdm(range(nt), desc="Semi-analytic", unit="step", total=nt)
            for i in iterator:
                mag_amounts[i] = M0 * np.sum(An * np.exp(-(t[i] - t_0) / Tn))
        else:
            decay = np.exp(-np.outer(t - t_0, 1.0 / Tn))
            mag_amounts = M0 * (decay @ An)

    # --- Absolute amount vs. volume-averaged
    if volume_:
        mag_amounts = V * mag_amounts  # M(t) = V ⟨m⟩_V(t)

    # --- Optional output normalization to enforce m(t_0)=1
    if normalize:
        m0 = mag_amounts[0]
        if m0 == 0.0:
            raise ZeroDivisionError("First sample is zero; cannot normalize to 1.")
        mag_amounts = mag_amounts / m0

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
    B_0 = 0.05,
    Temp = 303.15,
    fluid = 'water'
):
    """
    Calculates the spatially-resolved magnetization profile M(r, t) at specific times.

    This function assembles the full spatial solution from the pre-computed
    eigenmodes (eps, Tn) based on the Brownstein-Tarr model for a sphere.
    
    The equilibrium magnetization (M0) is calculated internally by attempting
    to import and call `mag_sat` from `Functions_NMR.py`. If this fails,
    M0 defaults to 1.0.

    The solution is given by:
        M(r, t) = M0 * Σ_n C_n * j0(ε_n * r / R) * exp(-(t - t0) / Tn)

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
        A list of specific time points [s] at which to compute the profile.
    B_0 : float, optional
        Magnetic field strength [T]. Used only by `mag_sat`.
    Temp : float, optional
        Temperature [K]. Used only by `mag_sat`.
    fluid : str, optional
        Fluid identifier string. Used only by `mag_sat`.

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
    
    # --- Equilibrium magnetization M0 (absolute scaling, optional)
    try:
        M0 = float(mag_sat(B_0, Temp, fluid)) if callable(mag_sat) else 1.0
    except Exception:
        M0 = 1.0

    print(f"Calculating spatial profile M(r, t) using {len(eps)} modes (M0={M0:.2e}).")

    # --- Calculate Spatial Amplitude Coefficients (C_n) ---
    # C_n = 2 * (sin(ε_n) - ε_n*cos(ε_n)) / (ε_n - sin(ε_n)*cos(ε_n))
    sin_eps = np.sin(eps)
    cos_eps = np.cos(eps)
    Cn_denom = eps - sin_eps * cos_eps
    Cn_num = 2.0 * (sin_eps - eps * cos_eps)

    # Initialize C_n and handle potential (though unlikely) division by zero
    Cn = np.zeros_like(Cn_denom)
    valid_idx = Cn_denom != 0.0
    Cn[valid_idx] = Cn_num[valid_idx] / Cn_denom[valid_idx]

    # --- Define Local Helper Function for Spherical Bessel j_0 ---
    def j0(x):
        """Zeroth-order spherical Bessel function, j_0(x) = sin(x)/x."""
        x = np.asarray(x)
        # Use np.where to handle the singularity at x=0 (limit is 1.0)
        return np.where(x == 0.0, 1.0, np.sin(x) / x)

    # --- Define Spatial (Radial) Grid ---
    r_grid = np.linspace(0.0, R, int(n_points_r))

    # --- Assemble and Store Profiles ---
    # Pre-compute the Bessel function matrix (time-independent)
    j0_args = np.outer(eps / R, r_grid)
    j0_matrix = j0(j0_args)  # Shape: (n_terms, n_points_r)
    
    profiles_dict = {}
    
    for t_fixed in t_vis_list:
        # Calculate time-dependent part (n_terms,)
        mode_amplitudes_at_t = Cn * np.exp(-(t_fixed - t0) / Tn)
        
        # Sum over modes (n) using matrix-vector product
        # M0 is now the locally computed equilibrium magnetization
        M_field_r = M0 * (j0_matrix.T @ mode_amplitudes_at_t)
        
        # Store the computed profile
        profiles_dict[t_fixed] = M_field_r
            
    return r_grid, profiles_dict


# Expose version for easy tracking
NMR_SemiA_sphere.__version__ = __version__