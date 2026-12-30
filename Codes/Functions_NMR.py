import math
from collections.abc import Mapping
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import scipy.optimize as opt
from tabulate import tabulate
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

__version__ = "1.2"

def NMR_Functions(__version__):
    pass

NMR_Functions.__version__ = __version__

########################################################################
# Normalize results data
def normalize_results(data, method="minmax"):
    '''
    Normalize an array-like signal using ``method``:
    - ``"minmax"`` (default): ``(x - min) / (max - min)``, returning zeros if constant.
    - ``"initial"``: ``x / x[0]``.
    - ``"max"``: ``x / max(|x|)``, returning zeros if identically zero.

    Return: norm_data
    '''
    vector = np.asarray(data, dtype=float)
    if vector.size == 0:
        raise ValueError("`data` must be non-empty.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("`data` must contain only finite values.")

    if method == "minmax":
        min_val = float(np.min(vector))
        max_val = float(np.max(vector))
        span = max_val - min_val
        if span == 0.0:
            return np.zeros_like(vector, dtype=float)
        return (vector - min_val) / span
    if method == "initial":
        v0 = float(vector.ravel()[0])
        if v0 == 0.0:
            raise ValueError("Cannot normalize by initial value 0.0.")
        return vector / v0
    if method == "max":
        max_abs = float(np.max(np.abs(vector)))
        if max_abs == 0.0:
            return np.zeros_like(vector, dtype=float)
        return vector / max_abs
    raise ValueError(f"Unsupported normalization method '{method}'. Use 'minmax', 'initial', or 'max'.")

########################################################################
# Fit data
def T2star_fit(time_data, data, p0=None):
    '''
    Fit ``a * exp(-(t - t[0]) / T2star)`` to 1D decay data.

    Return: float (fitted T2star)
    '''
    t = np.asarray(time_data, dtype=float).ravel()
    y = np.asarray(data, dtype=float).ravel()
    if t.shape != y.shape:
        raise ValueError(f"Shape mismatch: time_data {t.shape} != data {y.shape}")
    if t.size < 2:
        raise ValueError("At least 2 data points are required for T2star_fit.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("`time_data` and `data` must contain only finite values.")

    t_span = float(np.ptp(t))
    if t_span <= 0.0:
        raise ValueError("`time_data` must span a positive interval.")

    dt = t - t[0]
    y_scale = float(np.max(np.abs(y)))
    if y_scale == 0.0:
        raise ValueError("`data` cannot be identically zero.")
    y_scaled = y / y_scale

    if p0 is None:
        a0 = float(y_scaled[0]) if y_scaled[0] != 0.0 else 1.0
        y_max = float(np.max(y_scaled))
        fallback_b0 = max(t_span / 2.0, 1e-6)
        if y_max > 0.0:
            pos = y_scaled > 0.05 * y_max
            if np.count_nonzero(pos) >= 2 and float(np.ptp(dt[pos])) > 0.0:
                slope, _ = np.polyfit(dt[pos], np.log(y_scaled[pos]), 1)
                if math.isfinite(slope) and slope < 0.0:
                    b0 = max(-1.0 / float(slope), np.finfo(float).tiny)
                else:
                    b0 = fallback_b0
            else:
                b0 = fallback_b0
        else:
            b0 = fallback_b0
        p0_scaled = [a0, b0]
    else:
        p0_arr = np.asarray(p0, dtype=float).ravel()
        if p0_arr.shape != (2,) or not np.all(np.isfinite(p0_arr)) or p0_arr[1] <= 0.0:
            raise ValueError("`p0` must contain 2 finite entries with p0[1] > 0.")
        p0_scaled = [float(p0_arr[0]) / y_scale, float(p0_arr[1])]

    def exp_function(x, a, b):
        return a * np.exp(-x / b)

    popt, _ = opt.curve_fit(
        exp_function,
        dt,
        y_scaled,
        p0=p0_scaled,
        bounds=([-np.inf, np.finfo(float).tiny], [np.inf, np.inf]),
        maxfev=10000,
    )
    return float(popt[1])

########################################################################
# Calculating conventional T2star
def T2star_conventional(T2B, rho, SVratio):
    '''
    Return: T_2star
    '''
    rho_val = float(rho)
    sv_val = float(SVratio)
    if not math.isfinite(rho_val) or rho_val < 0.0:
        raise ValueError("`rho` must be finite and >= 0.")
    if not math.isfinite(sv_val) or sv_val < 0.0:
        raise ValueError("`SVratio` must be finite and >= 0.")

    if T2B is None:
        inv_T2B = 0.0
    else:
        T2B_val = float(T2B)
        if math.isnan(T2B_val) or (math.isinf(T2B_val) and T2B_val < 0.0):
            raise ValueError("`T2B` must not be NaN or negative infinity.")
        inv_T2B = 0.0 if (T2B_val <= 0.0 or math.isinf(T2B_val)) else 1.0 / T2B_val

    inv_rate = inv_T2B + rho_val * sv_val
    if inv_rate == 0.0:
        return math.inf
    return 1.0 / inv_rate

########################################################################
# Calculating analytical surface area and volume ratio
def SV_ratio_analytical(radius, aspect_ratio=1.0):
    '''
    Return: S, V, SVratio
    '''
    r = float(radius)
    ar = float(aspect_ratio)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError("`radius` must be finite and > 0.")
    if not math.isfinite(ar) or ar <= 0.0:
        raise ValueError("`aspect_ratio` must be finite and > 0.")

    if ar == 1.0:
        S = 4.0 * np.pi * r**2
        V = 4.0 * np.pi * r**3 / 3.0
    else:
        a = r
        b = r * ar
        V = 4.0 * np.pi * a * b * b / 3.0
        if ar < 1.0:
            # Prolate spheroid (a > b = c)
            e = math.sqrt((a - b) * (a + b)) / a
            S = 2.0 * np.pi * b**2 * (1.0 + (a / (b * e)) * math.asin(e))
        else:
            # Oblate spheroid (b = c > a)
            e = math.sqrt((b - a) * (b + a)) / b
            S = 2.0 * np.pi * b**2 * (1.0 + ((a / b) ** 2 / e) * math.atanh(e))

    return float(S), float(V), float(S / V)
    
########################################################################
# Calculating magnetic saturation (Curie's law)
# Global constants (CODATA 2018)
AVOGADRO_NUMBER = 6.02214076e23
H_PLANCK = 6.62607015e-34
H_BAR = H_PLANCK / (2.0 * np.pi)
K_BOLTZMANN = 1.380649e-23
GAMMA = 267.52218744e6
    
# Fluid properties
FLUID_PROPERTIES = {
    'water': {'number_hydrogen': 2., 'mol_weight': 18.0153e-3, 'density': 9.97e2},
    'oil': {'number_hydrogen': 12., 'mol_weight': 72.151e-3, 'density': 6.26e2},
    'gas': {'number_hydrogen': 4., 'mol_weight': 16.04e-3, 'density': 6.56e-1}
    }
    
def mag_sat(B_0, Temp, fluid):
    if B_0 is None or Temp is None or fluid is None:
        return 1.0
        
    if fluid not in FLUID_PROPERTIES:
        raise ValueError("Fluid must be 'water', 'oil', or 'gas'")

    B_0_val = float(B_0)
    Temp_val = float(Temp)
    if not math.isfinite(B_0_val) or B_0_val < 0.0:
        raise ValueError("`B_0` must be finite and >= 0.")
    if not math.isfinite(Temp_val) or Temp_val <= 0.0:
        raise ValueError("`Temp` must be finite and > 0.")
        
    properties = FLUID_PROPERTIES[fluid]
    number_hydrogen = properties['number_hydrogen']
    mol_weight = properties['mol_weight']
    density = properties['density']
        
    proton_density = (number_hydrogen * AVOGADRO_NUMBER * density) / mol_weight
    m_s = (proton_density * B_0_val * (GAMMA**2) * (H_BAR**2)) / (4. * K_BOLTZMANN * Temp_val)
    return float(m_s)

########################################################################
# Mesh statistics
def mesh_statistics(mesh, T2B, rho):
    try:
        from dolfin import Expression, assemble, dx, ds, Constant, MPI
    except ImportError as exc:
        raise ImportError(
            "mesh_statistics() requires legacy FEniCS ('dolfin') to be installed."
        ) from exc

    dim = mesh.topology().dim()
    for d in range(dim + 1):
        mesh.init(d)
    comm = mesh.mpi_comm()

    if dim == 1:
        r2 = Expression('x[0]*x[0]', degree=3)
        volume_mesh = float(assemble(4 * np.pi * r2 * dx(mesh)))
        surface_mesh = float(assemble(4 * np.pi * r2 * ds(mesh)))
    else:
        volume_mesh = float(assemble(Constant(1) * dx(mesh)))
        surface_mesh = float(assemble(Constant(1) * ds(mesh)))

    if volume_mesh <= 0.0:
        raise ValueError("Mesh volume must be positive.")

    surface_volume_ratio = surface_mesh / volume_mesh
    hmin = float(MPI.min(comm, mesh.hmin()))
    hmax = float(MPI.max(comm, mesh.hmax()))

    def _num_entities_global(d):
        return int(mesh.num_entities_global(d)) if 0 <= d <= dim else 0

    if MPI.rank(comm) == 0:
        mesh_data = [
            ["hmin", f"{hmin:.4e}"],
            ["hmax", f"{hmax:.4e}"],
            ["num. cells", _num_entities_global(dim)],
            ["num. edges", _num_entities_global(1)],
            ["num. entities 0d", _num_entities_global(0)],
            ["num. entities 1d", _num_entities_global(1)],
            ["num. entities 2d", _num_entities_global(2)],
            ["num. entities 3d", _num_entities_global(3)],
            ["num. faces", _num_entities_global(2)],
            ["num. facets", _num_entities_global(dim - 1)],
            ["num. vertices", _num_entities_global(0)],
            ["Mesh Volume", f"{volume_mesh:.4e} [m^3]"],
            ["Mesh Surface area", f"{surface_mesh:.4e} [m^2]"],
            ["Mesh Surface to Volume ratio", f"{surface_volume_ratio:.4e} [m^-1]"],
            ["T2star conventional", f"{T2star_conventional(T2B, rho, surface_volume_ratio):.4e} [s]"]
        ]

        print(tabulate(mesh_data, headers=["Mesh statistics", ""], tablefmt="github"))

########################################################################
# Brownstein-Tarr number
def BrownsteinTarr_number(r, rho, D, text=True):
    '''
    Return: kappa, kappa_regime
    '''
    r_val = float(r)
    rho_val = float(rho)
    D_val = float(D)
    if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError("`r` must be finite and >= 0.")
    if not math.isfinite(rho_val) or rho_val < 0.0:
        raise ValueError("`rho` must be finite and >= 0.")
    if not math.isfinite(D_val) or D_val <= 0.0:
        raise ValueError("`D` must be finite and > 0.")

    kappa = (r_val * rho_val) / D_val
    if kappa <= 1:
        kappa_regime = 'Fast diffusion'
    elif kappa <= 10:
        kappa_regime = 'Intermediate diffusion'
    else:
        kappa_regime = 'Slow diffusion'

    if text:
        table = [["Pore [m]", "Regime", "Kappa"],
                 [f"{r_val:.2e}", kappa_regime, f"{kappa:.4f}"]]
        print(tabulate(table, headers="firstrow", tablefmt="github"))

    return kappa, kappa_regime

########################################################################

def compute_error_metrics(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    *,
    t: Optional[Union[np.ndarray, list]] = None,
    tol: float = 1e-12,
    table: bool = False,
    digits: int = 6
) -> Dict[str, Union[int, float]]:
    """
    Computes comprehensive error metrics for physical signal analysis with optional
    time-domain weighting for continuous signals.
    
    This function calculates absolute and relative error metrics suitable for comparing
    continuous signals, particularly in applications like NMR spectroscopy, where 
    signals may be sampled at non-uniform time intervals. The metrics include 
    functional norms (L1, L2, L∞) and statistical measures (MAE, RMSE, R²).
    
    Parameters
    ----------
    y_true : array-like
        Ground truth signal values. Can be 1D or 2D array (will be flattened).
        Must contain finite numerical values.
    y_pred : array-like
        Predicted or reconstructed signal values. Must have same shape as y_true.
    t : array-like, optional
        Time vector corresponding to signal samples. Required for weighted metrics 
        with non-uniform sampling. When provided, metrics are computed using 
        trapezoidal integration weights. Must be strictly increasing. 
        If None, uniform sampling is assumed.
    tol : float, default=1e-12
        Numerical tolerance to prevent division by zero in relative error calculations.
    table : bool, default=False
        If True, prints a formatted table summarizing all computed metrics.
    digits : int, default=6
        Number of decimal digits displayed in the output table (when table=True).
    
    Returns
    -------
    dict
        Dictionary containing the following error metrics:
        
        **Basic Information**
        count : int
            Number of valid (finite) data points used for calculations.
        
        **Absolute Error Metrics**
        MAE : float
            Mean Absolute Error - average of absolute errors (weighted if t provided).
        RMSE : float
            Root Mean Square Error - square root of average squared errors.
        L1_norm : float
            L1 norm of the error - integral of absolute error over domain.
        L2_norm : float
            L2 norm of the error - square root of integral of squared error.
        Linf_norm : float
            L∞ norm (maximum norm) - maximum absolute error across all points.
        
        **Relative Error Metrics**
        Global_Rel_Error_Pct : float
            Global relative error percentage based on L1 norm:
            ||error||₁ / ||true_signal||₁ × 100%
        Rel_L2 : float
            Relative L2 error (dimensionless):
            ||error||₂ / ||true_signal||₂
        
        **Statistical Measure**
        R2 : float
            Coefficient of determination (R² score) - proportion of variance explained.
            Range: (-∞, 1], where 1 indicates perfect prediction.
    
    Notes
    -----
    1. **Weighting Logic**:
       - When `t` is provided, metrics use trapezoidal integration weights for 
         proper treatment of non-uniform sampling.
       - Integration weights (`w_int`) are used for computing norms (L1, L2).
       - Statistical weights (`w_stat = w_int / sum(w_int)`) are used for averages.
       - For uniform sampling (t=None), all points receive equal weight.
    
    2. **Error Norm Definitions**:
       - L1 norm: ∫|error(t)| dt (approximated by trapezoidal rule)
       - L2 norm: √[∫error(t)² dt] (approximated by trapezoidal rule)
       - L∞ norm: max(|error(t)|) (no weighting applied)
    
    3. **Relative Error Calculations**:
       - Global_Rel_Error_Pct: Compares integrated absolute error to integrated 
         absolute signal magnitude.
       - Rel_L2: Compares integrated squared error to integrated squared signal 
         magnitude.
    
    4. **R² Calculation**:
       - Uses weighted mean and sums when time weights are provided.
       - Standard unweighted formula for uniform sampling.
       - Formula: R² = 1 - SS_res / SS_tot, where SS_res is residual sum of squares
         and SS_tot is total sum of squares about the (weighted) mean.
    
    5. **Robustness Features**:
       - Automatically filters out non-finite values (NaN, inf).
       - Adds tolerance (`tol`) to denominators to avoid division by zero.
       - Handles edge cases with single or few data points.
       - Validates time vector monotonicity.
    
    Examples
    --------
    >>> # Basic usage with uniform sampling
    >>> y_true = [1.0, 2.0, 3.0, 4.0]
    >>> y_pred = [1.1, 1.9, 3.2, 3.8]
    >>> metrics = compute_error_metrics(y_true, y_pred)
    >>> print(f"MAE: {metrics['MAE']:.3f}, R²: {metrics['R2']:.3f}")
    
    >>> # With non-uniform time sampling
    >>> t = [0, 1, 3, 6]  # Non-uniform intervals
    >>> metrics = compute_error_metrics(y_true, y_pred, t=t)
    >>> print(f"L2 norm: {metrics['L2_norm']:.3f}")
    
    >>> # With table display
    >>> metrics = compute_error_metrics(y_true, y_pred, t=t, table=True)
    
    Raises
    ------
    ValueError
        - If y_true and y_pred have different shapes.
        - If no finite data is available after filtering.
        - If t is provided and contains non-increasing values.
        - If t length doesn't match number of valid data points.
    
    See Also
    --------
    numpy.trapezoid : Trapezoidal integration method.
    sklearn.metrics.mean_absolute_error : Similar MAE calculation.
    sklearn.metrics.r2_score : Similar R² calculation.
    """
    
    # ============================================================================
    # DATA VALIDATION AND PREPROCESSING
    # ============================================================================
    
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError("`tol` must be finite and >= 0.")
    if isinstance(digits, bool) or not isinstance(digits, (int, np.integer)) or int(digits) < 0:
        raise ValueError("`digits` must be a non-negative integer.")
    digits_val = int(digits)
    tol = tol_val

    # Convert inputs to 1D float arrays and flatten to ensure consistent processing
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    
    # Validate array dimensions match
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} != y_pred {y_pred.shape}")
    
    # Validate time vector shape and create mask excluding non-finite values
    if t is not None:
        t_arr = np.asarray(t, dtype=float).ravel()
        if t_arr.shape != y_true.shape:
            raise ValueError(
                f"Time vector length ({t_arr.size}) must match data length ({y_true.size})."
            )
        mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(t_arr)
    else:
        t_arr = None
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
    
    # Check if any valid data remains
    if not np.any(mask):
        raise ValueError("No finite data points available for error computation.")
    
    # Apply mask to obtain clean datasets for analysis
    yt = y_true[mask]
    yp = y_pred[mask]
    
    # Compute error vector: prediction - ground truth
    e = yp - yt
    N = len(yt)
    
    # ============================================================================
    # WEIGHT CALCULATION FOR NON-UNIFORM SAMPLING
    # ============================================================================
    
    if t_arr is not None:
        # Extract time values corresponding to valid data points
        t = t_arr[mask]
        
        # Check for strictly increasing time values
        diffs = np.diff(t)
        if np.any(diffs <= 0):
            raise ValueError("Time vector t must contain strictly increasing values.")
        
        # Initialize integration weights array
        dt = np.zeros(N)
        
        # Handle edge cases based on number of points
        if N == 1:
            # Single point: unit weight for integration
            dt[0] = 1.0
        elif N == 2:
            # Two points: trapezoidal rule simplifies to equal halves
            dt[0] = 0.5 * diffs[0]
            dt[1] = 0.5 * diffs[0]
        else:
            # Three or more points: full trapezoidal integration weights
            # Interior points: average of adjacent intervals
            dt[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
            # Boundary points: half of first/last interval
            dt[0] = 0.5 * diffs[0]
            dt[-1] = 0.5 * diffs[-1]
        
        # Integration weights represent the dt for trapezoidal integration
        integration_weights = dt
        
        # Total domain span for normalization
        domain_span = np.sum(integration_weights)
        
        # Statistical weights for computing averages (normalized to sum to 1)
        stat_weights = integration_weights / domain_span
    else:
        # Uniform sampling case: equal weights for all points
        integration_weights = np.ones(N)
        stat_weights = np.ones(N) / N
    
    # ============================================================================
    # ABSOLUTE ERROR METRICS (FUNCTIONAL NORMS)
    # ============================================================================
    
    # L1 norm: ∫|error(t)| dt (trapezoidal approximation)
    # Represents the total absolute error integrated over the domain
    l1_norm = np.sum(np.abs(e) * integration_weights)
    
    # L2 norm squared: ∫error(t)² dt
    l2_sq = np.sum((e**2) * integration_weights)
    
    # L2 norm: √[∫error(t)² dt]
    # Represents the Euclidean distance between signals
    l2_norm = np.sqrt(l2_sq)
    
    # L∞ norm (maximum norm): max|error(t)|
    # Identifies the worst-case error point
    linf_norm = float(np.max(np.abs(e)))
    
    # ============================================================================
    # RELATIVE ERROR METRICS
    # ============================================================================
    
    # Denominator for L1-based relative error: ∫|true_signal(t)| dt
    den_l1 = np.sum(np.abs(yt) * integration_weights)
    
    # Global relative error (L1-based): ||error||₁ / ||true_signal||₁ × 100%
    # Provides percentage error relative to total signal magnitude
    rel_l1_percent = (l1_norm / (den_l1 + tol)) * 100.0
    
    # Denominator for L2-based relative error: √[∫true_signal(t)² dt]
    den_l2 = np.sqrt(np.sum((yt**2) * integration_weights))
    
    # Relative L2 error: ||error||₂ / ||true_signal||₂
    # Dimensionless measure of error relative to signal energy
    rel_l2 = l2_norm / (den_l2 + tol)
    
    # ============================================================================
    # STATISTICAL ERROR METRICS
    # ============================================================================
    
    # Mean Absolute Error (MAE): ∫|error(t)| w_stat dt
    # Weighted average of absolute errors
    mae = np.sum(np.abs(e) * stat_weights)
    
    # Mean Squared Error (MSE): ∫error(t)² w_stat dt
    mse = np.sum((e**2) * stat_weights)
    
    # Root Mean Square Error (RMSE): √MSE
    # Standard deviation of prediction errors
    rmse = np.sqrt(mse)
    
    # ============================================================================
    # COEFFICIENT OF DETERMINATION (R² SCORE)
    # ============================================================================
    
    # Weighted mean of ground truth signal
    yt_mean = np.sum(yt * stat_weights)
    
    # Residual sum of squares (weighted)
    ss_res = np.sum((yt - yp)**2 * stat_weights)
    
    # Total sum of squares (weighted)
    ss_tot = np.sum((yt - yt_mean)**2 * stat_weights)
    
    # R² = 1 - SS_res / SS_tot (with tolerance to avoid division by zero)
    r2 = 1.0 - ss_res / (ss_tot + tol)
    
    # ============================================================================
    # RESULTS COMPILATION
    # ============================================================================
    
    metrics = {
        # Basic information
        "count": int(N),
        
        # Statistical measure
        "R2": float(r2),
        
        # Absolute error metrics
        "MAE": float(mae),
        "RMSE": float(rmse),
        "L1_norm": float(l1_norm),
        "L2_norm": float(l2_norm),
        "Linf_norm": float(linf_norm),
        
        # Relative error metrics
        "Rel_L2": float(rel_l2),
        "Global_Rel_Error_Pct": float(rel_l1_percent),
    }
    
    # ============================================================================
    # OPTIONAL TABLE DISPLAY
    # ============================================================================
    
    if table:
        print("\n" + "=" * 60)
        print("ERROR METRICS SUMMARY")
        print("=" * 60)
        print(f"{'Metric':<30} {'Value':>20}")
        print("-" * 60)
        
        # Display formatting based on metric type
        for key, value in metrics.items():
            if key == "count":
                # Integer formatting for count
                print(f"{key:<30} {int(value):>20}")
            elif key == "R2":
                # R² formatted with requested decimal digits
                print(f"{key:<30} {value:>20.{digits_val}f}")
            elif "Pct" in key:
                # Percentage formatting for relative errors
                print(f"{key:<30} {value:>20.{digits_val}f} %")
            elif "norm" in key or key in ["MAE", "RMSE"]:
                # Scientific notation for norms and absolute errors
                print(f"{key:<30} {value:>20.{digits_val}e}")
            else:
                # Default formatting for other metrics (e.g. Rel_L2)
                print(f"{key:<30} {value:>20.{digits_val}f}")
        
        print("=" * 60)
        print(f"Total points analyzed: {N}")
        if t_arr is not None:
            domain_length = float(t[-1] - t[0]) if len(t) > 1 else 0.0
            print(f"Time domain span: {domain_length:.4f}")
    
    return metrics


########################################################################
def _validate_ilt_peak_inputs(x, y, threshold, decimals):
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.size == 0:
        raise ValueError("`x` and `y` must be non-empty.")
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"Shape mismatch: x {x_arr.shape} != y {y_arr.shape}")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("`x` and `y` must contain only finite values.")
    thr = float(threshold)
    if not math.isfinite(thr) or thr < 0.0:
        raise ValueError("`threshold` must be finite and >= 0.")
    if decimals is not None:
        if isinstance(decimals, bool) or not isinstance(decimals, (int, np.integer)) or int(decimals) < 0:
            raise ValueError("`decimals` must be None or a non-negative integer.")
        dec = int(decimals)
    else:
        dec = None
    return x_arr, y_arr, thr, dec


def _format_peak_value(val, dec):
    fval = float(val)
    return round(fval, dec) if dec is not None else fval


# Function for >=1 peaks
def maxT2_ilt(x, y, threshold=0.01, *, max_peaks=None, decimals=None):
    '''
    Identify interior peaks above ``threshold * max(y)`` sorted descending by
    amplitude (falling back to ``argmax(y)`` only when no interior peak exists).

    Return: max_y, x_position (lists of floats)
    '''
    x_arr, y_arr, thr, dec = _validate_ilt_peak_inputs(x, y, threshold, decimals)
    if max_peaks is not None:
        if isinstance(max_peaks, bool) or not isinstance(max_peaks, (int, np.integer)) or int(max_peaks) < 1:
            raise ValueError("`max_peaks` must be None or an integer >= 1.")
        max_p = int(max_peaks)
    else:
        max_p = None

    y_max = float(np.max(y_arr))
    if y_max > 0.0:
        peaks, _ = find_peaks(y_arr, height=thr * y_max)
    else:
        peaks = np.array([], dtype=int)

    if len(peaks) >= 1:
        sorted_peaks = sorted(peaks, key=lambda i: y_arr[i], reverse=True)
        if max_p is not None:
            sorted_peaks = sorted_peaks[:max_p]
        max_y = [_format_peak_value(y_arr[i], dec) for i in sorted_peaks]
        x_position = [_format_peak_value(x_arr[i], dec) for i in sorted_peaks]
    else:
        index_max_y = int(np.argmax(y_arr))
        max_y = [_format_peak_value(y_arr[index_max_y], dec)]
        x_position = [_format_peak_value(x_arr[index_max_y], dec)]
    return max_y, x_position

########################################################################
# Function for 1 peak
def maxT2_ilt_1peak(x, y, threshold=0.01, *, decimals=None):
    '''
    Identify the tallest interior peak above ``threshold * max(y)`` (falling
    back to ``argmax(y)`` only when no interior peak exists).

    Return: max_y, x_position (floats)
    '''
    x_arr, y_arr, thr, dec = _validate_ilt_peak_inputs(x, y, threshold, decimals)
    y_max = float(np.max(y_arr))
    if y_max > 0.0:
        peaks, _ = find_peaks(y_arr, height=thr * y_max)
    else:
        peaks = np.array([], dtype=int)

    if len(peaks) >= 1:
        index_max_y = sorted(peaks, key=lambda i: y_arr[i], reverse=True)[0]
    else:
        index_max_y = int(np.argmax(y_arr))
    max_y = _format_peak_value(y_arr[index_max_y], dec)
    x_position = _format_peak_value(x_arr[index_max_y], dec)
    return max_y, x_position

########################################################################
# Kernel PDF estimation
def OT_kernel_pdf(data, data_sampling=100):
    '''
    Return: x, y
    '''
    try:
        import openturns as ot
    except ImportError as exc:
        raise ImportError(
            "OT_kernel_pdf() requires optional dependency 'openturns' to be installed."
        ) from exc

    if isinstance(data_sampling, bool) or not isinstance(data_sampling, (int, np.integer)) or int(data_sampling) < 2:
        raise ValueError("`data_sampling` must be an integer >= 2.")
    arr = np.asarray(data, dtype=float).ravel()
    if arr.size < 2:
        raise ValueError("`data` must contain at least 2 points.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("`data` must contain only finite values.")
    if float(np.ptp(arr)) <= 0.0:
        raise ValueError("`data` must not be constant for kernel density estimation.")

    data_ot = ot.Sample([[float(value)] for value in arr])
    kernel = ot.Epanechnikov()
    kernelSmoothing = ot.KernelSmoothing(kernel)
    fittedDistribution = kernelSmoothing.build(data_ot)
    x = np.linspace(float(np.min(arr)), float(np.max(arr)), int(data_sampling))
    x_sample = ot.Sample([[float(xi)] for xi in x])
    y = np.asarray(fittedDistribution.computePDF(x_sample), dtype=float).ravel()
    return x, y

########################################################################
# PLOTTING FUNCTIONS
def _configure_plot_axis(
    ax,
    xdata,
    ydata,
    *,
    label,
    title,
    xlabel,
    ylabel,
    xscale,
    marker,
    linestyle,
    color,
    xlim,
    ylim,
):
    if xdata is None or ydata is None:
        raise ValueError("`xdata` and `ydata` must not be None.")
    if xscale not in ("linear", "log", "symlog", "logit"):
        raise ValueError("xscale must be one of 'linear', 'log', 'symlog', or 'logit'.")

    ax.plot(xdata, ydata, marker=marker, linestyle=linestyle, color=color, label=label)
    ax.set_xscale(xscale)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which='both')
    return ax


# Plot single graph
def plot_single_graph(xdata=None, ydata=None, label='data', title='figure', xlabel='x', ylabel='y', xscale='linear',
                      marker='', linestyle='solid', color=None, xlim=None, ylim=None,
                      figsize=(20, 4), savefig=None, show=True):
    fig, ax = plt.subplots(figsize=figsize)
    _configure_plot_axis(
        ax,
        xdata,
        ydata,
        label=label,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xscale=xscale,
        marker=marker,
        linestyle=linestyle,
        color=color,
        xlim=xlim,
        ylim=ylim,
    )
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig)
    if show:
        plt.show()
    return fig, ax

########################################################################
# Plot dual graphs
def plot_dual_graphs(xdata1=None, ydata1=None, label1='data1', title1='figure1', xlabel1='x', ylabel1='y', xscale1='linear',
                     xdata2=None, ydata2=None, label2='data2', title2='figure2', xlabel2='x', ylabel2='y', xscale2='linear',
                     marker1='', linestyle1='solid', marker2='', linestyle2='solid', color1=None, color2=None,
                     xlim1=None, ylim1=None, xlim2=None, ylim2=None,
                     figsize=(20, 4), savefig=None, show=True):
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    _configure_plot_axis(
        axs[0],
        xdata1,
        ydata1,
        label=label1,
        title=title1,
        xlabel=xlabel1,
        ylabel=ylabel1,
        xscale=xscale1,
        marker=marker1,
        linestyle=linestyle1,
        color=color1,
        xlim=xlim1,
        ylim=ylim1,
    )
    _configure_plot_axis(
        axs[1],
        xdata2,
        ydata2,
        label=label2,
        title=title2,
        xlabel=xlabel2,
        ylabel=ylabel2,
        xscale=xscale2,
        marker=marker2,
        linestyle=linestyle2,
        color=color2,
        xlim=xlim2,
        ylim=ylim2,
    )
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig)
    if show:
        plt.show()
    return fig, axs

########################################################################
# Plot triple graphs
def plot_triple_graphs(xdata1=None, ydata1=None, label1='data1', title1='figure1', xlabel1='x', ylabel1='y', xscale1='linear',
                       xdata2=None, ydata2=None, label2='data2', title2='figure2', xlabel2='x', ylabel2='y', xscale2='linear',
                       xdata3=None, ydata3=None, label3='data3', title3='figure3', xlabel3='x', ylabel3='y', xscale3='linear',
                       marker1='', linestyle1='solid', marker2='', linestyle2='solid', marker3='', linestyle3='solid',
                       color1=None, color2=None, color3=None, xlim1=None, ylim1=None, xlim2=None, ylim2=None, xlim3=None, ylim3=None,
                       figsize=(20, 4), savefig=None, show=True):
    fig, axs = plt.subplots(1, 3, figsize=figsize)
    _configure_plot_axis(
        axs[0],
        xdata1,
        ydata1,
        label=label1,
        title=title1,
        xlabel=xlabel1,
        ylabel=ylabel1,
        xscale=xscale1,
        marker=marker1,
        linestyle=linestyle1,
        color=color1,
        xlim=xlim1,
        ylim=ylim1,
    )
    _configure_plot_axis(
        axs[1],
        xdata2,
        ydata2,
        label=label2,
        title=title2,
        xlabel=xlabel2,
        ylabel=ylabel2,
        xscale=xscale2,
        marker=marker2,
        linestyle=linestyle2,
        color=color2,
        xlim=xlim2,
        ylim=ylim2,
    )
    _configure_plot_axis(
        axs[2],
        xdata3,
        ydata3,
        label=label3,
        title=title3,
        xlabel=xlabel3,
        ylabel=ylabel3,
        xscale=xscale3,
        marker=marker3,
        linestyle=linestyle3,
        color=color3,
        xlim=xlim3,
        ylim=ylim3,
    )
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig)
    if show:
        plt.show()
    return fig, axs

######################################################################
def profile_to_csv(
    profiles_dict,
    r_grid,
    output_filename='spatial_profiles.csv',
    *,
    grid_col='r_grid',
    time_unit=' s',
    sort_times=True,
    verbose=True,
):
    """
    Saves the calculated spatial magnetization profiles to a CSV file.

    This function takes the dictionary of profiles and the spatial grid array,
    assembles them into a pandas DataFrame, and exports them to a CSV file.

    Parameters
    ----------
    profiles_dict : Mapping
        A mapping where keys are the time points (float) and
        values are the corresponding 1D magnetization profile arrays (np.ndarray).
    r_grid : np.ndarray
        A 1D array containing the spatial coordinates.
    output_filename : str, optional
        The desired name for the output CSV file.
        Defaults to 'spatial_profiles.csv'.
    grid_col : str, optional
        Column name for the spatial grid. Defaults to 'r_grid'.
    time_unit : str, optional
        Suffix appended to each time key in column headers. Defaults to ' s'.
    sort_times : bool, optional
        If True, sort time keys before exporting (falls back to insertion order
        if keys are not mutually comparable). Defaults to True.
    verbose : bool, optional
        If True, print progress and column summary. Defaults to True.

    Returns
    -------
    None
        This function does not return a value; its side effect is
        saving a file to disk.
    """
    if not isinstance(profiles_dict, Mapping) or len(profiles_dict) == 0:
        raise ValueError("`profiles_dict` must be a non-empty mapping.")
    r_arr = np.asarray(r_grid)
    if r_arr.ndim != 1 or r_arr.size == 0:
        raise ValueError("`r_grid` must be a non-empty 1D array.")

    if sort_times:
        try:
            keys = sorted(profiles_dict.keys())
        except TypeError:
            keys = list(profiles_dict.keys())
    else:
        keys = list(profiles_dict.keys())

    ordered = {}
    for k in keys:
        prof = np.asarray(profiles_dict[k])
        if prof.ndim != 1 or prof.size != r_arr.size:
            raise ValueError(
                f"Profile for key {k!r} has shape {prof.shape}, expected ({r_arr.size},)."
            )
        ordered[f"{k}{time_unit}"] = prof

    if verbose:
        print(f"\nAssembling data to save to {output_filename}...")

    df = pd.DataFrame(ordered)
    df.insert(0, grid_col, r_arr)
    df.to_csv(output_filename, index=False)

    if verbose:
        print(f"Success! Results have been saved to: {output_filename}")
        print("The CSV file contains the following columns:")
        print(list(df.columns))

##################################################################
