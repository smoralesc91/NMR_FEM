"""Spectral (generalized eigenvalue) FEM solver for the spherical Bloch-Torrey equation.

Extracted from ``BT_fenics_optimizacion.ipynb`` and formulated on the normalized
radial domain r_tilde in [0, 1] so that assembled matrices remain O(1) across
pore radii (avoiding R^3 ~ 1e-18 underflow for micron-scale pores).
"""

import time
import numpy as np
import scipy.linalg as sla
from dolfin import (
    Constant,
    Function,
    FunctionSpace,
    IntervalMesh,
    MPI,
    Measure,
    MeshFunction,
    SpatialCoordinate,
    SubDomain,
    TestFunction,
    TrialFunction,
    assemble,
    dot,
    grad,
    LogLevel,
    near,
    set_log_level,
    DOLFIN_EPS,
)

__version__ = "1.0"

set_log_level(LogLevel.ERROR)


def BT_fenics_decay_spectral(
    R_phys=100.0e-6,
    rho_phys=40.0e-6,
    D_phys=2.30e-9,
    T2B_phys=2.0,
    t_start=0.0,
    t_final=10.0,
    dt_phys=0.01,
    t_array=None,
    NUM_ELEMS=100,
    DEGREE=2,
    comm=None,
    verbose=False,
):
    r"""Solve the spherical Bloch-Torrey decay via FEM spectral decomposition.

    Instead of time-stepping, this solver discretizes the radial operator on
    the normalized interval $\tilde{r} = r / R \in [0, 1]$ and solves the
    generalized symmetric eigenvalue problem:

        K_tilde v_k = mu_k M_tilde v_k

    with $\kappa = R \rho / D$, giving physical decay rates:

        lambda_k = (D / R^2) mu_k + 1 / T2B

    The normalized signal is evaluated analytically in time for any grid,
    eliminating temporal discretization error O(dt).

    Parameters
    ----------
    R_phys : float
        Pore radius [m], must be > 0.
    rho_phys : float
        Surface relaxivity [m/s], must be >= 0.
    D_phys : float
        Self-diffusion coefficient [m^2/s], must be > 0.
    T2B_phys : float or None
        Bulk T2 relaxation time [s]. If <= 0 or None, bulk term is disabled.
    t_start, t_final : float
        Start and end times [s] when ``t_array`` is not provided.
    dt_phys : float
        Time spacing [s] when ``t_array`` is not provided.
    t_array : array-like, optional
        Explicit physical time points [s] at which to evaluate the signal.
        Overrides ``t_start``, ``t_final``, and ``dt_phys``.
    NUM_ELEMS : int
        Number of 1D radial elements on [0, 1].
    DEGREE : int
        Lagrange polynomial degree for the CG space.
    comm : MPI communicator, optional
        Defaults to ``MPI.comm_self`` (dense eigensolve is serial).
    verbose : bool
        If True, prints runtime metrics.

    Returns
    -------
    t_eval : ndarray
        Physical time vector [s].
    signal_norm : ndarray
        Normalized magnetization decay signal S(t) / S(t_0).
    """
    R_val = float(R_phys)
    D_val = float(D_phys)
    rho_val = float(rho_phys)
    if R_val <= 0.0:
        raise ValueError("`R_phys` must be > 0.")
    if D_val <= 0.0:
        raise ValueError("`D_phys` must be > 0.")
    if rho_val < 0.0:
        raise ValueError("`rho_phys` must be >= 0.")
    if NUM_ELEMS < 2:
        raise ValueError("`NUM_ELEMS` must be >= 2.")

    if t_array is not None:
        t_eval = np.asarray(t_array, dtype=np.float64).ravel()
        if t_eval.size == 0:
            raise ValueError("`t_array` must be non-empty.")
    else:
        if dt_phys <= 0.0:
            raise ValueError("`dt_phys` must be > 0.")
        if t_final <= t_start:
            raise ValueError("Require `t_final` > `t_start`.")
        num_steps = int(round((t_final - t_start) / dt_phys))
        t_eval = np.linspace(t_start, t_final, num_steps + 1, dtype=np.float64)

    if comm is None:
        comm = MPI.comm_self

    if verbose:
        start_time = time.perf_counter()

    # Normalized radial domain r_tilde in [0, 1] keeps K_tilde and M_tilde O(1)
    mesh = IntervalMesh(comm, int(NUM_ELEMS), 0.0, 1.0)
    V = FunctionSpace(mesh, "CG", int(DEGREE))

    facet_markers = MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)

    class OuterBoundary(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[0], 1.0, DOLFIN_EPS)

    OuterBoundary().mark(facet_markers, 1)

    dx = Measure("dx", domain=mesh)
    ds = Measure("ds", domain=mesh, subdomain_data=facet_markers)

    u = TrialFunction(V)
    v = TestFunction(V)

    x = SpatialCoordinate(mesh)
    r2 = x[0] * x[0]

    kappa = R_val * rho_val / D_val
    inv_T2B = 0.0 if (T2B_phys is None or T2B_phys <= 0.0) else 1.0 / float(T2B_phys)

    k_form = dot(grad(u), grad(v)) * r2 * dx + Constant(kappa) * u * v * ds(1)
    m_form = u * v * r2 * dx
    w_form = v * r2 * dx

    K_mat = assemble(k_form)
    M_mat = assemble(m_form)
    w_vec = assemble(w_form)

    u0 = Function(V)
    u0.interpolate(Constant(1.0))

    K_np = K_mat.array()
    M_np = M_mat.array()
    w_np = w_vec.get_local()
    u0_np = u0.vector().get_local()

    # Generalized symmetric eigenvalue problem: K_tilde v = mu M_tilde v
    mu_vals, evecs = sla.eigh(K_np, M_np)
    # Guard against tiny negative roundoff when kappa == 0
    mu_vals = np.maximum(mu_vals, 0.0)
    evals = (D_val / (R_val**2)) * mu_vals + inv_T2B

    # Modal projection of uniform initial condition u0 = 1
    M_evecs = M_np @ evecs
    numerator = u0_np @ M_evecs
    denominator = np.einsum("ij,ij->j", evecs, M_evecs)
    excitation_coeffs = numerator / denominator
    mode_integrals = w_np @ evecs
    amplitudes = excitation_coeffs * mode_integrals

    # Exact temporal reconstruction relative to t_eval[0]
    decay_matrix = np.exp(-np.outer(evals, t_eval - t_eval[0]))
    signal_total = amplitudes @ decay_matrix

    if np.abs(signal_total[0]) > 1e-14:
        signal_norm = signal_total / signal_total[0]
    else:
        signal_norm = signal_total

    if verbose:
        end_time = time.perf_counter()
        print(
            f"-> Spectral Solver: Computed {len(t_eval)} points "
            f"in {end_time - start_time:.4f} s (kappa={kappa:.4e})"
        )

    return t_eval, signal_norm


# Backward-compatibility alias matching BT_fenics_optimizacion notebook
BT_fenics_decay_SPECTRAL = BT_fenics_decay_spectral
BT_fenics_decay_spectral.__version__ = __version__
BT_fenics_decay_SPECTRAL.__version__ = __version__
