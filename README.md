# NMR_FEM

Computational tools for simulating nuclear magnetic resonance (NMR) transverse magnetization relaxation ($T_2$) in porous media via the **Bloch–Torrey equation** (with Robin surface-relaxation boundary conditions) and solving its associated inverse problems using **regularized Inverse Laplace Transform (ILT)** and **Bayesian MCMC inference (`t-walk`)**.

The repository includes:
- Semi-analytical **Brownstein–Tarr** solutions (dimensional and dimensionless).
- Fast **1D radial FEM** solvers in both **legacy FEniCS (`dolfin`)** and **FEniCSx (`dolfinx`)** using pre-assembled PETSc operators and zero-copy pointer swapping.
- A **spectral (generalized eigenvalue) FEM** solver exact in time (`Spectral_FEM_NMR.py`).
- Prototypes for **coupled 3D Bloch–Torrey**, **adaptive mesh refinement (AMR 1D & 3D)**, **Fisher Information Matrix (FIM)** sensitivity analysis, and **MRPM 2026 poster** plotting.

---

## Repository Structure

```text
NMR_FEM/
├── Codes/                       # Reusable Python modules (flat imports for Colab compatibility)
│   ├── __init__.py
│   ├── BT_3D_T1_fenics.py       # 3D scalar Brownstein–Tarr T1 recovery solver (legacy dolfin)
│   ├── BT_3D_T1_fenicsx.py      # 3D scalar Brownstein–Tarr T1 recovery solver (FEniCSx / PETSc)
│   ├── BT_3D_T2_fenics.py       # 3D scalar Brownstein–Tarr T2 decay solver (legacy dolfin)
│   ├── BT_3D_T2_fenicsx.py      # 3D scalar Brownstein–Tarr T2 decay solver (FEniCSx / PETSc)
│   ├── Conv_NMR.py              # Conventional fast-diffusion mono-exponential model
│   ├── FEM_NMR.py               # Dimensional 1D radial FEM solver (legacy dolfin)
│   ├── Functions_NMR.py         # Physics helpers, error metrics, plotting, CSV export
│   ├── ILT.py                   # CONTIN-style regularized NNLS Inverse Laplace Transform
│   ├── ND_BT_FENICSX.py         # Optimized dimensionless FEM solver (FEniCSx / PETSc)
│   ├── ND_BT_FENICSX_ALL.py     # Optimized FEniCSx solver with radial profile extraction
│   ├── ND_FEM_NMR.py            # Optimized dimensionless FEM solver (legacy dolfin / PETSc)
│   ├── SemiA_Cube_NMR.py        # Dimensional Brownstein–Tarr 3D cubic pore solver
│   ├── SemiA_Cylinder_NMR.py    # Dimensional Brownstein–Tarr cylindrical pore solver
│   ├── SemiA_Plane_NMR.py       # Dimensional Brownstein–Tarr planar-slit pore solver
│   ├── SemiA_Sphere_NMR.py      # Dimensional Brownstein–Tarr spherical solver + M(r, t)
│   ├── SemiA_Sphere_NMR_dimensionless.py  # Dimensionless Brownstein–Tarr spherical solver
│   ├── Spectral_FEM_NMR.py      # Normalized spectral eigenvalue FEM solver (legacy dolfin)
│   └── pytwalk.py               # t-walk MCMC sampler (NumPy 2.x compatible)
├── notebooks/
│   ├── analytic/                # Unified Brownstein–Tarr analytical solutions (Rev2.0)
│   ├── forward_fem/             # Forward simulations, benchmarking, PSD, coupled 3D BT
│   ├── adaptive_mesh/           # 1D and 3D adaptive mesh refinement (AMR) prototypes
│   ├── bayesian/                # 1D/2D Bayesian MCMC inversion & FIM studies (outputs cleared)
│   ├── posters/                 # Publication/poster figure generation (MRPM 2026)
│   └── archive/                 # Earlier notebook revisions (outputs cleared)
├── docs/
│   ├── assets/cilindro_nucleo.png
│   └── run_single_case_changes.md
├── tests/                       # Unit and validation tests (pytest)
├── environment_fenics.yml       # Conda environment for legacy FEniCS (dolfin)
├── environment_fenicsx.yml      # Conda environment for FEniCSx (dolfinx)
├── requirements.txt             # Lightweight base stack (no FEniCS required)
└── LICENSE                      # GNU GPLv3
```

> **Google Colab compatibility:** `Codes/` intentionally remains at the repository root with flat module imports so Colab notebooks can continue downloading modules directly from:
> `https://raw.githubusercontent.com/smoralesc91/NMR_FEM/main/Codes/<module>.py`.

---

## Core Modules (`Codes/`)

| Module | Backend | Purpose |
| :--- | :--- | :--- |
| `Conv_NMR.py` | NumPy / SciPy | Conventional mono-exponential $T_2^*$ decay (`NMR_Conventional`) and time integral |
| `SemiA_Cube_NMR.py` | NumPy / SciPy | Dimensional Brownstein–Tarr 3D cubic pore solution, `cj_cube_1d`, & spatial profiles |
| `SemiA_Cylinder_NMR.py` | NumPy / SciPy | Dimensional Brownstein–Tarr cylindrical pore solution & radial profile `M(r, t)` |
| `SemiA_Plane_NMR.py` | NumPy / SciPy | Dimensional Brownstein–Tarr planar-slit pore solution & profile `M(x, t)` |
| `SemiA_Sphere_NMR.py` | NumPy / SciPy | Dimensional Brownstein–Tarr spherical pore solution & spatial profile `M(r, t)` |
| `SemiA_Sphere_NMR_dimensionless.py` | NumPy / SciPy | Dimensionless Brownstein–Tarr solver supporting explicit `tau_array` grids, direct `(phi_R, alpha/kappa)` inputs, and `μ(φ, τ)` profiles |
| `FEM_NMR.py` | Legacy FEniCS (`dolfin`) | Dimensional 1D radial $r^2$-weighted Backward Euler FEM solver |
| `ND_FEM_NMR.py` | Legacy FEniCS (`dolfin`) + PETSc | High-speed dimensionless FEM solver (`BT_fenics_decay`) with LU pre-factorization |
| `Spectral_FEM_NMR.py` | Legacy FEniCS (`dolfin`) + SciPy | Normalized-domain spectral FEM solver (`BT_fenics_decay_spectral`), exact in time |
| `ND_BT_FENICSX.py` | FEniCSx (`dolfinx`) + PETSc | High-speed dimensionless FEM solver (`BT_fenicsx_decay`) for Bayesian workflows |
| `ND_BT_FENICSX_ALL.py` | FEniCSx (`dolfinx`) + PETSc | Pre-assembled FEniCSx solver with spatial profiles and text export |
| `BT_3D_T2_fenics.py` | Legacy FEniCS (`dolfin`) + PETSc | 3D scalar Brownstein–Tarr $T_2$ Backward Euler solver with `.xdmf`/`.msh`/`.xml` loaders |
| `BT_3D_T1_fenics.py` | Legacy FEniCS (`dolfin`) + PETSc | 3D scalar Brownstein–Tarr $T_1$ recovery (IR/SR) Backward Euler solver with `.xdmf`/`.msh`/`.xml` loaders |
| `BT_3D_T2_fenicsx.py` | FEniCSx (`dolfinx`) + PETSc | 3D scalar Brownstein–Tarr $T_2$ Backward Euler solver with `.xdmf`/`.msh`/`.xml` loaders |
| `BT_3D_T1_fenicsx.py` | FEniCSx (`dolfinx`) + PETSc | 3D scalar Brownstein–Tarr $T_1$ recovery (IR/SR) Backward Euler solver with `.xdmf`/`.msh`/`.xml` loaders |
| `ILT.py` | NumPy / SciPy | Regularized NNLS / LDP numerical Inverse Laplace Transform (`ilt`, `ldp`) |
| `pytwalk.py` | NumPy / Matplotlib | Self-adjusting *t-walk* MCMC sampler (NumPy 2.x compatible) |
| `Functions_NMR.py` | NumPy / SciPy / Pandas / Matplotlib | `mag_sat` (Curie law using $\hbar$), `SV_ratio_analytical`, `BrownsteinTarr_number`, `compute_error_metrics`, peak finding, plotting, lazy `openturns` KDE and `dolfin` mesh stats |

---

## Notebooks (`notebooks/`)

- **`analytic/`**
  - `NMR_Analytic_solutions_Rev2.0.ipynb` — Sphere, plane, cube, and cylinder Brownstein–Tarr solutions validated against Ögren et al. (2019) and fast/slow diffusion limits.
- **`forward_fem/`**
  - `BT_3D_T1_T2_Validation_Geometries.ipynb` — 3D validation of $T_2$ and $T_1$ (IR/SR) solvers across plane, cube (`.xdmf`), cylinder, sphere, and a synthetic porous-medium REV (`.xml` + `_facet_region.xml`).
  - `RMN_Bloch_Torrey_Acoplado_Adimensional.ipynb` — Coupled 3D rotating-frame Bloch–Torrey solver (90° RF pulse + FID).
  - `BT_fenics_optimizacion.ipynb` — Solver benchmarks comparing baseline, pre-assembled, PETSc `ULTRA`, and spectral eigenvalue formulations.
  - `FEM_NvsCvsA_ver1_1.ipynb`, `pore_scale_ND_NMR_FEM.ipynb`, `pore_scale_NMR_forward.ipynb`, `2p25-10um_3p5um-0p5_8um-0p5.ipynb`, `FW_model_rev1.ipynb`.
- **`adaptive_mesh/`**
  - `Adaptative_mesh_fenics_1D.ipynb` — Residual-based 1D AMR with Dörfler marking (validated against Brownstein–Tarr).
  - `Adaptative_mesh_fenics_3D_prototipo_v2.ipynb` — 3D octant-sphere AMR prototype updated to avoid Python 3.13 `dolfin` entity-iterator issues.
- **`bayesian/`** *(outputs cleared to keep the repository lightweight)*
  - `bayesian_ND_NMR_sphere_fenicsx.ipynb` — FEniCSx Bayesian inversion (6 classic cases).
  - `bayesian_ND_NMR_sphere_fenics_FIM.ipynb` — Fisher Information Matrix sensitivity study linking $\kappa_F$ to posterior uncertainty.
  - `bayesian_ND_NMR_sphere_fenics_2par.ipynb` — 2D joint inference of $(\alpha, \phi_R)$ over the C1–C8 rock benchmark (`PHI_R_MAX = 100.0`).
  - `bayesian_ND_NMR_sphere_fenics_alpha_1D.ipynb` — 1D inference of dimensionless surface relaxivity $\alpha$ (C1–C8).
  - `bayesian_ND_NMR_sphere_fenics_phiR_1D.ipynb` — 1D inference of dimensionless pore radius $\phi_R$ (C1–C8).
- **`posters/`**
  - `MRPM2026_poster_graphs.ipynb` — A0 poster dashboards and comparative posterior histograms for C2, C5, and C8.
- **`archive/`** *(previous versions, outputs cleared)*
  - `NMR_Analytic_solutions_Rev1.1.ipynb`, `FEM_Conventional_Analytic.ipynb`, `bayesian_ND_NMR_sphere.ipynb`, `bayesian_ND_NMR_sphere_261225.ipynb`.

---

## Installation

Legacy FEniCS (`dolfin`) and FEniCSx (`dolfinx`) cannot be installed in the same environment. Choose the specification that matches your workflow:

### 1. Lightweight setup (analytical, ILT, MCMC, utilities, tests)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Legacy FEniCS (`dolfin`)
```bash
conda env create -f environment_fenics.yml
conda activate nmr-fem-fenics
```

### 3. FEniCSx (`dolfinx`)
```bash
conda env create -f environment_fenicsx.yml
conda activate nmr-fem-fenicsx
```

---

## Running Tests

```bash
pytest -v tests/
```

- `tests/test_analytic_and_conv.py`, `tests/test_semianalytic_geometries.py`, and `tests/test_functions_and_ilt.py` run without FEniCS.
- `tests/test_fem_validation.py` automatically skips legacy FEniCS or FEniCSx tests if `dolfin` / `dolfinx` is not installed in the active environment.
- `tests/test_fem_3d_validation.py` runs pure-Python XML/XDMF parser and export tests unconditionally and automatically skips `dolfin` / `dolfinx` 3D cube validations when those backends are absent.

---

## License

This project is licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE) for details.
