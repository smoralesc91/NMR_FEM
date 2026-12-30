"""NMR_FEM computational modules for Bloch-Torrey forward and inverse modeling.

This directory is kept at the repository root and modules use flat intra-package
imports so they remain directly downloadable and importable from Google Colab
notebooks via ``raw.githubusercontent.com``.

Modules are imported lazily rather than eagerly at package import time because
``FEM_NMR``, ``ND_FEM_NMR``, ``Spectral_FEM_NMR``, ``BT_3D_T2_fenics``, and
``BT_3D_T1_fenics`` require legacy FEniCS (``dolfin``), while
``ND_BT_FENICSX``, ``ND_BT_FENICSX_ALL``, ``BT_3D_T2_fenicsx``, and
``BT_3D_T1_fenicsx`` require FEniCSx (``dolfinx``).
"""

__all__ = [
    "BT_3D_T1_fenics",
    "BT_3D_T1_fenicsx",
    "BT_3D_T2_fenics",
    "BT_3D_T2_fenicsx",
    "Conv_NMR",
    "FEM_NMR",
    "Functions_NMR",
    "ILT",
    "ND_BT_FENICSX",
    "ND_BT_FENICSX_ALL",
    "ND_FEM_NMR",
    "SemiA_Cube_NMR",
    "SemiA_Cylinder_NMR",
    "SemiA_Plane_NMR",
    "SemiA_Sphere_NMR",
    "SemiA_Sphere_NMR_dimensionless",
    "Spectral_FEM_NMR",
    "pytwalk",
]
