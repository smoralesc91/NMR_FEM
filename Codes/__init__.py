"""NMR_FEM computational modules for Bloch-Torrey forward and inverse modeling.

This directory is kept at the repository root and modules use flat intra-package
imports so they remain directly downloadable and importable from Google Colab
notebooks via ``raw.githubusercontent.com``.

Modules are imported lazily rather than eagerly at package import time because
``FEM_NMR``, ``ND_FEM_NMR``, and ``Spectral_FEM_NMR`` require legacy FEniCS
(``dolfin``), while ``ND_BT_FENICSX`` and ``ND_BT_FENICSX_ALL`` require
FEniCSx (``dolfinx``).
"""

__all__ = [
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
