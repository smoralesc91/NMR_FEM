"""Pytest configuration that adds ``Codes/`` to ``sys.path`` for flat imports."""

import os
import sys

CODES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Codes"))
if CODES_DIR not in sys.path:
    sys.path.insert(0, CODES_DIR)
