"""Dual-backend thermodynamic, speciation, VLCE, and thermophysical property package (`cpp` & `python`)."""

import os
import sys

THERMO_DIR = os.path.dirname(os.path.abspath(__file__))
THERMO_CPP_DIR = os.path.join(THERMO_DIR, "cpp")
THERMO_CPP_BUILD_DIR = os.path.join(THERMO_CPP_DIR, "build")
THERMO_PYTHON_SRC = os.path.join(THERMO_DIR, "python", "src")

if os.path.isdir(THERMO_CPP_BUILD_DIR) and THERMO_CPP_BUILD_DIR not in sys.path:
    sys.path.insert(0, THERMO_CPP_BUILD_DIR)
