"""acid_vle package root: exposes mesoscale frontends and thermo/python/src backend modules."""

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
THERMO_PYTHON_SRC = os.path.join(PACKAGE_DIR, "thermo", "python", "src")
THERMO_CPP_DIR = os.path.join(PACKAGE_DIR, "thermo", "cpp")
THERMO_CPP_BUILD_DIR = os.path.join(THERMO_CPP_DIR, "build")

if os.path.isdir(THERMO_PYTHON_SRC) and THERMO_PYTHON_SRC not in __path__:
    __path__.append(THERMO_PYTHON_SRC)
for _p in (THERMO_CPP_BUILD_DIR, THERMO_PYTHON_SRC):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
