"""Pytest path configuration for acid_vle frontend and thermo/python/src backend modules."""

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ACID_VLE_DIR = os.path.dirname(TESTS_DIR)
THERMO_PY_SRC = os.path.join(ACID_VLE_DIR, "thermo", "python", "src")

for _p in (THERMO_PY_SRC, ACID_VLE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
