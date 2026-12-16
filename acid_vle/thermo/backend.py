"""Backend dispatcher and SHA-256 parameter synchronization gate for `acid_vle`."""

from __future__ import annotations

import os
import sys
from typing import Any

THERMO_DIR = os.path.dirname(os.path.abspath(__file__))
THERMO_CPP_DIR = os.path.join(THERMO_DIR, "cpp")
THERMO_CPP_BUILD_DIR = os.path.join(THERMO_CPP_DIR, "build")
THERMO_CPP_TOOLS_DIR = os.path.join(THERMO_CPP_DIR, "tools")
THERMO_PYTHON_SRC = os.path.join(THERMO_DIR, "python", "src")

for _p in (THERMO_CPP_BUILD_DIR, THERMO_PYTHON_SRC):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

_CPP_MOD: Any = None
_CPP_LOAD_ATTEMPTED = False
_SYNC_VERIFIED = False

MODEL_ID_MAP = {
    "H2SO4": 0,
    "HF": 1,
    "H2O2": 2,
    "CARO": 3,
}


def compute_python_parameter_sha256() -> str:
    """Compute canonical SHA-256 digest of current Python source-of-truth parameters."""
    if THERMO_CPP_TOOLS_DIR not in sys.path:
        sys.path.insert(0, THERMO_CPP_TOOLS_DIR)
    from sync_params_to_cpp import compute_parameter_sha256

    return compute_parameter_sha256()


def get_cpp_module(require: bool = False, check_sync: bool = True) -> Any:
    """Load `acid_vle_cpp` extension module and optionally verify SHA-256 sync."""
    global _CPP_MOD, _CPP_LOAD_ATTEMPTED, _SYNC_VERIFIED

    if not _CPP_LOAD_ATTEMPTED:
        _CPP_LOAD_ATTEMPTED = True
        try:
            import acid_vle_cpp as _mod

            _CPP_MOD = _mod
        except ImportError:
            _CPP_MOD = None

    if _CPP_MOD is None:
        if require:
            raise RuntimeError(
                "C++ backend 'acid_vle_cpp' is not compiled. Build via: "
                "cmake -S acid_vle/thermo/cpp -B acid_vle/thermo/cpp/build -G Ninja && "
                "cmake --build acid_vle/thermo/cpp/build -j"
            )
        return None

    if check_sync and not _SYNC_VERIFIED:
        py_sha = compute_python_parameter_sha256()
        cpp_sha = _CPP_MOD.parameter_sha256()
        if py_sha != cpp_sha:
            if require:
                raise RuntimeError(
                    f"Parameter SHA-256 mismatch between Python ({py_sha}) and C++ ({cpp_sha}). "
                    f"Run `python3 acid_vle/thermo/cpp/tools/sync_params_to_cpp.py` and rebuild."
                )
            return None
        _SYNC_VERIFIED = True

    return _CPP_MOD


def verify_parameter_sync() -> str:
    """Explicitly re-verify live Python parameter SHA-256 against compiled `acid_vle_cpp`."""
    mod = get_cpp_module(require=True, check_sync=False)
    py_sha = compute_python_parameter_sha256()
    cpp_sha = mod.parameter_sha256()
    if py_sha != cpp_sha:
        raise RuntimeError(
            f"Parameter SHA-256 mismatch: Python={py_sha} vs. C++={cpp_sha}. "
            f"Regenerate headers with sync_params_to_cpp.py and rebuild acid_vle_cpp."
        )
    return cpp_sha


def resolve_backend(backend: str = "auto") -> tuple[str, Any]:
    """Resolve `backend` ('auto' | 'cpp' | 'python') to ('cpp', mod) or ('python', None)."""
    b = str(backend).strip().lower()
    if b == "auto":
        env_b = os.environ.get("ACID_VLE_BACKEND", "").strip().lower()
        if env_b in ("cpp", "python"):
            b = env_b
    if b == "python":
        return "python", None
    if b == "cpp":
        return "cpp", get_cpp_module(require=True, check_sync=True)
    if b == "auto":
        mod = get_cpp_module(require=False, check_sync=True)
        return ("cpp", mod) if mod is not None else ("python", None)
    raise ValueError(f"Unsupported backend '{backend}'. Choose 'auto', 'cpp', or 'python'.")
