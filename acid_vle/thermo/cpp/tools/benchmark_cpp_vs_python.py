#!/usr/bin/env python3
"""Comprehensive 1-Run Latency & Multi-Million-Cell CFD Mesh Benchmark Harness.

Measures wall-clock timings and speedups comparing:
  1. Single-call (`N = 1`) latency: Python vs. C++ (`pybind11`) across speciation,
     eNRTL+PDH activity, VLCE flash, Caro 12-species VLE, 0D `linking_scale`,
     stationary `simulate_caro_droplet_puddle`, and 1D1D `solve_wafer_1d1d_linking_scale`.
  2. CFD-mesh batch throughput (`N = 10^3, 10^5, 10^6` cells):
     Python vs. C++ 1-thread vs. C++ OpenMP (`max_threads`) for binary VLCE flash,
     Caro interfacial VLE, and wafer thermophysical/transport property evaluation.
  3. Presentation diagram sweep runtime (`generate_presentation_plots.py` workload).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
ACID_VLE_DIR = os.path.join(REPO_ROOT, "acid_vle")
THERMO_PY_SRC = os.path.join(ACID_VLE_DIR, "thermo", "python", "src")
BUILD_DIR = os.path.join(ACID_VLE_DIR, "thermo", "cpp", "build")

for _p in (REPO_ROOT, ACID_VLE_DIR, THERMO_PY_SRC, BUILD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from acid_vle.thermo.backend import get_cpp_module, verify_parameter_sync
from constants import A, B, P, species_H2SO4
from activity_parameters import params
from reaction import rxn_equi, calculate_sulfuric_equilibrium, calculate_caro_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vle_solver import (
    run_vlce_flash_calculation,
    solve_bubble_point_temperature,
    evaluate_caro_vle_state,
)
from linking_scale import (
    DEFAULT_N_RADIAL,
    linking_scale,
    simulate_caro_droplet_puddle,
    solve_wafer_1d1d_linking_scale,
)


def _time_callable(fn, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(statistics.median(samples))


def run_all_benchmarks() -> dict:
    sha = verify_parameter_sync()
    cpp = get_cpp_module(require=True, check_sync=True)
    omp_threads = int(cpp.omp_max_threads())

    print("=" * 88)
    print("ACID_VLE C++17 THERMO BACKEND BENCHMARK SUITE")
    print(f"Parameter SHA-256 : {sha}")
    print(f"OpenMP Max Threads: {omp_threads}")
    print("=" * 88)

    results: dict = {
        "parameter_sha256": sha,
        "omp_max_threads": omp_threads,
        "single_run_latency": [],
        "mesoscale_solvers": [],
        "cfd_mesh_throughput": [],
    }

    # -------------------------------------------------------------------------
    # PART A: N = 1 Scalar Kernel Latency (Python vs. C++)
    # -------------------------------------------------------------------------
    K_s = rxn_equi(A, B, 393.15)
    sp_ref = calculate_sulfuric_equilibrium(K_s, 0.45, 0.55, T_system=393.15, backend="cpp")
    x_s_vec = np.array([sp_ref[s] for s in species_H2SO4], dtype=float)

    scalar_cases = [
        (
            "H2SO4 8-species speciation (N=1)",
            lambda: calculate_sulfuric_equilibrium(K_s, 0.45, 0.55, T_system=393.15, backend="python"),
            lambda: calculate_sulfuric_equilibrium(K_s, 0.45, 0.55, T_system=393.15, backend="cpp"),
            25,
        ),
        (
            "eNRTL + PDH + Solvation activity (N=1)",
            lambda: eNRTL_activity_coefficients(
                species_H2SO4, x_s_vec, 393.15, P, params, 82.0, model="H2SO4", backend="python"
            ),
            lambda: eNRTL_activity_coefficients(
                species_H2SO4, x_s_vec, 393.15, P, params, 82.0, model="H2SO4", backend="cpp"
            ),
            40,
        ),
        (
            "H2SO4 interfacial VLCE flash (N=1)",
            lambda: run_vlce_flash_calculation(85.0, 393.15, P, model="H2SO4", interfacial=True, backend="python"),
            lambda: cpp.flash_scalar_fast(85.0, 393.15, P, 0, True),
            25,
        ),
        (
            "HF oligomerizing VLCE flash (N=1)",
            lambda: run_vlce_flash_calculation(38.26, 370.0, P, model="HF", interfacial=True, backend="python"),
            lambda: cpp.flash_scalar_fast(38.26, 370.0, P, 1, True),
            25,
        ),
        (
            "H2O2 VLCE flash (N=1)",
            lambda: run_vlce_flash_calculation(50.0, 363.15, P, model="H2O2", interfacial=True, backend="python"),
            lambda: cpp.flash_scalar_fast(50.0, 363.15, P, 2, True),
            25,
        ),
        (
            "HF 1 atm bubble-point solve (N=1)",
            lambda: solve_bubble_point_temperature([0.35, 0.65], P, model="HF", backend="python"),
            lambda: solve_bubble_point_temperature([0.35, 0.65], P, model="HF", backend="cpp"),
            12,
        ),
        (
            "CARO 12-species equilibrium VLE (N=1)",
            lambda: evaluate_caro_vle_state(0.72, 0.08, 0.20, T_system=373.15, P_system=P, equilibrate_caro=True, backend="python"),
            lambda: evaluate_caro_vle_state(0.72, 0.08, 0.20, T_system=373.15, P_system=P, equilibrate_caro=True, backend="cpp"),
            15,
        ),
    ]

    print("\n[1] Single-Call (N = 1) Thermodynamic Latency:")
    print(f"{'Operation':<42} {'Python (us)':>13} {'C++ (us)':>12} {'Speedup':>10}")
    print("-" * 80)
    for label, fn_py, fn_cpp, reps in scalar_cases:
        t_py = _time_callable(fn_py, repeats=max(reps // 3, 3), warmup=1)
        t_cpp = _time_callable(fn_cpp, repeats=reps, warmup=2)
        sp_up = t_py / max(t_cpp, 1e-12)
        results["single_run_latency"].append(
            {
                "operation": label,
                "python_us": t_py * 1e6,
                "cpp_us": t_cpp * 1e6,
                "speedup": sp_up,
            }
        )
        print(f"{label:<42} {t_py*1e6:13.1f} {t_cpp*1e6:12.2f} {sp_up:9.1f}x")

    # -------------------------------------------------------------------------
    # PART B: Complete Mesoscale Solver Runs (0D, Puddle, 1D1D Wafer)
    # -------------------------------------------------------------------------
    meso_cases = [
        (
            "0D linking_scale (H2SO4 conjugate wafer)",
            lambda: linking_scale(
                80.0, 363.15, P, 0.30, 92.0, 2.0, 500.0,
                model="H2SO4", thermal_mode="conjugate_wafer", max_time=300.0, backend="python"
            ),
            lambda: linking_scale(
                80.0, 363.15, P, 0.30, 92.0, 2.0, 500.0,
                model="H2SO4", thermal_mode="conjugate_wafer", max_time=300.0, backend="cpp"
            ),
            3,
        ),
        (
            "0D simulate_caro_droplet_puddle (180 s)",
            lambda: simulate_caro_droplet_puddle(droplet_type="CARO", total_time_s=180.0, backend="python"),
            lambda: simulate_caro_droplet_puddle(droplet_type="CARO", total_time_s=180.0, backend="cpp"),
            3,
        ),
        (
            f"1D1D wafer solver (H2SO4, N={DEFAULT_N_RADIAL} rings)",
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 85.0, T_inlet_K=363.15, model="H2SO4", n_radial=DEFAULT_N_RADIAL, backend="python"
            ),
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 85.0, T_inlet_K=363.15, model="H2SO4", n_radial=DEFAULT_N_RADIAL, backend="cpp"
            ),
            3,
        ),
        (
            f"1D1D wafer solver (HF, N={DEFAULT_N_RADIAL} rings)",
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 25.0, T_inlet_K=313.15, model="HF", n_radial=DEFAULT_N_RADIAL, backend="python"
            ),
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 25.0, T_inlet_K=313.15, model="HF", n_radial=DEFAULT_N_RADIAL, backend="cpp"
            ),
            3,
        ),
        (
            f"1D1D wafer solver (CARO SPM, N={DEFAULT_N_RADIAL} rings)",
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 96.0, T_inlet_K=298.15, model="CARO", n_radial=DEFAULT_N_RADIAL, backend="python"
            ),
            lambda: solve_wafer_1d1d_linking_scale(
                1.5e-5, 10.0, 96.0, T_inlet_K=298.15, model="CARO", n_radial=DEFAULT_N_RADIAL, backend="cpp"
            ),
            2,
        ),
    ]

    print("\n[2] End-to-End Mesoscale Solver Wall-Clock Runtime:")
    print(f"{'Solver Workload':<42} {'Python (ms)':>13} {'C++ (ms)':>12} {'Speedup':>10}")
    print("-" * 80)
    for label, fn_py, fn_cpp, reps in meso_cases:
        t_py = _time_callable(fn_py, repeats=max(reps - 1, 1), warmup=1)
        t_cpp = _time_callable(fn_cpp, repeats=reps, warmup=1)
        sp_up = t_py / max(t_cpp, 1e-12)
        results["mesoscale_solvers"].append(
            {
                "workload": label,
                "python_ms": t_py * 1e3,
                "cpp_ms": t_cpp * 1e3,
                "speedup": sp_up,
            }
        )
        print(f"{label:<42} {t_py*1e3:13.2f} {t_cpp*1e3:12.2f} {sp_up:9.1f}x")

    # -------------------------------------------------------------------------
    # PART C: CFD-Mesh Batch Throughput (N = 10^3, 10^5, 10^6 cells)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(42)

    # Measure Python exact per-cell throughput on N = 1,000 representative mesh cells
    N_py_ref = 1000
    wt_1k = rng.uniform(5.0, 96.0, size=N_py_ref)
    T_1k = rng.uniform(295.0, 430.0, size=N_py_ref)

    t0 = time.perf_counter()
    for k in range(N_py_ref):
        run_vlce_flash_calculation(float(wt_1k[k]), float(T_1k[k]), P, model="H2SO4", interfacial=True, backend="python")
    t_py_flash_1k = time.perf_counter() - t0

    N_py_caro_ref = 250
    ns_c = rng.uniform(4.0, 9.0, size=N_py_caro_ref)
    np_c = rng.uniform(0.2, 2.5, size=N_py_caro_ref)
    nc_c = rng.uniform(0.1, 1.5, size=N_py_caro_ref)
    nw_c = rng.uniform(3.0, 15.0, size=N_py_caro_ref)
    Tc_c = rng.uniform(300.0, 410.0, size=N_py_caro_ref)
    t0 = time.perf_counter()
    for k in range(N_py_caro_ref):
        evaluate_caro_vle_state(
            float(ns_c[k]), float(np_c[k]), float(nw_c[k]), n_H2SO5=float(nc_c[k]),
            T_system=float(Tc_c[k]), P_system=P, equilibrate_caro=False,
            include_full_details=False, backend="python",
        )
    t_py_caro_per_cell = (time.perf_counter() - t0) / N_py_caro_ref

    ya_1k = (wt_1k / 100.0) / 0.098079
    yw_1k = (1.0 - wt_1k / 100.0) / 0.01801528
    from properties import (
        calculate_h2so4_density,
        get_liquid_cp,
        get_liquid_thermal_conductivity,
        get_liquid_viscosity,
        get_surface_tension,
    )
    t0 = time.perf_counter()
    for k in range(N_py_ref):
        wk = float(wt_1k[k])
        Tk = float(T_1k[k])
        calculate_h2so4_density(wk, Tk)
        get_liquid_viscosity(Tk, wk, model="H2SO4")
        get_surface_tension(Tk, wk, model="H2SO4")
        get_liquid_cp(Tk, wk, model="H2SO4")
        get_liquid_thermal_conductivity(Tk, wk, model="H2SO4")
    t_py_props_1k = time.perf_counter() - t0

    print("\n[3] CFD-Mesh Batch Throughput (Python vs. 1-Thread C++ vs. OpenMP C++):")
    print(
        f"{'Batch Kernel':<30} {'Cells':>9} {'Python (s)':>12} {'C++ 1T (s)':>12} "
        f"{f'C++ {omp_threads}T (s)':>13} {'1T Spd':>9} {'OMP Spd':>10}"
    )
    print("-" * 102)

    for n_cells in (1_000, 100_000, 1_000_000):
        wt_n = np.ascontiguousarray(rng.uniform(5.0, 96.0, size=n_cells), dtype=float)
        T_n = np.ascontiguousarray(rng.uniform(295.0, 430.0, size=n_cells), dtype=float)
        ya_n = np.ascontiguousarray((wt_n / 100.0) / 0.098079, dtype=float)
        yw_n = np.ascontiguousarray((1.0 - wt_n / 100.0) / 0.01801528, dtype=float)

        # 1. Binary Wafer Thermophysical + Transport Properties
        reps_p = 5 if n_cells <= 100_000 else 3
        t_cpp_1t_p = _time_callable(
            lambda: cpp.batch_evaluate_binary_wafer_props(ya_n, yw_n, T_n, "H2SO4", 1),
            repeats=reps_p, warmup=1,
        )
        t_cpp_omp_p = _time_callable(
            lambda: cpp.batch_evaluate_binary_wafer_props(ya_n, yw_n, T_n, "H2SO4", omp_threads),
            repeats=reps_p, warmup=1,
        )
        t_py_p = t_py_props_1k * (n_cells / N_py_ref)
        sp_1t_p = t_py_p / max(t_cpp_1t_p, 1e-12)
        sp_omp_p = t_py_p / max(t_cpp_omp_p, 1e-12)
        results["cfd_mesh_throughput"].append(
            {
                "kernel": "H2SO4 Transport/Thermo Props",
                "n_cells": n_cells,
                "python_s": t_py_p,
                "python_measured_directly": n_cells == 1000,
                "cpp_1thread_s": t_cpp_1t_p,
                "cpp_openmp_s": t_cpp_omp_p,
                "speedup_1thread": sp_1t_p,
                "speedup_openmp": sp_omp_p,
                "throughput_openmp_Mcells_s": (n_cells / 1e6) / max(t_cpp_omp_p, 1e-12),
            }
        )
        py_tag = f"{t_py_p:12.4f}" if n_cells == 1000 else f"{t_py_p:11.2f}*"
        print(
            f"{'H2SO4 Transport Props':<30} {n_cells:9,d} {py_tag} {t_cpp_1t_p:12.5f} "
            f"{t_cpp_omp_p:13.5f} {sp_1t_p:8.1f}x {sp_omp_p:9.1f}x"
        )

        # 2. Full H2SO4 Coupled Speciation + eNRTL + Interfacial VLCE Flash
        reps_f = 3 if n_cells <= 100_000 else 1
        t_cpp_1t_f = _time_callable(
            lambda: cpp.batch_run_vlce_flash(wt_n, T_n, P, "H2SO4", True, 1),
            repeats=reps_f, warmup=1 if n_cells <= 100_000 else 0,
        )
        t_cpp_omp_f = _time_callable(
            lambda: cpp.batch_run_vlce_flash(wt_n, T_n, P, "H2SO4", True, omp_threads),
            repeats=max(reps_f, 2), warmup=1,
        )
        t_py_f = t_py_flash_1k * (n_cells / N_py_ref)
        sp_1t_f = t_py_f / max(t_cpp_1t_f, 1e-12)
        sp_omp_f = t_py_f / max(t_cpp_omp_f, 1e-12)
        results["cfd_mesh_throughput"].append(
            {
                "kernel": "H2SO4 Full VLCE Flash",
                "n_cells": n_cells,
                "python_s": t_py_f,
                "python_measured_directly": n_cells == 1000,
                "cpp_1thread_s": t_cpp_1t_f,
                "cpp_openmp_s": t_cpp_omp_f,
                "speedup_1thread": sp_1t_f,
                "speedup_openmp": sp_omp_f,
                "throughput_openmp_Mcells_s": (n_cells / 1e6) / max(t_cpp_omp_f, 1e-12),
            }
        )
        py_tag_f = f"{t_py_f:12.4f}" if n_cells == 1000 else f"{t_py_f:11.2f}*"
        print(
            f"{'H2SO4 Full VLCE Flash':<30} {n_cells:9,d} {py_tag_f} {t_cpp_1t_f:12.5f} "
            f"{t_cpp_omp_f:13.5f} {sp_1t_f:8.1f}x {sp_omp_f:9.1f}x"
        )

        # 3. CARO 12-Species Reactive Interfacial VLE (10^3 and 10^5 directly; 10^6 OpenMP directly)
        ns_n = np.ascontiguousarray(rng.uniform(4.0, 9.0, size=n_cells), dtype=float)
        np_n = np.ascontiguousarray(rng.uniform(0.2, 2.5, size=n_cells), dtype=float)
        nc_n = np.ascontiguousarray(rng.uniform(0.1, 1.5, size=n_cells), dtype=float)
        nw_n = np.ascontiguousarray(rng.uniform(3.0, 15.0, size=n_cells), dtype=float)
        Tc_n = np.ascontiguousarray(rng.uniform(300.0, 410.0, size=n_cells), dtype=float)

        t_cpp_omp_c = _time_callable(
            lambda: cpp.batch_evaluate_caro_interfacial_vle(ns_n, np_n, nc_n, nw_n, Tc_n, P, False, omp_threads),
            repeats=2 if n_cells <= 100_000 else 1,
            warmup=1 if n_cells <= 100_000 else 0,
        )
        if n_cells <= 100_000:
            t_cpp_1t_c = _time_callable(
                lambda: cpp.batch_evaluate_caro_interfacial_vle(ns_n, np_n, nc_n, nw_n, Tc_n, P, False, 1),
                repeats=1, warmup=0,
            )
            c1t_projected = False
        else:
            # Project 1-thread 10^6 from measured 10^5 1-thread rate
            prev_100k = [
                r["cpp_1thread_s"]
                for r in results["cfd_mesh_throughput"]
                if r["kernel"] == "CARO 12-Species Interfacial VLE" and r["n_cells"] == 100_000
            ][0]
            t_cpp_1t_c = prev_100k * 10.0
            c1t_projected = True

        t_py_c = t_py_caro_per_cell * n_cells
        sp_1t_c = t_py_c / max(t_cpp_1t_c, 1e-12)
        sp_omp_c = t_py_c / max(t_cpp_omp_c, 1e-12)
        results["cfd_mesh_throughput"].append(
            {
                "kernel": "CARO 12-Species Interfacial VLE",
                "n_cells": n_cells,
                "python_s": t_py_c,
                "python_measured_directly": False,
                "cpp_1thread_s": t_cpp_1t_c,
                "cpp_1thread_projected": c1t_projected,
                "cpp_openmp_s": t_cpp_omp_c,
                "speedup_1thread": sp_1t_c,
                "speedup_openmp": sp_omp_c,
                "throughput_openmp_Mcells_s": (n_cells / 1e6) / max(t_cpp_omp_c, 1e-12),
            }
        )
        c1t_tag = f"{t_cpp_1t_c:11.3f}*" if c1t_projected else f"{t_cpp_1t_c:12.5f}"
        print(
            f"{'CARO 12-Sp Interfacial VLE':<30} {n_cells:9,d} {t_py_c:11.2f}* {c1t_tag} "
            f"{t_cpp_omp_c:13.5f} {sp_1t_c:8.1f}x {sp_omp_c:9.1f}x"
        )

    print("  (* linearly scaled from directly measured 1,000-cell / 100,000-cell per-cell throughput)")

    out_json = os.path.join(BUILD_DIR, "benchmark_results.json")
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved benchmark report -> {out_json}")
    return results


if __name__ == "__main__":
    run_all_benchmarks()
