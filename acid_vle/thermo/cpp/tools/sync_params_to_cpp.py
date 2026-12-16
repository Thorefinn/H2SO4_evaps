#!/usr/bin/env python3
"""Single-source Python-to-C++17 constexpr parameter exporter & SHA-256 sync generator.

Reads the authoritative Python thermodynamic/activity parameter modules in
`acid_vle/thermo/python/src/` (`constants.py`, `activity_parameters.py`, and
lookup tables in `properties.py`) and generates two zero-allocation, O(1)
integer-indexed C++17 headers:
  - `acid_vle/thermo/cpp/include/acid_vle/constants_gen.hpp`
  - `acid_vle/thermo/cpp/include/acid_vle/activity_parameters_gen.hpp`

Both headers embed `PARAMETER_SHA256`, matching `compute_parameter_sha256()` so
automated `pytest` checks immediately detect any unsynchronized Python edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
CPP_DIR = TOOLS_DIR.parent
THERMO_DIR = CPP_DIR.parent
PY_SRC_DIR = THERMO_DIR / "python" / "src"
INCLUDE_OUT_DIR = CPP_DIR / "include" / "acid_vle"

if str(PY_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(PY_SRC_DIR))

import activity_parameters as act_mod  # noqa: E402
import constants as const_mod  # noqa: E402
import properties as prop_mod  # noqa: E402


def _canonicalize(obj: Any) -> Any:
    """Convert nested Python/NumPy dicts, tuples, and floats into canonical JSON-ready objects."""
    if isinstance(obj, np.ndarray):
        return [_canonicalize(v) for v in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key_str = "|".join(str(part) for part in k) if isinstance(k, tuple) else str(k)
            out[key_str] = _canonicalize(v)
        return {k: out[k] for k in sorted(out.keys())}
    if isinstance(obj, (float, np.floating)):
        return repr(float(obj))
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def build_parameter_payload(c_mod=const_mod, a_mod=act_mod, p_mod=prop_mod) -> dict[str, Any]:
    """Assemble the complete authoritative parameter dictionary hashed by SHA-256."""
    return _canonicalize(
        {
            "R": c_mod.R,
            "mol_weights": {
                "h2o": c_mod.mol_weight_h2o,
                "h2so4": c_mod.mol_weight_h2so4,
                "air": c_mod.mol_weight_air,
                "H3O+": c_mod.mol_weight_H3O,
                "HSO4-": c_mod.mol_weight_HSO4,
                "SO4--": c_mod.mol_weight_SO4,
                "H5O2+": c_mod.mol_weight_H5O2,
                "SO3": c_mod.mol_weight_SO3,
                "H2S2O7": c_mod.mol_weight_H2S2O7,
                "hf": c_mod.mol_weight_hf,
                "H+": c_mod.mol_weight_h_pos,
                "F-": c_mod.mol_weight_f_neg,
                "HF2-": c_mod.mol_weight_hf2,
                "H2F3-": c_mod.mol_weight_h2f3,
                "h2o2": c_mod.mol_weight_h2o2,
                "HO2-": c_mod.mol_weight_ho2_neg,
                "OH-": c_mod.mol_weight_oh_neg,
                "H3O2+": c_mod.mol_weight_h3o2_pos,
                "h2so5": c_mod.mol_weight_h2so5,
                "HSO5-": c_mod.mol_weight_hso5_neg,
                "SO5--": c_mod.mol_weight_so5_neg2,
                "o2": c_mod.mol_weight_o2,
            },
            "mol_H2SO4_ref": c_mod.mol_H2SO4,
            "mol_H2O_ref": c_mod.mol_H2O,
            "comp_data": c_mod.comp_data,
            "species_H2SO4": c_mod.species_H2SO4,
            "species_HF": c_mod.species_HF,
            "species_H2O2": c_mod.species_H2O2,
            "species_CARO": c_mod.species_CARO,
            "CARO_THERMO_DATA_298": c_mod.CARO_THERMO_DATA_298,
            "A": c_mod.A,
            "B": c_mod.B,
            "Tc": c_mod.Tc,
            "Pc": c_mod.Pc,
            "omega": c_mod.omega,
            "kij": c_mod.kij,
            "dielectric_H2SO4": c_mod.dielectric_solvent_constant_H2SO4,
            "dielectric_HF": c_mod.dielectric_solvent_constant_HF,
            "dielectric_H2O2": c_mod.dielectric_solvent_constant_H2O2,
            "dielectric_CARO": c_mod.dielectric_solvent_constant_CARO,
            "tau_params_H2SO4": a_mod.tau_params_H2SO4,
            "tau_params_HF": a_mod.tau_params_HF,
            "tau_params_H2O2": a_mod.tau_params_H2O2,
            "tau_params_CARO": a_mod.tau_params_CARO,
            "alpha_params": a_mod.alpha_params,
            "h2so4_invariant_rk_coeffs": a_mod.h2so4_invariant_rk_coeffs,
            "hf_rk_params": a_mod.hf_rk_params,
            "h2o2_rk_params": a_mod.h2o2_rk_params,
            "born_radii": a_mod.born_radii,
            "master_types": a_mod.master_types,
            "master_charges": a_mod.master_charges,
            "pdh_F": a_mod.params["F"],
            "pdh_I0x": a_mod.params["I0x"],
            "zeleznik_hr_298": p_mod._ZELEZNIK_HR_OVER_RT_298,
            "zeleznik_cp_298": p_mod._ZELEZNIK_CP_OVER_R_298,
            "zeleznik_cp_300": p_mod._ZELEZNIK_CP_OVER_R_300,
            "hammett_wt": p_mod._HAMMETT_WT_GRID,
            "hammett_h0": p_mod._HAMMETT_H0_298,
        }
    )


def compute_parameter_sha256(c_mod=const_mod, a_mod=act_mod, p_mod=prop_mod) -> str:
    """Compute canonical SHA-256 hex digest over all Python source-of-truth parameters."""
    payload = build_parameter_payload(c_mod=c_mod, a_mod=a_mod, p_mod=p_mod)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _fmt(val: float) -> str:
    s = f"{float(val):.17g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _fmt_1d(vals, indent: str = "    ") -> str:
    items = [_fmt(v) for v in vals]
    lines = []
    for i in range(0, len(items), 6):
        lines.append(indent + ", ".join(items[i : i + 6]))
    return ",\n".join(lines)


def _species_type_enum(ch: str) -> str:
    if ch == "m":
        return "SpeciesType::Molecule"
    if ch == "c":
        return "SpeciesType::Cation"
    if ch == "a":
        return "SpeciesType::Anion"
    raise ValueError(f"Unknown species type '{ch}'")


def _dense_tau_alpha(species_list: list[str], tau_dict: dict, alpha_dict: dict):
    n = len(species_list)
    tau_mat = np.zeros((n, n, 3), dtype=float)
    alpha_mat = np.zeros((n, n), dtype=float)
    for i, si in enumerate(species_list):
        ti = act_mod.master_types[si]
        for j, sj in enumerate(species_list):
            if i == j:
                continue
            tj = act_mod.master_types[sj]
            if (si, sj) in tau_dict:
                t1, t2, t3 = tau_dict[(si, sj)]
                tau_mat[i, j, 0] = float(t1)
                tau_mat[i, j, 1] = float(t2)
                tau_mat[i, j, 2] = float(t3)
            default_alpha = 0.3 if (ti == "m" and tj == "m") else 0.2
            alpha_mat[i, j] = float(alpha_dict.get((si, sj), default_alpha))
    return tau_mat, alpha_mat


def render_constants_header(sha256_hex: str) -> str:
    temps_c = [0.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0]
    concs = [float(c) for c in range(1, 101)]
    dens_grid = [
        [prop_mod.calculate_h2so4_density(c, t + 273.15) / 1000.0 for t in temps_c]
        for c in concs
    ]

    visc_96 = [
        21.0778, 18.1321, 15.7089, 13.6921, 11.9966, 10.5587, 9.33036, 8.27412,
        7.36079, 6.56716, 5.87455, 5.26781, 4.73448, 4.26426, 3.84854, 3.48009,
        3.15278, 2.86141, 2.60153, 2.36931, 2.16144, 1.97508, 1.80773, 1.65724,
        1.52171, 1.3995, 1.28914, 1.18936, 1.09904, 1.01717, 0.942882, 0.875391,
        0.814006, 0.758111, 0.707161, 0.660668, 0.6182, 0.579373, 0.543845, 0.51132,
        0.481544, 0.454323, 0.429565, 0.407491, 0.390266, 0.360563,
    ]

    def _fmt_spline_c(spline_obj) -> str:
        c = np.asarray(spline_obj.c, dtype=float)  # shape (4, 50)
        rows = []
        for r in range(4):
            rows.append("    std::array<double, 50>{{\n" + _fmt_1d(c[r], "        ") + "\n    }}")
        return ",\n".join(rows)

    dens_rows = []
    for row in dens_grid:
        dens_rows.append("    std::array<double, 11>{{" + ", ".join(_fmt(v) for v in row) + "}}")

    comp_order = ["H2SO4", "H2O", "HF", "H2O2", "H2SO5", "CARO", "O2", "Air"]
    comp_entries = []
    for name in comp_order:
        cd = const_mod.comp_data[name]
        tc = cd.get("Tc", 0.0)
        pc = cd.get("Pc", 0.0)
        om = cd.get("omega", 0.0)
        mw = cd["MW"]
        mw_kg = cd["mol_weight"]
        dv = cd["dif_vol"]
        comp_entries.append(
            f"    CompEntry{{{_fmt(tc)}, {_fmt(pc)}, {_fmt(om)}, {_fmt(mw)}, {_fmt(mw_kg)}, {_fmt(dv)}}}, // {name}"
        )

    def _diel_struct(d: dict[str, float]) -> str:
        return f"DielectricCoeffs{{{_fmt(d['A'])}, {_fmt(d['B'])}, {_fmt(d['C'])}}}"

    diel_h2so4 = ",\n    ".join(
        _diel_struct(const_mod.dielectric_solvent_constant_H2SO4[k])
        for k in ["H2O", "H2SO4", "SO3", "H2S2O7"]
    )
    diel_hf = ",\n    ".join(
        _diel_struct(const_mod.dielectric_solvent_constant_HF[k])
        for k in ["H2O", "HF"]
    )
    diel_h2o2 = ",\n    ".join(
        _diel_struct(const_mod.dielectric_solvent_constant_H2O2[k])
        for k in ["H2O", "H2O2"]
    )
    diel_caro = ",\n    ".join(
        _diel_struct(const_mod.dielectric_solvent_constant_CARO[k])
        for k in ["H2O", "H2SO4", "H2O2", "H2SO5", "SO3", "H2S2O7"]
    )

    m_h2so4 = [
        const_mod.mol_weight_h2o, const_mod.mol_weight_h2so4, const_mod.mol_weight_H3O,
        const_mod.mol_weight_HSO4, const_mod.mol_weight_SO4, const_mod.mol_weight_H5O2,
        const_mod.mol_weight_SO3, const_mod.mol_weight_H2S2O7,
    ]
    m_hf = [
        const_mod.mol_weight_h2o, const_mod.mol_weight_hf, const_mod.mol_weight_h_pos,
        const_mod.mol_weight_f_neg, const_mod.mol_weight_hf2, const_mod.mol_weight_h2f3,
    ]
    m_h2o2 = [
        const_mod.mol_weight_h2o, const_mod.mol_weight_h2o2, const_mod.mol_weight_H3O,
        const_mod.mol_weight_ho2_neg, const_mod.mol_weight_oh_neg, const_mod.mol_weight_h3o2_pos,
    ]
    m_caro = [
        const_mod.mol_weight_h2o, const_mod.mol_weight_h2so4, const_mod.mol_weight_h2o2,
        const_mod.mol_weight_h2so5, const_mod.mol_weight_H3O, const_mod.mol_weight_HSO4,
        const_mod.mol_weight_SO4, const_mod.mol_weight_H5O2, const_mod.mol_weight_SO3,
        const_mod.mol_weight_H2S2O7, const_mod.mol_weight_h3o2_pos, const_mod.mol_weight_hso5_neg,
    ]

    return f"""// AUTO-GENERATED by acid_vle/thermo/cpp/tools/sync_params_to_cpp.py — DO NOT EDIT MANUALLY.
#pragma once

#include <array>
#include <string_view>

namespace acid_vle {{

inline constexpr std::string_view PARAMETER_SHA256 = "{sha256_hex}";

enum class AcidModel : int {{
    H2SO4 = 0,
    HF = 1,
    H2O2 = 2,
    CARO = 3
}};

enum class SpeciesType : int {{
    Molecule = 0,
    Cation = 1,
    Anion = 2
}};

enum class CompIndex : int {{
    H2SO4 = 0,
    H2O = 1,
    HF = 2,
    H2O2 = 3,
    H2SO5 = 4,
    CARO = 5,
    O2 = 6,
    Air = 7
}};

struct CompEntry {{
    double Tc;
    double Pc;
    double omega;
    double MW_g_mol;
    double mol_weight_kg_mol;
    double dif_vol;
}};

struct DielectricCoeffs {{
    double A;
    double B;
    double C;
}};

inline constexpr double R_GAS = {_fmt(const_mod.R)};
inline constexpr double NA_CONST = 6.02214076e23;
inline constexpr double E_CHARGE = 1.602176634e-19;
inline constexpr double EPS0_CONST = 8.8541878128e-12;
inline constexpr double KB_CONST = 1.380649e-23;

// Molecular weights in g/mol (matching properties.py) and kg/mol (matching constants.py)
inline constexpr double MW_G_H2SO4 = {_fmt(prop_mod.MW_H2SO4)};
inline constexpr double MW_G_H2O = {_fmt(prop_mod.MW_H2O)};
inline constexpr double MW_G_HF = {_fmt(prop_mod.MW_HF)};
inline constexpr double MW_G_H2O2 = {_fmt(prop_mod.MW_H2O2)};
inline constexpr double MW_G_H2SO5 = {_fmt(prop_mod.MW_H2SO5)};

inline constexpr double MOL_WEIGHT_H2SO4 = {_fmt(const_mod.mol_weight_h2so4)};
inline constexpr double MOL_WEIGHT_H2O = {_fmt(const_mod.mol_weight_h2o)};
inline constexpr double MOL_WEIGHT_AIR = {_fmt(const_mod.mol_weight_air)};
inline constexpr double MOL_WEIGHT_HF = {_fmt(const_mod.mol_weight_hf)};
inline constexpr double MOL_WEIGHT_H2O2 = {_fmt(const_mod.mol_weight_h2o2)};
inline constexpr double MOL_WEIGHT_H2SO5 = {_fmt(const_mod.mol_weight_h2so5)};
inline constexpr double MOL_WEIGHT_O2 = {_fmt(const_mod.mol_weight_o2)};

inline constexpr double MOL_H2SO4_REF = {_fmt(const_mod.mol_H2SO4)};
inline constexpr double MOL_H2O_REF = {_fmt(const_mod.mol_H2O)};

inline constexpr std::array<CompEntry, 8> COMP_DATA = {{{{
{"\n".join(comp_entries)}
}}}};

inline constexpr std::array<double, 5> A_QUE = {{{", ".join(_fmt(x) for x in const_mod.A)}}};
inline constexpr std::array<double, 5> B_QUE = {{{", ".join(_fmt(x) for x in const_mod.B)}}};

inline constexpr std::array<double, 2> PR_DEFAULT_TC = {{{_fmt(const_mod.Tc[0])}, {_fmt(const_mod.Tc[1])}}};
inline constexpr std::array<double, 2> PR_DEFAULT_PC = {{{_fmt(const_mod.Pc[0])}, {_fmt(const_mod.Pc[1])}}};
inline constexpr std::array<double, 2> PR_DEFAULT_OMEGA = {{{_fmt(const_mod.omega[0])}, {_fmt(const_mod.omega[1])}}};
inline constexpr double PR_DEFAULT_KIJ_01 = {_fmt(const_mod.kij[0, 1])};

inline constexpr std::array<double, 8> M_ARRAY_H2SO4 = {{{", ".join(_fmt(x) for x in m_h2so4)}}};
inline constexpr std::array<double, 6> M_ARRAY_HF = {{{", ".join(_fmt(x) for x in m_hf)}}};
inline constexpr std::array<double, 6> M_ARRAY_H2O2 = {{{", ".join(_fmt(x) for x in m_h2o2)}}};
inline constexpr std::array<double, 12> M_ARRAY_CARO = {{{", ".join(_fmt(x) for x in m_caro)}}};

inline constexpr std::array<DielectricCoeffs, 4> DIELECTRIC_H2SO4 = {{{{
    {diel_h2so4}
}}}};
inline constexpr std::array<DielectricCoeffs, 2> DIELECTRIC_HF = {{{{
    {diel_hf}
}}}};
inline constexpr std::array<DielectricCoeffs, 2> DIELECTRIC_H2O2 = {{{{
    {diel_h2o2}
}}}};
inline constexpr std::array<DielectricCoeffs, 6> DIELECTRIC_CARO = {{{{
    {diel_caro}
}}}};

// Perry's Handbook H2SO4-H2O density table [g/mL] (100 concentrations x 11 temperatures)
inline constexpr std::array<double, 11> H2SO4_DENSITY_TEMPS_C = {{{", ".join(_fmt(t) for t in temps_c)}}};
inline constexpr std::array<double, 100> H2SO4_DENSITY_CONCS = {{
{_fmt_1d(concs, "    ")}
}};
inline constexpr std::array<std::array<double, 11>, 100> H2SO4_DENSITY_TABLE = {{
{",\n".join(dens_rows)}
}};

// 96 wt% H2SO4 viscosity table [mPa*s] from 25 C to 250 C in 5 C steps (46 knots)
inline constexpr std::array<double, 46> VISC_96_MPAS = {{
{_fmt_1d(visc_96, "    ")}
}};

// Hammett acidity function H_0(w, 298.15 K) table (20 knots)
inline constexpr std::array<double, 20> HAMMETT_WT_GRID = {{
{_fmt_1d(prop_mod._HAMMETT_WT_GRID, "    ")}
}};
inline constexpr std::array<double, 20> HAMMETT_H0_298 = {{
{_fmt_1d(prop_mod._HAMMETT_H0_298, "    ")}
}};

// Exact 51-knot natural cubic spline coefficients c[4][50] on uniform grid dx = 0.02 (Zeleznik 1991 Table 7)
inline constexpr std::array<std::array<double, 50>, 4> ZELEZNIK_SPLINE_HE_C = {{
{_fmt_spline_c(prop_mod._SPLINE_HE_298)}
}};
inline constexpr std::array<std::array<double, 50>, 4> ZELEZNIK_SPLINE_CP_C = {{
{_fmt_spline_c(prop_mod._SPLINE_CP_298)}
}};
inline constexpr std::array<std::array<double, 50>, 4> ZELEZNIK_SPLINE_DCP_C = {{
{_fmt_spline_c(prop_mod._SPLINE_DCP_DT)}
}};

}} // namespace acid_vle
"""


def render_activity_header(sha256_hex: str) -> str:
    def _fmt_types(sp_list: list[str]) -> str:
        return ", ".join(_species_type_enum(act_mod.master_types[s]) for s in sp_list)

    def _fmt_charges(sp_list: list[str]) -> str:
        return ", ".join(str(int(act_mod.master_charges[s])) for s in sp_list)

    def _fmt_born(sp_list: list[str]) -> str:
        return ", ".join(_fmt(act_mod.born_radii.get(s, 2.2e-10)) for s in sp_list)

    def _fmt_tau_alpha_cpp(name_suffix: str, sp_list: list[str], tau_d: dict) -> str:
        n = len(sp_list)
        tau_m, alpha_m = _dense_tau_alpha(sp_list, tau_d, act_mod.alpha_params)
        tau_rows = []
        alpha_rows = []
        for i in range(n):
            cells = [
                f"std::array<double, 3>{{{_fmt(tau_m[i, j, 0])}, {_fmt(tau_m[i, j, 1])}, {_fmt(tau_m[i, j, 2])}}}"
                for j in range(n)
            ]
            tau_rows.append("    std::array<std::array<double, 3>, " + str(n) + ">{{" + ", ".join(cells) + "}}")
            alpha_rows.append(
                "    std::array<double, " + str(n) + ">{{" + ", ".join(_fmt(alpha_m[i, j]) for j in range(n)) + "}}"
            )
        return (
            f"inline constexpr std::array<std::array<std::array<double, 3>, {n}>, {n}> TAU_{name_suffix} = {{{{\n"
            + ",\n".join(tau_rows)
            + f"\n}}}};\n\ninline constexpr std::array<std::array<double, {n}>, {n}> ALPHA_{name_suffix} = {{{{\n"
            + ",\n".join(alpha_rows)
            + "\n}};"
        )

    blocks = [
        _fmt_tau_alpha_cpp("H2SO4", const_mod.species_H2SO4, act_mod.tau_params_H2SO4),
        _fmt_tau_alpha_cpp("HF", const_mod.species_HF, act_mod.tau_params_HF),
        _fmt_tau_alpha_cpp("H2O2", const_mod.species_H2O2, act_mod.tau_params_H2O2),
        _fmt_tau_alpha_cpp("CARO", const_mod.species_CARO, act_mod.tau_params_CARO),
    ]

    hf_a = [act_mod.hf_rk_params[f"a{k}"][0] for k in range(4)]
    hf_b = [act_mod.hf_rk_params[f"b{k}"][0] for k in range(4)]
    sc = act_mod.h2o2_rk_params["scatchard_1952"]
    mn = act_mod.h2o2_rk_params["manatt_2004"]

    return f"""// AUTO-GENERATED by acid_vle/thermo/cpp/tools/sync_params_to_cpp.py — DO NOT EDIT MANUALLY.
#pragma once

#include <array>
#include <string_view>
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {{

inline constexpr std::string_view ACTIVITY_PARAMETER_SHA256 = "{sha256_hex}";

inline constexpr double PDH_RHO = {_fmt(act_mod.params["F"])};
inline constexpr double PDH_I0X = {_fmt(act_mod.params["I0x"])};

inline constexpr std::array<SpeciesType, 8> TYPES_H2SO4 = {{{_fmt_types(const_mod.species_H2SO4)}}};
inline constexpr std::array<SpeciesType, 6> TYPES_HF = {{{_fmt_types(const_mod.species_HF)}}};
inline constexpr std::array<SpeciesType, 6> TYPES_H2O2 = {{{_fmt_types(const_mod.species_H2O2)}}};
inline constexpr std::array<SpeciesType, 12> TYPES_CARO = {{{_fmt_types(const_mod.species_CARO)}}};

inline constexpr std::array<int, 8> CHARGES_H2SO4 = {{{_fmt_charges(const_mod.species_H2SO4)}}};
inline constexpr std::array<int, 6> CHARGES_HF = {{{_fmt_charges(const_mod.species_HF)}}};
inline constexpr std::array<int, 6> CHARGES_H2O2 = {{{_fmt_charges(const_mod.species_H2O2)}}};
inline constexpr std::array<int, 12> CHARGES_CARO = {{{_fmt_charges(const_mod.species_CARO)}}};

inline constexpr std::array<double, 8> BORN_RADII_H2SO4 = {{{_fmt_born(const_mod.species_H2SO4)}}};
inline constexpr std::array<double, 6> BORN_RADII_HF = {{{_fmt_born(const_mod.species_HF)}}};
inline constexpr std::array<double, 6> BORN_RADII_H2O2 = {{{_fmt_born(const_mod.species_H2O2)}}};
inline constexpr std::array<double, 12> BORN_RADII_CARO = {{{_fmt_born(const_mod.species_CARO)}}};

{chr(10).join(blocks)}

// 33-coefficient reaction-invariant Chebyshev/Pitzer solvation basis for H2SO4 & CARO
inline constexpr std::array<double, 33> H2SO4_INVARIANT_RK_COEFFS = {{
{_fmt_1d(act_mod.h2so4_invariant_rk_coeffs, "    ")}
}};

// Full-range HF-H2O 4-term Redlich-Kister bridge parameters
inline constexpr std::array<double, 4> HF_RK_A = {{{", ".join(_fmt(x) for x in hf_a)}}};
inline constexpr std::array<double, 4> HF_RK_B = {{{", ".join(_fmt(x) for x in hf_b)}}};

// H2O2-H2O Redlich-Kister parameter sets [cal/mol & cal/(mol*K)]
struct H2O2RKParams {{
    double H0_cal;
    double S0_cal_K;
    double B1_cal;
    double B2_cal;
    double H3_cal;
    double S3_cal_K;
}};

inline constexpr H2O2RKParams H2O2_RK_SCATCHARD_1952 = {{
    {_fmt(sc["H0_cal"])}, {_fmt(sc["S0_cal_K"])}, {_fmt(sc["B1_cal"])},
    {_fmt(sc["B2_cal"])}, {_fmt(sc["B3_cal"])}, 0.0
}};

inline constexpr H2O2RKParams H2O2_RK_MANATT_2004 = {{
    {_fmt(mn["H0_cal"])}, {_fmt(mn["S0_cal_K"])}, {_fmt(mn["B1_cal"])},
    {_fmt(mn["B2_cal"])}, {_fmt(mn["H3_cal"])}, {_fmt(mn["S3_cal_K"])}
}};

}} // namespace acid_vle
"""


def sync_all(output_dir: Path = INCLUDE_OUT_DIR, check_only: bool = False) -> str:
    sha256_hex = compute_parameter_sha256()
    const_text = render_constants_header(sha256_hex)
    act_text = render_activity_header(sha256_hex)

    output_dir.mkdir(parents=True, exist_ok=True)
    const_path = output_dir / "constants_gen.hpp"
    act_path = output_dir / "activity_parameters_gen.hpp"

    if check_only:
        if not const_path.exists() or not act_path.exists():
            raise RuntimeError("Generated C++ headers are missing; run sync_params_to_cpp.py.")
        if const_path.read_text() != const_text or act_path.read_text() != act_text:
            raise RuntimeError(
                f"C++ constexpr headers are out of sync with Python parameters (expected SHA-256 {sha256_hex})."
            )
        return sha256_hex

    const_path.write_text(const_text)
    act_path.write_text(act_text)
    return sha256_hex


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Python thermo/activity parameters to C++17 constexpr headers.")
    parser.add_argument("--check", action="store_true", help="Verify existing generated headers match Python SHA-256.")
    args = parser.parse_args()
    digest = sync_all(check_only=args.check)
    mode = "Verified" if args.check else "Generated"
    print(f"{mode} C++17 constexpr headers (SHA-256: {digest})")


if __name__ == "__main__":
    main()
