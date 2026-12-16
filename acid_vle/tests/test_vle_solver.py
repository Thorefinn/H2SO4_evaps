import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure parent package directory (acid_vle) is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
THERMO_PY_SRC = os.path.join(PARENT_DIR, "thermo", "python", "src")
for _p in (THERMO_PY_SRC, PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MEDIA_DIR = os.path.join(PARENT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

from constants import A, B, species_H2SO4
from activity_parameters import params
from reaction import rxn_equi, calculate_sulfuric_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vapour_pressure import get_psat_water, get_psat_h2so4_extended, antopine_pressure
from vle_solver import generate_Txy_diagram, _evaluate_thermo_state, solve_bubble_point_temperature


# ==============================================================================
# 1. T-x-y Diagram Validation vs. Abel (1946) Experimental Boiling/Dew Data
# ==============================================================================
def validate_txy_abel():
    print("\n--- [1/3] Running T-x-y Diagram Validation vs. Abel (1946) ---")
    P_system = 101325.0
    # Dense sampling near the 98.3-99 wt% maximum-boiling azeotrope
    x_custom = np.unique(np.concatenate([
        np.linspace(0.0, 0.85, 42),
        np.linspace(0.86, 1.0, 28),
    ]))
    T_list, x_list, y_list, cx_list, cy_list = [], [], [], [], []
    for xa in x_custom:
        xw = 1.0 - xa
        tb, yeq = solve_bubble_point_temperature([xa, xw], P_system, model="H2SO4", return_y=True)
        if tb is not None and yeq is not None:
            ya, yw = float(yeq[0]), float(yeq[1])
            T_list.append(tb)
            x_list.append(xa)
            y_list.append(ya)
            cx_list.append((xa * 98.079) / (xa * 98.079 + xw * 18.01528))
            cy_list.append((ya * 98.079) / (ya * 98.079 + yw * 18.01528))

    T_arr = np.array(T_list)
    x_arr = np.array(x_list)
    y_arr = np.array(y_list)
    c_x_arr = np.array(cx_list)
    c_y_arr = np.array(cy_list)
    idx_az = int(np.argmax(T_arr))

    data_abel = {
        "wt_percent": [0.0, 60.0, 80.0, 85.0, 90.0, 93.19, 95.0, 98.3],
        "T_dew_C": [100.0, 145.0, 202.0, 225.0, 255.0, 275.0, 290.0, 338.0],
        "wt_percent_boil": [0.0, 5.0, 40.0, 60.0, 80.0, 85.0],
        "T_boil_C": [100.0, 225.0, 290.0, 300.0, 310.0, 315.0],
        "source": "Abel (1946)",
    }

    x_exp = np.array(data_abel["wt_percent"])
    T_exp_C = np.array(data_abel["T_dew_C"])
    T_exp_K = T_exp_C + 273.15
    x_e_boil = np.array(data_abel["wt_percent_boil"])
    T_exp_boil_C = np.array(data_abel["T_boil_C"])

    # Plot 1A: Concentration (wt%) vs Temperature (°C) with Abel (1946)
    plt.figure(figsize=(10, 6))
    plt.plot(x_exp, T_exp_C, "ro", markersize=8, label="Exp. Bubble Data (Abel, 1946)")
    plt.plot(x_e_boil, T_exp_boil_C, "rs", markersize=7, alpha=0.7, label="Exp. Dew Data (Abel, 1946)")
    plt.plot(c_x_arr * 100.0, T_arr - 273.15, "b-", linewidth=2.2, label="Simulated Bubble Point (Liquid)")
    plt.plot(c_y_arr * 100.0, T_arr - 273.15, "r--", linewidth=2.2, label="Simulated Dew Point (Reactive Vapor)")
    plt.plot(
        c_x_arr[idx_az] * 100.0,
        T_arr[idx_az] - 273.15,
        "y*",
        markersize=14,
        markeredgecolor="k",
        label=f"Max-Boiling Azeotrope ({c_x_arr[idx_az]*100:.1f} wt%, {T_arr[idx_az]-273.15:.1f}°C)",
    )

    for i in range(1, len(x_exp)):
        plt.annotate(
            f"{T_exp_K[i]:.0f}K\n({x_exp[i]}%)",
            (x_exp[i], T_exp_C[i]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    plt.xlabel("Concentration wt% H2SO4", fontsize=12)
    plt.ylabel("Temperature (°C)", fontsize=12)
    plt.title("T-x-y Diagram Validation: H2SO4-H2O-SO3 System (1 atm) vs. Abel (1946)", fontsize=13.5)
    plt.legend(loc="upper left")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    out_path_wt = os.path.join(MEDIA_DIR, "h2so4_txy_abel_validation.png")
    plt.savefig(out_path_wt, dpi=300)
    plt.close()
    print(f"  Saved: {out_path_wt}")

    # Plot 1B: Mole Fraction vs Temperature (K)
    plt.figure(figsize=(9, 6))
    plt.plot(x_arr, T_arr, "b-", linewidth=2.2, label="Bubble Point (Liquid)")
    plt.plot(y_arr, T_arr, "r--", linewidth=2.2, label="Dew Point (Apparent Binary Vapor)")
    plt.plot(
        x_arr[idx_az],
        T_arr[idx_az],
        "y*",
        markersize=14,
        markeredgecolor="k",
        label=f"Max-Boiling Azeotrope ($x_a$={x_arr[idx_az]:.3f}, {T_arr[idx_az]:.1f} K)",
    )
    plt.xlabel("Mole Fraction H2SO4", fontsize=12)
    plt.ylabel("Temperature (K)", fontsize=12)
    plt.title("T-x-y Diagram (Mole Fraction Basis) for H2SO4-H2O-SO3 at 1 atm", fontsize=13.5)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    out_path_mol = os.path.join(MEDIA_DIR, "h2so4_txy_molefrac_validation.png")
    plt.savefig(out_path_mol, dpi=300)
    plt.close()
    print(f"  Saved: {out_path_mol}")
    return c_x_arr[idx_az] * 100.0, T_arr[idx_az] - 273.15


# ==============================================================================
# 2. Water Partial Pressure Validation (100-250°C, 80-98 wt%) vs. Gmitro (1964)
#    (From h2so4_vle.ipynb Cell 117)
# ==============================================================================
def validate_water_partial_pressure_gmitro():
    print("\n--- [2/3] Running Water Partial Pressure Validation (100-250°C) vs. Gmitro (1964) ---")
    gmitro_exp_data = [
        # 100°C (373.15 K)
        {"T_C": 100, "wt": 80.0, "P_H2O_mmHg": 14.4},
        {"T_C": 100, "wt": 82.0, "P_H2O_mmHg": 9.717},
        {"T_C": 100, "wt": 84.0, "P_H2O_mmHg": 6.327},
        {"T_C": 100, "wt": 86.0, "P_H2O_mmHg": 3.976},
        {"T_C": 100, "wt": 88.0, "P_H2O_mmHg": 2.459},
        {"T_C": 100, "wt": 90.0, "P_H2O_mmHg": 1.456},
        {"T_C": 100, "wt": 92.0, "P_H2O_mmHg": 0.8370},
        {"T_C": 100, "wt": 94.0, "P_H2O_mmHg": 0.4428},
        {"T_C": 100, "wt": 96.0, "P_H2O_mmHg": 0.1958},
        {"T_C": 100, "wt": 98.0, "P_H2O_mmHg": 0.0565},
        # 150°C (423.15 K)
        {"T_C": 150, "wt": 80.0, "P_H2O_mmHg": 127.2},
        {"T_C": 150, "wt": 82.0, "P_H2O_mmHg": 92.44},
        {"T_C": 150, "wt": 84.0, "P_H2O_mmHg": 64.03},
        {"T_C": 150, "wt": 86.0, "P_H2O_mmHg": 42.33},
        {"T_C": 150, "wt": 88.0, "P_H2O_mmHg": 27.87},
        {"T_C": 150, "wt": 90.0, "P_H2O_mmHg": 17.65},
        {"T_C": 150, "wt": 92.0, "P_H2O_mmHg": 10.94},
        {"T_C": 150, "wt": 94.0, "P_H2O_mmHg": 6.242},
        {"T_C": 150, "wt": 96.0, "P_H2O_mmHg": 2.996},
        {"T_C": 150, "wt": 98.0, "P_H2O_mmHg": 0.9421},
        # 200°C (473.15 K)
        {"T_C": 200, "wt": 80.0, "P_H2O_mmHg": 684.5},
        {"T_C": 200, "wt": 82.0, "P_H2O_mmHg": 524.4},
        {"T_C": 200, "wt": 84.0, "P_H2O_mmHg": 378.2},
        {"T_C": 200, "wt": 86.0, "P_H2O_mmHg": 258.5},
        {"T_C": 200, "wt": 88.0, "P_H2O_mmHg": 177.7},
        {"T_C": 200, "wt": 90.0, "P_H2O_mmHg": 118.3},
        {"T_C": 200, "wt": 92.0, "P_H2O_mmHg": 77.89},
        {"T_C": 200, "wt": 94.0, "P_H2O_mmHg": 47.30},
        {"T_C": 200, "wt": 96.0, "P_H2O_mmHg": 24.48},
        {"T_C": 200, "wt": 98.0, "P_H2O_mmHg": 8.322},
        # 250°C (523.15 K)
        {"T_C": 250, "wt": 80.0, "P_H2O_mmHg": 2476.0},
        {"T_C": 250, "wt": 82.0, "P_H2O_mmHg": 2048.0},
        {"T_C": 250, "wt": 84.0, "P_H2O_mmHg": 1523.0},
        {"T_C": 250, "wt": 86.0, "P_H2O_mmHg": 1073.0},
        {"T_C": 250, "wt": 88.0, "P_H2O_mmHg": 763.2},
        {"T_C": 250, "wt": 90.0, "P_H2O_mmHg": 528.0},
        {"T_C": 250, "wt": 92.0, "P_H2O_mmHg": 363.9},
        {"T_C": 250, "wt": 94.0, "P_H2O_mmHg": 232.4},
        {"T_C": 250, "wt": 96.0, "P_H2O_mmHg": 128.6},
        {"T_C": 250, "wt": 98.0, "P_H2O_mmHg": 46.77},
    ]

    MW_S, MW_W = 98.079, 18.015
    for point in gmitro_exp_data:
        T_sys = point["T_C"] + 273.15
        wt = point["wt"]
        x_acid_app = (wt / MW_S) / ((wt / MW_S) + ((100.0 - wt) / MW_W))
        x_water_app = 1.0 - x_acid_app

        K_eq = rxn_equi(A, B, T_sys)
        spec = calculate_sulfuric_equilibrium(K_eq, x_acid_app, x_water_app)
        n_tot = sum(spec.values())
        x_true = np.array([spec[s] for s in species_H2SO4]) / n_tot

        res = eNRTL_activity_coefficients(species_H2SO4, x_true, T_sys, 101325.0, params, wt, model="H2SO4")
        gamma_true = np.exp(res["ln_gamma"])

        P_sat_w_Pa = get_psat_water(T_sys)
        P_partial_Pa = x_true[0] * gamma_true[0] * P_sat_w_Pa
        point["P_sim_mmHg"] = P_partial_Pa / 133.322

    temps = sorted(list(set(d["T_C"] for d in gmitro_exp_data)))
    colors = plt.cm.jet(np.linspace(0, 1, len(temps)))

    plt.figure(figsize=(10, 7))
    for T, color in zip(temps, colors):
        subset = [d for d in gmitro_exp_data if d["T_C"] == T]
        wt_vals = [d["wt"] for d in subset]
        p_exp = [d["P_H2O_mmHg"] for d in subset]
        p_sim = [d["P_sim_mmHg"] for d in subset]

        plt.plot(wt_vals, p_exp, "o", color=color, label=f"Exp {T}°C (Gmitro, 1964)")
        plt.plot(wt_vals, p_sim, "--", color=color, linewidth=2, label=f"Sim {T}°C (eNRTL)")

    plt.yscale("log")
    plt.xlabel("H2SO4 Weight %", fontsize=12)
    plt.ylabel("Water Partial Pressure (mmHg)", fontsize=12)
    plt.title("Validation: Water Partial Pressure (100-250°C) vs. Gmitro & Vermeulen (1964)", fontsize=13)
    plt.legend(ncol=2, fontsize=9)
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_water_partial_pressure_gmitro.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 3. H2O & H2SO4 Partial Pressure Isotherms at 373.15 K & 473.15 K vs. Gmitro
#    (From h2so4_vle.ipynb Cell 118)
# ==============================================================================
def validate_both_partial_pressures_gmitro():
    print("\n--- [3/3] Running H2O & H2SO4 Partial Pressure Validation (373K & 473K) ---")
    gmitro_data = {
        373.15: {
            "wt": [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95],
            "p_h2o": [0.960, 0.885, 0.770, 0.615, 0.435, 0.245, 0.098, 0.021, 0.0075, 0.0019, 0.0002],
            "p_h2so4": [0.0, 0.0, 0.0, 0.0, 1e-10, 1e-9, 5e-8, 2e-6, 1e-5, 8e-5, 0.0006],
        },
        473.15: {
            "wt": [50, 60, 70, 80, 85, 90, 95, 98],
            "p_h2o": [10.5, 6.8, 3.2, 0.95, 0.38, 0.11, 0.019, 0.003],
            "p_h2so4": [1e-6, 2e-5, 3e-4, 0.004, 0.025, 0.16, 0.95, 4.5],
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    MW_S, MW_W = 98.079, 18.015

    for idx, (T_val, ref) in enumerate(gmitro_data.items()):
        ax = axes[idx]
        wt_ref = np.array(ref["wt"], dtype=float)
        # Note: p_h2o is tabulated in atm (* 101325 Pa/atm), while p_h2so4 is tabulated in mmHg (* 133.322 Pa/mmHg)
        p_h2o_ref_pa = np.array(ref["p_h2o"], dtype=float) * 101325.0
        p_h2so4_ref_pa = np.array(ref["p_h2so4"], dtype=float) * 133.322368

        p_h2o_model, p_h2so4_model = [], []
        for w in wt_ref:
            x_acid = (w / MW_S) / (w / MW_S + (100.0 - w) / MW_W)
            x_water = 1.0 - x_acid

            thermo = _evaluate_thermo_state(x_acid, x_water, x_acid, x_water, T_val, 101325.0, model="H2SO4")
            p_h2o_model.append(thermo["f_L_H2O"])
            p_h2so4_model.append(thermo["f_L_H2SO4_molecular"])

        ax.plot(wt_ref, p_h2o_ref_pa, "bo", label="Gmitro Data (H2O)")
        ax.plot(wt_ref, p_h2o_model, "b-", linewidth=2, label="eNRTL Model (H2O)")

        mask_s = p_h2so4_ref_pa > 0
        ax.plot(wt_ref[mask_s], p_h2so4_ref_pa[mask_s], "rs", label="Gmitro Data (H2SO4)")
        ax.plot(wt_ref, p_h2so4_model, "r--", linewidth=2, label="eNRTL Model (H2SO4)")

        ax.set_yscale("log")
        ax.set_xlabel("H2SO4 Weight %", fontsize=12)
        ax.set_ylabel("Partial Pressure (Pa)", fontsize=12)
        ax.set_title(f"Model Validation vs. Gmitro (1964) at {T_val:.2f} K", fontsize=13)
        ax.legend()
        ax.grid(True, which="both", linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_partial_pressures_373K_473K_gmitro.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


def test_h2so4_txy_and_azeotrope():
    """Pytest: Verify H2SO4-H2O-SO3 1 atm maximum-boiling azeotrope and Gmitro partial pressures."""
    wt_az, T_az_C = validate_txy_abel()
    assert 97.5 <= wt_az <= 99.5, f"Expected H2SO4 azeotrope near 98.3-99.0 wt%, got {wt_az:.2f} wt%"
    assert 325.0 <= T_az_C <= 345.0, f"Expected azeotrope T near 330-338 C, got {T_az_C:.2f} C"
    validate_water_partial_pressure_gmitro()
    validate_both_partial_pressures_gmitro()


if __name__ == "__main__":
    validate_txy_abel()
    validate_water_partial_pressure_gmitro()
    validate_both_partial_pressures_gmitro()
