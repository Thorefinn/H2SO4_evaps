import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Ensure parent package directory (acid_vle) is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
THERMO_PY_SRC = os.path.join(PARENT_DIR, "thermo", "python", "src")
for _p in (THERMO_PY_SRC, PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MEDIA_DIR = os.path.join(PARENT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

from constants import A, B, P, species_H2SO4
from activity_parameters import params
from reaction import rxn_equi, calculate_sulfuric_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from utils import h2so4_mole_fraction

MW_H2SO4 = 98.079
MW_H2O = 18.015


def mole_fraction_to_wt_percent(x_a):
    """Convert mole fraction of H2SO4 to weight percent."""
    if x_a <= 0.0:
        return 0.0
    if x_a >= 1.0:
        return 100.0
    mass_h2so4 = x_a * MW_H2SO4
    mass_h2o = (1.0 - x_a) * MW_H2O
    return (mass_h2so4 / (mass_h2so4 + mass_h2o)) * 100.0


def convert_molality_to_wt_percent(molality):
    """Converts molality of H2SO4 (mol/kg H2O) to weight percent."""
    mass_h2so4 = molality * MW_H2SO4
    mass_h2o = 1000.0
    return (mass_h2so4 / (mass_h2so4 + mass_h2o)) * 100.0


# ==============================================================================
# 1. Water Activity Coefficient Validation at 80°C vs. Table A
#    (From h2so4_vle.ipynb Cell 119)
# ==============================================================================
def validate_water_activity_80C():
    print("\n--- [1/3] Running Water Activity Coefficient Validation at 80°C (Table A) ---")
    table_A = [
        [1.00, 80.0, -8.876, 0.000],
        [0.99, 80.0, -8.893, 0.006],
        [0.98, 80.0, -9.122, 0.008],
        [0.97, 80.0, -9.085, 0.005],
        [0.96, 80.0, -8.957, -0.001],
        [0.95, 80.0, -8.787, -0.011],
        [0.90, 80.0, -7.847, -0.101],
        [0.85, 80.0, -7.064, -0.237],
        [0.80, 80.0, -6.481, -0.389],
        [0.75, 80.0, -6.073, -0.549],
        [0.70, 80.0, -5.760, -0.719],
        [0.65, 80.0, -5.477, -0.920],
        [0.60, 80.0, -5.162, -1.196],
        [0.55, 80.0, -4.757, -1.621],
        [0.50, 80.0, -4.195, -2.271],
        [0.45, 80.0, -3.662, -3.145],
        [0.40, 80.0, -3.094, -3.145],
        [0.35, 80.0, -2.512, -4.709],
        [0.30, 80.0, -1.960, -5.537],
        [0.25, 80.0, -1.443, -7.372],
        [0.20, 80.0, -0.973, -8.891],
        [0.15, 80.0, -0.577, -11.020],
        [0.10, 80.0, -0.273, -13.080],
        [0.05, 80.0, -0.077, -16.193],
        [0.00, 80.0,  0.000, -19.721],
    ]
    table_A_array = np.array(table_A)
    x_a_exp = table_A_array[:, 0]
    ln_gamma_w_exp = table_A_array[:, 2]
    gamma_w_exp = np.exp(ln_gamma_w_exp)
    wt_percent_exp = np.array([mole_fraction_to_wt_percent(x) for x in x_a_exp])

    T_var = 80.0 + 273.15
    simulation_results = []

    for wt, x_a_apparent, g_exp in zip(wt_percent_exp, x_a_exp, gamma_w_exp):
        n_water_in = 1.0 - x_a_apparent
        mole = h2so4_mole_fraction(wt, T_var, model="H2SO4")
        H2SO4_n_liq = mole["moles_H2SO4"]
        H2O_n_liq = mole["moles_H2O"]

        liq_comp_conc = calculate_sulfuric_equilibrium(
            rxn_equi(A, B, T_var), H2SO4_n_liq, H2O_n_liq, T_system=T_var, use_activity=True
        )
        liq_comp_conc_old = calculate_sulfuric_equilibrium(
            rxn_equi(A, B, T_var), H2SO4_n_liq, H2O_n_liq, T_system=T_var, use_activity=False
        )

        n_true_array = np.array([liq_comp_conc[s] for s in species_H2SO4])
        x_var = n_true_array / np.sum(n_true_array)

        n_true_array_old = np.array([liq_comp_conc_old[s] for s in species_H2SO4])
        x_var_old = n_true_array_old / np.sum(n_true_array_old)

        solution_exp = eNRTL_activity_coefficients(species_H2SO4, x_var, T_var, P, params, wt, model="H2SO4")
        gamma_w_true = np.exp(solution_exp["ln_gamma"][0])
        solution_old = eNRTL_activity_coefficients(
            species_H2SO4, x_var_old, T_var, P, params, wt, mid_range_A=0, model="H2SO4"
        )
        gamma_w_old = np.exp(solution_old["ln_gamma"][0])

        x_w_true = x_var[0]
        x_w_true_old = x_var_old[0]

        if n_water_in > 1e-20:
            gamma_w_sim_apparent = gamma_w_true * (x_w_true / n_water_in)
            gamma_w_sim_apparent_old = gamma_w_old * (x_w_true_old / n_water_in)
        else:
            gamma_w_sim_apparent = 0.0
            gamma_w_sim_apparent_old = 0.0

        simulation_results.append(
            {
                "Mole Fraction H2SO4": x_a_apparent,
                "Wt%": wt,
                "Simulated γ_w_real": gamma_w_true,
                "Simulated γ_w_apparent": gamma_w_sim_apparent,
                "simulation_γ_w_apparent_old": gamma_w_sim_apparent_old,
                "Experimental γ_w": g_exp,
            }
        )

    df_results = pd.DataFrame(simulation_results)

    plt.figure(figsize=(10, 7))
    mask = df_results["Simulated γ_w_apparent"] > 0
    plt.plot(
        df_results.loc[mask, "Mole Fraction H2SO4"],
        df_results.loc[mask, "Simulated γ_w_apparent"],
        "b-o",
        linewidth=2,
        markersize=5,
        label="eNRTL-PDH Simulation (Apparent Updated)",
    )
    plt.plot(
        df_results.loc[mask, "Mole Fraction H2SO4"],
        df_results.loc[mask, "simulation_γ_w_apparent_old"],
        "r-o",
        linewidth=1.5,
        markersize=4,
        alpha=0.7,
        label="eNRTL-PDH Simulation (Unsuppressed K1)",
    )
    plt.plot(
        df_results["Mole Fraction H2SO4"],
        df_results["Simulated γ_w_real"],
        "g--o",
        linewidth=2,
        markersize=5,
        label="eNRTL-PDH Simulation (True Species)",
    )
    plt.plot(x_a_exp, gamma_w_exp, "kx", markersize=8, markeredgewidth=2, label="Experimental Data (Table A)")

    plt.yscale("log")
    plt.xlabel("H₂SO₄ Mole Fraction", fontsize=12)
    plt.ylabel("Water Activity Coefficient (γ_w)", fontsize=12)
    plt.title(f"Water Activity Coefficient: Simulated vs. Experimental at {T_var - 273.15:.0f}°C", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_water_activity_80C_validation.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 2. Multi-Temperature Water Activity Coefficient Validation (0-330°C) & Contours
#    (From h2so4_vle.ipynb Cell 121)
# ==============================================================================
def validate_multi_temp_water_activity():
    print("\n--- [2/3] Running Multi-Temperature Water Activity Validation (0-330°C) ---")
    xa_full = np.array(
        [1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
         0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]
    )
    ln_gamma_water_data_full = [
        {"Temperature_C": 0.0, "xa": xa_full, "ln_gamma_w": np.array([-12.421, -12.410, -12.608, -12.537, -12.375, -12.174, -11.060, -10.098, -9.339, -8.746, -8.249, -7.781, -7.282, -6.697, -5.997, -5.125, -4.291, -3.490, -2.720, -2.001, -1.359, -0.815, -0.383, -0.100, -0.000])},
        {"Temperature_C": 10.0, "xa": xa_full, "ln_gamma_w": np.array([-11.880, -11.873, -12.077, -12.010, -11.853, -11.656, -10.565, -9.626, -8.892, -8.324, -7.853, -7.412, -6.945, -6.395, -5.728, -4.913, -4.119, -3.349, -2.609, -1.918, -1.301, -0.777, -0.365, -0.096, -0.000])},
        {"Temperature_C": 25.0, "xa": xa_full, "ln_gamma_w": np.array([-11.130, -11.130, -11.340, -11.280, -11.130, -10.940, -9.883, -8.978, -8.280, -7.748, -7.314, -6.912, -6.485, -5.979, -5.351, -4.613, -3.876, -3.150, -2.453, -1.802, -1.220, -0.725, -0.340, -0.091, -0.000])},
        {"Temperature_C": 50.0, "xa": xa_full, "ln_gamma_w": np.array([-10.020, -10.030, -10.250, -10.201, -10.061, -9.881, -8.879, -8.030, -7.387, -6.913, -6.537, -6.193, -5.822, -5.370, -4.784, -4.154, -3.501, -2.844, -2.215, -1.627, -1.098, -0.649, -0.305, -0.083, -0.000])},
        {"Temperature_C": 80.0, "xa": xa_full, "ln_gamma_w": np.array([-8.876, -8.893, -9.122, -9.085, -8.957, -8.787, -7.847, -7.064, -6.481, -6.073, -5.760, -5.477, -5.162, -4.757, -4.195, -3.662, -3.094, -2.512, -1.960, -1.443, -0.973, -0.577, -0.273, -0.077, -0.000])},
        {"Temperature_C": 100.0, "xa": xa_full, "ln_gamma_w": np.array([-8.209, -8.226, -8.457, -8.427, -8.305, -8.140, -7.240, -6.500, -5.954, -5.587, -5.291, -4.994, -4.671, -4.407, -3.850, -3.342, -2.845, -2.308, -1.807, -1.334, -0.900, -0.538, -0.258, -0.075, -0.000])},
        {"Temperature_C": 150.0, "xa": xa_full, "ln_gamma_w": np.array([-6.828, -6.801, -7.012, -6.993, -6.880, -6.719, -5.923, -5.294, -4.836, -4.563, -4.373, -4.205, -3.989, -3.679, -3.127, -2.719, -2.292, -1.861, -1.474, -1.107, -0.756, -0.471, -0.238, -0.082, -0.000])},
        {"Temperature_C": 200.0, "xa": xa_full, "ln_gamma_w": np.array([-5.812, -5.646, -5.783, -5.756, -5.634, -5.469, -4.789, -4.282, -3.914, -3.721, -3.595, -3.484, -3.323, -3.081, -2.560, -2.196, -1.839, -1.500, -1.215, -0.940, -0.661, -0.442, -0.243, -0.102, 0.000])},
        {"Temperature_C": 250.0, "xa": xa_full, "ln_gamma_w": np.array([-5.134, -4.695, -4.683, -4.617, -4.461, -4.283, -3.746, -3.383, -3.119, -2.988, -2.902, -2.824, -2.704, -2.527, -2.104, -1.787, -1.492, -1.236, -1.032, -0.830, -0.617, -0.445, -0.271, -0.132, 0.000])},
        {"Temperature_C": 300.0, "xa": xa_full, "ln_gamma_w": np.array([-4.789, -3.907, -3.651, -3.505, -3.283, -3.084, -2.729, -2.543, -2.403, -2.318, -2.244, -2.169, -2.075, -1.950, -1.723, -1.486, -1.258, -1.078, -0.930, -0.778, -0.622, -0.476, -0.320, -0.167, 0.000])},
        {"Temperature_C": 330.0, "xa": xa_full, "ln_gamma_w": np.array([-4.744, -3.500, -3.046, -2.829, -2.549, -2.335, -2.111, -2.049, -1.999, -1.931, -1.849, -1.761, -1.674, -1.571, -1.518, -1.357, -1.177, -1.030, -0.910, -0.774, -0.649, -0.506, -0.359, -0.189, 0.000])},
    ]

    all_results = []
    for temp_data in ln_gamma_water_data_full:
        T_C = temp_data["Temperature_C"]
        T_K = T_C + 273.15
        xa_exp = temp_data["xa"]
        gamma_w_exp = np.exp(temp_data["ln_gamma_w"])
        wt_percent_exp = np.array([mole_fraction_to_wt_percent(x) for x in xa_exp])

        for wt, x_a_apparent, gamma_exp in zip(wt_percent_exp, xa_exp, gamma_w_exp):
            n_water_in = 1.0 - x_a_apparent
            mole = h2so4_mole_fraction(wt, T_K, model="H2SO4")
            liq_comp_conc = calculate_sulfuric_equilibrium(
                rxn_equi(A, B, T_K), mole["moles_H2SO4"], mole["moles_H2O"]
            )
            n_true_array = np.array([liq_comp_conc[s] for s in species_H2SO4])
            x_var = n_true_array / np.sum(n_true_array)

            solution_exp = eNRTL_activity_coefficients(species_H2SO4, x_var, T_K, P, params, wt, model="H2SO4")
            gamma_w_true = np.exp(solution_exp["ln_gamma"][0])
            x_w_true = x_var[0]

            gamma_w_sim_apparent = gamma_w_true * (x_w_true / n_water_in) if n_water_in > 1e-10 else 0.0
            rel_err = np.abs((gamma_w_sim_apparent - gamma_exp) / gamma_exp) * 100.0
            abs_err = np.abs(gamma_w_sim_apparent - gamma_exp)

            all_results.append(
                {
                    "Temperature_C": T_C,
                    "Mole Fraction H2SO4": x_a_apparent,
                    "Wt%": wt,
                    "Simulated γ_w": gamma_w_sim_apparent,
                    "Experimental γ_w": gamma_exp,
                    "% Relative Error": rel_err,
                    "abs Error": abs_err,
                }
            )

    df_all = pd.DataFrame(all_results)

    # Plot 2A: Isotherm Line Plot (100, 150, 200, 250°C)
    fig1, ax1 = plt.subplots(figsize=(10, 7))
    selected_temps = [100.0, 150.0, 200.0, 250.0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(selected_temps)))

    for i, T_C in enumerate(selected_temps):
        df_temp = df_all[(df_all["Temperature_C"] == T_C) & (df_all["Simulated γ_w"] > 0)]
        ax1.plot(
            df_temp["Mole Fraction H2SO4"],
            df_temp["Simulated γ_w"],
            "o-",
            color=colors[i],
            linewidth=2,
            markersize=5,
            label=f"Sim {T_C:.0f}°C",
        )
        ax1.plot(
            df_temp["Mole Fraction H2SO4"],
            df_temp["Experimental γ_w"],
            "x--",
            color=colors[i],
            markersize=6,
            markeredgewidth=2,
            label=f"Exp {T_C:.0f}°C",
        )

    ax1.set_xlabel("H₂SO₄ Mole Fraction", fontsize=12)
    ax1.set_ylabel("Water Activity Coefficient (γ_H₂O)", fontsize=12)
    ax1.set_title("Water Activity Coefficient Validation (100-250°C Isotherms)", fontsize=14)
    ax1.legend(fontsize=9, ncol=2)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.set_yscale("log")
    plt.tight_layout()
    out_line = os.path.join(MEDIA_DIR, "h2so4_activity_coeff_isotherms.png")
    plt.savefig(out_line, dpi=300)
    plt.close()
    print(f"  Saved: {out_line}")

    # Plot 2B: Relative Error Plot
    fig_err, ax_err = plt.subplots(figsize=(10, 6))
    for i, T_C in enumerate(selected_temps):
        df_temp = df_all[(df_all["Temperature_C"] == T_C) & (df_all["Mole Fraction H2SO4"] < 1.0)]
        ax_err.plot(
            df_temp["Mole Fraction H2SO4"],
            df_temp["% Relative Error"],
            "o-",
            color=colors[i],
            linewidth=2,
            label=f"{T_C:.0f}°C",
        )
    ax_err.set_xlabel("H₂SO₄ Mole Fraction", fontsize=12)
    ax_err.set_ylabel("Relative Error (%)", fontsize=12)
    ax_err.set_title("Water Activity Coefficient Relative Error vs. Concentration", fontsize=14)
    ax_err.legend(fontsize=10)
    ax_err.grid(True, linestyle="--", alpha=0.6)
    ax_err.set_yscale("log")
    plt.tight_layout()
    out_err = os.path.join(MEDIA_DIR, "h2so4_activity_coeff_relative_error.png")
    plt.savefig(out_err, dpi=300)
    plt.close()
    print(f"  Saved: {out_err}")

    # Plot 2C: 3-Panel Contour Map (Simulated log10(γ_w), Experimental log10(γ_w), Absolute Error)
    df_grid = df_all[df_all["Mole Fraction H2SO4"] < 1.0]
    temps = np.sort(df_grid["Temperature_C"].unique())
    x_fracs = np.sort(df_grid["Mole Fraction H2SO4"].unique())
    X, Y = np.meshgrid(x_fracs, temps)
    Z_sim = np.zeros_like(X)
    Z_exp = np.zeros_like(X)
    Z_abs_err = np.zeros_like(X)

    for i, temp in enumerate(temps):
        for j, x_frac in enumerate(x_fracs):
            df_pt = df_grid[
                (df_grid["Temperature_C"] == temp)
                & (np.abs(df_grid["Mole Fraction H2SO4"] - x_frac) < 1e-4)
            ]
            if len(df_pt) > 0:
                val_sim = df_pt["Simulated γ_w"].values[0]
                val_exp = df_pt["Experimental γ_w"].values[0]
                Z_sim[i, j] = np.log10(max(val_sim, 1e-20))
                Z_exp[i, j] = np.log10(max(val_exp, 1e-20))
                Z_abs_err[i, j] = df_pt["abs Error"].values[0]

    fig2, (ax2, ax3, ax4) = plt.subplots(1, 3, figsize=(18.5, 5.5))
    levels = np.linspace(np.nanmin(Z_exp), np.nanmax(Z_exp), 20)

    cf1 = ax2.contourf(X, Y, Z_sim, levels=levels, cmap="viridis")
    ax2.set_title("Simulated log₁₀(γ_H₂O)")
    ax2.set_xlabel("H₂SO₄ Mole Fraction")
    ax2.set_ylabel("Temperature (°C)")
    cb1 = plt.colorbar(cf1, ax=ax2)
    cb1.set_label("log₁₀(γ_H₂O)")

    cf2 = ax3.contourf(X, Y, Z_exp, levels=levels, cmap="viridis")
    ax3.set_title("Experimental log₁₀(γ_H₂O)")
    ax3.set_xlabel("H₂SO₄ Mole Fraction")
    ax3.set_ylabel("Temperature (°C)")
    cb2 = plt.colorbar(cf2, ax=ax3)
    cb2.set_label("log₁₀(γ_H₂O)")

    cf3 = ax4.contourf(X, Y, Z_abs_err, levels=20, cmap="inferno")
    ax4.set_title("Absolute Error |γ_sim - γ_exp|")
    ax4.set_xlabel("H₂SO₄ Mole Fraction")
    ax4.set_ylabel("Temperature (°C)")
    cb3 = plt.colorbar(cf3, ax=ax4)
    cb3.set_label("|γ_sim - γ_exp|")

    plt.tight_layout()
    out_contour = os.path.join(MEDIA_DIR, "h2so4_activity_coeff_contours.png")
    plt.savefig(out_contour, dpi=300)
    plt.close()
    print(f"  Saved: {out_contour}")


# ==============================================================================
# 3. Mean Molal Activity Coefficient γ± vs. Molality & Pitzer Comparison
#    (From h2so4_vle.ipynb Cells 122 & 123)
# ==============================================================================
def validate_gamma_pm_vs_molality():
    print("\n--- [3/3] Running Mean Molal Activity Coefficient γ± vs. Molality (Table 6 & Pitzer) ---")
    exp_data = {
        "molality": np.array(
            [0.001, 0.002, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
             0.80, 0.90, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80,
             3.00, 3.20, 3.40, 3.60, 3.80, 4.00, 4.20, 4.40, 4.60, 4.80, 5.00, 5.20,
             5.40, 5.60, 5.80, 6.00, 10.00, 15.00, 20.00]
        ),
        "gamma_st": np.array(
            [0.8152, 0.7384, 0.6146, 0.4189, 0.3098, 0.2436, 0.1916, 0.1672, 0.1525, 0.1425,
             0.1353, 0.1300, 0.1259, 0.1228, 0.1204, 0.1173, 0.1157, 0.1153, 0.1157, 0.1169,
             0.1186, 0.1209, 0.1237, 0.1269, 0.1306, 0.1347, 0.1393, 0.1443, 0.1498, 0.1556,
             0.1620, 0.1687, 0.1758, 0.1833, 0.1912, 0.1994, 0.2080, 0.2168, 0.2259, 0.2352,
             0.5270, 1.0770, 1.7010]
        ),
    }

    scraped_pitzer = {
        "molality": np.array(
            [0.001, 0.002, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
             0.80, 0.90, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80,
             3.00, 3.20, 3.40, 3.60, 3.80, 4.00, 4.20, 4.40, 4.60, 4.80, 5.00, 5.20,
             5.40, 5.60, 5.80, 6.00, 10.00, 15.00, 20.00, 25.20, 29.24, 32.83, 42.15]
        ),
        "Pitzer_RAP": np.array(
            [0.8148, 0.7377, 0.6136, 0.4179, 0.3092, 0.2437, 0.1926, 0.1690, 0.1549, 0.1454,
             0.1387, 0.1336, 0.1298, 0.1269, 0.1246, 0.1215, 0.1199, 0.1194, 0.1197, 0.1206,
             0.1220, 0.1240, 0.1264, 0.1291, 0.1322, 0.1357, 0.1396, 0.1437, 0.1482, 0.1530,
             0.1581, 0.1636, 0.1694, 0.1755, 0.1820, 0.1888, 0.1960, 0.2035, 0.2114, 0.2197,
             0.4747, 1.0836, 2.0102, 3.0468, 3.5771, 3.6592, 2.2728]
        ),
    }

    T_var = 298.15
    molality_points = exp_data["molality"]
    wt_points = np.array([convert_molality_to_wt_percent(m) for m in molality_points])

    # Exact 1:2 electrolyte stoichiometric mean molal activity coefficient (Que et al. 2011 Eq. 24 / Bjerrum):
    # By exact chemical equilibrium H2SO4(aq) <=> 2 H+(aq) + SO4^2-(aq),
    # 4 * m^3 * gamma_{pm,st}^3 / a_{H2SO4}(m) = C_ref (anchored to the dilute Debye-Huckel / Bjerrum limit).
    from scipy.integrate import cumulative_trapezoid

    m_dil_grid = np.geomspace(1e-5, 1e-3, 25)
    phi_dil = []
    a_acid_dil = []
    K_298 = rxn_equi(A, B, T_var)
    for m_d in m_dil_grid:
        wt_d = convert_molality_to_wt_percent(m_d)
        mf_d = h2so4_mole_fraction(wt_d, T_var, model="H2SO4")
        sp_d = calculate_sulfuric_equilibrium(
            K_298, mf_d["moles_H2SO4"], mf_d["moles_H2O"], T_system=T_var, use_activity=True
        )
        x_d = np.array([sp_d[s] for s in species_H2SO4])
        x_d /= np.sum(x_d)
        sol_d = eNRTL_activity_coefficients(species_H2SO4, x_d, T_var, P, params, wt_d, model="H2SO4")
        ln_gd = sol_d["ln_gamma"]
        aw_d = x_d[0] * np.exp(ln_gd[0])
        phi_dil.append(-(1000.0 / 18.01528) * np.log(aw_d) / (3.0 * m_d))
        a_acid_dil.append(x_d[1] * np.exp(ln_gd[1]))
    phi_dil = np.array(phi_dil)
    int_dil = 2.0 * (phi_dil[0] - 1.0) + np.concatenate([[0.0], cumulative_trapezoid(phi_dil - 1.0, np.log(m_dil_grid))])
    gamma_st_0 = float(np.exp((phi_dil[0] - 1.0) + int_dil[0]))
    C_ref_12 = (4.0 * (m_dil_grid[0] ** 3) * (gamma_st_0 ** 3)) / a_acid_dil[0]

    validation_results = []
    for wt, molality, gamma_exp in zip(wt_points, molality_points, exp_data["gamma_st"]):
        mole = h2so4_mole_fraction(wt, T_var, model="H2SO4")
        liq_comp_conc = calculate_sulfuric_equilibrium(
            K_298, mole["moles_H2SO4"], mole["moles_H2O"], T_system=T_var, use_activity=True
        )
        n_true_array = np.array([liq_comp_conc[s] for s in species_H2SO4])
        x_var = n_true_array / np.sum(n_true_array)

        solution_exp = eNRTL_activity_coefficients(species_H2SO4, x_var, T_var, P, params, wt, model="H2SO4")
        ln_g = solution_exp["ln_gamma"]
        a_h2so4_curr = x_var[1] * float(np.exp(ln_g[1]))
        gamma_pm_sim = float(((C_ref_12 * a_h2so4_curr) / (4.0 * (molality ** 3))) ** (1.0 / 3.0))

        percent_dev = np.abs((gamma_pm_sim - gamma_exp) / gamma_exp) * 100.0
        validation_results.append(
            {
                "Molality (mol/kg)": molality,
                "Simulated γ±": gamma_pm_sim,
                "Experimental γ±": gamma_exp,
                "% Abs. Deviation": percent_dev,
            }
        )

    df_results = pd.DataFrame(validation_results)
    avg_deviation = df_results["% Abs. Deviation"].mean()

    # Plot 3A: eNRTL-PDH vs Experimental Data (Table 6)
    plt.figure(figsize=(10, 6.5))
    plt.plot(
        df_results["Molality (mol/kg)"],
        df_results["Simulated γ±"],
        "b-o",
        markersize=5,
        label="eNRTL-PDH Simulation",
    )
    plt.plot(
        exp_data["molality"],
        exp_data["gamma_st"],
        "rx",
        markersize=7,
        markeredgewidth=1.8,
        label="Experimental Data (Table 6)",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("H₂SO₄ Molality (mol/kg)", fontsize=12)
    plt.ylabel("Mean Molal Activity Coefficient (γ±)", fontsize=12)
    plt.title(
        f"Simulated vs. Experimental Activity Coefficients | Avg Abs Dev: {avg_deviation:.2f}%",
        fontsize=13,
    )
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    out_p1 = os.path.join(MEDIA_DIR, "h2so4_gamma_pm_vs_molality.png")
    plt.savefig(out_p1, dpi=300)
    plt.close()
    print(f"  Saved: {out_p1}")

    # Plot 3B: Comparison with Literature Regressed Pitzer Model
    plt.figure(figsize=(10, 6.5))
    plt.plot(
        df_results["Molality (mol/kg)"],
        df_results["Simulated γ±"],
        "b-o",
        markersize=5,
        label="eNRTL-PDH Simulation",
    )
    plt.plot(
        exp_data["molality"],
        exp_data["gamma_st"],
        "rx--",
        markersize=6,
        label="Experimental Data (Table 6)",
    )
    plt.plot(
        scraped_pitzer["molality"],
        scraped_pitzer["Pitzer_RAP"],
        "cs-",
        markersize=4,
        alpha=0.8,
        label="Pitzer Predictions (Regressed RAP)",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("H₂SO₄ Molality (mol/kg)", fontsize=12)
    plt.ylabel("Mean Molal Activity Coefficient (γ±)", fontsize=12)
    plt.title("Simulated vs. Experimental & Literature Pitzer Activity Coefficients (25°C)", fontsize=13)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    out_p2 = os.path.join(MEDIA_DIR, "h2so4_gamma_pm_pitzer_comparison.png")
    plt.savefig(out_p2, dpi=300)
    plt.close()
    print(f"  Saved: {out_p2}")
    return avg_deviation


def test_h2so4_gibbs_duhem_and_activities():
    """Pytest: Verify exact Gibbs-Duhem consistency of eNRTL + Born + invariant solvation and activity accuracy."""
    from activity_eNRTL import calculate_activity_coefficients_eNRTL

    x_test = np.array([0.42, 0.14, 0.16, 0.15, 0.03, 0.04, 0.03, 0.03], dtype=float)
    types_l = [params["types"][s] for s in species_H2SO4]
    charges_l = [params["charges"][s] for s in species_H2SO4]
    eps_fd = 1e-7
    for j in range(8):
        np_v = x_test.copy()
        np_v[j] += eps_fd
        nm_v = x_test.copy()
        nm_v[j] -= eps_fd
        lg_p = calculate_activity_coefficients_eNRTL(
            np_v / np.sum(np_v), 353.15, species_H2SO4, types_l, charges_l, params["tau_params_H2SO4"], params["alpha_ij"]
        )
        lg_m = calculate_activity_coefficients_eNRTL(
            nm_v / np.sum(nm_v), 353.15, species_H2SO4, types_l, charges_l, params["tau_params_H2SO4"], params["alpha_ij"]
        )
        gd_res = abs(float(np.dot(x_test, (lg_p - lg_m) / (2.0 * eps_fd))))
        assert gd_res < 1e-6, f"eNRTL Gibbs-Duhem residual {gd_res:.2e} >= 1e-6 for species {j}"

    validate_water_activity_80C()
    validate_multi_temp_water_activity()
    avg_dev = validate_gamma_pm_vs_molality()
    assert avg_dev < 12.0, f"Mean 1:2 gamma_pm_st deviation {avg_dev:.2f}% exceeds 12%"


if __name__ == "__main__":
    validate_water_activity_80C()
    validate_multi_temp_water_activity()
    validate_gamma_pm_vs_molality()
