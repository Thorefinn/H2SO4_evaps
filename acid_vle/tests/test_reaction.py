import io
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.optimize import root

# Ensure parent package directory (acid_vle) is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

MEDIA_DIR = os.path.join(PARENT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

from constants import A, B, species_H2SO4
from activity_parameters import params
from reaction import rxn_equi, calculate_sulfuric_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from utils import h2so4_mole_fraction


# ==============================================================================
# 1. Speciation Profile across Apparent SO3 Mole Fraction x_SO3 in [0, 1] at 298.15 K
#    (From h2so4_vle.ipynb Cells 89, 90, 91 - Que et al. 2011 Validation)
# ==============================================================================
def _solve_so3_h2o_speciation(x_so3_apparent, K_vals, T=298.15, use_activity=False, initial_guess_log=None):
    n_so3_in = float(x_so3_apparent)
    n_h2o_in = 1.0 - n_so3_in
    target_S = n_so3_in
    target_H = 2.0 * n_h2o_in

    if initial_guess_log is not None:
        initial_guess = initial_guess_log.copy()
    else:
        initial_guess = np.full(8, -5.0)
        if n_so3_in > 0.5:
            initial_guess[1] = -0.1
            initial_guess[6] = -2.0
            initial_guess[7] = -2.0

    gamma = np.ones(8)
    MW_SO3, MW_H2O, MW_H2SO4 = 80.06, 18.015, 98.079
    total_mass = n_so3_in * MW_SO3 + n_h2o_in * MW_H2O
    current_wt = min((n_so3_in * MW_H2SO4 / total_mass) * 100.0, 99.9) if total_mass > 0 else 0.0

    max_iter = 25 if use_activity else 1
    for iteration in range(max_iter):
        def residuals(log_n):
            n = np.exp(np.clip(log_n, -90.0, 40.0))
            n_total = np.sum(n)
            x = np.maximum(n / n_total, 1e-100)
            g = gamma

            eq1 = np.log(x[3]) + np.log(x[2]) + np.log(g[3]) + np.log(g[2]) - np.log(x[1]) - np.log(x[0]) - np.log(g[1]) - np.log(g[0]) - np.log(K_vals[0])
            eq2 = np.log(x[4]) + np.log(x[2]) + np.log(g[4]) + np.log(g[2]) - np.log(x[3]) - np.log(x[0]) - np.log(g[3]) - np.log(g[0]) - np.log(K_vals[1])
            eq3 = np.log(x[5]) + np.log(g[5]) - np.log(x[2]) - np.log(x[0]) - np.log(g[2]) - np.log(g[0]) - np.log(K_vals[2])
            eq4 = np.log(x[1]) + np.log(g[1]) - np.log(x[6]) - np.log(x[0]) - np.log(g[6]) - np.log(g[0]) - np.log(K_vals[3])
            eq5 = np.log(x[7]) + np.log(g[7]) - np.log(x[6]) - np.log(x[1]) - np.log(g[6]) - np.log(g[1]) - np.log(K_vals[4])

            eq_S = (n[1] + n[3] + n[4] + n[6] + 2.0 * n[7]) - target_S
            eq_H = (2.0 * n[0] + 2.0 * n[1] + 3.0 * n[2] + n[3] + 5.0 * n[5] + 2.0 * n[7]) - target_H
            eq_C = (n[2] + n[5]) - (n[3] + 2.0 * n[4])
            return [eq1, eq2, eq3, eq4, eq5, eq_S, eq_H, eq_C]

        sol = root(residuals, initial_guess, method="lm")
        if not sol.success:
            return np.full(8, np.nan), None

        n_new = np.exp(np.clip(sol.x, -90.0, 40.0))
        x_true_calc = n_new / np.sum(n_new)

        if use_activity:
            try:
                res_dict = eNRTL_activity_coefficients(
                    species_H2SO4, x_true_calc, T, 101325.0, params, current_wt, born_scale=387.2, mid_range_A=3.22, model="H2SO4"
                )
                gamma_new = np.exp(np.clip(res_dict["ln_gamma"], -30.0, 30.0))
                if np.max(np.abs(gamma_new - gamma)) < 1e-4 and iteration > 0:
                    gamma = gamma_new
                    break
                gamma = 0.5 * gamma + 0.5 * gamma_new
            except Exception:
                pass
        initial_guess = sol.x

    n_final = np.exp(np.clip(sol.x, -90.0, 40.0))
    return n_final / np.sum(n_final), sol.x


def validate_speciation_vs_x_so3():
    print("\n--- [1/3] Running Full Speciation Profile vs. Apparent x_SO3 at 298.15 K ---")
    T = 298.15
    x2_range = np.linspace(0.002, 0.995, 120)
    labels = [r"$H_2O$", r"$H_2SO_4$", r"$H_3O^+$", r"$HSO_4^-$", r"$SO_4^{2-}$", r"$H_5O_2^+$", r"$SO_3$", r"$H_2S_2O_7$"]
    colors = ["k", "b", "r", "orange", "g", "purple", "brown", "m"]

    # 1A: Ideal Mole-Fraction Speciation (Cell 91)
    K_ideal = np.exp(A + (B / T))
    results_ideal = []
    last_guess = None
    for x2 in x2_range:
        x_eq, last_guess = _solve_so3_h2o_speciation(x2, K_ideal, T=T, use_activity=False, initial_guess_log=last_guess)
        results_ideal.append(x_eq)
    results_ideal = np.array(results_ideal)

    plt.figure(figsize=(9, 6.5))
    for i in range(8):
        y_data = results_ideal[:, i]
        mask = (y_data > 1e-20) & (~np.isnan(y_data))
        if np.any(mask):
            plt.plot(x2_range[mask], y_data[mask], label=labels[i], color=colors[i], linewidth=2)

    plt.yscale("log")
    plt.ylim(0.001, 1.1)
    plt.xlim(0.0, 1.0)
    plt.xlabel(r"$x_{\mathrm{SO}_3}$ (apparent mole fraction)", fontsize=12)
    plt.ylabel(r"$x$ (true mole fraction)", fontsize=12)
    plt.title(f"H2SO4-H2O-SO3 Equilibrium Speciation at T = {T} K (Que et al. 2011)", fontsize=13)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.tight_layout()
    out_ideal = os.path.join(MEDIA_DIR, "h2so4_speciation_vs_x_298K.png")
    plt.savefig(out_ideal, dpi=300)
    plt.close()
    print(f"  Saved: {out_ideal}")

    # 1B: Suppressed K1/K2 Speciation (Cell 89)
    K_supp = np.exp(A + (B / T))
    K_supp[0] *= 0.23
    K_supp[1] *= 0.10
    results_supp = []
    last_guess = None
    for x2 in x2_range:
        x_eq, last_guess = _solve_so3_h2o_speciation(x2, K_supp, T=T, use_activity=False, initial_guess_log=last_guess)
        results_supp.append(x_eq)
    results_supp = np.array(results_supp)

    plt.figure(figsize=(9, 6.5))
    for i in range(8):
        y_data = results_supp[:, i]
        mask = (y_data > 1e-20) & (~np.isnan(y_data))
        if np.any(mask):
            plt.plot(x2_range[mask], y_data[mask], label=labels[i], color=colors[i], linewidth=2)

    plt.yscale("log")
    plt.ylim(0.001, 1.1)
    plt.xlim(0.0, 1.0)
    plt.xlabel(r"$x_{\mathrm{SO}_3}$ (apparent mole fraction)", fontsize=12)
    plt.ylabel(r"$x$ (true mole fraction)", fontsize=12)
    plt.title(f"Refined Speciation Profile (Suppression=0.23) at T = {T} K", fontsize=13)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.tight_layout()
    out_supp = os.path.join(MEDIA_DIR, "h2so4_speciation_coupled_activity_298K.png")
    plt.savefig(out_supp, dpi=300)
    plt.close()
    print(f"  Saved: {out_supp}")


# ==============================================================================
# 2. Speciation vs. Temperature Sweep at 80 wt% & 96 wt% Experimental Comparison
#    (From h2so4_vle.ipynb Cells 11 & 86)
# ==============================================================================
def validate_temperature_sweep_and_96wt():
    print("\n--- [2/3] Running Temperature Sweep (80 wt%) & 96 wt% Speciation Validation ---")
    T_range = np.linspace(273.15, 650.0, 40)
    wt_percent_h2SO4 = 80.0
    species_keys = species_H2SO4

    results = {"T": []}
    for k in species_keys:
        results[k] = []

    for T in T_range:
        moles_var = h2so4_mole_fraction(wt_percent_h2SO4, T, model="H2SO4")
        eq = calculate_sulfuric_equilibrium(
            rxn_equi(A, B, T), moles_var["moles_H2SO4"], moles_var["moles_H2O"]
        )
        results["T"].append(T)
        for k in species_keys:
            results[k].append(eq[k])

    for mode, fname in [
        ("log", "h2so4_equilibrium_vs_temp_log.png"),
        ("normalized", "h2so4_equilibrium_vs_temp_normalized.png"),
        ("linear", "h2so4_equilibrium_vs_temp_linear.png"),
    ]:
        plt.figure(figsize=(9.5, 6))
        conc_matrix = np.array([results[k] for k in species_keys])
        if mode == "normalized":
            conc_matrix = conc_matrix / np.sum(conc_matrix, axis=0)

        for i, k in enumerate(species_keys):
            plt.plot(results["T"], conc_matrix[i], lw=2, label=k)

        plt.xlabel("Temperature [K]", fontsize=12)
        plt.title(f"Reaction Equilibrium vs. Temperature | 80 wt% H₂SO₄ ({mode})", fontsize=13)
        plt.legend(ncol=2)
        plt.grid(True, which="both", ls="--", lw=0.5)
        if mode == "log":
            plt.ylabel("Mole Fraction (log scale)", fontsize=12)
            plt.yscale("log")
        elif mode == "normalized":
            plt.ylabel("Normalized Mole Fraction", fontsize=12)
            plt.ylim(0, 1.05)
        else:
            plt.ylabel("Mole Fraction", fontsize=12)

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, fname)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"  Saved: {out_path}")

    # Cell 11: 96 wt% Reference Speciation Data vs. Model
    data_str = """
    Temperature H2O H2SO4 H3O_pos HSO4_neg OH_neg SO3 SO4_neg2
    25 0.591666 8.15938 1.62866 1.62853 3.67E-27 0.00000654 0.0000687
    50 0.752124 8.31985 1.46821 1.46804 1.95E-25 0.0000164 0.0000834
    75 0.901247 8.46896 1.31909 1.31894 5.27E-24 0.0000397 0.0000732
    100 1.03643 8.60411 1.18391 1.18381 8.54E-23 0.0000927 0.0000527
    125 1.15837 8.72601 1.06198 1.06191 9.25E-22 0.000209 0.0000335
    150 1.26994 8.83751 0.950435 0.950395 7.27E-21 0.000453 0.0000196
    175 1.37464 8.94211 0.845783 0.845762 4.4E-20 0.000949 0.0000109
    200 1.47629 9.04355 0.744236 0.744224 2.15E-19 0.00192 0.00000576
    225 1.57894 9.14584 0.641764 0.641758 8.79E-19 0.00376 0.00000292
    250 1.6862 9.25242 0.534838 0.534836 3.08E-18 0.00713 0.0000014
    """
    df_96 = pd.read_csv(io.StringIO(data_str), sep=r"\s+")
    T_C_96 = df_96["Temperature"].values
    tot_ref = (
        df_96["H2O"] + df_96["H2SO4"] + df_96["H3O_pos"] + df_96["HSO4_neg"] + df_96["SO3"] + df_96["SO4_neg2"]
    ).values

    sim_h2so4, sim_h2o, sim_hso4, sim_so3 = [], [], [], []
    for tc in T_C_96:
        tk = tc + 273.15
        m_var = h2so4_mole_fraction(96.0, tk, model="H2SO4")
        eq = calculate_sulfuric_equilibrium(rxn_equi(A, B, tk), m_var["moles_H2SO4"], m_var["moles_H2O"])
        sim_h2so4.append(eq["H2SO4"])
        sim_h2o.append(eq["H2O"])
        sim_hso4.append(eq["HSO4-"])
        sim_so3.append(eq["SO3"])

    plt.figure(figsize=(10, 6))
    plt.plot(T_C_96, df_96["H2SO4"].values / tot_ref, "bo", label="Ref H2SO4 (96 wt%)")
    plt.plot(T_C_96, sim_h2so4, "b-", lw=2, label="Sim H2SO4")
    plt.plot(T_C_96, df_96["H2O"].values / tot_ref, "go", label="Ref H2O (96 wt%)")
    plt.plot(T_C_96, sim_h2o, "g-", lw=2, label="Sim H2O")
    plt.plot(T_C_96, df_96["HSO4_neg"].values / tot_ref, "ro", label="Ref HSO4- (96 wt%)")
    plt.plot(T_C_96, sim_hso4, "r-", lw=2, label="Sim HSO4-")
    plt.yscale("log")
    plt.xlabel("Temperature (°C)", fontsize=12)
    plt.ylabel("True Mole Fraction", fontsize=12)
    plt.title("96 wt% H₂SO₄ Speciation vs. Temperature: Reference vs. Model", fontsize=13)
    plt.legend(ncol=2)
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.tight_layout()
    out_96 = os.path.join(MEDIA_DIR, "h2so4_speciation_96wt_exp_comparison.png")
    plt.savefig(out_96, dpi=300)
    plt.close()
    print(f"  Saved: {out_96}")


# ==============================================================================
# 3. 2D Speciation Heatmaps across (Temperature, wt% H2SO4)
#    (From h2so4_vle.ipynb Cell 87)
# ==============================================================================
def validate_2d_speciation_heatmaps():
    print("\n--- [3/3] Running 2D Equilibrium Speciation Heatmaps (T vs. wt% H2SO4) ---")
    T_range = np.linspace(373.0, 473.0, 25)
    wt_percent_range = np.linspace(60.0, 96.0, 35)
    species_keys = ["H2SO4", "HSO4-", "SO4--", "H3O+", "H5O2+", "SO3", "H2S2O7", "H2O"]

    results = {"T": T_range, "wt_percent": wt_percent_range}
    for k in species_keys:
        results[k] = np.zeros((len(wt_percent_range), len(T_range)))

    for i, wt in enumerate(wt_percent_range):
        for j, T in enumerate(T_range):
            moles_var = h2so4_mole_fraction(wt, T, model="H2SO4")
            eq = calculate_sulfuric_equilibrium(
                rxn_equi(A, B, T), moles_var["moles_H2SO4"], moles_var["moles_H2O"]
            )
            for k in species_keys:
                results[k][i, j] = eq[k]

    T_mesh, wt_mesh = np.meshgrid(T_range, wt_percent_range)

    # Plot 3A: 8-panel 2D log heatmap
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.flatten()
    for idx, sp in enumerate(species_keys):
        ax = axes[idx]
        conc_plot = np.where(results[sp] > 1e-20, results[sp], np.nan)
        im = ax.pcolormesh(
            T_mesh,
            wt_mesh,
            conc_plot,
            shading="auto",
            cmap="viridis",
            norm=LogNorm(vmin=np.nanmin(conc_plot), vmax=np.nanmax(conc_plot)),
        )
        ax.set_xlabel("Temperature [K]", fontsize=10)
        ax.set_ylabel("wt% H₂SO₄", fontsize=10)
        ax.set_title(sp, fontsize=12, fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Mole Fraction", fontsize=9)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    fig.delaxes(axes[8])
    plt.tight_layout()
    out_hm = os.path.join(MEDIA_DIR, "h2so4_heatmap_all_species_log.png")
    plt.savefig(out_hm, dpi=300)
    plt.close()
    print(f"  Saved: {out_hm}")

    # Plot 3B: Interactive-style cross-section comparison for key species
    fig = plt.figure(figsize=(16, 10))
    key_species = ["H2SO4", "HSO4-", "H3O+", "H2O"]
    for idx, sp in enumerate(key_species):
        conc_data = results[sp]
        ax1 = plt.subplot(3, 4, idx + 1)
        im = ax1.pcolormesh(T_mesh, wt_mesh, np.maximum(conc_data, 1e-20), shading="auto", cmap="viridis", norm=LogNorm())
        ax1.set_xlabel("T [K]")
        ax1.set_ylabel("wt% H₂SO₄")
        ax1.set_title(sp)
        plt.colorbar(im, ax=ax1, label="Mole Frac")

        ax2 = plt.subplot(3, 4, idx + 5)
        t_mid = len(T_range) // 2
        ax2.plot(wt_percent_range, conc_data[:, t_mid], "b-", lw=2)
        ax2.set_xlabel("wt% H₂SO₄")
        ax2.set_ylabel("Mole Frac")
        ax2.set_title(f"{sp} @ T={T_range[t_mid]:.0f}K")
        ax2.set_yscale("log")
        ax2.grid(True, alpha=0.3)

        ax3 = plt.subplot(3, 4, idx + 9)
        w_mid = len(wt_percent_range) // 2
        ax3.plot(T_range, conc_data[w_mid, :], "r-", lw=2)
        ax3.set_xlabel("T [K]")
        ax3.set_ylabel("Mole Frac")
        ax3.set_title(f"{sp} @ {wt_percent_range[w_mid]:.0f} wt%")
        ax3.set_yscale("log")
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_comp = os.path.join(MEDIA_DIR, "h2so4_heatmap_interactive_comparison.png")
    plt.savefig(out_comp, dpi=300)
    plt.close()
    print(f"  Saved: {out_comp}")


if __name__ == "__main__":
    validate_speciation_vs_x_so3()
    validate_temperature_sweep_and_96wt()
    validate_2d_speciation_heatmaps()
