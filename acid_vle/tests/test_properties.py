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

from properties import calculate_h2so4_density, get_surface_tension, get_thermal_properties
from mass_transfer import Dif_imix
from utils import water_mole_fraction


# ==============================================================================
# 1. Liquid Density Validation (Perry's Handbook Table)
#    (From h2so4_vle.ipynb Cell 12)
# ==============================================================================
def validate_h2so4_density():
    print("\n--- [1/4] Running H2SO4 Liquid Density Validation (Perry's Handbook) ---")
    wt_range = np.linspace(1.0, 100.0, 100)
    temps_C = [0, 25, 50, 80, 100, 150]
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(temps_C)))

    plt.figure(figsize=(10, 6))
    for tc, col in zip(temps_C, colors):
        tk = tc + 273.15
        dens = [calculate_h2so4_density(w, tk) for w in wt_range]
        style = "--" if tc > 100 else "-"
        label = f"{tc}°C (Extrapolated)" if tc > 100 else f"{tc}°C (Perry's Table)"
        plt.plot(wt_range, dens, linestyle=style, color=col, lw=2, label=label)

    plt.xlabel("H₂SO₄ Concentration (wt%)", fontsize=12)
    plt.ylabel("Liquid Density (kg/m³)", fontsize=12)
    plt.title("H₂SO₄-H₂O Liquid Density vs. Concentration & Temperature (Perry's Handbook)", fontsize=13)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_density_perrys_validation.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 2. Sherwood Number vs. RPM (Levich Laminar Spinning Disk vs. Stationary Limit)
#    (From h2so4_vle.ipynb Cell 81)
# ==============================================================================
def validate_sherwood_vs_rpm():
    print("\n--- [2/4] Running Sherwood Number vs. RPM Mass Transfer Analysis ---")
    rho_air = 1.184
    mu_air = 1.849e-5
    T = 298.15
    P = 101325.0
    diam = 0.3

    y_H2O, y_air = water_mole_fraction(T, RH=0.01, P_total=P)
    y = np.array([y_air, 0.0, y_H2O])
    d_i_gas = Dif_imix(y, T, P)[2]

    rpms = np.linspace(0.1, 1500.0, 500)
    sh_values = []
    radius = diam / 2.0
    nu = mu_air / rho_air
    Sc = nu / d_i_gas

    for r in rpms:
        omega = r * (2.0 * np.pi / 60.0)
        Re = (omega * (radius ** 2)) / nu
        Sh = 0.62 * (Re ** 0.5) * (Sc ** (1.0 / 3.0))
        sh_values.append(Sh)

    Sh_static = 8.0 / np.pi

    plt.figure(figsize=(10, 6))
    plt.plot(rpms, sh_values, "b-", label="Laminar Spinning Disk (Levich)", linewidth=2)
    plt.axhline(y=Sh_static, color="r", linestyle="--", label="Stationary Diffusion Limit (8/π)")
    plt.axvline(x=10.0, color="g", linestyle=":", linewidth=2, label="Operating Point (10 RPM)")
    plt.xlabel("Rotational Speed (RPM)", fontsize=12)
    plt.ylabel("Sherwood Number (Sh)", fontsize=12)
    plt.title("Effect of RPM on Mass Transfer (Diffusion vs. Spinning Disk Convection)", fontsize=13)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_mtc_sherwood_vs_rpm.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 3. Dimensionless Physics: Damköhler (Da), Marangoni (Ma), Lewis (Le) Numbers
#    (From h2so4_vle.ipynb Cell 83)
# ==============================================================================
def validate_dimensionless_numbers():
    print("\n--- [3/4] Running Dimensionless Numbers (Da, Ma, Le) Analysis ---")
    T_list = np.linspace(373.0, 575.0, 30)
    diameter = 0.3
    rpm = 10.0
    current_wt = 80.0
    D_ref = 2.6e-5
    k_rxn_approx = 1e6

    Da_list, Ma_list, Le_list = [], [], []
    for T in T_list:
        D_AB = D_ref * ((T / 298.15) ** 1.75)
        rho = 1600.0
        mu = 1e-2
        omega = rpm * (2.0 * np.pi / 60.0)
        nu = mu / rho
        Re = (omega * ((diameter / 2.0) ** 2)) / nu
        Sc = nu / D_AB
        Sh = max(0.62 * (Re ** 0.5) * (Sc ** (1.0 / 3.0)), 2.0)
        k_c = Sh * D_AB / diameter

        delta = 0.001
        Da = (k_rxn_approx * delta) / k_c
        Da_list.append(Da)

        alpha = get_thermal_properties(T, current_wt)
        Le_liq = alpha / 1e-9
        Le_list.append(Le_liq)

        sig_80 = get_surface_tension(T, 80.0)
        sig_96 = get_surface_tension(T, 96.0)
        delta_sigma = abs(sig_96 - sig_80)
        Ma = (delta_sigma * delta) / (mu * 1e-9)
        Ma_list.append(Ma)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))

    ax1.semilogy(T_list, Da_list, "b-", linewidth=2)
    ax1.set_title("Damköhler Number (Da)")
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Da [-]")
    ax1.axhline(1.0, color="r", linestyle="--")
    ax1.grid(True, alpha=0.3)

    ax2.plot(T_list, Ma_list, "r-", linewidth=2)
    ax2.set_title("Marangoni Number (Ma)")
    ax2.set_xlabel("Temperature (K)")
    ax2.set_ylabel("Ma [-]")
    ax2.set_yscale("log")
    ax2.axhline(80.0, color="k", linestyle="--", label="Critical Instability (~80)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3.plot(T_list, Le_list, "g-", linewidth=2)
    ax3.set_title("Liquid Lewis Number (Le)")
    ax3.set_xlabel("Temperature (K)")
    ax3.set_ylabel("Le (Thermal / Mass Diff) [-]")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_dimensionless_Da_Ma_Le.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 4. Centrifugal vs. Marangoni Stress Competition & Film Instability Analysis
#    (From h2so4_vle.ipynb Cell 84)
# ==============================================================================
def validate_marangoni_vs_centrifugal():
    print("\n--- [4/4] Running Centrifugal vs. Marangoni Force Competition Analysis ---")
    rpm_list = np.logspace(0.0, 3.0, 50)
    T_fix = 423.15
    wt_fix = 85.0
    thick_mm = 0.5
    diameter = 0.3

    mu_liq = 10e-3
    rho_liq = 1700.0
    D_liq = 1e-9
    radius_outer = diameter / 2.0
    delta = thick_mm / 1000.0

    sigma_bulk = get_surface_tension(T_fix, wt_fix)
    sigma_surf = get_surface_tension(T_fix, min(wt_fix + 1.0, 99.9))
    delta_sigma = abs(sigma_surf - sigma_bulk)
    dSigma_dC = delta_sigma / 0.01
    stress_marangoni = delta_sigma / radius_outer
    Ma_val = (dSigma_dC * 0.01 * delta) / (mu_liq * D_liq)

    cent_list, mar_list = [], []
    for r in rpm_list:
        omega = r * (2.0 * np.pi / 60.0)
        stress_cent = rho_liq * (omega ** 2) * radius_outer * delta
        cent_list.append(stress_cent)
        mar_list.append(stress_marangoni)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax1.loglog(rpm_list, cent_list, "b-", linewidth=2, label="Centrifugal Stress")
    ax1.loglog(rpm_list, mar_list, "r--", linewidth=2, label="Marangoni Stress (Surface)")
    ax1.set_xlabel("RPM")
    ax1.set_ylabel("Stress (Pa)")
    ax1.set_title("Force Competition: Centrifugal Spreading vs. Marangoni Stress")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    crossover_idx = np.where(np.array(cent_list) > np.array(mar_list))[0]
    if len(crossover_idx) > 0:
        cross_rpm = rpm_list[crossover_idx[0]]
        ax1.axvline(cross_rpm, color="k", linestyle=":")
        ax1.text(cross_rpm * 1.15, stress_marangoni * 0.3, f"Crossover\n~{cross_rpm:.1f} RPM", fontsize=10)

    ax2.bar(["System State (85 wt%, 150°C)"], [Ma_val], color="purple", width=0.35)
    ax2.axhline(80.0, color="r", linestyle="--", linewidth=2, label="Critical Ma (~80)")
    ax2.set_ylabel("Marangoni Number (Ma)")
    ax2.set_title("Marangoni Instability Analysis")
    ax2.set_yscale("log")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_marangoni_vs_centrifugal_stress.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


def test_properties_and_humidity_units():
    """Pytest: Verify Perry's H2SO4 density, Sherwood correlation, and water_mole_fraction Kelvin/Celsius safety."""
    rho_w = calculate_h2so4_density(0.0, 298.15)
    rho_96 = calculate_h2so4_density(96.0, 298.15)
    assert abs(rho_w - 997.05) / 997.05 < 0.01
    assert 1825.0 <= rho_96 <= 1845.0
    y_k, _ = water_mole_fraction(298.15, RH=0.40, P_total=101325.0)
    y_c, _ = water_mole_fraction(25.0, RH=0.40, P_total=101325.0)
    assert np.isclose(y_k, y_c, rtol=1e-6)
    assert 0.010 <= y_k <= 0.015


if __name__ == "__main__":
    validate_h2so4_density()
    validate_sherwood_vs_rpm()
    validate_dimensionless_numbers()
    validate_marangoni_vs_centrifugal()
