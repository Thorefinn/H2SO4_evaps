import numpy as np
from constants import comp_data
from utils import water_mole_fraction, reynolds_number_radial, scmidt_number
from properties import (
    get_gas_properties,
    get_liquid_diffusivity,
    get_liquid_viscosity,
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
)


def D_ij(T, P, model="H2SO4"):
    """
    Calculation of binary gas diffusion coefficients [cm^2/s] using
    the Fuller-Schettler-Giddings correlation for pairs:
    0: Air - Acid (e.g., H2SO4 or HF)
    1: Air - H2O
    2: Acid - H2O
    """
    acid_info = comp_data.get(model, comp_data["H2SO4"])
    air_info = comp_data["Air"]
    h2o_info = comp_data["H2O"]

    M_mass_g = np.array([air_info["MW"], acid_info["MW"], h2o_info["MW"]])
    v_dif = np.array([air_info["dif_vol"], acid_info["dif_vol"], h2o_info["dif_vol"]])

    Dij = np.empty(3)

    # 0: Interaction of Air (0) and Acid (1)
    Dij[0] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[0]) + (1.0 / M_mass_g[1]))**0.5)) / (
        (P / 101325.0) * (((v_dif[0]**(1.0 / 3.0)) + (v_dif[1]**(1.0 / 3.0)))**2)
    )
    # 1: Interaction of Air (0) and H2O (2)
    Dij[1] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[0]) + (1.0 / M_mass_g[2]))**0.5)) / (
        (P / 101325.0) * (((v_dif[0]**(1.0 / 3.0)) + (v_dif[2]**(1.0 / 3.0)))**2)
    )
    # 2: Interaction of Acid (1) and H2O (2)
    Dij[2] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[1]) + (1.0 / M_mass_g[2]))**0.5)) / (
        (P / 101325.0) * (((v_dif[1]**(1.0 / 3.0)) + (v_dif[2]**(1.0 / 3.0)))**2)
    )

    return Dij


def Dif_imix(y, T, P_tot, model="H2SO4"):
    """
    Calculation of effective mixture diffusion coefficients [m^2/s] using Blanc's law.
    y = [y_air, y_acid, y_H2O]
    """
    # Convert cm^2/s to m^2/s
    Dij = np.multiply(D_ij(T, P_tot, model=model), 1e-4)
    D_imix = np.empty(3)

    # Air (0) in mixture
    denom_0 = y[1] / Dij[0] + y[2] / Dij[1]
    D_imix[0] = (1.0 - y[0]) / denom_0 if denom_0 > 1e-30 else Dij[1]

    # Acid (1) in mixture
    denom_1 = y[0] / Dij[0] + y[2] / Dij[2]
    D_imix[1] = (1.0 - y[1]) / denom_1 if denom_1 > 1e-30 else Dij[0]

    # H2O (2) in mixture
    denom_2 = y[0] / Dij[1] + y[1] / Dij[2]
    D_imix[2] = (1.0 - y[2]) / denom_2 if denom_2 > 1e-30 else Dij[1]

    return D_imix


def liquid_mass_transfer_coefficient(
    T_K, wt_percent, rpm, diameter, film_thickness=0.5e-3, rho_L=None, model="H2SO4", component="H2O"
):
    """
    Calculates liquid-phase mass transfer coefficient k_L [m/s] for the electrolyte film
    on a rotating wafer, accounting for ionic & molecular diffusion (Nernst-Haskell /
    Stokes-Einstein) and thin-film boundary layer resistance.

    Combines thin-film diffusive conductance (k_L,film = 2 * D_L / delta_L) with
    rotating-disk Levich boundary layer (k_L,rot = 0.6205 * D_L^(2/3) * nu_L^(-1/6) * omega^(1/2)).
    """
    if rho_L is None:
        if model == "HF":
            rho_L = calculate_hf_density(wt_percent, T_K)
        elif model == "H2O2":
            rho_L = calculate_h2o2_density(wt_percent, T_K)
        else:
            rho_L = calculate_h2so4_density(wt_percent, T_K)

    D_L = get_liquid_diffusivity(T_K, wt_percent, model=model)
    mu_L = get_liquid_viscosity(T_K, wt_percent, model=model)
    nu_L = mu_L / max(rho_L, 100.0)

    # 1. Thin-film conduction limit across liquid thickness film_thickness (characteristic length h/2)
    h_eff = max(film_thickness if film_thickness is not None else 0.5e-3, 1e-6)
    k_L_film = 2.0 * D_L / h_eff

    # 2. Rotating liquid Levich convective-diffusive enhancement
    omega_rad = 2.0 * np.pi * max(rpm, 0.0) / 60.0
    if omega_rad > 1e-3:
        k_L_levich = 0.6205 * (D_L ** (2.0 / 3.0)) * (nu_L ** (-1.0 / 6.0)) * (omega_rad ** 0.5)
    else:
        k_L_levich = 0.0

    # Effective liquid-side mass transfer coefficient [m/s]
    k_L = np.sqrt(k_L_film**2 + k_L_levich**2)
    return float(k_L)


def mass_transfer_coefficient(
    density,
    rpm,
    diameter,
    viscosity,
    T_air,
    P_air,
    mode="lam disk",
    component="H2O",
    model="H2SO4",
    RH=0.01,
    wt_percent=80.0,
    film_thickness=None,
    partition_m=0.0,
):
    """
    Calculates convective gas-phase (or overall Two-Film gas-equivalent) mass transfer
    coefficient k_c [m/s] above a stationary or rotating wafer.

    Modes:
    - 'spinning_wafer': Physically consistent rotating wafer correlation (Sparrow & Gregg /
      Levich laminar spinning disk for Re < 2.5e5 + Kreith/Dorfman turbulent regime for
      Re >= 2.5e5 + stagnant natural/forced background Sherwood floor for 0 RPM).
      Automatically uses true gas-phase film density and viscosity.
    - 'lam spin': Laminar rotating disk (Levich / Sparrow & Gregg:
      k_c = 0.6205 * D^(2/3) * nu^(-1/6) * omega^(1/2)).
    - 'Turb spin': Turbulent spinning disk correlation.
    - 'lam disk': Stationary disk diffusion limit (Sh = 8/pi).

    If `film_thickness` is provided and `partition_m > 0`, couples the gas-phase k_G with
    the liquid-phase electrolyte/ion diffusion resistance k_L via Two-Film Theory:
        1 / K_G = 1 / k_G + partition_m / k_L
    where partition_m = (y_i* / x_i) * (c_G / c_L) is the dimensionless phase partition factor.
    """
    y_H2O, y_air = water_mole_fraction(T_air, RH=RH, P_total=P_air)
    y_acid = 0.0
    y = np.array([y_air, y_acid, y_H2O])  # [air, acid, H2O]

    D_mix = Dif_imix(y, T_air, P_air, model=model)
    d_i_gas = D_mix[2] if component == "H2O" else D_mix[1]

    # Ensure physically realistic gas properties if liquid density/dummy viscosity were passed
    if mode in ("spinning_wafer", "lam spin") or density > 100.0 or viscosity > 1e-2:
        gas_props = get_gas_properties(T_air, P_air)
        rho_gas = gas_props["rho_g"]
        mu_gas = gas_props["mu_g"]
    else:
        rho_gas, mu_gas = density, viscosity

    nu_gas = mu_gas / rho_gas
    omega_rad = 2.0 * np.pi * max(rpm, 0.0) / 60.0
    R_disk = 0.5 * diameter
    Re_rot = (omega_rad * (R_disk**2)) / nu_gas
    Sc = scmidt_number(mu_gas, rho_gas, d_i_gas)

    # Stationary diffusive/natural-convection floor (Sh_0 = 8/pi)
    k_stationary = (8.0 / np.pi) * (d_i_gas / diameter)

    if mode == "spinning_wafer":
        if Re_rot < 1e-3:
            k_G = k_stationary
        elif Re_rot < 2.5e5:
            # Laminar rotating disk (Sparrow & Gregg / Levich exact asymptotic form for Sc ~ 0.6 - 2)
            k_rot = 0.6205 * (d_i_gas ** (2.0 / 3.0)) * (nu_gas ** (-1.0 / 6.0)) * (omega_rad ** 0.5)
            k_G = np.sqrt(k_stationary**2 + k_rot**2)
        else:
            # Transitional / Turbulent rotating disk (Dorfman / Kreith)
            Sh_turb = 0.015 * (Re_rot ** 0.8) * (Sc ** (1.0 / 3.0))
            k_rot = Sh_turb * d_i_gas / R_disk
            k_G = np.sqrt(k_stationary**2 + k_rot**2)
    elif mode == "lam spin":
        k_rot = 0.6205 * (d_i_gas ** (2.0 / 3.0)) * (nu_gas ** (-1.0 / 6.0)) * (omega_rad ** 0.5)
        k_G = max(k_stationary, k_rot)
    elif mode == "Turb spin":
        N_reynolds = reynolds_number_radial(rho_gas, rpm, diameter, mu_gas)
        N_schmidt = scmidt_number(mu_gas, rho_gas, d_i_gas)
        k_G = (5.6 * (N_reynolds ** 1.1) * (N_schmidt ** (1.0 / 3.0))) * d_i_gas / diameter
    elif mode == "lam disk":
        k_G = k_stationary
    else:
        raise ValueError(f"Unknown mass transfer mode: {mode}")

    if film_thickness is not None and partition_m > 0.0:
        rho_L = density if density > 500.0 else None
        k_L = liquid_mass_transfer_coefficient(
            T_air, wt_percent, rpm, diameter, film_thickness=film_thickness, rho_L=rho_L, model=model, component=component
        )
        # Two-Film overall gas-side mass transfer coefficient K_G [m/s]
        K_G = 1.0 / ((1.0 / max(k_G, 1e-12)) + (partition_m / max(k_L, 1e-12)))
        return float(K_G)

    return float(k_G)
