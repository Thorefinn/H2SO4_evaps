import os
import sys
import numpy as np

_THERMO_PY_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermo", "python", "src")
if _THERMO_PY_SRC not in sys.path:
    sys.path.insert(0, _THERMO_PY_SRC)

from constants import comp_data
from utils import water_mole_fraction, reynolds_number_radial, scmidt_number
from properties import (
    get_gas_properties,
    get_liquid_diffusivity,
    get_liquid_viscosity,
    get_surface_tension,
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_caro_density,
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
        elif model == "CARO":
            rho_L = calculate_caro_density(wt_percent, T_K)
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
    T_liquid=None,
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
        Sh_turb = 0.015 * (max(Re_rot, 1.0) ** 0.8) * (Sc ** (1.0 / 3.0))
        k_rot = Sh_turb * d_i_gas / max(R_disk, 1e-6)
        k_G = np.sqrt(k_stationary**2 + k_rot**2)
    elif mode == "lam disk":
        k_G = k_stationary
    else:
        raise ValueError(f"Unknown mass transfer mode: {mode}")

    if film_thickness is not None and partition_m > 0.0:
        rho_L = density if density > 500.0 else None
        T_liq_eval = float(T_liquid) if T_liquid is not None else float(T_air)
        k_L = liquid_mass_transfer_coefficient(
            T_liq_eval,
            wt_percent,
            rpm,
            diameter,
            film_thickness=film_thickness,
            rho_L=rho_L,
            model=model,
            component=component,
        )
        # Two-Film overall gas-side mass transfer coefficient K_G [m/s]
        K_G = 1.0 / ((1.0 / max(k_G, 1e-12)) + (partition_m / max(k_L, 1e-12)))
        return float(K_G)

    return float(k_G)


def vogt_bubble_mass_transfer_coefficient(
    T_K,
    wt_percent,
    v_gas_superficial_m_s,
    film_thickness=1.0e-3,
    rho_L=None,
    model="CARO",
):
    """
    Calculates liquid-side mass transfer coefficient k_L,eff [m/s] and dimensionless
    enhancement factor E_bubble = k_L,eff / k_L,0 during vigorous O2 micro-bubble
    evolution in stationary (RPM = 0) Caro's acid / SPM mixtures, using the
    Vogt (1987, Electrochim. Acta 32(4), 633-636) / Stephan & Vogt (1979) micro-convection
    correlation:
        Sh_b = k_L,b * d_b / D_L = 0.925 * Re_b^0.5 * Sc_L^(1/3)
    where Re_b = (v_G * d_b) / nu_L, Sc_L = nu_L / D_L, and Fritz departure bubble
    diameter d_b is bounded by the puddle/plume depth.
    """
    if rho_L is None:
        rho_L = calculate_caro_density(wt_percent, T_K) if model == "CARO" else calculate_h2so4_density(wt_percent, T_K)

    D_L = get_liquid_diffusivity(T_K, wt_percent, model="H2SO4" if model == "CARO" else model)
    mu_L = get_liquid_viscosity(T_K, wt_percent, model="H2SO4" if model == "CARO" else model)
    nu_L = mu_L / max(rho_L, 100.0)
    sigma_L = get_surface_tension(T_K, wt_percent)

    h_eff = max(float(film_thickness), 5e-5)
    k_L_quiescent = 2.0 * D_L / h_eff

    v_g = max(float(v_gas_superficial_m_s), 0.0)
    if v_g <= 1e-12:
        return {
            "k_L_quiescent_m_s": float(k_L_quiescent),
            "k_L_bubble_m_s": 0.0,
            "k_L_eff_m_s": float(k_L_quiescent),
            "enhancement_factor": 1.0,
            "bubble_diameter_m": 0.0,
            "Re_bubble": 0.0,
        }

    # Fritz capillary departure bubble diameter (contact angle ~ 35 deg on SiO2/Si, bounded by 0.65 * h_eff)
    d_cap = 0.0208 * 35.0 * np.sqrt(sigma_L / max(9.81 * (rho_L - 1.2), 100.0))
    d_b = float(np.clip(d_cap, 8.0e-5, max(0.65 * h_eff, 1.0e-4)))

    Re_b = (v_g * d_b) / max(nu_L, 1e-9)
    Sc_L = nu_L / max(D_L, 1e-13)
    Sh_b = 0.925 * (Re_b ** 0.5) * (Sc_L ** (1.0 / 3.0))
    k_L_b = (Sh_b * D_L) / d_b

    k_L_eff = float(np.sqrt(k_L_quiescent ** 2 + k_L_b ** 2))
    return {
        "k_L_quiescent_m_s": float(k_L_quiescent),
        "k_L_bubble_m_s": float(k_L_b),
        "k_L_eff_m_s": k_L_eff,
        "enhancement_factor": float(k_L_eff / max(k_L_quiescent, 1e-15)),
        "bubble_diameter_m": d_b,
        "Re_bubble": float(Re_b),
    }


def local_wafer_mass_transfer_coefficient(
    r_m,
    u_r_m_s,
    h_film_m,
    T_L_K,
    T_air_K,
    P_air,
    wt_percent,
    rpm,
    diameter,
    component="H2O",
    model="H2SO4",
    RH=0.01,
    partition_m=0.0,
    include_liquid_resistance=True,
    wave_enhancement=1.0,
    rho_L=None,
):
    """
    Calculates local axisymmetric Two-Film mass transfer coefficients at radius r_m [m]
    for a top-jet impinging liquid film on a rotating or stationary silicon wafer:
      - Gas-side k_G(r) [m/s]: Combines Sparrow & Gregg / Levich rotating-disk boundary
        layer, stationary disk diffusive floor (Sh = 8/pi), and radial liquid-interface
        surface-renewal boundary layer (Rice, Faghri & Cetegen 2005; Staudegger et al. 2009).
      - Liquid-side k_L(r) [m/s]: Combines thin-film diffusive conductance (2 * D_L / h),
        Levich rotational enhancement, Graetz radial boundary-layer renewal, and Kapitza
        surface-wave enhancement factor (Prieling & Steiner 2013; Sisoev et al. 2003).
    """
    mdl_gas = "H2SO4" if str(model).upper() == "CARO" else model
    T_film_gas = 0.5 * (float(T_L_K) + float(T_air_K))
    y_H2O, y_air = water_mole_fraction(T_air_K, RH=RH, P_total=P_air)
    D_mix = Dif_imix(np.array([y_air, 0.0, y_H2O]), T_film_gas, P_air, model=mdl_gas)
    if component == "H2O":
        d_i_gas = D_mix[2]
    elif component == "H2O2":
        D_mix_p = Dif_imix(np.array([y_air, 0.0, y_H2O]), T_film_gas, P_air, model="H2O2")
        d_i_gas = D_mix_p[1]
    else:
        d_i_gas = D_mix[1]

    gas = get_gas_properties(T_film_gas, P_air)
    nu_g = gas["nu_g"]
    Sc_g = max(nu_g / max(d_i_gas, 1.0e-12), 0.1)

    k_disk = mass_transfer_coefficient(
        gas["rho_g"],
        rpm,
        diameter,
        gas["mu_g"],
        T_film_gas,
        P_air,
        mode="spinning_wafer",
        component="H2O" if component == "H2O" else "Acid",
        model="H2O2" if component == "H2O2" else mdl_gas,
        RH=RH,
        wt_percent=wt_percent,
        film_thickness=None,
        partition_m=0.0,
        T_liquid=T_L_K,
    )

    r_eff = max(float(r_m), 1.0e-3)
    u_surf = max(1.5 * float(u_r_m_s), 0.0)
    k_G_jet = 0.332 * d_i_gas * np.sqrt(u_surf / max(nu_g * r_eff, 1.0e-12)) * (Sc_g ** (1.0 / 3.0))
    k_G = float(np.sqrt(k_disk ** 2 + k_G_jet ** 2))

    mdl_liq = "H2SO4" if str(model).upper() == "CARO" else model
    k_L_base = liquid_mass_transfer_coefficient(
        T_L_K,
        wt_percent,
        rpm,
        diameter,
        film_thickness=max(float(h_film_m), 2.0e-6),
        rho_L=rho_L,
        model=mdl_liq,
        component=component,
    )
    D_L = get_liquid_diffusivity(T_L_K, wt_percent, model=mdl_liq)
    k_L_graetz = 0.538 * ((D_L ** 2 * max(float(u_r_m_s), 0.0) / max(float(h_film_m) * r_eff, 1.0e-12)) ** (1.0 / 3.0))
    k_L = float(max(float(wave_enhancement), 1.0) * np.sqrt(k_L_base ** 2 + k_L_graetz ** 2))

    if include_liquid_resistance and float(partition_m) > 0.0:
        K_G = 1.0 / ((1.0 / max(k_G, 1.0e-12)) + (float(partition_m) / max(k_L, 1.0e-12)))
    else:
        K_G = k_G

    return {
        "K_G_m_s": float(K_G),
        "k_G_m_s": k_G,
        "k_L_m_s": k_L,
    }


def compute_radial_dispersion_and_damkohler(
    r_m,
    u_r_m_s,
    h_film_m,
    T_L_K,
    wt_percent,
    rho_L=None,
    model="H2SO4",
    evap_mass_flux_kg_m2_s=0.0,
    k_rxn_s_inv=0.0,
):
    """
    Computes axisymmetric radial Taylor-Aris dispersion and dimensionless Péclet &
    Damköhler numbers for a thin free-surface liquid film on a spinning wafer
    (assuming perfect circumferential theta-mixing):

      1. Exact semi-parabolic free-surface Taylor-Aris radial dispersion coefficient:
             D_r,eff(r) = D_L(w, T) + (2 / 105) * (u_r(r)^2 * h(r)^2) / D_L(w, T)
         derived from u_r(z) = (3/2) * u_bar * (2*(z/h) - (z/h)^2) with zero-flux BCs
         at z = 0 and z = h (integral_0^1 [g'(eta)]^2 d_eta = 2/105).
      2. Radial Péclet (Bodenstein) number:
             Pe_r(r) = u_r(r) * r / D_r,eff(r)
      3. Transverse film Péclet number (Kebinger, Brenn & Steiner 2025):
             Pe_z(r) = u_r(r) * h(r)^2 / (D_L(w, T) * r)
      4. Advective Damköhler numbers (First Damköhler number, tau_adv / tau_proc):
             Da_I,evap(r) = r * m_evap''(r) / (rho_L * h(r) * u_r(r))
             Da_I,rxn(r)  = k_rxn(r) * r / u_r(r)
      5. Radial-dispersion Damköhler numbers (Second Damköhler number, tau_disp / tau_proc):
             Da_II,disp,evap(r) = r^2 * m_evap''(r) / (D_r,eff(r) * rho_L * h(r))
             Da_II,disp,rxn(r)  = k_rxn(r) * r^2 / D_r,eff(r)
      6. Transverse vertical-film reaction Damköhler number (Kebinger et al. 2025 Eq. 27):
             Da_z,rxn(r) = k_rxn(r) * h(r)^2 / D_L(w, T)
    """
    r_arr = np.maximum(np.asarray(r_m, dtype=float), 1.0e-5)
    u_arr = np.maximum(np.asarray(u_r_m_s, dtype=float), 0.0)
    h_arr = np.maximum(np.asarray(h_film_m, dtype=float), 1.0e-7)
    T_arr = np.broadcast_to(np.asarray(T_L_K, dtype=float), r_arr.shape)
    wt_arr = np.broadcast_to(np.asarray(wt_percent, dtype=float), r_arr.shape)
    evap_arr = np.broadcast_to(np.asarray(evap_mass_flux_kg_m2_s, dtype=float), r_arr.shape)
    krxn_arr = np.broadcast_to(np.asarray(k_rxn_s_inv, dtype=float), r_arr.shape)

    mdl_liq = "H2SO4" if str(model).upper() == "CARO" else model
    D_L = np.array(
        [get_liquid_diffusivity(float(ti), float(wi), model=mdl_liq) for ti, wi in zip(T_arr.ravel(), wt_arr.ravel())],
        dtype=float,
    ).reshape(r_arr.shape)

    if rho_L is None:
        def _rho_pt(wi, ti):
            if model == "HF":
                return calculate_hf_density(wi, ti)
            if model == "H2O2":
                return calculate_h2o2_density(wi, ti)
            if str(model).upper() == "CARO":
                return calculate_caro_density(wi, ti)
            return calculate_h2so4_density(wi, ti)

        rho_arr = np.array([_rho_pt(float(wi), float(ti)) for wi, ti in zip(wt_arr.ravel(), T_arr.ravel())], dtype=float).reshape(r_arr.shape)
    else:
        rho_arr = np.broadcast_to(np.asarray(rho_L, dtype=float), r_arr.shape)

    Pe_z = (u_arr * (h_arr ** 2)) / np.maximum(D_L * r_arr, 1.0e-18)
    # Gill & Sankarasubramanian (1970) cross-film vertical-diffusion maturation factor:
    #   xi(r) = t_adv / tau_z = pi^2 / Pe_z(r),  phi_GS(r) = 1 - exp(-xi)
    # Recovers exact 2/105 Taylor-Aris limit when Pe_z << pi^2 (thin spinning films) while
    # preventing pre-asymptotic jet-entry singularities when Pe_z >> pi^2 (thick low-RPM puddles).
    xi_gs = np.minimum((np.pi ** 2) / np.maximum(Pe_z, 1.0e-12), 100.0)
    phi_gs = np.where(u_arr > 0.0, -np.expm1(-xi_gs), 0.0)
    D_r_taylor_asym = (2.0 / 105.0) * ((u_arr ** 2) * (h_arr ** 2)) / np.maximum(D_L, 1.0e-15)
    D_r_eff = D_L + D_r_taylor_asym * phi_gs
    Pe_r = (u_arr * r_arr) / np.maximum(D_r_eff, 1.0e-18)
    Pe_r_mol = (u_arr * r_arr) / np.maximum(D_L, 1.0e-18)

    mass_flux_radial = np.maximum(rho_arr * h_arr * u_arr, 1.0e-15)
    Da_I_evap = (r_arr * np.maximum(evap_arr, 0.0)) / mass_flux_radial
    Da_II_disp_evap = ((r_arr ** 2) * np.maximum(evap_arr, 0.0)) / np.maximum(D_r_eff * rho_arr * h_arr, 1.0e-20)

    u_pos = np.maximum(u_arr, 1.0e-9)
    Da_I_rxn = (krxn_arr * r_arr) / u_pos
    Da_II_disp_rxn = (krxn_arr * (r_arr ** 2)) / np.maximum(D_r_eff, 1.0e-18)
    Da_z_rxn = (krxn_arr * (h_arr ** 2)) / np.maximum(D_L, 1.0e-18)

    is_scalar = np.ndim(r_m) == 0
    out = {
        "D_L_m2_s": D_L,
        "D_r_eff_m2_s": D_r_eff,
        "D_r_taylor_asymptotic_m2_s": D_L + D_r_taylor_asym,
        "taylor_maturation_factor": phi_gs,
        "Pe_r": Pe_r,
        "Pe_r_molecular": Pe_r_mol,
        "Pe_z_transverse": Pe_z,
        "Da_I_evap": Da_I_evap,
        "Da_II_disp_evap": Da_II_disp_evap,
        "Da_I_rxn": Da_I_rxn,
        "Da_II_disp_rxn": Da_II_disp_rxn,
        "Da_z_rxn": Da_z_rxn,
    }
    if is_scalar:
        return {k: float(v) for k, v in out.items()}
    return out

