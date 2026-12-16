"""
Convective and conductive heat transfer and latent-heat energy balance module
for rotating-wafer thin-film evaporation.

Implements:
1. Pure-component latent heats of vaporization Delta H_vap,i(T) [J/mol] using
   Watson's correlation (Que et al. 2011 Table 5; DIPPR / Scatchard / Simons).
2. Rotating-disk gas-film convective heat transfer coefficient h_G [W/(m^2·K)]
   using the Sparrow & Gregg (1959) laminar spinning-disk Nusselt correlation,
   Kreith/Dorfman turbulent regime, and stationary conduction/natural-convection floor.
3. Non-isothermal thin-film energy balance dT_L/dt coupling evaporative cooling,
   gas-side sensible heat flux, substrate/chuck thermal conductance h_chuck,
   and exothermic H2O2 liquid-phase decomposition heat release.
"""

import os
import sys
import numpy as np

_ACID_VLE_DIR = os.path.dirname(os.path.abspath(__file__))
_THERMO_PY_SRC = os.path.join(_ACID_VLE_DIR, "thermo", "python", "src")
for _p in (_THERMO_PY_SRC, _ACID_VLE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from acid_vle.thermo.backend import resolve_backend
except ImportError:
    from thermo.backend import resolve_backend

from properties import (
    get_gas_properties,
    get_liquid_cp,
    get_liquid_thermal_conductivity,
    get_liquid_viscosity,
    get_silicon_wafer_properties,
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_caro_density,
    calculate_h2so4_excess_enthalpy,
)
from reaction import calculate_caro_equilibrium

# Watson correlation parameters: (DeltaH_ref [J/mol], T_ref [K], Tc [K], exponent_n)
WATSON_HVAP = {
    "H2O": (40683.0, 373.20, 647.13, 0.3106),     # Que et al. (2011) Table 5
    "H2SO4": (85000.0, 298.15, 925.00, 0.3800),   # Que et al. (2011) Table 5
    "SO3": (40679.0, 318.00, 490.85, 0.3633),     # Que et al. (2011) Table 5
    "HF": (30250.0, 292.66, 461.15, 0.3700),      # Jarry & Davis (1953) / DIPPR (monomer basis)
    "H2O2": (51630.0, 298.15, 730.15, 0.3500),    # Giguere et al. (1955) 12.34 kcal/mol at 25 C
    "H2SO5": (74000.0, 298.15, 860.00, 0.3700),   # Kyrki (1963) / group-contribution estimate
}

# Standard 298.15 K liquid-phase reaction & decomposition enthalpies [J/mol]
# Sources: Steele & Appelman (1982); O'Hare, Basile & Appelman (1985); Giguere et al. (1955); Wagman et al. (1982).
DH_CARO_FORMATION_J_MOL = -5720.0      # HSO4-(aq) + H2O2(aq) -> HSO5-(aq) + H2O(l)
DH_H2O2_DECOMP_J_MOL = -98070.0        # H2O2(l/aq) -> H2O(l) + 0.5 O2(g)
DH_CARO_DECOMP_J_MOL = -111700.0       # HSO5-(aq) -> HSO4-(aq) + 0.5 O2(g)
DH_CROSS_DECOMP_J_MOL = -209770.0      # HSO5-(aq) + H2O2(aq) -> HSO4-(aq) + H2O(l) + O2(g)


def get_latent_heat_vaporization(component, T_K):
    """
    Calculates molar enthalpy of vaporization Delta H_vap [J/mol] at temperature T_K [K]
    via Watson's equation:
        Delta H_vap(T) = Delta H_vap(T_1) * ((1 - T / Tc) / (1 - T_1 / Tc))^n
    """
    dh_ref, t_ref, tc, n_exp = WATSON_HVAP.get(component, WATSON_HVAP["H2O"])
    tr_num = max(1.0 - float(T_K) / tc, 0.02)
    tr_den = max(1.0 - t_ref / tc, 0.02)
    return float(dh_ref * ((tr_num / tr_den) ** n_exp))


def gas_heat_transfer_coefficient(rpm, diameter, T_film_gas, P_Pa=101325.0, mode="spinning_wafer"):
    """
    Calculates convective gas-phase heat transfer coefficient h_G [W/(m^2·K)]
    above a stationary or rotating wafer.
    """
    gas = get_gas_properties(T_film_gas, P_Pa)
    nu_g = gas["nu_g"]
    k_g = gas["k_g"]
    Pr = gas["Pr_g"]

    d_eff = max(float(diameter), 1e-4)
    R_disk = 0.5 * d_eff
    omega_rad = 2.0 * np.pi * max(float(rpm), 0.0) / 60.0
    Re_rot = (omega_rad * (R_disk ** 2)) / max(nu_g, 1e-12)

    # Stationary diffusive / natural-convection floor (Nu_0 = 8 / pi)
    h_stat = (8.0 / np.pi) * (k_g / d_eff)

    if mode == "lam disk" or Re_rot < 1e-3:
        return float(h_stat)

    if Re_rot < 2.5e5:
        # Sparrow & Gregg (1959) laminar rotating disk heat transfer
        Nu_rot = 0.6205 * (Re_rot ** 0.5) * (Pr ** (1.0 / 3.0))
        h_rot = Nu_rot * k_g / R_disk
    else:
        # Dorfman / Kreith turbulent rotating disk
        Nu_rot = 0.015 * (Re_rot ** 0.8) * (Pr ** (1.0 / 3.0))
        h_rot = Nu_rot * k_g / R_disk

    return float(np.sqrt(h_stat ** 2 + h_rot ** 2))


def compute_film_temperature_rhs(
    T_L,
    T_air_K,
    T_chuck_K,
    area_m2,
    liquid_mass_kg,
    wt_percent,
    mole_flux_acid,
    mole_flux_H2O,
    rpm,
    diameter,
    P_Pa=101325.0,
    model="H2SO4",
    h_chuck=0.0,
    r_decomp_mol_s=0.0,
):
    """
    Computes liquid film temperature rate of change dT_L/dt [K/s] from the coupled
    energy balance:
        m_L * Cp_L * dT_L/dt = h_G * A * (T_air - T_L)
                             + h_chuck * A * (T_chuck - T_L)
                             - A * (N_acid * dH_vap,acid + N_H2O * dH_vap,H2O)
                             + r_decomp * (-Delta H_rxn,decomp)
    """
    if liquid_mass_kg <= 1e-12:
        return 0.0

    T_film_gas = 0.5 * (float(T_L) + float(T_air_K))
    h_G = gas_heat_transfer_coefficient(rpm, diameter, T_film_gas, P_Pa=P_Pa)
    Cp_L = get_liquid_cp(T_L, wt_percent, model=model)

    q_conv_gas = h_G * area_m2 * (float(T_air_K) - float(T_L))
    q_chuck = float(h_chuck) * area_m2 * (float(T_chuck_K) - float(T_L))

    dh_w = get_latent_heat_vaporization("H2O", T_L)
    dh_a = get_latent_heat_vaporization(model if model in WATSON_HVAP else "H2SO4", T_L)
    q_evap = area_m2 * (float(mole_flux_acid) * dh_a + float(mole_flux_H2O) * dh_w)

    # Exothermic H2O2 decomposition releases 98.07 kJ/mol (Giguere et al. 1955)
    q_rxn = float(r_decomp_mol_s) * 98070.0 if (model == "H2O2" and r_decomp_mol_s > 0.0) else 0.0

    thermal_mass = max(liquid_mass_kg * Cp_L, 1e-9)
    return float((q_conv_gas + q_chuck - q_evap + q_rxn) / thermal_mass)


def compute_caro_thermal_sources(
    T_L,
    wt_h2so4_backbone,
    r_caro_net_mol_s=0.0,
    r_dec_H2O2_mol_s=0.0,
    r_hom_Caro_mol_s=0.0,
    r_cross_mol_s=0.0,
    r_BE_mol_s=0.0,
    dn_water_entrained_mol_s=0.0,
    dn_h2so4_entrained_mol_s=0.0,
    wt_entrained_source=96.0,
    backend="auto",
):
    """
    Computes total exothermic/endothermic chemical + differential-dilution heat release
    Q_chem_dil [W = J/s] in a reactive Caro's acid / SPM zone using Zeleznik (1991)
    partial molar excess enthalpies H_1^E, H_2^E and Steele/O'Hare/Giguere reaction enthalpies:

      1. Peresterification H2SO4 + H2O2 -> H2SO5 + H2O releases BOTH standard reaction heat
         (-Delta H_rxn^0 = +5.72 kJ/mol) AND Zeleznik differential hydration heat (-H_2^E(w, T),
         up to +33 kJ/mol in 96 wt% H2SO4!) as newly formed H2O hydrates concentrated H2SO4!
      2. H2O2 decomposition H2O2 -> H2O + 0.5 O2 releases 98.07 kJ/mol + (-H_2^E(w, T)) (~128 kJ/mol
         in concentrated H2SO4, matching Wu et al. 2008 calorimetry!).
      3. Caro homolytic decomposition H2SO5 -> H2SO4 + 0.5 O2 releases 111.7 kJ/mol (O'Hare 1985).
      4. Cross-peroxide decomposition H2SO5 + H2O2 -> H2SO4 + H2O + O2 releases 209.8 kJ/mol + (-H_2^E).
      5. Entrainment / mixing of concentrated H2SO4 and aqueous H2O2/water releases exact
         Zeleznik differential enthalpy of dilution.
    """
    b_mode, cpp_mod = resolve_backend(backend)
    _he_fn = cpp_mod.calculate_h2so4_excess_enthalpy if b_mode == "cpp" else calculate_h2so4_excess_enthalpy
    zel_zone = _he_fn(wt_h2so4_backbone, T_K=T_L, input_is_wt=True)
    H2_E_zone = zel_zone["H_H2O_E_J_mol"]      # negative in H2SO4 (e.g. -31 kJ/mol at 95 wt%)
    H1_E_zone = zel_zone["H_H2SO4_E_J_mol"]    # negative in dilute/mid H2SO4

    # Hydration heat released when 1 mol of liquid water is liberated inside the concentrated acid zone
    q_hyd_per_mol_w = -H2_E_zone

    q_caro_form = float(r_caro_net_mol_s) * (-DH_CARO_FORMATION_J_MOL + 0.65 * q_hyd_per_mol_w)
    q_dec_p = float(r_dec_H2O2_mol_s) * (-DH_H2O2_DECOMP_J_MOL + q_hyd_per_mol_w)
    q_dec_c = float(r_hom_Caro_mol_s) * (-DH_CARO_DECOMP_J_MOL - H1_E_zone)
    q_cross = float(r_cross_mol_s + r_BE_mol_s) * (-DH_CROSS_DECOMP_J_MOL + q_hyd_per_mol_w)

    # Differential mixing heat from fresh H2SO4/H2O entraining from a source of wt_entrained_source into wt_zone
    zel_src = _he_fn(wt_entrained_source, T_K=T_L, input_is_wt=True)
    q_mix_entrain = (
        float(dn_h2so4_entrained_mol_s) * (zel_src["H_H2SO4_E_J_mol"] - H1_E_zone)
        + float(dn_water_entrained_mol_s) * (zel_src["H_H2O_E_J_mol"] - H2_E_zone)
    )

    q_total = q_caro_form + q_dec_p + q_dec_c + q_cross + q_mix_entrain
    return {
        "Q_total_W": float(q_total),
        "Q_caro_form_W": float(q_caro_form),
        "Q_dec_H2O2_W": float(q_dec_p),
        "Q_dec_Caro_W": float(q_dec_c),
        "Q_cross_W": float(q_cross),
        "Q_dilution_entrain_W": float(q_mix_entrain),
        "H_H2O_E_J_mol": float(H2_E_zone),
        "H_H2SO4_E_J_mol": float(H1_E_zone),
        "Cp_J_kg_K": float(zel_zone["Cp_J_kg_K"]),
    }


def compute_adiabatic_spm_mixing(
    vol_h2so4_ratio,
    vol_h2o2_ratio=1.0,
    wt_h2so4=98.0,
    wt_h2o2=30.0,
    T_init_K=293.15,
    include_caro_equilibrium=True,
    decomposition_fraction=0.0,
    backend="auto",
):
    """
    Solves the exact adiabatic enthalpy balance when `vol_h2so4_ratio` volumes of aqueous H2SO4
    (`wt_h2so4` wt%) at `T_init_K` are mixed with `vol_h2o2_ratio` volumes of aqueous H2O2
    (`wt_h2o2` wt%) at `T_init_K`, using:
      - Zeleznik (1991) Table 7 excess enthalpy H^E(x_1, T) and mixture Cp(x_1, T),
      - Giguere et al. (1955) H2O2-H2O excess enthalpy,
      - Self-consistent Caro's acid chemical equilibrium at T_ad (Christenson et al. 2008 Fig. 1;
        Reinhardt & Kern 2008/2018 Handbook of Silicon Wafer Cleaning Technology).
    """
    from scipy.optimize import brentq

    b_mode, cpp_mod = resolve_backend(backend)
    _rho_s_fn = cpp_mod.calculate_h2so4_density if b_mode == "cpp" else calculate_h2so4_density
    _rho_p_fn = cpp_mod.calculate_h2o2_density if b_mode == "cpp" else calculate_h2o2_density
    _he_fn = cpp_mod.calculate_h2so4_excess_enthalpy if b_mode == "cpp" else calculate_h2so4_excess_enthalpy
    _caro_eq_fn = cpp_mod.calculate_caro_equilibrium if b_mode == "cpp" else calculate_caro_equilibrium

    v_s = max(float(vol_h2so4_ratio), 1e-9)
    v_p = max(float(vol_h2o2_ratio), 0.0)
    T0 = float(T_init_K)

    rho_s0 = _rho_s_fn(wt_h2so4, T0) * 1e-3  # g/mL
    rho_p0 = _rho_p_fn(wt_h2o2, T0) * 1e-3    # g/mL

    m_s_sol_g = v_s * rho_s0
    m_p_sol_g = v_p * rho_p0
    m_tot_kg = (m_s_sol_g + m_p_sol_g) * 1e-3

    ws = float(wt_h2so4) / 100.0
    wp = float(wt_h2o2) / 100.0

    n_s_in = (m_s_sol_g * ws) / 98.079
    n_w_from_s = (m_s_sol_g * (1.0 - ws)) / 18.01528
    n_p_in = (m_p_sol_g * wp) / 34.0147
    n_w_from_p = (m_p_sol_g * (1.0 - wp)) / 18.01528
    n_w_in = n_w_from_s + n_w_from_p

    if v_p <= 1e-12:
        return {
            "T_adiabatic_K": T0,
            "T_adiabatic_C": T0 - 273.15,
            "delta_T_K": 0.0,
            "Q_dilution_kJ_kg": 0.0,
            "Q_reaction_kJ_kg": 0.0,
            "zeta_caro": 0.0,
            "Caro_M": 0.0,
            "H2O2_rem_M": 0.0,
        }

    # Initial excess enthalpy of feed streams at T0 [J]
    zel_init = _he_fn(wt_h2so4, T_K=T0, input_is_wt=True)
    H_E_init_s = (n_s_in + n_w_from_s) * zel_init["H_E_J_mol"]
    xp_feed = n_p_in / max(n_p_in + n_w_from_p, 1e-30)
    xw_feed = 1.0 - xp_feed
    u_feed = xp_feed - xw_feed
    H_E_init_p = (n_p_in + n_w_from_p) * xw_feed * xp_feed * (-1017.0 + 85.0 * u_feed + 13.0 * (u_feed ** 2)) * 4.184

    f_dec = float(np.clip(decomposition_fraction, 0.0, 1.0))

    def _eval_at_T(T_cand):
        n_p_avail = n_p_in * (1.0 - f_dec)
        n_p_dec = n_p_in * f_dec
        n_w_eff = n_w_in + n_p_dec

        if include_caro_equilibrium and n_p_avail > 1e-15:
            _, det = _caro_eq_fn(
                n_s_in, n_p_avail, n_w_eff, T_system=T_cand, equilibrate_caro=True, return_details=True
            )
            zeta = det["zeta_caro"]
            n_caro = zeta * n_p_avail
            c_caro = det["molarity"]["HSO5-"] + det["molarity"]["H2SO5"]
            c_p_rem = det["molarity"]["H2O2"] + det["molarity"]["H3O2+"]
        else:
            zeta = 0.0
            n_caro = 0.0
            c_caro = 0.0
            c_p_rem = 0.0

        # Total liquid water + peroxide solvating the sulfate backbone after reaction:
        # Note: each mole of H2O2 converted to Caro releases 1 mole of H2O into the H2SO4 matrix!
        n_s_tot = n_s_in
        n_solv_equiv_w = n_w_eff + 0.62 * (n_p_avail - n_caro) + n_caro
        x1_final = n_s_tot / max(n_s_tot + n_solv_equiv_w, 1e-30)
        zel_fin_T0 = _he_fn(x1_final, T_K=T0, input_is_wt=False)
        H_E_final_T0 = (n_s_tot + n_solv_equiv_w) * zel_fin_T0["H_E_J_mol"]

        # Isothermal heat released at T0 [J]:
        Q_dil_J = (H_E_init_s + H_E_init_p) - H_E_final_T0
        Q_rxn_J = n_caro * (-DH_CARO_FORMATION_J_MOL) + n_p_dec * (-DH_H2O2_DECOMP_J_MOL)

        # Sensible enthalpy required to heat product mixture from T0 to T_cand [J]:
        wt_backbone_fin = (n_s_in * 98.079 / max(m_tot_kg * 1e3, 1e-30)) * 100.0
        T_mid = 0.5 * (T0 + T_cand)
        cp_s_mix = _he_fn(wt_backbone_fin, T_K=T_mid, input_is_wt=True)["Cp_J_kg_K"]
        # Blend slight higher Cp of residual H2O2/water mass fraction
        w_p_tot = (n_p_avail * 34.0147) / max(m_tot_kg * 1e3, 1e-30)
        cp_eff = (1.0 - w_p_tot) * cp_s_mix + w_p_tot * 2680.0
        Q_sens_J = m_tot_kg * cp_eff * (T_cand - T0)

        return (Q_dil_J + Q_rxn_J) - Q_sens_J, Q_dil_J, Q_rxn_J, zeta, c_caro, c_p_rem

    T_ad = brentq(lambda T_x: _eval_at_T(T_x)[0], T0 - 5.0, 540.0, xtol=1e-3)
    _, Q_dil_J, Q_rxn_J, zeta_ad, c_caro_ad, c_p_ad = _eval_at_T(T_ad)

    return {
        "T_adiabatic_K": float(T_ad),
        "T_adiabatic_C": float(T_ad - 273.15),
        "delta_T_K": float(T_ad - T0),
        "Q_dilution_kJ_kg": float((Q_dil_J * 1e-3) / max(m_tot_kg, 1e-12)),
        "Q_reaction_kJ_kg": float((Q_rxn_J * 1e-3) / max(m_tot_kg, 1e-12)),
        "zeta_caro": float(zeta_ad),
        "Caro_M": float(c_caro_ad),
        "H2O2_rem_M": float(c_p_ad),
    }


STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)


def local_gas_heat_transfer_coefficient(
    r_m,
    u_surf_m_s,
    rpm,
    diameter,
    T_film_gas,
    P_Pa=101325.0,
):
    """
    Calculates local gas-side convective heat transfer coefficient h_G(r) [W/(m^2·K)]
    above an axisymmetric liquid film on a spinning or stationary wafer, combining:
      1. Stationary diffusive / natural-convection floor (Nu_0 = 8 / pi),
      2. Sparrow & Gregg (1959) / Dorfman rotating-disk gas boundary layer,
      3. Radial liquid-surface motion / impinging-jet gas shear boundary layer
         (Rice, Faghri & Cetegen 2005; Staudegger et al. 2009).
    """
    T_fg_scalar = float(np.mean(T_film_gas))
    h_disk = gas_heat_transfer_coefficient(rpm, diameter, T_fg_scalar, P_Pa=P_Pa, mode="spinning_wafer")
    gas = get_gas_properties(T_fg_scalar, P_Pa)
    r_eff = np.maximum(np.asarray(r_m, dtype=float), 1.0e-3)
    u_eff = np.maximum(np.asarray(u_surf_m_s, dtype=float), 0.0)
    h_adv = (
        0.332
        * gas["k_g"]
        * np.sqrt(u_eff / np.maximum(gas["nu_g"] * r_eff, 1.0e-12))
        * (gas["Pr_g"] ** (1.0 / 3.0))
    )
    res = np.sqrt(h_disk ** 2 + h_adv ** 2)
    return float(res) if np.ndim(r_m) == 0 else res


def liquid_wafer_heat_transfer_coefficient(
    T_L,
    wt_percent,
    h_film_m,
    u_r_m_s=0.0,
    r_m=0.05,
    model="H2SO4",
    rho_L=None,
):
    """
    Calculates local liquid-to-wafer convective/conductive heat transfer coefficient
    h_Lw(r) [W/(m^2·K)] between bulk cup-mixing liquid temperature T_L(r) and the
    top silicon wafer surface T_w(r) (Rice, Faghri & Cetegen 2005; Rahman & Faghri 1992):
      - Fully developed semi-parabolic free-surface film conductance: Nu_fd = 35/11 ~ 3.182
      - Developing thermal entry Graetz enhancement near the jet impingement zone.
    """
    T_eval = float(np.mean(T_L))
    wt_eval = float(np.mean(wt_percent))
    mdl_prop = "H2SO4" if str(model).upper() == "CARO" else model
    k_L = get_liquid_thermal_conductivity(T_eval, wt_eval, model=mdl_prop)
    cp_L = get_liquid_cp(T_eval, wt_eval, model=mdl_prop)
    mu_L = get_liquid_viscosity(T_eval, wt_eval, model=mdl_prop)
    if rho_L is None:
        if model == "HF":
            rho_val = calculate_hf_density(wt_eval, T_eval)
        elif model == "H2O2":
            rho_val = calculate_h2o2_density(wt_eval, T_eval)
        elif str(model).upper() == "CARO":
            rho_val = calculate_caro_density(wt_eval, T_eval)
        else:
            rho_val = calculate_h2so4_density(wt_eval, T_eval)
    else:
        rho_val = float(np.mean(rho_L))

    nu_L = mu_L / max(rho_val, 100.0)
    alpha_L = k_L / max(rho_val * cp_L, 1.0)
    Pr_L = max(nu_L / max(alpha_L, 1.0e-12), 0.1)

    h_eff = np.maximum(np.asarray(h_film_m, dtype=float), 2.0e-6)
    u_eff = np.maximum(np.asarray(u_r_m_s, dtype=float), 0.0)
    r_eff = np.maximum(np.asarray(r_m, dtype=float), 1.5e-3)

    # Exact semi-parabolic free-surface film Nusselt number Nu_film = 35 / 11
    h_fd = (35.0 / 11.0) * k_L / h_eff
    # Thermal entry boundary-layer conductance near jet impingement (Rahman & Faghri 1992)
    h_entry = 0.664 * k_L * np.sqrt(u_eff / np.maximum(nu_L * r_eff, 1.0e-12)) * (Pr_L ** (1.0 / 3.0))
    res = np.sqrt(h_fd ** 2 + h_entry ** 2)
    return float(res) if np.ndim(h_film_m) == 0 else res


def wafer_backside_heat_transfer_coefficient(
    rpm,
    diameter,
    T_wafer_K,
    T_amb_bot_K=298.15,
    P_Pa=101325.0,
    backside_mode="free_spinning_air",
    n2_gap_m=1.0e-3,
    h_backside_override=None,
):
    """
    Computes the non-fixed silicon wafer backside convective/gap heat transfer coefficient
    h_bot [W/(m^2·K)] without assuming a fixed wafer temperature:
      - 'free_spinning_air': Open pin-chuck rotating disk in ambient air (Sparrow & Gregg 1959
        + downward horizontal plate natural-convection floor).
      - 'n2_cushion_chuck': Bernoulli / N2-purged spin chuck with gas gap `n2_gap_m`
        (Staudegger, Hofbaur & Kruwinus 2009: conduction + Couette shear across N2 gap).
      - 'insulated': Adiabatic backside convection (h_bot = 0; optional radiation handled separately).
    """
    if h_backside_override is not None:
        return float(max(h_backside_override, 0.0))

    mode_str = str(backside_mode).strip().lower()
    if mode_str in ("insulated", "adiabatic", "none"):
        return 0.0

    T_mean = 0.5 * (float(np.mean(T_wafer_K)) + float(T_amb_bot_K))
    gas = get_gas_properties(T_mean, P_Pa)
    h_rot_air = gas_heat_transfer_coefficient(rpm, diameter, T_mean, P_Pa=P_Pa, mode="spinning_wafer")

    # Natural convection floor on horizontal wafer underside (McAdams correlation)
    dT_abs = max(abs(float(np.mean(T_wafer_K)) - float(T_amb_bot_K)), 0.2)
    L_char = max(0.25 * float(diameter), 1.0e-3)
    alpha_g = gas["nu_g"] / max(gas["Pr_g"], 0.1)
    Ra = (9.81 * (dT_abs / max(T_mean, 200.0)) * (L_char ** 3)) / max(gas["nu_g"] * alpha_g, 1e-14)
    Nu_nat = 0.27 * (max(Ra, 1.0) ** 0.25)
    h_nat = Nu_nat * gas["k_g"] / L_char

    if mode_str in ("n2_cushion_chuck", "n2_gap", "bernoulli_chuck"):
        gap = max(float(n2_gap_m), 1.0e-4)
        h_gap_cond = gas["k_g"] / gap
        return float(np.sqrt(h_gap_cond ** 2 + (0.35 * h_rot_air) ** 2))

    return float(np.sqrt(h_rot_air ** 2 + h_nat ** 2))


def compute_wafer_0d_temperature_rhs(
    T_w,
    T_L,
    T_amb_bot_K,
    area_m2,
    h_Lw,
    rpm,
    diameter,
    thickness_Si_m=775e-6,
    P_Pa=101325.0,
    backside_mode="free_spinning_air",
    n2_gap_m=1.0e-3,
    q_ext_bot_W_m2=0.0,
    include_radiation=True,
):
    """
    Computes transient lumped silicon wafer temperature rate dT_w/dt [K/s] when no
    fixed temperature boundary condition is imposed on the wafer side.
    """
    si = get_silicon_wafer_properties(T_w, thickness_m=thickness_Si_m)
    h_bot = wafer_backside_heat_transfer_coefficient(
        rpm,
        diameter,
        T_w,
        T_amb_bot_K=T_amb_bot_K,
        P_Pa=P_Pa,
        backside_mode=backside_mode,
        n2_gap_m=n2_gap_m,
    )
    q_top_flux = float(h_Lw) * (float(T_L) - float(T_w))
    q_bot_conv = h_bot * (float(T_w) - float(T_amb_bot_K))
    q_bot_rad = (
        si["emissivity_Si"] * STEFAN_BOLTZMANN * ((float(T_w) ** 4) - (float(T_amb_bot_K) ** 4))
        if include_radiation
        else 0.0
    )
    c_areal = max(si["rho_Si"] * si["Cp_Si"] * si["thickness_m"], 1.0)
    return float((q_top_flux - q_bot_conv - q_bot_rad + float(q_ext_bot_W_m2)) / c_areal)


def solve_conjugate_wafer_temperature_1d(
    r_grid_m,
    T_L_r,
    h_Lw_r,
    f_wet_r=None,
    T_air_top_K=298.15,
    h_G_dry_r=None,
    rpm=10.0,
    diameter=0.300,
    thickness_Si_m=775e-6,
    T_amb_bot_K=298.15,
    P_Pa=101325.0,
    backside_mode="free_spinning_air",
    n2_gap_m=1.0e-3,
    h_backside_override=None,
    q_ext_bot_W_m2=0.0,
    include_radiation=True,
    T_w_prev=None,
    dt_s=None,
    max_iter=8,
):
    """
    Solves the conservative 1D axisymmetric radial conjugate energy equation in a
    crystalline silicon wafer of thickness `thickness_Si_m` WITHOUT any fixed wafer
    temperature boundary condition:

        rho_Si * Cp_Si(T_w) * d_Si * (dT_w / dt) =
            (1 / r) * d/dr [ r * k_Si(T_w) * d_Si * (dT_w / dr) ]
            + f_wet(r) * h_Lw(r) * (T_L(r) - T_w(r))
            + (1 - f_wet(r)) * h_G,dry(r) * (T_air,top - T_w(r))
            - h_bot(r) * (T_w(r) - T_amb,bot)
            - eps_Si * sigma_SB * (T_w(r)^4 - T_amb,bot^4)
            + q_ext,bot''(r)

    Boundary conditions:
      - Centerline symmetry at r = r_0: dT_w / dr = 0
      - Outer wafer rim at r = R: -k_Si * dT_w / dr = h_rim * (T_w(R) - T_amb,bot)

    Supports both steady-state (`dt_s=None`) and implicit backward-Euler time stepping
    (`dt_s > 0` with `T_w_prev` supplied).
    """
    r = np.asarray(r_grid_m, dtype=float)
    N = len(r)
    T_L = np.asarray(T_L_r, dtype=float)
    h_Lw = np.asarray(h_Lw_r, dtype=float)
    f_wet = np.ones(N, dtype=float) if f_wet_r is None else np.clip(np.asarray(f_wet_r, dtype=float), 0.0, 1.0)
    if h_G_dry_r is None:
        h_G_dry = np.full(
            N,
            gas_heat_transfer_coefficient(rpm, diameter, T_air_top_K, P_Pa=P_Pa, mode="spinning_wafer"),
            dtype=float,
        )
    else:
        h_G_dry = np.broadcast_to(np.asarray(h_G_dry_r, dtype=float), (N,)).copy()
    q_ext = np.broadcast_to(np.asarray(q_ext_bot_W_m2, dtype=float), (N,)).copy()

    # Conservative annular control-volume geometry
    r_faces = np.empty(N + 1, dtype=float)
    r_faces[0] = 0.0
    r_faces[1:-1] = 0.5 * (r[:-1] + r[1:])
    r_faces[-1] = max(float(0.5 * diameter), float(r[-1]))
    areas = np.maximum(np.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2), 1.0e-12)
    dr_centers = np.maximum(r[1:] - r[:-1], 1.0e-9)

    T_w = T_L.copy() if T_w_prev is None else np.asarray(T_w_prev, dtype=float).copy()
    is_transient = (dt_s is not None) and (float(dt_s) > 0.0) and (T_w_prev is not None)
    T_prev_arr = np.asarray(T_w_prev, dtype=float) if is_transient else T_w.copy()

    for _ in range(max_iter):
        T_old_iter = T_w.copy()
        k_si = np.array([get_silicon_wafer_properties(tk, thickness_Si_m)["k_Si"] for tk in T_w], dtype=float)
        cp_si = np.array([get_silicon_wafer_properties(tk, thickness_Si_m)["Cp_Si"] for tk in T_w], dtype=float)
        si0 = get_silicon_wafer_properties(float(np.mean(T_w)), thickness_Si_m)
        rho_si = si0["rho_Si"]
        eps_si = si0["emissivity_Si"]

        h_bot_val = wafer_backside_heat_transfer_coefficient(
            rpm,
            diameter,
            float(np.mean(T_w)),
            T_amb_bot_K=T_amb_bot_K,
            P_Pa=P_Pa,
            backside_mode=backside_mode,
            n2_gap_m=n2_gap_m,
            h_backside_override=h_backside_override,
        )
        h_bot = np.full(N, h_bot_val, dtype=float)
        if include_radiation:
            h_rad = eps_si * STEFAN_BOLTZMANN * (
                (T_w ** 2 + float(T_amb_bot_K) ** 2) * (T_w + float(T_amb_bot_K))
            )
        else:
            h_rad = np.zeros(N, dtype=float)

        # Harmonic interface conductances G_{k+1/2} [W/K] across internal radial cell faces
        k_face = (2.0 * k_si[:-1] * k_si[1:]) / np.maximum(k_si[:-1] + k_si[1:], 1.0e-9)
        G_int = 2.0 * np.pi * r_faces[1:-1] * float(thickness_Si_m) * k_face / dr_centers

        # Rim convective conductance at r = R [W/K]
        G_rim = 2.0 * np.pi * r_faces[-1] * float(thickness_Si_m) * max(h_bot_val, 5.0)

        h_top_wet = f_wet * h_Lw
        h_top_dry = (1.0 - f_wet) * h_G_dry
        h_bot_tot = h_bot + h_rad

        if is_transient:
            c_trans = (rho_si * cp_si * float(thickness_Si_m)) / float(dt_s)
        else:
            c_trans = np.zeros(N, dtype=float)

        # Build tridiagonal matrix A * T_w = rhs
        lower = np.zeros(N - 1, dtype=float)
        diag = np.zeros(N, dtype=float)
        upper = np.zeros(N - 1, dtype=float)
        rhs = np.zeros(N, dtype=float)

        sink_coeff = areas * (c_trans + h_top_wet + h_top_dry + h_bot_tot)
        rhs = areas * (
            c_trans * T_prev_arr
            + h_top_wet * T_L
            + h_top_dry * float(T_air_top_K)
            + h_bot_tot * float(T_amb_bot_K)
            + q_ext
        )

        diag[:] = sink_coeff
        diag[:-1] += G_int
        diag[1:] += G_int
        lower[:] = -G_int
        upper[:] = -G_int

        # Rim loss at outer radial cell k = N - 1
        diag[-1] += G_rim
        rhs[-1] += G_rim * float(T_amb_bot_K)

        # Thomas tridiagonal algorithm
        c_prime = np.zeros(N - 1, dtype=float)
        d_prime = np.zeros(N, dtype=float)
        c_prime[0] = upper[0] / diag[0]
        d_prime[0] = rhs[0] / diag[0]
        for i in range(1, N):
            denom = diag[i] - lower[i - 1] * c_prime[i - 1]
            if i < N - 1:
                c_prime[i] = upper[i] / denom
            d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

        T_new = np.empty(N, dtype=float)
        T_new[-1] = d_prime[-1]
        for i in range(N - 2, -1, -1):
            T_new[i] = d_prime[i] - c_prime[i] * T_new[i + 1]

        T_w = np.clip(T_new, 240.0, 850.0)
        if float(np.max(np.abs(T_w - T_old_iter))) < 1.0e-7:
            break

    # Final local heat fluxes [W/m^2]
    q_liq_to_wafer_flux = f_wet * h_Lw * (T_L - T_w)
    q_dry_to_wafer_flux = (1.0 - f_wet) * h_G_dry * (float(T_air_top_K) - T_w)
    q_bot_flux = (h_bot + h_rad) * (T_w - float(T_amb_bot_K)) - q_ext

    return {
        "T_wafer_K": T_w,
        "T_wafer_C": T_w - 273.15,
        "k_Si_W_m_K": k_si,
        "h_bot_W_m2_K": h_bot + h_rad,
        "q_liq_to_wafer_W_m2": q_liq_to_wafer_flux,
        "q_top_net_W_m2": q_liq_to_wafer_flux + q_dry_to_wafer_flux,
        "q_bot_loss_W_m2": q_bot_flux,
        "Q_liq_to_wafer_W": float(np.sum(areas * q_liq_to_wafer_flux)),
        "Q_bot_loss_W": float(np.sum(areas * q_bot_flux)),
    }

