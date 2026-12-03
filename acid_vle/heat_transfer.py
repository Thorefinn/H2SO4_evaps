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

import numpy as np
from properties import (
    get_gas_properties,
    get_liquid_cp,
    calculate_h2so4_density,
    calculate_h2o2_density,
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
    zel_zone = calculate_h2so4_excess_enthalpy(wt_h2so4_backbone, T_K=T_L, input_is_wt=True)
    H2_E_zone = zel_zone["H_H2O_E_J_mol"]      # negative in H2SO4 (e.g. -31 kJ/mol at 95 wt%)
    H1_E_zone = zel_zone["H_H2SO4_E_J_mol"]    # negative in dilute/mid H2SO4

    # Hydration heat released when 1 mol of liquid water is liberated inside the concentrated acid zone
    q_hyd_per_mol_w = -H2_E_zone

    q_caro_form = float(r_caro_net_mol_s) * (-DH_CARO_FORMATION_J_MOL + 0.65 * q_hyd_per_mol_w)
    q_dec_p = float(r_dec_H2O2_mol_s) * (-DH_H2O2_DECOMP_J_MOL + q_hyd_per_mol_w)
    q_dec_c = float(r_hom_Caro_mol_s) * (-DH_CARO_DECOMP_J_MOL - H1_E_zone)
    q_cross = float(r_cross_mol_s + r_BE_mol_s) * (-DH_CROSS_DECOMP_J_MOL + q_hyd_per_mol_w)

    # Differential mixing heat from fresh H2SO4/H2O entraining from a source of wt_entrained_source into wt_zone
    zel_src = calculate_h2so4_excess_enthalpy(wt_entrained_source, T_K=T_L, input_is_wt=True)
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

    v_s = max(float(vol_h2so4_ratio), 1e-9)
    v_p = max(float(vol_h2o2_ratio), 0.0)
    T0 = float(T_init_K)

    rho_s0 = calculate_h2so4_density(wt_h2so4, T0) * 1e-3  # g/mL
    rho_p0 = calculate_h2o2_density(wt_h2o2, T0) * 1e-3    # g/mL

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
    zel_init = calculate_h2so4_excess_enthalpy(wt_h2so4, T_K=T0, input_is_wt=True)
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
            _, det = calculate_caro_equilibrium(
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
        zel_fin_T0 = calculate_h2so4_excess_enthalpy(x1_final, T_K=T0, input_is_wt=False)
        H_E_final_T0 = (n_s_tot + n_solv_equiv_w) * zel_fin_T0["H_E_J_mol"]

        # Isothermal heat released at T0 [J]:
        Q_dil_J = (H_E_init_s + H_E_init_p) - H_E_final_T0
        Q_rxn_J = n_caro * (-DH_CARO_FORMATION_J_MOL) + n_p_dec * (-DH_H2O2_DECOMP_J_MOL)

        # Sensible enthalpy required to heat product mixture from T0 to T_cand [J]:
        wt_backbone_fin = (n_s_in * 98.079 / max(m_tot_kg * 1e3, 1e-30)) * 100.0
        T_mid = 0.5 * (T0 + T_cand)
        cp_s_mix = calculate_h2so4_excess_enthalpy(wt_backbone_fin, T_K=T_mid, input_is_wt=True)["Cp_J_kg_K"]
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
