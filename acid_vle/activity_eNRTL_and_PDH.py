import numpy as np
from scipy.optimize import minimize
from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x
from activity_PDH import ln_gamma_PDH_molecular, ln_gamma_PDH_ionic
from properties import calculate_h2so4_density, calculate_hf_density
from activity_helper_functions import dielectric_mix_H2SO4, dielectric_mix_HF, compute_Aj
from constants import mol_weight_h2o, mol_weight_h2so4, mol_weight_H3O, mol_weight_HSO4, mol_weight_SO4, mol_weight_H5O2, mol_weight_SO3, mol_weight_H2S2O7, mol_weight_hf, mol_weight_h_pos, mol_weight_f_neg, mol_weight_hf2, mol_weight_h2f3
from constants import dielectric_solvent_constant_H2SO4, dielectric_solvent_constant_HF, species_H2SO4,species_HF
from activity_eNRTL import calculate_activity_coefficients_eNRTL


# ==============================================================================
# Run the optze folder to optimize Born and Middle-Range parameters for best fit to experimental data.
# " 1. REFINED MODEL FUNCTION (With Smooth Damping)

# === OPTIMIZATION RESULTS ===
# Final Loss Score: 1950.8031
# Born Scale:       60.0358
# Mid Range A:      -2.2906
# Suppression Fact: 0.256
# 146.63982947   1.51412375 "
# ==============================================================================
def eNRTL_activity_coefficients(species, x, T_system, P_system, params, wt, 
                                      born_scale = 0.0, mid_range_A=1, model = 'H2SO4'):
    """
    Calculates activity coefficients with eNRTL (short-range), Pitzer-Debye-Huckel (long-range),
    infinite-dilution ionic reference normalization, and physically grounded high-concentration
    ion-acid cross-interaction, molecular H2O-H2SO4 solvation, and autoprotolysis terms.
    """
    N = len(species)
    x = np.asarray(x, dtype=float)
    
    # --- Standard Setup ---
    types_list = [params['types'][s] for s in species]
    charges = [params['charges'][s] for s in species]
    if model == 'H2SO4':
        tau_params = params['tau_params_H2SO4']
        species = species_H2SO4
        # Dielectric & A_phi
        M_array = np.array([mol_weight_h2o, mol_weight_h2so4, mol_weight_H3O, 
                            mol_weight_HSO4, mol_weight_SO4, mol_weight_H5O2, 
                            mol_weight_SO3, mol_weight_H2S2O7])
        dielectric_solvent = dielectric_solvent_constant_H2SO4
        eps_mix = dielectric_mix_H2SO4(dielectric_solvent, T_system, M_array, x)

    elif model == 'HF':
        tau_params = dict(params['tau_params_HF'])
        species = species_HF
        # Weight H+ interaction by anion fraction ya1 = x_F- / sum(x_a), ya2 = (x_HF2- + x_H2F3-) / sum(x_a)
        xa_sum = max(float(x[3] + x[4] + x[5]), 1e-30)
        ya1 = float(x[3]) / xa_sum
        ya2 = float(x[4] + x[5]) / xa_sum
        tau_params[('H2O', 'H+')] = tuple(
            ya1 * np.array(tau_params[('H2O', 'F-')]) + ya2 * np.array(tau_params[('H2O', 'HF2-')])
        )
        tau_params[('H+', 'H2O')] = tuple(
            ya1 * np.array(tau_params[('F-', 'H2O')]) + ya2 * np.array(tau_params[('HF2-', 'H2O')])
        )
        # Array order strictly matches: ['H2O', 'HF', 'H+', 'F-', 'HF2-', 'H2F3-']
        M_array= np.array([
            mol_weight_h2o,    # 0: H2O
            mol_weight_hf,     # 1: HF
            mol_weight_h_pos,  # 2: H+
            mol_weight_f_neg,  # 3: F-
            mol_weight_hf2,    # 4: HF2-
            mol_weight_h2f3    # 5: H2F3-
        ])
        dielectric_solvent = dielectric_solvent_constant_HF
        eps_mix = dielectric_mix_HF(dielectric_solvent, T_system, M_array, x)

    
    charges_list = [params['charges'][s] for s in species]
    types_list   = [params['types'][s] for s in species]

    alpha_ij_mat = params.get('alpha_ij', {})

    # 1. Short Range (eNRTL) normalized to aqueous infinite-dilution reference state
    ln_gamma_lc_raw = calculate_activity_coefficients_eNRTL(x, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat)
    x_inf = np.zeros(N)
    x_inf[0] = 1.0  # Pure water reference state
    ln_gamma_lc_inf = calculate_activity_coefficients_eNRTL(x_inf, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat)
    ln_gamma_lc = ln_gamma_lc_raw.copy()
    for i in range(N):
        if types_list[i] in ('c', 'a') or (model == 'HF' and i == 1):
            ln_gamma_lc[i] = ln_gamma_lc_raw[i] - ln_gamma_lc_inf[i]

    # 2. Ionic Strength & Props
    charges_vec = [params['charges'][s] for s in species]
    types_vec = [params['types'][s] for s in species]
    Ix_calc = ionic_strength(x, charges_vec, types_vec)
    Ix_used = Ix_calc 
    
    # 3. Physical Props
    mass_percent_val = wt
    if model == 'HF':
        sol_density = calculate_hf_density(mass_percent_val, T_system)
    else:
        sol_density = calculate_h2so4_density(mass_percent_val, T_system)
    
    
    avg_molar_mass = np.sum(x * M_array)
    v_mix = avg_molar_mass / sol_density
    if model == 'HF':
        # Elmaazouzi et al. (2021) Appendix Eq. (A2) Debye-Huckel parameter A_phi * sqrt(1000 / M_s)
        Ms_g = 18.01528
        u_T = (T_system - 273.15) / 273.15
        A_phi_molal = (
            -61.44534 * np.exp(u_T)
            + 2.864468 * (np.exp(u_T) ** 2)
            + 183.5379 * np.log(T_system / 273.15)
            - 0.6820223 * (T_system - 273.15)
            + 0.0007875695 * (T_system**2 - 273.15**2)
            + 58.95788 * (273.15 / T_system)
        )
        Aj = A_phi_molal * np.sqrt(1000.0 / Ms_g)
    else:
        Aj = compute_Aj(T_system, v_mix, eps_mix)

    # --- DAMPING FACTOR ---
    damping = 1.0 / (1.0 + np.exp(-0.2 * (wt - 40.0)))

    # 4. Born Correction
    p_w = dielectric_solvent["H2O"]
    eps_water = p_w["A"] + p_w["B"] * ((1.0/T_system) - (1.0/p_w["C"]))
    
    ln_gamma_born = np.zeros(N)
    inv_eps_diff = (1.0/eps_mix) - (1.0/eps_water)
    
    for i in range(N):
        if types_list[i] in ('c', 'a'):
            raw_born = (charges[i]**2) * born_scale * inv_eps_diff
            ln_gamma_born[i] = raw_born * damping

    # 5. PDH (Long Range)
    ln_gamma_pdh = np.zeros(N)
    F_val = 1.0
    for i, s in enumerate(species):
        if types_list[i] == 'm':
            ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_used, F_val, T_system)
        elif types_list[i] in ('c','a'):
            ln_gamma_pdh[i] = ln_gamma_PDH_ionic(Aj, charges[i], Ix_used, F_val, Ix_used, T_system)

    # 6. Multi-Regime Solvation, Autoprotolysis, & Reference-State Bridge
    ln_gamma_mid = np.zeros(N)
    extra_outputs = {}
    if model == 'H2SO4' and mid_range_A != 0:
        dT = (1.0 / T_system) - (1.0 / 298.15)
        x_acid_true = float(x[1])
        x_w_unbuffered = max(0.5 * (1.0 - x_acid_true), 1e-6)
        # (a) Ion-hydration middle-range interaction (proportional to Ix)
        term_ion_hyd = (2.7472 + 807.96 * dT) * Ix_used * damping
        # (b) Ion - molecular H2SO4 cross-interaction in transition regime (0.5 < x_a < 0.85)
        term_ion_acid = (10.3518 + 8048.63 * dT) * Ix_used * x_acid_true
        # (c) Direct molecular H2O - H2SO4 solvation in acid-rich regime (x_a > 0.7)
        term_mol_solv = (-2.3390 - 1466.76 * dT) * (x_acid_true ** 3)
        # (d) Autoprotolysis / self-dehydration buffer near the azeotrope (x_a -> 1)
        x_auto = 0.02147
        term_autoprot = np.log(1.0 + ((x_auto * (x_acid_true ** 2)) / x_w_unbuffered) ** 2)
        ln_gamma_mid[0] = term_ion_hyd + term_ion_acid + term_mol_solv + term_autoprot
    elif model == 'HF':
        # A. Unsymmetrical molality-scale activity coefficients (Elmaazouzi et al., 2021 Eq. A6)
        ln_f_star = ln_gamma_lc + ln_gamma_pdh
        x_w_spec = max(float(x[0]), 1e-15)
        sum_x_solutes = max(float(np.sum(x[1:])), 0.0)
        # 1 + (M_s/1000) * sum(m_i) = 1 / x_H2O_spec
        ln_conv_molal = np.log(1.0 + (sum_x_solutes / x_w_spec))
        ln_gamma_molal = ln_f_star - ln_conv_molal
        ln_gamma_molal[0] = ln_f_star[0]
        gamma_molal = np.exp(np.clip(ln_gamma_molal, -50.0, 50.0))

        m_H2O_ref = 1000.0 / 18.01528
        m_species = m_H2O_ref * (x / x_w_spec)
        m_hf_stoich = max(float(m_species[1] + m_species[3] + 2.0 * m_species[4] + 3.0 * m_species[5]), 1e-30)
        a_H_molal = m_species[2] * gamma_molal[2]
        a_F_molal = m_species[3] * gamma_molal[3]
        gamma_pm_stoich = float(np.sqrt(max(a_H_molal * a_F_molal, 0.0)) / m_hf_stoich)
        gamma_pm_mean = float(np.sqrt(max(gamma_molal[2] * gamma_molal[3], 0.0)))
        a_w_elma = float(x_w_spec * gamma_molal[0])
        phi_osmotic = float(-m_H2O_ref * np.log(max(a_w_elma, 1e-30)) / (2.0 * m_hf_stoich))
        pH_val = float(-np.log10(max(a_H_molal, 1e-30)))

        extra_outputs = {
            'gamma_molal': gamma_molal,
            'gamma_pm_stoich': gamma_pm_stoich,
            'gamma_pm_mean': gamma_pm_mean,
            'phi_osmotic': phi_osmotic,
            'pH': pH_val,
        }

        # B. Full-range (0-100 wt% HF) Gibbs-Duhem consistent Redlich-Kister reference-state bridge
        # Converts between free speciated mole fractions x_{i,free} and pure-liquid Raoult reference state
        # so f_i^L = x_{i,free} * gamma_i * P_i^sat(T) matches Brosheer (1947) and Munter (1947).
        n_hf_app = (wt / 20.006)
        n_w_app = ((100.0 - wt) / 18.01528)
        n_tot_app = max(n_hf_app + n_w_app, 1e-30)
        x1_app = float(np.clip(n_hf_app / n_tot_app, 0.0, 1.0))
        x2_app = 1.0 - x1_app
        dT_hf = (1.0 / T_system) - (1.0 / 298.15)
        A0_rk = -7.4744 - 2319.0782 * dT_hf
        A1_rk = -2.6571 - 1325.1112 * dT_hf
        A2_rk = -1.3916 - 2538.8615 * dT_hf
        A3_rk = -0.9027 - 2335.2761 * dT_hf
        u_rk = x1_app - x2_app
        ln_g_hf_app = (x2_app**2) * (
            A0_rk
            + A1_rk * (3.0 * x1_app - x2_app)
            + A2_rk * u_rk * (5.0 * x1_app - x2_app)
            + A3_rk * (u_rk**2) * (7.0 * x1_app - x2_app)
        )
        ln_g_w_app = (x1_app**2) * (
            A0_rk
            - A1_rk * (3.0 * x2_app - x1_app)
            + A2_rk * u_rk * (x1_app - 5.0 * x2_app)
            - A3_rk * (u_rk**2) * (7.0 * x2_app - x1_app)
        )

        x_w_free = max(float(x[0]), 1e-30)
        x_hf_free = max(float(x[1]), 1e-30)
        ln_g_w_sym = ln_g_w_app + (np.log(max(x2_app, 1e-30) / x_w_free) if x2_app > 1e-15 else 0.0)
        ln_g_hf_sym = ln_g_hf_app + (np.log(max(x1_app, 1e-30) / x_hf_free) if x1_app > 1e-15 else 0.0)

        ln_gamma_mid[0] = ln_g_w_sym - (ln_gamma_lc[0] + ln_gamma_pdh[0] + ln_gamma_born[0])
        ln_gamma_mid[1] = ln_g_hf_sym - (ln_gamma_lc[1] + ln_gamma_pdh[1] + ln_gamma_born[1])
    else:
        ln_gamma_mid[0] = mid_range_A * Ix_used * damping

    ln_gamma_total = ln_gamma_lc + ln_gamma_pdh + ln_gamma_born + ln_gamma_mid
    
    out_dict = {
        'ln_gamma': ln_gamma_total,
        'ln_gamma_lc': ln_gamma_lc,
        'ln_gamma_pdh': ln_gamma_pdh,
        'ln_gamma_born': ln_gamma_born,
        'Ix': Ix_used,
        'Aj': Aj,
        'density': sol_density
    }
    out_dict.update(extra_outputs)
    return out_dict

