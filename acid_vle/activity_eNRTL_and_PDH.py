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
        tau_params = params['tau_params_HF']
        species = species_HF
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

    # 1. Short Range (eNRTL) normalized to aqueous infinite-dilution reference state for ions
    ln_gamma_lc_raw = calculate_activity_coefficients_eNRTL(x, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat)
    x_inf = np.zeros(N)
    x_inf[0] = 1.0  # Pure water reference state
    ln_gamma_lc_inf = calculate_activity_coefficients_eNRTL(x_inf, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat)
    ln_gamma_lc = ln_gamma_lc_raw.copy()
    for i in range(N):
        if types_list[i] in ('c', 'a'):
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

    # 6. Multi-Regime Solvation & Autoprotolysis Correction for Water (Index 0)
    ln_gamma_mid = np.zeros(N)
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
    else:
        ln_gamma_mid[0] = mid_range_A * Ix_used * damping

    ln_gamma_total = ln_gamma_lc + ln_gamma_pdh + ln_gamma_born + ln_gamma_mid
    
    return {
        'ln_gamma': ln_gamma_total,
        'ln_gamma_lc': ln_gamma_lc,
        'ln_gamma_pdh': ln_gamma_pdh,
        'ln_gamma_born': ln_gamma_born, # Return for debug
        'Ix': Ix_used,
        'Aj': Aj,
        'density': sol_density
    }

