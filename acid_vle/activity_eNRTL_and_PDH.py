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
                                      born_scale = 100, mid_range_A=1, model = 'H2SO4'):
    """
    Calculates activity coefficients with optimized Born and Middle-Range terms.
    Includes smooth damping to prevent low-concentration artifacts.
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
                            mol_weight_SO3, mol_weight_H2S2O7])    # Approximate V_mix for speed in optimization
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

    # 1. Short Range (eNRTL)
    ln_gamma_lc = calculate_activity_coefficients_eNRTL(x, T_system,species, types_list, charges_list, tau_params, alpha_ij_mat)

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
    # eps_mix = dielectric_mix(dielectric_solvent, T_system, M_array, x)
    Aj = compute_Aj(T_system, v_mix, eps_mix)

    # --- DAMPING FACTOR ---
    # Smoothly turns ON the corrections as concentration increases.
    # 0.0 at low conc, 1.0 at high conc.
    # Center = 40 wt%, Slope = 0.2 (Spans approx 20% to 60%)
    damping = 1.0 / (1.0 + np.exp(-0.2 * (wt - 40.0)))

    # 4. Born Correction (Optimized)
    p_w = dielectric_solvent["H2O"]
    eps_water = p_w["A"] + p_w["B"] * ((1.0/T_system) - (1.0/p_w["C"]))
    
    ln_gamma_born = np.zeros(N)
    inv_eps_diff = (1.0/eps_mix) - (1.0/eps_water)
    
    for i in range(N):
        if types_list[i] in ('c', 'a'):
            # Apply Scale AND Damping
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

    # 6. Middle Range Shift (Optimized)
    # Applied to Water (Index 0)
    ln_gamma_mid = np.zeros(N)
    # Apply Scale AND Damping
    ln_gamma_mid[0] = mid_range_A * Ix_used * damping

    # Sum (No hard IF check needed now)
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

