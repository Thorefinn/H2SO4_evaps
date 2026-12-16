import os
import sys
import numpy as np
import scipy.optimize as least_squares
from scipy.optimize import root

try:
    from acid_vle.thermo.backend import resolve_backend
except ImportError:
    _THERMO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _THERMO_DIR not in sys.path:
        sys.path.insert(0, _THERMO_DIR)
    from backend import resolve_backend

# Thermodynamic reaction equilibrium constants ln(K_i) = A_i + B_i / T (Que et al. 2011, Table 10)
def rxn_equi(A, B, T, suppression_factor=1.0):
    """
    Calculate thermodynamic reaction equilibrium constants K_1..K_5 at temperature T [K].
    Uses exact Que, Song & Chen (2011) Table 10 constants (suppression_factor=1.0)
    when coupled with symmetric eNRTL + PDH + Born activity coefficients.
    """
    K_vals = np.exp(A + (B / T))
    if suppression_factor != 1.0:
        K_vals = K_vals.copy()
        K_vals[0] *= suppression_factor
    return K_vals

import numpy as np

def calculate_hf_rxn_equi(T):
    """
    Calculates the chemical equilibrium constants (K1, K2, K3) for the HF-H2O 
    speciation system at a given temperature T (in Kelvin).
    
    Reactions:
    K1: HF <=> H+ + F-
    K2: HF + F- <=> HF2-
    K3: HF + HF2- <=> H2F3-
    """
    T0 = 298.15 # Reference temperature in Kelvin
    
    # Parameters from Table 2: [lnK_T0, K_b, K_c]
    params = {
        'K1': [-7.2876,  1537.8, -24.015], #
        'K2': [ 1.6292, -540.34,   1.419], #
        'K3': [-0.6932,  -95.18,  -2.038]  #
    }
    
    K_vals = []
    for key in ['K1', 'K2', 'K3']:
        lnK_T0, K_b, K_c = params[key]
        
        # Equation 8 from the Elmaazouzi et al. paper
        lnK_T = (lnK_T0 
         + K_b * ((1.0 / T) - (1.0 / T0)) 
         + K_c * (np.log(T / T0) + (T0 / T) - 1.0))
                 
        K_vals.append(np.exp(lnK_T))
        
    return K_vals # Returns [K1, K2, K3]


#######################################################################################################################
# Actually used in the main code
# ## Full equilibrium solver with all species as unknowns with log-linear equations
def _infer_temperature_from_h2so4_K(K_vals):
    """Infers temperature T [K] from K_4(T) = exp(-12.29 + 14245.7 / T) when T_system is omitted."""
    try:
        return float(np.clip(14245.7 / (np.log(max(float(K_vals[3]), 1e-30)) + 12.29), 250.0, 900.0))
    except Exception:
        return 298.15


def calculate_sulfuric_equilibrium(
    K_vals,
    n_H2SO4_init,
    n_H2O_init,
    gamma_array=None,
    T_system=None,
    use_activity=True,
    backend='auto',
):
    """
    Calculates the self-consistent equilibrium mole fractions of all 8 species
    in the H2SO4-H2O-SO3 liquid phase:
        ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']

    Iterates chemical mass-action laws (R1-R5) with eNRTL + symmetric PDH
    activity coefficients (Que, Song & Chen, 2011) unless `gamma_array` is explicitly
    provided or `use_activity=False`.
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.calculate_sulfuric_equilibrium(
            np.asarray(K_vals, dtype=float),
            float(n_H2SO4_init),
            float(n_H2O_init),
            gamma_array=None if gamma_array is None else np.asarray(gamma_array, dtype=float),
            T_system=None if T_system is None else float(T_system),
            use_activity=bool(use_activity),
        )

    species_names = ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']

    n_tot_in = float(n_H2SO4_init + n_H2O_init)
    if n_tot_in <= 1e-30:
        return {k: (1.0 if k == 'H2O' else 0.0) for k in species_names}

    n_acid = float(n_H2SO4_init) / n_tot_in
    n_water = float(n_H2O_init) / n_tot_in

    if n_acid <= 1e-15:
        return {k: (1.0 if k == 'H2O' else 0.0) for k in species_names}

    target_S = n_acid
    target_H = (2.0 * n_acid) + (2.0 * n_water)

    if T_system is None:
        T_eval = _infer_temperature_from_h2so4_K(K_vals)
    else:
        T_eval = float(T_system)

    m_acid_g = n_acid * 98.079
    m_water_g = n_water * 18.01528
    wt_est = (m_acid_g / max(m_acid_g + m_water_g, 1e-30)) * 100.0

    if gamma_array is not None:
        log_g = np.log(np.maximum(np.asarray(gamma_array, dtype=float), 1e-30))
        couple_loop = False
    elif use_activity:
        from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
        from activity_parameters import params as _act_params
        if n_acid < 0.05:
            x_seed = np.array([1.0 - 3e-12, 0.0, 2e-13, 0.0, 1e-12, 1.8e-12, 0.0, 0.0])
            log_g = eNRTL_activity_coefficients(
                species_names, x_seed, T_eval, 101325.0, _act_params, wt_est, mid_range_A=0, model='H2SO4', backend='python'
            )['ln_gamma'].copy()
        else:
            log_g = np.zeros(8, dtype=float)
        couple_loop = True
    else:
        log_g = np.zeros(8, dtype=float)
        couple_loop = False

    lnK = np.log(np.maximum(np.asarray(K_vals, dtype=float), 1e-60))

    def _solve_for_log_g(lg_vec, init_guess):
        def residuals(log_n):
            log_n_clipped = np.clip(log_n, -220.0, 15.0)
            n = np.exp(log_n_clipped)
            n_total = np.sum(n)
            log_x = log_n_clipped - np.log(n_total)
            la = log_x + lg_vec

            eq1 = la[3] + la[2] - la[1] - la[0] - lnK[0]
            eq2 = la[4] + la[2] - la[3] - la[0] - lnK[1]
            eq3 = la[5] - la[2] - la[0] - lnK[2]
            eq4 = la[1] - la[6] - la[0] - lnK[3]
            eq5 = la[7] - la[6] - la[1] - lnK[4]

            calc_S = n[1] + n[3] + n[4] + n[6] + 2.0 * n[7]
            eq_S = (calc_S - target_S) / max(target_S, 1e-30)

            calc_H = 2.0 * n[0] + 2.0 * n[1] + 3.0 * n[2] + n[3] + 5.0 * n[5] + 2.0 * n[7]
            eq_H = (calc_H - target_H) / max(target_H, 1e-30)

            calc_charge = (n[2] + n[5]) - (n[3] + 2.0 * n[4])
            eq_C = calc_charge / max(target_S, 1e-30)
            return [eq1, eq2, eq3, eq4, eq5, eq_S, eq_H, eq_C]

        sol_lm = root(residuals, init_guess, method='lm')
        if not sol_lm.success or np.max(np.abs(residuals(sol_lm.x))) > 1e-5:
            sol_hyb = root(residuals, init_guess, method='hybr')
            if np.max(np.abs(residuals(sol_hyb.x))) < np.max(np.abs(residuals(sol_lm.x))):
                sol_lm = sol_hyb
        if np.max(np.abs(residuals(sol_lm.x))) > 1e-4:
            sol_fb = root(residuals, np.full(8, -5.0), method='lm')
            if np.max(np.abs(residuals(sol_fb.x))) < np.max(np.abs(residuals(sol_lm.x))):
                sol_lm = sol_fb
        return sol_lm.x

    n0_w = max(n_water - min(n_acid, n_water) * 0.95, 1e-6)
    n0_h3o = max(min(n_acid, n_water) * 0.8, 1e-15)
    n0_hso4 = n0_h3o * 0.8
    n0_so4 = max(n0_h3o * 0.1, 1e-18)
    n0_h5o2 = max(n0_h3o * 0.2, 1e-18)
    n0_h2so4 = max(n_acid - n0_h3o, 1e-25)
    n0_so3 = max(n0_h2so4 / max(float(K_vals[3]) * n0_w, 1e-30), 1e-40)
    n0_h2s2o7 = max(float(K_vals[4]) * n0_so3 * n0_h2so4, 1e-48)
    curr_guess = np.log(np.array([
        n0_w, n0_h2so4, n0_h3o, n0_hso4, n0_so4, n0_h5o2, n0_so3, n0_h2s2o7
    ]))

    max_outer = 65 if couple_loop else 1
    for _ in range(max_outer):
        curr_guess = _solve_for_log_g(log_g, curr_guess)
        n_curr = np.exp(np.clip(curr_guess, -220.0, 15.0))
        x_curr = n_curr / np.sum(n_curr)
        if not couple_loop:
            break
        lg_new = eNRTL_activity_coefficients(
            species_names, x_curr, T_eval, 101325.0, _act_params, wt_est, mid_range_A=0, model='H2SO4', backend='python'
        )['ln_gamma']
        if np.max(np.abs(lg_new - log_g)) < 1e-8:
            log_g = lg_new
            break
        log_g = 0.45 * log_g + 0.55 * lg_new

    n_final = np.exp(np.clip(curr_guess, -220.0, 15.0))
    x_final = n_final / np.sum(n_final)

    return {
        'H2O': float(x_final[0]),
        'H2SO4': float(x_final[1]),
        'H3O+': float(x_final[2]),
        'HSO4-': float(x_final[3]),
        'SO4--': float(x_final[4]),
        'H5O2+': float(x_final[5]),
        'SO3': float(x_final[6]),
        'H2S2O7': float(x_final[7]),
    }
    


#####################################################################################
### Alternative version with γ_H2O dependency retained
def acid_equilibrium_reduced(K_array, c_H2SO4_init, c_H2O_init,
                             x0_override=None, tol=1e-12, max_nfev=10000):
    """
    Solve equilibrium by reducing unknowns via algebraic relations.

    Inputs
    ------
    K_array : array-like of length 5
        [K1, K2, K3, K4, K5] (use consistent concentration units, e.g. mol/L)
    c_H2SO4_init : float
        Initial molar concentration of H2SO4 (mol/m3)  -- this supplies total S atoms
    c_H2O_init : float
        Initial molar concentration of H2O (mol/m3)
    Returns
    -------
    dict : species concentrations at equilibrium (mol/m3)
        keys: 'H2SO4','HSO4-','SO4--','H3O+','H5O2+','SO3','H2S2O7','H2O'
    """
    K1, K2, K3, K4, K5 = K_array
    
    # 1. Handle Trivial Case (Pure Water or negligible Acid)
    # This prevents solver instability when H2SO4 is effectively 0.
    if c_H2SO4_init < 1e-6:
        return {
            'H2SO4': 0.0,
            'HSO4-': 0.0,
            'SO4--': 0.0,
            'H3O+': 1.0e-7, # Trace / Neutral pH approximation
            'H5O2+': 0.0,
            'SO3': 0.0,
            'H2S2O7': 0.0,
            'H2O': c_H2O_init
        }

    # small floor to avoid div-by-zero
    # Lowered to 1e-60 to allow for strong dissociation of H2SO4
    tiny = 1e-60

    # Reasonable initial guesses (you can override via x0_override)
    H2SO4_0 = max(c_H2SO4_init * 0.1, 1e-20) # Assume mostly dissociated
    H3O_0   = max(min(c_H2SO4_init * 1.0 + 1e-20, 1e3), 1e-20)
    H2O_0   = max(c_H2O_init, 1e-20)

    if x0_override is not None:
        x0 = np.array(x0_override, dtype=float)
    else:
        x0 = np.array([H2SO4_0, H3O_0, H2O_0], dtype=float)

    # bounds: Relaxed lower bound to 1e-50 to allow H2SO4 to "disappear"
    lower = np.array([1e-50, 1e-50, 1e-50], dtype=float)
    upper = np.array([1e19, 1e19, 1e19], dtype=float)

    # def derived_species(H2SO4, H3O, H2O):
    #     # avoid division by zero by clamping denominators
    #     denom_H3O = max(H3O, tiny)
    #     denom_H2O = max(H2O, tiny)

    #     HSO4 = K1 * H2SO4 * denom_H2O / denom_H3O
    #     SO4  = K2 * HSO4 * denom_H2O / denom_H3O
    #     H5O2 = K3 * H3O * denom_H2O
    #     SO3  = H2SO4 / (K4 * denom_H2O) if K4 != 0 else 0.0
    #     H2S2O7 = K5 * SO3 * H2SO4 if (K5 != 0 and SO3>0) else 0.0

    #     return HSO4, SO4, H5O2, SO3, H2S2O7

    def derived_species(H2SO4, H3O, H2O, gamma_H2O=1.0):
        """
        gamma_H2O: water activity coefficient from eNRTL
        a_H2O = gamma_H2O * x_H2O
        """
        denom_H3O = max(H3O, tiny)
        denom_H2O = max(H2O, tiny)

        HSO4 = K1 * H2SO4 * denom_H2O / denom_H3O
        SO4  = K2 * HSO4 * denom_H2O / denom_H3O
        
        # Calculate water activity using eNRTL activity coefficient
        total_moles = H2SO4 + HSO4 + SO4 + H3O + H2O + 1e-30
        x_H2O = H2O / total_moles
        a_H2O = gamma_H2O * x_H2O  # True thermodynamic activity
        
        # Use activity for H5O2+ formation
        H5O2 = K3 * H3O * a_H2O
        
        SO3  = H2SO4 / (K4 * denom_H2O) if K4 != 0 else 0.0
        H2S2O7 = K5 * SO3 * H2SO4 if (K5 != 0 and SO3>0) else 0.0

        return HSO4, SO4, H5O2, SO3, H2S2O7

    # Residuals: (1) sulfur balance, (2) charge balance, (3) hydrogen atom balance
    def residuals(vars):
        H2SO4, H3O, H2O = vars
        HSO4, SO4, H5O2, SO3, H2S2O7 = derived_species(H2SO4, H3O, H2O)

        # 1) Sulfur atoms: initial S (from initial H2SO4 moles) must equal sum of S atoms
        # Each H2S2O7 contains 2 S atoms.
        r_S = (H2SO4 + HSO4 + SO4 + SO3 + 2.0 * H2S2O7) - c_H2SO4_init

        # 2) Charge balance: positive charges == negative charges
        r_charge = (H3O + H5O2) - (HSO4 + 2.0 * SO4)

        # 3) Hydrogen atom balance (exact counting of H atoms)
        H_init_atoms = 2.0 * c_H2SO4_init + 2.0 * c_H2O_init
        H_eq_atoms = (2.0 * H2SO4               # H2SO4 has 2 H
                      + 1.0 * HSO4               # HSO4 has 1 H
                      + 0.0 * SO4                # SO4 has 0 H
                      + 3.0 * H3O               # H3O+ has 3 H
                      + 5.0 * H5O2              # H5O2+ has 5 H
                      + 0.0 * SO3               # SO3 has 0 H
                      + 2.0 * H2S2O7            # H2S2O7 has 2 H
                      + 2.0 * H2O)              # free water
        r_H = H_eq_atoms - H_init_atoms

        # return vector of residuals
        return np.array([r_S, r_charge, r_H], dtype=float)

    # attempt solve
    sol = least_squares(residuals, x0, bounds=(lower, upper),
                        xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev)

    if not sol.success:
        # Try a fallback: log-space initial guess (more robust for widely varying scales)
        x0_log = np.log(np.maximum(x0, 1e-20))
        def residuals_log(logvars):
            vars = np.exp(logvars)
            return residuals(vars)
        sol2 = least_squares(residuals_log, np.log(np.maximum(x0,1e-20)),
                             xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev)
        if not sol2.success:
            # If failed, return x0 as "best effort" or raise error
            raise RuntimeError(f"Equilibrium solver failed: {sol.message}")
        H2SO4, H3O, H2O = np.exp(sol2.x)
    else:
        H2SO4, H3O, H2O = sol.x

    # compute dependent species one last time
    HSO4, SO4, H5O2, SO3, H2S2O7 = derived_species(H2SO4, H3O, H2O)

    species = {
        'H2SO4': H2SO4,
        'HSO4-': HSO4,
        'SO4--': SO4,
        'H3O+': H3O,
        'H5O2+': H5O2,
        'SO3': SO3,
        'H2S2O7': H2S2O7,
        'H2O': H2O
    }
    return species

########################################### HF reaction equilibrium function ##########################################
# Paper: Chemical Speciation, Thermodynamic Properties, and Salt Solubility in Aqueous Hydrogen Fluoride at Various 
# Temperatures Part I: Liquid Chemical composition and Thermodynamics Properties of the HF-H2O system. 
# https://doi.org/10.1016/j.jfluchem.2021.109918

import numpy as np
from scipy.optimize import root

# def calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init, T_system=None, max_iter=1, tol=1e-7):
#     """
#     Solves HF speciation. 
#     Note: To fully fix Bug 4, max_iter should be > 1 and you'd pass the eNRTL function in.
#     For now, this fixed version resolves your NameError and Circular Import.
#     """
#     K1, K2, K3 = K_vals
    
#     # 1. Define initial_guess LOCALLY to avoid NameError and Circular Imports
#     initial_guess = np.log(np.array([
#         m_HF_init * 0.9,   # HF
#         m_HF_init * 0.05,  # H+
#         m_HF_init * 0.05,  # F-
#         m_HF_init * 0.001, # HF2-
#         m_HF_init * 0.0001 # H2F3-
#     ]) + 1e-15)

#     # placeholder for gamma ratios (Bug 4)
#     # If it's the first run or max_iter=1, we assume ideal (gamma=1)
#     gr1, gr2, gr3 = 1.0, 1.0, 1.0

#     def residuals(log_m):
#         m = np.exp(log_m)
#         m_HF, m_H, m_F, m_HF2, m_H2F3 = m
        
#         # Law of Mass Action with gamma ratios
#         eq1 = np.log(m_H) + np.log(m_F) - np.log(m_HF) - np.log(K1) + np.log(gr1)
#         eq2 = np.log(m_HF) + np.log(m_F) - np.log(m_HF2) - np.log(K2) + np.log(gr2)
#         eq3 = np.log(m_HF) + np.log(m_HF2) - np.log(m_H2F3) - np.log(K3) + np.log(gr3)
        
#         # Mass Balance (Fluorine)
#         eq4 = (m_HF + m_F + 2*m_HF2 + 3*m_H2F3) - m_HF_init
#         # Charge Balance
#         eq5 = m_H - (m_F + m_HF2 + m_H2F3)
        
#         return [eq1, eq2, eq3, eq4, eq5]

#     sol = root(residuals, initial_guess, method='lm')
    
#     if sol.success:
#         m_final = np.exp(sol.x)
#         return {
#             'H2O': m_H2O_init,
#             'HF': m_final[0], 
#             'H+': m_final[1], 
#             'F-': m_final[2], 
#             'HF2-': m_final[3], 
#             'H2F3-': m_final[4]
#         }
#     else:
#         # Fallback to a simpler solver if LM fails
#         sol = root(residuals, initial_guess, method='hybr')
#         if sol.success:
#             m_final = np.exp(sol.x)
#             return {'H2O': m_H2O_init, 'HF': m_final[0], 'H+': m_final[1], 
#                     'F-': m_final[2], 'HF2-': m_final[3], 'H2F3-': m_final[4]}
#         raise ValueError("HF Speciation solver failed to converge.")

import numpy as np
from scipy.optimize import least_squares


def _eval_elmaazouzi_molal_gammas(m_vec, T):
    """
    Evaluates the molality-scale activity coefficients [gamma_H2O_x, gamma_HF, gamma_H+, gamma_F-, gamma_HF2-, gamma_H2F3-]
    following the Appendix (Eqs. A1-A6) and Table 2 of Elmaazouzi et al. (2021).
    """
    from activity_eNRTL import calculate_activity_coefficients_eNRTL
    from constants import species_HF
    from activity_parameters import tau_params_HF, master_types, master_charges

    Ms = 18.01528
    m_H2O = 1000.0 / Ms
    n = np.array([m_H2O, m_vec[0], m_vec[1], m_vec[2], m_vec[3], m_vec[4]], dtype=float)
    x = n / np.sum(n)
    xa_sum = max(x[3] + x[4] + x[5], 1e-30)
    ya1 = x[3] / xa_sum
    ya2 = (x[4] + x[5]) / xa_sum

    tau_loc = dict(tau_params_HF)
    tau_loc[('H2O', 'H+')] = tuple(
        ya1 * np.array(tau_params_HF[('H2O', 'F-')]) + ya2 * np.array(tau_params_HF[('H2O', 'HF2-')])
    )
    tau_loc[('H+', 'H2O')] = tuple(
        ya1 * np.array(tau_params_HF[('F-', 'H2O')]) + ya2 * np.array(tau_params_HF[('HF2-', 'H2O')])
    )

    types_list = [master_types[s] for s in species_HF]
    charges_list = [master_charges[s] for s in species_HF]

    ln_g_raw = calculate_activity_coefficients_eNRTL(x, T, species_HF, types_list, charges_list, tau_loc, {})
    x_inf = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ln_g_inf = calculate_activity_coefficients_eNRTL(x_inf, T, species_HF, types_list, charges_list, tau_loc, {})
    ln_g_sr = ln_g_raw - ln_g_inf
    ln_g_sr[0] = ln_g_raw[0]

    u = (T - 273.15) / 273.15
    A_phi = (
        -61.44534 * np.exp(u)
        + 2.864468 * (np.exp(u) ** 2)
        + 183.5379 * np.log(T / 273.15)
        - 0.6820223 * (T - 273.15)
        + 0.0007875695 * (T**2 - 273.15**2)
        + 58.95788 * (273.15 / T)
    )
    rho = 14.9
    z = np.array([0.0, 0.0, 1.0, -1.0, -1.0, -1.0])
    scale_pdh = np.sqrt(1000.0 / Ms)
    Ix = 0.5 * np.sum(x * (z**2))
    sIx = np.sqrt(max(Ix, 1e-30))
    ln_f_pdh = np.zeros(6)
    for i in range(6):
        if z[i] == 0:
            ln_f_pdh[i] = scale_pdh * (2.0 * A_phi * (Ix**1.5) / (1.0 + rho * sIx))
        else:
            ln_f_pdh[i] = -scale_pdh * A_phi * (
                ((z[i]**2) * sIx - 2.0 * (Ix**1.5)) / (1.0 + rho * sIx)
                + (2.0 * (z[i]**2) / rho) * np.log(1.0 + rho * sIx)
            )

    ln_f_star = ln_g_sr + ln_f_pdh
    ln_gamma_m = ln_f_star - np.log(1.0 + (Ms / 1000.0) * np.sum(m_vec))
    ln_gamma_m[0] = ln_f_star[0]
    return np.exp(np.clip(ln_gamma_m, -50.0, 50.0))


def _infer_temperature_from_hf_K1(K1):
    """Infers temperature T [K] from K1(T) when T_system is not explicitly passed."""
    from scipy.optimize import brentq
    try:
        return brentq(lambda T: calculate_hf_rxn_equi(T)[0] - K1, 240.0, 520.0)
    except Exception:
        return 298.15


###############################################################################
def calculate_hf_equilibrium(
    K_vals, m_HF_init, m_H2O_init, gamma_array=None, T_system=None, coupled_activity=True, backend='auto'
):
    """
    Solves HF-H2O chemical speciation equilibrium (Elmaazouzi et al., 2021).
    Automatically converts arbitrary input mole ratios (m_HF_init, m_H2O_init)
    to the molality basis (mol per kg of H2O, where m_H2O_ref = 1000 / 18.01528 = 55.5084)
    required by K1, K2, K3, couples with the Elmaazouzi eNRTL+PDH molality activity
    coefficients, and scales output back to the input basis.

    Reactions:
      (R1) HF <=> H+ + F-           : K1 = (a_H+ * a_F-) / a_HF
      (R2) HF + F- <=> HF2-         : K2 = a_HF2- / (a_HF * a_F-)
      (R3) HF + HF2- <=> H2F3-      : K3 = a_H2F3- / (a_HF * a_HF2-)
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.calculate_hf_equilibrium(
            np.asarray(K_vals, dtype=float),
            float(m_HF_init),
            float(m_H2O_init),
            gamma_array=None if gamma_array is None else np.asarray(gamma_array, dtype=float),
            T_system=None if T_system is None else float(T_system),
            coupled_activity=bool(coupled_activity),
        )

    K1, K2, K3 = K_vals
    m_H2O_ref = 1000.0 / 18.01528  # 55.5084 mol H2O per kg solvent

    # Handle pure water or pure HF boundary cases
    if m_HF_init <= 1e-15:
        return {
            'H2O': max(float(m_H2O_init), 1.0),
            'HF': 0.0,
            'H+': 0.0,
            'F-': 0.0,
            'HF2-': 0.0,
            'H2F3-': 0.0
        }
    if m_H2O_init <= 1e-15:
        return {
            'H2O': 0.0,
            'HF': max(float(m_HF_init), 1.0),
            'H+': 0.0,
            'F-': 0.0,
            'HF2-': 0.0,
            'H2F3-': 0.0
        }

    if T_system is None:
        T_system = _infer_temperature_from_hf_K1(K1)

    # Apparent water mole fraction x_w_app for anhydrous HF de-ionization suppression (Miki et al., 1990)
    x_w_app = float(m_H2O_init) / float(m_HF_init + m_H2O_init)
    scale_to_molal = m_H2O_ref / float(m_H2O_init)
    m_HF_molal_raw = float(m_HF_init) * scale_to_molal

    # Cap effective molality used inside the aqueous eNRTL activity routine at 35 mol/kg to avoid
    # molality-scale singularity as x_w_app -> 0, while attenuating K1 by water solvation availability (x_w_app^2)
    # when x_w_app < 0.5 (above ~52 wt% HF, approaching anhydrous HF where x_F- ~ 3e-8).
    m_HF_molal = min(m_HF_molal_raw, 100.0)
    if x_w_app < 0.65:
        solvation_factor = (x_w_app / 0.65) ** 3
        K1_eff = K1 * max(solvation_factor, 1e-12)
    else:
        K1_eff = K1

    def get_gamma_ratios(m_vec):
        if gamma_array is not None:
            g = np.maximum(np.asarray(gamma_array, dtype=float), 1e-30)
            gr1 = (g[2] * g[3]) / g[1]
            gr2 = g[4] / (g[1] * g[3])
            gr3 = g[5] / (g[1] * g[4])
            return gr1, gr2, gr3
        elif coupled_activity:
            # Evaluate Elmaazouzi eNRTL+PDH molal activity coefficients (capped at m <= 25 for stability)
            m_tot_curr = np.sum(m_vec)
            if m_tot_curr > 25.0:
                m_eval = m_vec * (25.0 / m_tot_curr)
            else:
                m_eval = m_vec
            g = _eval_elmaazouzi_molal_gammas(m_eval, T_system)
            gr1 = (g[2] * g[3]) / g[1]
            gr2 = g[4] / (g[1] * g[3])
            gr3 = g[5] / (g[1] * g[4])
            return gr1, gr2, gr3
        else:
            return 1.0, 1.0, 1.0

    def residuals(log_m):
        log_m_clipped = np.clip(log_m, -80.0, 25.0)
        m = np.exp(log_m_clipped)
        m_HF, m_H, m_F, m_HF2, m_H2F3 = m
        gr1, gr2, gr3 = get_gamma_ratios(m)

        # (R1) HF <=> H+ + F-       : (m_H * m_F / m_HF) * (g_H * g_F / g_HF) = K1
        eq1 = log_m_clipped[1] + log_m_clipped[2] - log_m_clipped[0] + np.log(gr1) - np.log(K1_eff)
        # (R2) HF + F- <=> HF2-     : (m_HF2 / (m_HF * m_F)) * (g_HF2 / (g_HF * g_F)) = K2
        eq2 = log_m_clipped[3] - log_m_clipped[0] - log_m_clipped[2] + np.log(gr2) - np.log(K2)
        # (R3) HF + HF2- <=> H2F3-  : (m_H2F3 / (m_HF * m_HF2)) * (g_H2F3 / (g_HF * g_HF2)) = K3
        eq3 = log_m_clipped[4] - log_m_clipped[0] - log_m_clipped[3] + np.log(gr3) - np.log(K3)

        eq4 = ((m_HF + m_F + 2.0 * m_HF2 + 3.0 * m_H2F3) - m_HF_molal_raw) / max(m_HF_molal_raw, 1e-12)
        eq5 = (m_H - (m_F + m_HF2 + m_H2F3)) / max(m_HF_molal_raw, 1e-12)
        return [eq1, eq2, eq3, eq4, eq5]

    initial_guess = np.log(np.array([
        m_HF_molal_raw * 0.80,
        m_HF_molal_raw * 0.08,
        m_HF_molal_raw * 0.015,
        m_HF_molal_raw * 0.045,
        m_HF_molal_raw * 0.020
    ]) + 1e-15)

    sol = root(residuals, initial_guess, method='hybr')
    if not sol.success or np.max(np.abs(residuals(sol.x))) > 1e-5:
        sol_lm = root(residuals, initial_guess, method='lm')
        if np.max(np.abs(residuals(sol_lm.x))) < np.max(np.abs(residuals(sol.x))):
            sol = sol_lm

    if sol.success or np.max(np.abs(residuals(sol.x))) < 1e-3:
        m_final = np.exp(np.clip(sol.x, -80.0, 25.0)) / scale_to_molal
        return {
            'H2O': float(m_H2O_init),
            'HF':   m_final[0],
            'H+':   m_final[1],
            'F-':   m_final[2],
            'HF2-': m_final[3],
            'H2F3-':m_final[4]
        }
    else:
        raise ValueError("HF speciation solver failed to converge.")


########################################### H2O2 reaction equilibrium functions #######################################
# References:
# 1. M. G. Evans & N. Uri, Trans. Faraday Soc. 45 (1949) 224-230 (pKa = 11.75 at 20 C, 11.65 at 25 C, dH = +8.2 kcal/mol).
# 2. J. Inczedy & L. Erdey, Periodica Polytechnica Chem. Eng. 6(4) (1962) 195-202, Table 1 (0-100 wt% H2O2 speciation).
# 3. J. J. Kosinski, P. Wang, R. D. Springer & A. Anderko, Fluid Phase Equilibria 256 (2007) 34-41.

def calculate_h2o2_rxn_equi(T):
    """
    Calculates temperature-dependent equilibrium constants [K1, Kw_sym, Kp_sym, Ka_molal]
    for the H2O2-H2O weak-acid and autoprotolysis system at temperature T [K]:
      (R1) H2O2 + H2O <=> H3O+ + HO2-   : K1 = (x_H3O+ * x_HO2-) / (x_H2O * x_H2O2)
      (R2) 2 H2O      <=> H3O+ + OH-    : Kw_sym = (x_H3O+ * x_OH-) / (x_H2O)^2
      (R3) 2 H2O2     <=> H3O2+ + HO2-  : Kp_sym = (x_H3O2+ * x_HO2-) / (x_H2O2)^2
    Also returns Ka_molal (mol/kg H2O) from Evans & Uri (1949): pKa(20 C) = 11.75, pKa(25 C) = 11.65.
    """
    R_gas = 8.314462618
    T0_20 = 293.15
    T0_25 = 298.15

    # (R1) Perhydroxyl dissociation: dH1 = +8.2 kcal/mol = 34308.8 J/mol (Evans & Uri 1949)
    # Inczedy & Erdey (1962): K1(20 C) = [H3O+][HO2-]/([H2O][H2O2]) = 2.90e-14
    dH1 = 34308.8
    K1 = 2.90e-14 * np.exp(-(dH1 / R_gas) * ((1.0 / T) - (1.0 / T0_20)))

    # Thermodynamic molal dissociation constant Ka (mol/kg H2O) from Evans & Uri (1949)
    Ka_molal = (10.0 ** (-11.75)) * np.exp(-(dH1 / R_gas) * ((1.0 / T) - (1.0 / T0_20)))

    # (R2) Water autoprotolysis: Kw(25 C) = 1.0e-14 (mol/kg)^2, dHw = 55815.0 J/mol
    dHw = 55815.0
    Kw_molal = 1.0e-14 * np.exp(-(dHw / R_gas) * ((1.0 / T) - (1.0 / T0_25)))
    Kw_sym = Kw_molal / (55.5084 ** 2)

    # (R3) Concentrated H2O2 autoprotolysis: 2 H2O2 <=> H3O2+ + HO2-
    # Inczedy & Erdey (1962): K2 = [H3O2+][HO2-] = 3.0e-17 M^2 in pure H2O2 ([H2O2] = 42.35 M at 20 C)
    # Proton transfer H3O2+ + H2O -> H3O+ + H2O2 has dH_trans = -4.2 kcal/mol (Evans & Uri 1949)
    # so dHp = dH1 - dH_trans = 8.2 + 4.2 = 12.4 kcal/mol = 51881.6 J/mol
    dHp = 51881.6
    Kp_sym = (3.0e-17 / (42.35 ** 2)) * np.exp(-(dHp / R_gas) * ((1.0 / T) - (1.0 / T0_20)))

    return [float(K1), float(Kw_sym), float(Kp_sym), float(Ka_molal)]


def calculate_h2o2_equilibrium(
    K_vals, n_H2O2_init, n_H2O_init, T_system=298.15, return_molarity=False, backend='auto'
):
    """
    Calculates the equilibrium species amounts (or molarities [mol/L] if return_molarity=True)
    for the 6-species H2O2-H2O system:
        ['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+']
    Couples:
      (R1) H2O2 + H2O <=> H3O+ + HO2-   (K1)
      (R2) 2 H2O      <=> H3O+ + OH-    (Kw_sym)
      (R3) 2 H2O2     <=> H3O2+ + HO2-  (Kp_sym)
    with exact electroneutrality:
      [H3O+] + [H3O2+] = [HO2-] + [OH-]
    Reproduces Inczedy & Erdey (1962) Table 1 across 0-100 wt% H2O2.
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.calculate_h2o2_equilibrium(
            np.asarray(K_vals, dtype=float),
            float(n_H2O2_init),
            float(n_H2O_init),
            T_system=float(T_system),
            return_molarity=bool(return_molarity),
        )

    from properties import calculate_h2o2_density

    K1, Kw_sym, Kp_sym = K_vals[0], K_vals[1], K_vals[2]
    n_tot_in = float(n_H2O2_init + n_H2O_init)
    if n_tot_in <= 1e-30:
        out = {'H2O': 1.0, 'H2O2': 0.0, 'H3O+': 0.0, 'HO2-': 0.0, 'OH-': 0.0, 'H3O2+': 0.0}
        return (out, out) if return_molarity else out

    x_p0 = float(np.clip(n_H2O2_init / n_tot_in, 0.0, 1.0))
    x_w0 = 1.0 - x_p0

    # Pure water limit (x_H2O2 -> 0)
    if x_p0 <= 1e-18:
        x_h3o = np.sqrt(Kw_sym) * x_w0
        x_oh = x_h3o
        x_w = max(x_w0 - 2.0 * x_h3o, 0.0)
        x_vec = np.array([x_w, 0.0, x_h3o, 0.0, x_oh, 0.0])
    # Pure H2O2 limit (x_H2O -> 0)
    elif x_w0 <= 1e-18:
        x_h3o2 = np.sqrt(Kp_sym) * x_p0
        x_ho2 = x_h3o2
        x_p = max(x_p0 - 2.0 * x_h3o2, 0.0)
        x_vec = np.array([0.0, x_p, 0.0, x_ho2, 0.0, x_h3o2])
    else:
        # Proton partitioning between H2O and H2O2 (Evans & Uri 1949 p. 225: K_trans ~ 600-1000;
        # Inczedy & Erdey 1962 Table 1: [H3O+]/[H3O2+] = 600 at equimolar H2O-H2O2, 65 wt% H2O2)
        K_trans = 600.0 * np.exp((17572.8 / 8.314462618) * ((1.0 / T_system) - (1.0 / 293.15)))
        ratio_h3o2_h3o = (1.0 / K_trans) * (x_p0 / max(x_w0, 1e-30))
        # Smooth anhydrous de-ionization transition as x_w0 -> 0 (matching [H3O2+]=[HO2-]=5.5e-9 M at 100 wt%)
        K1_eff = K1 * (x_w0 / (x_w0 + 0.008 * (x_p0 ** 3)))
        num = K1_eff * x_w0 * x_p0 + Kw_sym * (x_w0 ** 2) + Kp_sym * (x_p0 ** 2) * ratio_h3o2_h3o
        den = 1.0 + ratio_h3o2_h3o
        x_h3o = float(np.sqrt(max(num / den, 1e-60)))
        x_h3o2 = x_h3o * ratio_h3o2_h3o
        x_ho2 = (K1_eff * x_w0 * x_p0 + Kp_sym * (x_p0 ** 2) * ratio_h3o2_h3o) / max(x_h3o, 1e-30)
        x_oh = (Kw_sym * (x_w0 ** 2)) / max(x_h3o, 1e-30)
        x_w = max(x_w0 - x_h3o - x_oh, 0.0)
        x_p = max(x_p0 - x_ho2 - x_h3o2, 0.0)
        x_vec = np.array([x_w, x_p, x_h3o, x_ho2, x_oh, x_h3o2], dtype=float)
        x_vec /= np.sum(x_vec)

    spec_out = {
        'H2O':   float(x_vec[0] * n_tot_in),
        'H2O2':  float(x_vec[1] * n_tot_in),
        'H3O+':  float(x_vec[2] * n_tot_in),
        'HO2-':  float(x_vec[3] * n_tot_in),
        'OH-':   float(x_vec[4] * n_tot_in),
        'H3O2+': float(x_vec[5] * n_tot_in),
    }

    if not return_molarity:
        return spec_out

    MW_w = 18.01528
    MW_p = 34.0147
    wt_pct = (x_p0 * MW_p / (x_p0 * MW_p + x_w0 * MW_w)) * 100.0
    rho_g_L = calculate_h2o2_density(wt_pct, T_system)  # kg/m^3 == g/L
    avg_MW = x_w0 * MW_w + x_p0 * MW_p
    c_tot_M = rho_g_L / avg_MW  # total mol/L
    molarity_out = {k: float(x_vec[i] * c_tot_M) for i, k in enumerate(['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+'])}
    return spec_out, molarity_out


########################################### Caro's Acid / SPM 12-Species Equilibrium ###################################
# References:
# 1. A. N. Ermakov, I. K. Larin, Yu. N. Kozlov & A. P. Purmal', Russ. J. Phys. Chem. A 80(12) (2006) 1895-1901:
#    K_1(298.15 K) = 8.0e-4 (H3O+ + H2O2 <=> H3O2+ + H2O); K_2(298.15 K) = 1.2e-2 (HSO4- + H2O2 <=> HSO5- + H2O).
# 2. T. G. Monger & O. Redlich, J. Phys. Chem. 60(6) (1956) 797-799 (Raman & titration yields at 25-75 C).
# 3. W. V. Steele & E. H. Appelman, J. Chem. Thermodyn. 14 (1982) 337-344; P. A. G. O'Hare et al. (1985) (dH_f0(HSO5-)).
# 4. D. L. Ball & J. O. Edwards, J. Am. Chem. Soc. 78 (1956) 1125-1129 (pKa2(HSO5-) = 9.40 at 25 C).
# 5. H. Que, Y. Song & C.-C. Chen, J. Chem. Eng. Data 56 (2011) 963-977, Table 10 (R1-R5 H2SO4-H2O-SO3 constants).


def calculate_caro_rxn_equi(T):
    """
    Calculates the 8 symmetric mole-fraction equilibrium constants K_caro[0..7] at temperature T [K]
    for the 12-species Caro's acid / SPM reactive electrolyte system:
        species_CARO = ['H2O', 'H2SO4', 'H2O2', 'H2SO5', 'H3O+', 'HSO4-',
                        'SO4--', 'H5O2+', 'SO3', 'H2S2O7', 'H3O2+', 'HSO5-']

      (R1) H2SO4 + H2O  <=> H3O+ + HSO4-     (K_S1, Que et al. 2011 Table 10)
      (R2) HSO4- + H2O  <=> H3O+ + SO4--     (K_S2, Que et al. 2011 Table 10)
      (R3) H3O+  + H2O  <=> H5O2+            (K_S3, Que et al. 2011 Table 10)
      (R4) SO3   + H2O  <=> H2SO4            (K_S4, Que et al. 2011 Table 10)
      (R5) SO3   + H2SO4<=> H2S2O7           (K_S5, Que et al. 2011 Table 10)
      (R6) H3O+  + H2O2 <=> H3O2+ + H2O      (K_P1_sym = K_1^Erm(T) / gamma_P^{inf,sym}(T))
      (R7) H2SO5 + H2O  <=> H3O+ + HSO5-     (K_C1_sym = 3.5 * K_S1(T), strong monoprotic peracid)
      (R8) HSO4- + H2O2 <=> HSO5- + H2O      (K_C2_sym = K_2^Erm(T) / gamma_P^{inf,sym}(T))
    Also returns Ka2_molal(T) for HSO5- <=> H+ + SO5-- (pKa2 = 9.40 at 298.15 K, Ball & Edwards 1956).
    """
    from constants import A as _A_QUE, B as _B_QUE

    R_gas = 8.314462618
    T_eval = float(np.clip(T, 250.0, 750.0))
    K_que = rxn_equi(_A_QUE, _B_QUE, T_eval)

    # Pure-water infinite-dilution symmetric activity coefficient of H2O2 in the CARO eNRTL basis:
    # tau('H2O','H2O2') = 0.145 - 149.1/T, tau('H2O2','H2O') = 0.349 - 350.0/T, alpha = 0.30, plus
    # Scatchard/Manatt (2004) bridge at x_S -> 0 gives exact gamma_P^{inf,sym}(T) = exp((B0-B1+B2-B3)/(R_cal*T)):
    R_cal = 1.9872042586
    RT_cal = R_cal * T_eval
    ln_gamma_P_inf_sym = (
        (-1015.4 + 0.9637 * T_eval) - 81.6 + 14.6 - (55.85 - 0.200 * T_eval)
    ) / RT_cal
    gamma_P_inf_sym = float(np.exp(ln_gamma_P_inf_sym))

    # (R6) Peroxonium ion formation: K_1(298.15 K) = 8.0e-4 (Ermakov et al. 2006 Eq. I),
    # dH_10 = +17.57 kJ/mol (+4.2 kcal/mol, Evans & Uri 1949)
    K1_erm = 8.0e-4 * np.exp((-17572.8 / R_gas) * ((1.0 / T_eval) - (1.0 / 298.15)))
    K_P1_sym = float(K1_erm / max(gamma_P_inf_sym, 1e-30))

    # (R7) First dissociation of Caro's acid: H2SO5 + H2O <=> H3O+ + HSO5-
    # H2SO5 is a strong acid slightly stronger than H2SO4's first proton, so HSO5- dominates below 85 wt%
    # while undissociated molecular H2SO5 grows above 85 wt% H2SO4 (Dalleska et al. 2000; Kyrki 1963):
    K_C1_sym = float(3.5 * K_que[0])

    # (R8) Caro's acid / peroxymonosulfate formation: HSO4-(aq) + H2O2(aq) <=> HSO5-(aq) + H2O(l)
    # Ermakov et al. (2006) Eq. II: K_2(298.15 K) = 1.2e-2;
    # Hess's law from Steele & Appelman (1982) + Wagman et al. (1982):
    #   dH_r0 = dfH0(HSO5-, -798.40) + dfH0(H2O, -285.83) - dfH0(HSO4-, -887.34) - dfH0(H2O2(aq), -191.17)
    #         = -5.72 kJ/mol (consistent with Ermakov 2006 p. 1899 <5% shift from 291-298 K and Monger & Redlich 1956!)
    dH2_J_mol = -5720.0
    K2_erm = 1.2e-2 * np.exp((-dH2_J_mol / R_gas) * ((1.0 / T_eval) - (1.0 / 298.15)))
    K_C2_sym = float(K2_erm / max(gamma_P_inf_sym, 1e-30))

    # Second dissociation HSO5- <=> H+ + SO5-- (Ball & Edwards 1956: pKa2 = 9.40 at 298.15 K)
    Ka2_molal = float((10.0 ** (-9.40)) * np.exp((-18000.0 / R_gas) * ((1.0 / T_eval) - (1.0 / 298.15))))

    return {
        'K_array': np.array([
            K_que[0], K_que[1], K_que[2], K_que[3], K_que[4],
            K_P1_sym, K_C1_sym, K_C2_sym,
        ], dtype=float),
        'K1_ermakov': float(K1_erm),
        'K2_ermakov': float(K2_erm),
        'gamma_H2O2_inf_sym': gamma_P_inf_sym,
        'Ka2_molal': Ka2_molal,
        'dH_caro_rxn_J_mol': dH2_J_mol,
    }


def calculate_caro_equilibrium(
    n_H2SO4_init,
    n_H2O2_init,
    n_H2O_init,
    n_H2SO5_init=0.0,
    T_system=298.15,
    equilibrate_caro=True,
    use_activity=True,
    return_details=False,
    backend='auto',
):
    """
    Calculates self-consistent equilibrium speciation of the 12-species Caro's acid / SPM
    liquid phase:
        ['H2O', 'H2SO4', 'H2O2', 'H2SO5', 'H3O+', 'HSO4-',
         'SO4--', 'H5O2+', 'SO3', 'H2S2O7', 'H3O2+', 'HSO5-']

    Supports TWO exact thermodynamic modes:
      1. `equilibrate_caro=True` (Full Thermodynamic & Reaction Equilibrium):
         Solves all 8 chemical mass-action laws (R1-R8) coupled with the 4 exact independent
         elemental/charge conservation laws (Total Sulfur S, Total Hydrogen H, Non-Redundant
         Active Peroxo-Oxygen O_act = O - 4*S - 0.5*H, and Electroneutrality).
      2. `equilibrate_caro=False` (Sub-Microsecond Proton/Hydration Equilibrium for Kinetic ODEs):
         Fixes total non-peroxo sulfate (`n_H2SO4_init`), total free/protonated peroxide
         (`n_H2O2_init`), and total Caro family (`n_H2SO5_init`), solving the 7 fast proton &
         hydration equilibria (R1-R7) + 5 exact family/H/charge conservation equations.
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.calculate_caro_equilibrium(
            float(n_H2SO4_init),
            float(n_H2O2_init),
            float(n_H2O_init),
            n_H2SO5_init=float(n_H2SO5_init),
            T_system=float(T_system),
            equilibrate_caro=bool(equilibrate_caro),
            use_activity=bool(use_activity),
            return_details=bool(return_details),
        )

    from constants import species_CARO
    from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
    from activity_parameters import params as _act_params
    from properties import calculate_caro_density

    n_s_in = max(float(n_H2SO4_init), 0.0)
    n_p_in = max(float(n_H2O2_init), 0.0)
    n_w_in = max(float(n_H2O_init), 0.0)
    n_c_in = max(float(n_H2SO5_init), 0.0)

    n_tot_in = n_s_in + n_p_in + n_w_in + n_c_in
    if n_tot_in <= 1e-30:
        zero_dict = {k: (1.0 if k == 'H2O' else 0.0) for k in species_CARO}
        return (zero_dict, {'molarity': zero_dict, 'zeta_caro': 0.0}) if return_details else zero_dict

    # Normalize extensive feed moles to O(1) total input moles for numerical conditioning
    ns0 = n_s_in / n_tot_in
    np0 = n_p_in / n_tot_in
    nw0 = n_w_in / n_tot_in
    nc0 = n_c_in / n_tot_in

    T_eval = float(np.clip(T_system, 250.0, 750.0))
    k_info = calculate_caro_rxn_equi(T_eval)
    K_arr = k_info['K_array']
    lnK = np.log(np.maximum(K_arr, 1e-80))

    # Exact elemental / family invariants:
    S_tot = ns0 + nc0
    O_peroxo_tot = np0 + nc0  # Exact linear combination O_tot - 4*S_tot - 0.5*H_tot (avoids cancellation!)
    H_tot = 2.0 * nw0 + 2.0 * ns0 + 2.0 * np0 + 2.0 * nc0

    # Pure binary H2O2-H2O limit when S_tot == 0
    if S_tot <= 1e-18:
        K_p_bin = calculate_h2o2_rxn_equi(T_eval)
        sp_p = calculate_h2o2_equilibrium(K_p_bin, np0, nw0, T_system=T_eval, backend='python')
        s_p_sum = max(sum(sp_p.values()), 1e-30)
        x_final = np.zeros(12, dtype=float)
        x_final[0] = sp_p['H2O'] / s_p_sum
        x_final[2] = sp_p['H2O2'] / s_p_sum
        x_final[4] = sp_p['H3O+'] / s_p_sum
        x_final[10] = sp_p['H3O2+'] / s_p_sum
        x_final /= max(np.sum(x_final), 1e-30)
        spec_dict = {species_CARO[i]: float(x_final[i]) for i in range(12)}
        if not return_details:
            return spec_dict
        wt_p_only = (np0 * 34.0147 / max(np0 * 34.0147 + nw0 * 18.01528, 1e-30)) * 100.0
        act_d = eNRTL_activity_coefficients(
            species_CARO, x_final, T_eval, 101325.0, _act_params, wt_p_only, model='CARO', backend='python'
        )
        c_tot_M = act_d['c_tot_M']
        mol_dict = {species_CARO[i]: float(x_final[i] * c_tot_M) for i in range(12)}
        return spec_dict, {
            'molarity': mol_dict,
            'activity': act_d,
            'zeta_caro': 0.0,
            'SO5--_M': 0.0,
            'K_info': k_info,
            'n_equil_per_input_mol': 1.0,
        }

    # Pure binary H2SO4-H2O limit when O_peroxo_tot == 0
    if O_peroxo_tot <= 1e-22:
        sp_s = calculate_sulfuric_equilibrium(
            K_arr[:5], ns0, nw0, T_system=T_eval, use_activity=use_activity, backend='python'
        )
        x_final = np.array([
            sp_s['H2O'], sp_s['H2SO4'], 0.0, 0.0,
            sp_s['H3O+'], sp_s['HSO4-'], sp_s['SO4--'], sp_s['H5O2+'],
            sp_s['SO3'], sp_s['H2S2O7'], 0.0, 0.0,
        ], dtype=float)
        x_final /= max(np.sum(x_final), 1e-30)
        spec_dict = {species_CARO[i]: float(x_final[i]) for i in range(12)}
        if not return_details:
            return spec_dict
        wt_s_only = (ns0 * 98.079 / max(ns0 * 98.079 + nw0 * 18.01528, 1e-30)) * 100.0
        act_d = eNRTL_activity_coefficients(
            species_CARO, x_final, T_eval, 101325.0, _act_params, wt_s_only, model='CARO', backend='python'
        )
        s_per_x = max(x_final[1] + x_final[5] + x_final[6] + x_final[8] + 2.0 * x_final[9], 1e-30)
        n_eq_per_in = S_tot / s_per_x
        c_tot_M = act_d['c_tot_M']
        mol_dict = {species_CARO[i]: float(x_final[i] * c_tot_M) for i in range(12)}
        return spec_dict, {
            'molarity': mol_dict,
            'activity': act_d,
            'zeta_caro': 0.0,
            'SO5--_M': 0.0,
            'K_info': k_info,
            'n_equil_per_input_mol': float(n_eq_per_in),
        }

    # Build a physically accurate initial guess from H2SO4-H2O backbone + Ermakov partitioning
    n_w_backbone = max(nw0 + np0, 1e-8)
    sp_base = calculate_sulfuric_equilibrium(
        K_arr[:5], S_tot, n_w_backbone, T_system=T_eval, use_activity=use_activity, backend='python'
    )
    s_per_x_b = max(sp_base['H2SO4'] + sp_base['HSO4-'] + sp_base['SO4--'] + sp_base['SO3'] + 2.0 * sp_base['H2S2O7'], 1e-30)
    scale_b = S_tot / s_per_x_b

    n0_w = max(sp_base['H2O'] * scale_b * (nw0 / max(nw0 + np0, 1e-12)), 1e-10)
    n0_h3o = max(sp_base['H3O+'] * scale_b, 1e-16)
    n0_hso4 = max(sp_base['HSO4-'] * scale_b, 1e-16)
    n0_so4 = max(sp_base['SO4--'] * scale_b, 1e-20)
    n0_h5o2 = max(sp_base['H5O2+'] * scale_b, 1e-20)
    n0_h2so4 = max(sp_base['H2SO4'] * scale_b, 1e-25)
    n0_so3 = max(sp_base['SO3'] * scale_b, 1e-40)
    n0_h2s2o7 = max(sp_base['H2S2O7'] * scale_b, 1e-48)

    if equilibrate_caro:
        r_c_est = min(K_arr[7] * (n0_hso4 / max(n0_w, 1e-12)), 50.0)
        f_caro_est = float(np.clip(r_c_est / (1.0 + r_c_est), 1e-6, 0.92))
        caro_tot_0 = min(O_peroxo_tot * f_caro_est, 0.90 * S_tot)
        perox_free_0 = max(O_peroxo_tot - caro_tot_0, 1e-22)
    else:
        caro_tot_0 = nc0
        perox_free_0 = np0

    r_h3o2_est = K_arr[5] * (n0_h3o / max(n0_w, 1e-12))
    n0_h2o2 = max(perox_free_0 / (1.0 + r_h3o2_est), 1e-35)
    n0_h3o2 = max(perox_free_0 - n0_h2o2, 1e-40)

    ratio_mol_c = n0_h2so4 / max(3.5 * n0_hso4, 1e-30)
    n0_hso5 = max(caro_tot_0 / (1.0 + ratio_mol_c), 1e-40)
    n0_h2so5 = max(caro_tot_0 - n0_hso5, 1e-45)
    if equilibrate_caro:
        n0_hso4 = max(n0_hso4 - n0_hso5, 1e-20)
        n0_h2so4 = max(n0_h2so4 - n0_h2so5, 1e-28)
        n0_w = max(n0_w + caro_tot_0 - nc0, 1e-10)

    init_n = np.array([
        n0_w, n0_h2so4, n0_h2o2, n0_h2so5,
        n0_h3o, n0_hso4, n0_so4, n0_h5o2,
        n0_so3, n0_h2s2o7, n0_h3o2, n0_hso5,
    ], dtype=float)
    curr_guess = np.log(np.maximum(init_n, 1e-80))

    wt_est = ((ns0 * 98.079 + nc0 * 114.0784) / max(
        ns0 * 98.079 + nc0 * 114.0784 + np0 * 34.0147 + nw0 * 18.01528, 1e-30
    )) * 100.0

    if use_activity:
        x_seed = init_n / np.sum(init_n)
        log_g = eNRTL_activity_coefficients(
            species_CARO, x_seed, T_eval, 101325.0, _act_params, wt_est, model='CARO', backend='python'
        )['ln_gamma'].copy()
        couple_loop = True
    else:
        log_g = np.zeros(12, dtype=float)
        couple_loop = False

    # Handle case when equilibrate_caro=False and either np0 == 0 or nc0 == 0 cleanly
    active_peroxide_family = equilibrate_caro or (np0 > 1e-28)
    active_caro_family = equilibrate_caro or (nc0 > 1e-28)

    def _solve_inner(lg_vec, guess_vec):
        def residuals(log_n):
            ln_c = np.clip(log_n, -220.0, 15.0)
            n = np.exp(ln_c)
            n_sum = np.sum(n)
            log_x = ln_c - np.log(n_sum)
            la = log_x + lg_vec

            # (R1) H2SO4 + H2O <=> H3O+ + HSO4-
            eq1 = la[4] + la[5] - la[1] - la[0] - lnK[0]
            # (R2) HSO4- + H2O <=> H3O+ + SO4--
            eq2 = la[4] + la[6] - la[5] - la[0] - lnK[1]
            # (R3) H3O+ + H2O <=> H5O2+
            eq3 = la[7] - la[4] - la[0] - lnK[2]
            # (R4) SO3 + H2O <=> H2SO4
            eq4 = la[1] - la[8] - la[0] - lnK[3]
            # (R5) SO3 + H2SO4 <=> H2S2O7
            eq5 = la[9] - la[8] - la[1] - lnK[4]

            # (R6) H3O+ + H2O2 <=> H3O2+ + H2O
            if active_peroxide_family:
                eq6 = la[10] + la[0] - la[4] - la[2] - lnK[5]
            else:
                eq6 = ln_c[10] - (-200.0)

            # (R7) H2SO5 + H2O <=> H3O+ + HSO5-
            if active_caro_family:
                eq7 = la[4] + la[11] - la[3] - la[0] - lnK[6]
            else:
                eq7 = ln_c[3] - (-200.0)

            if equilibrate_caro:
                # (R8) HSO4- + H2O2 <=> HSO5- + H2O
                eq8 = la[11] + la[0] - la[5] - la[2] - lnK[7]
                calc_S = n[1] + n[3] + n[5] + n[6] + n[8] + 2.0 * n[9] + n[11]
                eq_S = (calc_S - S_tot) / max(S_tot, 1e-30)
                calc_Op = n[2] + n[3] + n[10] + n[11]
                eq_Op = (calc_Op - O_peroxo_tot) / max(O_peroxo_tot, 1e-30)
            else:
                # Separate non-peroxo S, free-peroxide family, and Caro family balances
                calc_S_nonp = n[1] + n[5] + n[6] + n[8] + 2.0 * n[9]
                eq_S = (calc_S_nonp - ns0) / max(ns0, 1e-30)
                if active_peroxide_family:
                    eq_Op = ((n[2] + n[10]) - np0) / max(np0, 1e-30)
                else:
                    eq_Op = ln_c[2] - (-200.0)
                if active_caro_family:
                    eq8 = ((n[3] + n[11]) - nc0) / max(nc0, 1e-30)
                else:
                    eq8 = ln_c[11] - (-200.0)

            calc_H = (
                2.0 * n[0] + 2.0 * n[1] + 2.0 * n[2] + 2.0 * n[3]
                + 3.0 * n[4] + n[5] + 5.0 * n[7] + 2.0 * n[9]
                + 3.0 * n[10] + n[11]
            )
            eq_H = (calc_H - H_tot) / max(H_tot, 1e-30)

            calc_chg = (n[4] + n[7] + n[10]) - (n[5] + 2.0 * n[6] + n[11])
            eq_C = calc_chg / max(S_tot, 1e-30)

            return [eq1, eq2, eq3, eq4, eq5, eq6, eq7, eq8, eq_S, eq_Op, eq_H, eq_C]

        sol_lm = root(residuals, guess_vec, method='lm')
        if not sol_lm.success or np.max(np.abs(residuals(sol_lm.x))) > 1e-6:
            sol_hyb = root(residuals, guess_vec, method='hybr')
            if np.max(np.abs(residuals(sol_hyb.x))) < np.max(np.abs(residuals(sol_lm.x))):
                sol_lm = sol_hyb
        return sol_lm.x

    max_outer = 65 if couple_loop else 1
    for _ in range(max_outer):
        curr_guess = _solve_inner(log_g, curr_guess)
        n_curr = np.exp(np.clip(curr_guess, -220.0, 15.0))
        if not active_peroxide_family:
            n_curr[2] = 0.0
            n_curr[10] = 0.0
        if not active_caro_family:
            n_curr[3] = 0.0
            n_curr[11] = 0.0
        x_curr = n_curr / max(np.sum(n_curr), 1e-30)
        if not couple_loop:
            break
        lg_new = eNRTL_activity_coefficients(
            species_CARO, x_curr, T_eval, 101325.0, _act_params, wt_est, model='CARO', backend='python'
        )['ln_gamma']
        if np.max(np.abs(lg_new - log_g)) < 1e-8:
            log_g = lg_new
            break
        log_g = 0.45 * log_g + 0.55 * lg_new

    n_final = np.exp(np.clip(curr_guess, -220.0, 15.0))
    if not active_peroxide_family:
        n_final[2] = 0.0
        n_final[10] = 0.0
    if not active_caro_family:
        n_final[3] = 0.0
        n_final[11] = 0.0
    n_eq_sum = float(np.sum(n_final))
    x_final = n_final / max(n_eq_sum, 1e-30)

    spec_dict = {species_CARO[i]: float(x_final[i]) for i in range(12)}
    if not return_details:
        return spec_dict

    act_final = eNRTL_activity_coefficients(
        species_CARO, x_final, T_eval, 101325.0, _act_params, wt_est, model='CARO', backend='python'
    )
    c_tot_M = act_final['c_tot_M']
    mol_dict = {species_CARO[i]: float(x_final[i] * c_tot_M) for i in range(12)}

    perox_sum_x = float(x_final[2] + x_final[3] + x_final[10] + x_final[11])
    zeta_caro = float((x_final[3] + x_final[11]) / perox_sum_x) if perox_sum_x > 1e-30 else 0.0

    # Diagnostic trace SO5^2- concentration from Ball & Edwards (1956) pKa2 = 9.40
    # Using effective proton activity 10^(-H0) in concentrated acid (or [H3O+] in dilute acid):
    c_H_eff = max(mol_dict['H3O+'] + mol_dict['H5O2+'], 10.0 ** (-act_final['H0_hammett']))
    c_SO5_M = float(mol_dict['HSO5-'] * k_info['Ka2_molal'] / max(c_H_eff, 1e-20))

    return spec_dict, {
        'molarity': mol_dict,
        'activity': act_final,
        'zeta_caro': zeta_caro,
        'SO5--_M': c_SO5_M,
        'K_info': k_info,
        'n_equil_per_input_mol': n_eq_sum,
    }