import numpy as np
import scipy.optimize as least_squares
from scipy.optimize import root

# This function calculates the equilibrium constant for the reaction given the temperature 
# and the parameters A and B. The suppression_factor is applied to the first reaction to account 
# for any suppression effects that may be present.
def rxn_equi(A, B,T, suppression_factor=0.226): #0.2560 
    '''
    Calculate the reaction rate given the temperature.'
    Arg:
       A, B, T
    Return: array
    '''

    K_vals = np.exp(A + (B / T))
    
    
    K_vals[0] *= suppression_factor
   #  K_vals[1] *= 0.1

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
def calculate_sulfuric_equilibrium(K_vals, n_H2SO4_init, n_H2O_init, gamma_array=None):
    """
    Calculates the equilibrium mole fractions of all species given initial 
    amounts of H2SO4 and H2O.

    Args:
        K_vals (array): The calculated equilibrium constants [K1, K2, K3, K4, K5].
        n_H2SO4_init (float): Initial moles (or mole fraction) of H2SO4.
        n_H2O_init (float): Initial moles (or mole fraction) of H2O.
        gamma_array (array, optional): Activity coefficients aligned with
            ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7'].

    Returns:
        dict: A dictionary containing the equilibrium mole fractions of:
              ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']
    """
    species_names = ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']

    # Normalize initial inputs to O(1) total moles for numerical conditioning
    n_tot_in = float(n_H2SO4_init + n_H2O_init)
    if n_tot_in <= 1e-30:
        return {k: (1.0 if k == 'H2O' else 0.0) for k in species_names}

    n_acid = float(n_H2SO4_init) / n_tot_in
    n_water = float(n_H2O_init) / n_tot_in

    # Edge case: Pure water (no sulfur present)
    if n_acid <= 1e-15:
        return {k: (1.0 if k == 'H2O' else 0.0) for k in species_names}

    target_S = n_acid
    target_H = (2.0 * n_acid) + (2.0 * n_water)

    if gamma_array is None:
        log_g = np.zeros(8)
    else:
        log_g = np.log(np.maximum(np.asarray(gamma_array, dtype=float), 1e-30))

    # 2. Define the System of Equations
    def residuals(log_n):
        log_n_clipped = np.clip(log_n, -140.0, 20.0)
        n = np.exp(log_n_clipped)
        n_total = np.sum(n)
        log_x = log_n_clipped - np.log(n_total)

        # Indices: 0:H2O, 1:H2SO4, 2:H3O+, 3:HSO4-, 4:SO4--, 5:H5O2+, 6:SO3, 7:H2S2O7
        # True log-activities: ln(a_i) = ln(x_i) + ln(gamma_i)
        la = log_x + log_g

        # --- Equilibrium Laws (Log-Linear Form) ---
        # R1: H2SO4 + H2O <-> HSO4- + H3O+
        eq1 = la[3] + la[2] - la[1] - la[0] - np.log(K_vals[0])

        # R2: HSO4- + H2O <-> SO4-- + H3O+
        eq2 = la[4] + la[2] - la[3] - la[0] - np.log(K_vals[1])

        # R3: H3O+ + H2O <-> H5O2+
        eq3 = la[5] - la[2] - la[0] - np.log(K_vals[2])

        # R4: SO3 + H2O <-> H2SO4
        eq4 = la[1] - la[6] - la[0] - np.log(K_vals[3])

        # R5: SO3 + H2SO4 <-> H2S2O7
        eq5 = la[7] - la[6] - la[1] - np.log(K_vals[4])

        # --- Conservation Laws (Normalized Linear Form) ---
        calc_S = n[1] + n[3] + n[4] + n[6] + 2.0 * n[7]
        eq_S = (calc_S - target_S) / max(target_S, 1e-30)

        calc_H = 2.0 * n[0] + 2.0 * n[1] + 3.0 * n[2] + n[3] + 5.0 * n[5] + 2.0 * n[7]
        eq_H = (calc_H - target_H) / max(target_H, 1e-30)

        calc_charge = (n[2] + n[5]) - (n[3] + 2.0 * n[4])
        eq_C = calc_charge / max(target_S, 1e-30)

        return [eq1, eq2, eq3, eq4, eq5, eq_S, eq_H, eq_C]

    # 3. Solve with physically consistent equilibrium initial guess
    n0_w = max(n_water - min(n_acid, n_water) * 0.9, 1e-6)
    n0_h3o = max(min(n_acid, n_water) * 0.9, 1e-12)
    n0_hso4 = n0_h3o * 0.5
    n0_so4 = n0_h3o * 0.25
    n0_h5o2 = max(n0_h3o * K_vals[2] * n0_w, 1e-15)
    if n_acid > 0.5:
        n0_h2so4 = max(n_acid - n0_h3o, 1e-6)
    else:
        n0_h2so4 = max((n0_h3o * n0_hso4) / max(K_vals[0] * n0_w, 1e-30), 1e-25)
    n0_so3 = max(n0_h2so4 / max(K_vals[3] * n0_w, 1e-30), 1e-45)
    n0_h2s2o7 = max(K_vals[4] * n0_so3 * n0_h2so4, 1e-50)
    initial_guess = np.log(np.array([
        n0_w, n0_h2so4, n0_h3o, n0_hso4, n0_so4, n0_h5o2, n0_so3, n0_h2s2o7
    ]))

    sol = root(residuals, initial_guess, method='hybr')
    if not sol.success or np.max(np.abs(residuals(sol.x))) > 1e-5:
        sol_lm = root(residuals, initial_guess, method='lm')
        if np.max(np.abs(residuals(sol_lm.x))) < np.max(np.abs(residuals(sol.x))):
            sol = sol_lm
    if not sol.success or np.max(np.abs(residuals(sol.x))) > 1e-4:
        sol_fallback = root(residuals, np.full(8, -5.0), method='lm')
        if np.max(np.abs(residuals(sol_fallback.x))) < np.max(np.abs(residuals(sol.x))):
            sol = sol_fallback

    # 4. Format Output
    n_final = np.exp(np.clip(sol.x, -120.0, 20.0))
    x_final = n_final / np.sum(n_final)

    species_out = {
        'H2O': x_final[0],
        'H2SO4': x_final[1],
        'H3O+': x_final[2],
        'HSO4-': x_final[3],
        'SO4--': x_final[4],
        'H5O2+': x_final[5],
        'SO3': x_final[6],
        'H2S2O7': x_final[7]
    }
    return species_out
    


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
            ln_f_pdh[i] = -scale_pdh * A_phi * (z[i]**2) * (
                (sIx / (1.0 + rho * sIx)) + (2.0 / rho) * np.log(1.0 + rho * sIx)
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
def calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init, gamma_array=None, T_system=None, coupled_activity=True):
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


def calculate_h2o2_equilibrium(K_vals, n_H2O2_init, n_H2O_init, T_system=298.15, return_molarity=False):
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