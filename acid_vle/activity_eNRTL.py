import numpy as np
from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x

def calculate_activity_coefficients_eNRTL(n_array, T, tau_params=None, alpha_params=None):
    """
    Calculate activity coefficients using corrected eNRTL.
    
    Input: n_array = [n_H2O, n_H2SO4, n_H3O, n_HSO4, n_SO4, n_H5O2, n_SO3, n_H2S2O7]
    Output: gamma_array (same order)
    """
    species = ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']
    types_list = ['m', 'm', 'c', 'a', 'a', 'c', 'm', 'm']
    charges_list = [0, 0, 1, -1, -2, 1, 0, 0]
    
    molecule_idx = [0, 1, 6, 7]
    cation_idx = [2, 5]
    anion_idx = [3, 4]
    
    # Convert to mole fractions
    n_total = np.sum(n_array)
    # if n_total < 1e-50:
    #     return np.ones(8)
    
    x = n_array / n_total
    
    # Effective mole fractions
    N = 8
    C = np.array([abs(charges_list[k]) if types_list[k] in ('c','a') else 1.0 for k in range(N)])
    Xraw = C * x
    Xsum = Xraw.sum()
    X = Xraw / (Xsum if Xsum > 0 else 1.0)
    
    # Calculate tau and G matrices
    tau_mat = np.zeros((N, N))
    G = np.ones((N, N))
    
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            
            tau_val = tau_ij(tau_params, species[i], species[j], T)
            alpha = alpha_params.get((species[i], species[j]), 0.2)
            tau_mat[i, j] = tau_val
            G[i, j] = np.exp(-alpha * tau_val)
    
    ln_gamma_lc = np.zeros(N)
    
    # Molecules
    for m in molecule_idx:
        S_m = (X * G[:, m]).sum()
        N_m = (X * G[:, m] * tau_mat[:, m]).sum()
        term1 = N_m / S_m if S_m > 0 else 0.0
        
        term2 = 0.0
        for mp in molecule_idx:
            S_mp = (X * G[:, mp]).sum()
            N_mp = (X * G[:, mp] * tau_mat[:, mp]).sum()
            bracket = tau_mat[m, mp] - (N_mp / S_mp if S_mp > 0 else 0.0)
            term2 += (X[mp] * G[m, mp] / S_mp if S_mp > 0 else 0.0) * bracket
        
        term3 = 0.0
        for c in cation_idx:
            mask_c = np.ones(N, dtype=bool)
            mask_c[cation_idx] = False
            S_c = (X[mask_c] * G[mask_c, c]).sum()
            N_c = (X[mask_c] * G[mask_c, c] * tau_mat[mask_c, c]).sum()
            bracket = tau_mat[m, c] - (N_c / S_c if S_c > 0 else 0.0)
            term3 += (X[c] * G[m, c] / S_c if S_c > 0 else 0.0) * bracket
        
        term4 = 0.0
        for a in anion_idx:
            mask_a = np.ones(N, dtype=bool)
            mask_a[anion_idx] = False
            S_a = (X[mask_a] * G[mask_a, a]).sum()
            N_a = (X[mask_a] * G[mask_a, a] * tau_mat[mask_a, a]).sum()
            bracket = tau_mat[m, a] - (N_a / S_a if S_a > 0 else 0.0)
            term4 += (X[a] * G[m, a] / S_a if S_a > 0 else 0.0) * bracket
        
        ln_gamma_lc[m] = term1 + term2 + term3 + term4
    
    # Cations
    for c in cation_idx:
        zc = abs(charges_list[c])
        term1 = 0.0
        for m in molecule_idx:
            S_m = (X * G[:, m]).sum()
            N_m = (X * G[:, m] * tau_mat[:, m]).sum()
            bracket = tau_mat[c, m] - (N_m / S_m if S_m > 0 else 0.0)
            term1 += (X[m] * G[c, m] / S_m if S_m > 0 else 0.0) * bracket
        
        mask_c = np.ones(N, dtype=bool)
        mask_c[cation_idx] = False
        S_c = (X[mask_c] * G[mask_c, c]).sum()
        N_c = (X[mask_c] * G[mask_c, c] * tau_mat[mask_c, c]).sum()
        term2 = N_c / S_c if S_c > 0 else 0.0
        
        term3 = 0.0
        for a in anion_idx:
            mask_a = np.ones(N, dtype=bool)
            mask_a[anion_idx] = False
            S_a = (X[mask_a] * G[mask_a, a]).sum()
            N_a = (X[mask_a] * G[mask_a, a] * tau_mat[mask_a, a]).sum()
            bracket = tau_mat[c, a] - (N_a / S_a if S_a > 0 else 0.0)
            term3 += (X[a] * G[c, a] / S_a if S_a > 0 else 0.0) * bracket
        
        ln_gamma_lc[c] = (term1 + term2 + term3) / zc if zc > 0 else 0.0
    
    # Anions
    for a in anion_idx:
        za = abs(charges_list[a])
        term1 = 0.0
        for m in molecule_idx:
            S_m = (X * G[:, m]).sum()
            N_m = (X * G[:, m] * tau_mat[:, m]).sum()
            bracket = tau_mat[a, m] - (N_m / S_m if S_m > 0 else 0.0)
            term1 += (X[m] * G[a, m] / S_m if S_m > 0 else 0.0) * bracket
        
        mask_a = np.ones(N, dtype=bool)
        mask_a[anion_idx] = False
        S_a = (X[mask_a] * G[mask_a, a]).sum()
        N_a = (X[mask_a] * G[mask_a, a] * tau_mat[mask_a, a]).sum()
        term2 = N_a / S_a if S_a > 0 else 0.0
        
        term3 = 0.0
        for c in cation_idx:
            mask_c = np.ones(N, dtype=bool)
            mask_c[cation_idx] = False
            S_c = (X[mask_c] * G[mask_c, c]).sum()
            N_c = (X[mask_c] * G[mask_c, c] * tau_mat[mask_c, c]).sum()
            bracket = tau_mat[a, c] - (N_c / S_c if S_c > 0 else 0.0)
            term3 += (X[c] * G[a, c] / S_c if S_c > 0 else 0.0) * bracket
        
        ln_gamma_lc[a] = (term1 + term2 + term3) / za if za > 0 else 0.0
    
    # Return gamma (not ln_gamma)
    return ln_gamma_lc

# ============================================================================
# TAU PARAMETERS FROM TABLE 9
# ============================================================================

# tau_params = {
#     ('SO3', 'H2SO4'): (1.949, -533.53, 0.0),
#     ('H2SO4', 'SO3'): (4.173, -1813.85, 0.0),
#     ('H2O', 'H3O+'): (6.88, 1478.7, -7.954),
#     ('H2O', 'HSO4-'): (6.88, 1478.7, -7.954),
#     ('H3O+', 'H2O'): (-4.03, -521.03, 3.493),
#     ('HSO4-', 'H2O'): (-4.03, -521.03, 3.493),
#     ('H2O', 'H5O2+'): (3.494, -0.403, -0.310),
#     ('H2O', 'SO4--'): (3.494, -0.403, -0.310),
#     ('H5O2+', 'H2O'): (-2.442, 3.203, 0.673),
#     ('SO4--', 'H2O'): (-2.442, 3.203, 0.673),
#     ('H2SO4', 'H3O+'): (3.978, 1100.60, -0.062),
#     ('H2SO4', 'HSO4-'): (3.978, 1100.60, -0.062),
#     ('H3O+', 'H2SO4'): (-2.541, -300.97, 0.513),
#     ('HSO4-', 'H2SO4'): (-2.541, -300.97, 0.513),
# }

# alpha_params = {k: 0.2 for k in tau_params.keys()}
# alpha_params[('SO3', 'H2SO4')] = 0.3
# alpha_params[('H2SO4', 'SO3')] = 0.3

