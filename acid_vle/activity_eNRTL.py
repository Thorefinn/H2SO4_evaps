import numpy as np
from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x

def calculate_activity_coefficients_eNRTL(n_array, T, species, types_list, charges_list, tau_params=None, alpha_params=None):
    """
    Calculate activity coefficients using corrected eNRTL for ANY electrolyte system.
    
    Inputs:
      n_array: Array of mole amounts (or fractions) matching the order of 'species'.
      T: Temperature in Kelvin.
      species: List of strings, e.g., ['H2O', 'HF', 'H+', 'F-', ...]
      types_list: List of strings ('m' for molecule, 'c' for cation, 'a' for anion).
      charges_list: List of integers (e.g., 0, 1, -1, -2).
      tau_params: Dictionary of interaction parameters.
      alpha_params: Dictionary of non-randomness factors (defaults to 0.2).
      
    Output: 
      ln_gamma_lc: Array of natural log of short-range activity coefficients.
    """
    # 1. Dynamically determine system size and component indices
    N = len(species)
    molecule_idx = [i for i, t in enumerate(types_list) if t == 'm']
    cation_idx   = [i for i, t in enumerate(types_list) if t == 'c']
    anion_idx    = [i for i, t in enumerate(types_list) if t == 'a']
    
    # 2. Convert to mole fractions
    n_total = np.sum(n_array)
    # Prevent division by zero for empty systems
    if n_total < 1e-50:
        return np.zeros(N)
    x = n_array / n_total
   
    # 3. Effective mole fractions (Charge-weighted)
    C = np.array([abs(charges_list[k]) if types_list[k] in ('c','a') else 1.0 for k in range(N)])
    Xraw = C * x
    Xsum = Xraw.sum()
    X = Xraw / (Xsum if Xsum > 0 else 1.0)
    
    # 4. Calculate tau and G matrices
    if alpha_params is None:
        alpha_params = {}
        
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
    
    # 5. Molecules Loop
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
    
    # 6. Cations Loop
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
    
    # 7. Anions Loop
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
    
    return ln_gamma_lc