import os
import sys
import numpy as np
from scipy.optimize import minimize

_OPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ACID_VLE_DIR = os.path.dirname(_OPT_DIR)
_REPO_ROOT = os.path.dirname(_ACID_VLE_DIR)
_THERMO_PY_SRC = os.path.join(_ACID_VLE_DIR, "thermo", "python", "src")
for _p in (_OPT_DIR, _THERMO_PY_SRC, _ACID_VLE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x
from activity_PDH import ln_gamma_PDH_molecular, ln_gamma_PDH_ionic
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from reaction import calculate_sulfuric_equilibrium, rxn_equi
from optimise_data import ln_gamma_water_data_full, gmitro_exp_data, mole_fraction_to_wt_percent, h2so4_mole_fraction, get_psat_water
from constants import  species, A, B
from activity_parameters import params

# ==============================================================================
# 2. OBJECTIVE FUNCTION
# ==============================================================================
def optimization_target(params_opt):
    born_scale, mid_range_A = params_opt
    total_error = 0.0
    count = 0
    
    # --- DATASET A: Activity Coefficients (High Conc Only) ---
    # We filter for >60 wt% because the damping kills the effect below that anyway.
    target_temps = [10.0, 60.0, 100.0]
    
    for dataset in ln_gamma_water_data_full:
        if dataset['Temperature_C'] not in target_temps: continue
        
        T_K = dataset['Temperature_C'] + 273.15
        
        for i, xa in enumerate(dataset['xa']):
            # xa is mole fraction acid. 
            # Low xa (<0.1) means low acid conc -> Damping is 0 -> No sensitivity. Skip.
            # High xa (>0.9) is pure acid.
            # Focus on 0.1 < xa < 0.9
            if xa < 0.1 or xa > 0.9: continue
            
            wt = mole_fraction_to_wt_percent(xa)
            ln_gamma_exp = dataset['ln_gamma_w'][i]
            
            # Run Model
            mole = h2so4_mole_fraction(wt, T_K)
            spec = calculate_sulfuric_equilibrium(rxn_equi(A, B, T_K), mole['moles_H2SO4'], mole['moles_H2O'])
            if spec is None: continue
            
            x_true = np.array([spec[s] for s in species])
            x_true /= x_true.sum()
            
            ln_gammas = eNRTL_activity_coefficients(species, x_true, T_K, 101325, params, wt, born_scale, mid_range_A)
            
            # Convert to Apparent
            gamma_true = np.exp(ln_gammas[0])
            x_w_app = 1.0 - xa
            gamma_app = gamma_true * (x_true[0] / x_w_app)
            
            if gamma_app > 1e-10:
                err = (np.log(gamma_app) - ln_gamma_exp)**2
                total_error += err
                count += 1

    # --- DATASET B: Partial Pressure (Gmitro) ---
    # These are all high concentration points
    for point in gmitro_exp_data:
        # Use a subset to balance weights (e.g., every 2nd point)
        if point['wt'] % 2 != 0: continue 
        
        T_K = point['T_C'] + 273.15
        wt = point['wt']
        P_exp = point['P_H2O_mmHg']
        
        mole = h2so4_mole_fraction(wt, T_K)
        spec = calculate_sulfuric_equilibrium(rxn_equi(A, B, T_K), mole['moles_H2SO4'], mole['moles_H2O'])
        if spec is None: continue
        
        x_true = np.array([spec[s] for s in species])
        x_true /= x_true.sum()
        
        ln_gammas = eNRTL_activity_coefficients(species, x_true, T_K, 101325, params, wt, born_scale, mid_range_A)
        gamma_w = np.exp(ln_gammas[0])
        
        P_sat = get_psat_water(T_K)
        P_sim_mmHg = (x_true[0] * gamma_w * P_sat) / 133.322
        
        # Log error for pressure
        total_error += 2.0 * (np.log(P_sim_mmHg) - np.log(P_exp))**2
        count += 1
        
    return total_error / max(1, count)

# # ==============================================================================
# # 3. RUN OPTIMIZATION
# # ==============================================================================
# print("Optimizing...")
# # Initial guess from your previous run
# x0 = [140.0, 1.5] 

# # Nelder-Mead is good for this rugged landscape
# res = minimize(optimization_target, x0, method='Nelder-Mead', tol=1e-4)

# print("\n--- Optimized Parameters ---")
# print(f"Born Scale:   {res.x[0]:.4f}")
# print(f"Mid Range A:  {res.x[1]:.4f}")
# print(f"Final Error:  {res.fun:.4f}")