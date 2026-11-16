import numpy as np
from scipy.optimize import brentq
from utils import h2so4_mole_fraction, thickness_to_volof_liquid
from constants import comp_data,  mol_H2SO4, mol_H2O, A, B, Tc, Pc, omega, kij, species_H2SO4, species_HF, mol_weight_hf
from activity_parameters import params
from reaction import calculate_sulfuric_equilibrium, rxn_equi, calculate_hf_equilibrium, calculate_hf_rxn_equi
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vapour_pressure import get_psat_h2so4_extended, get_psat_water, wilsons_equation_k, rachford_rice_psi, antoine_pressure_H2O, get_psat_h20_yaws
from properties import calculate_partial_fugacity_coeffs, MW_H2O, MW_H2SO4, calculate_pure_pr_parameters, get_psat_hf
import matplotlib.pyplot as plt

#########################################################################################
# VLCE Flash Calculation for H2SO4-H2O System
def initial_condition(mass_percentage_H2SO4, V_liq_guess,P_system,T_system ):


    mole_frac = h2so4_mole_fraction(mass_percentage_H2SO4, T_system)
    # calculate the wilsons constant for H2SO4 and H2O
    k_H2SO4 = wilsons_equation_k(comp_data["H2SO4"]['Pc'], comp_data["H2SO4"]['Tc'], comp_data["H2SO4"]['omega'], P_system, T_system)
    k_H2O = wilsons_equation_k(comp_data["H2O"]['Pc'], comp_data["H2O"]['Tc'], comp_data["H2O"]['omega'], P_system, T_system)

    # now calculate the vapor and feed fraction
    vap_liq_frac = rachford_rice_psi(np.array([mole_frac['mole_fraction_H2SO4'],
                                        mole_frac['mole_fraction_H2O']]), np.array([k_H2SO4,k_H2O]))


    x_H2SO4_guess = (mole_frac['mole_fraction_H2SO4'])/(1+ vap_liq_frac*(k_H2SO4 - 1))
    x_H2O_guess = (mole_frac['mole_fraction_H2O'])/(1+ vap_liq_frac*(k_H2O - 1))
    
    y_H2SO4_guess  = k_H2SO4 * x_H2SO4_guess
    y_H2O_guess = k_H2O * x_H2O_guess


    H2SO4_conc_liq = x_H2SO4_guess * mol_H2SO4 / V_liq_guess
    H2O_conc_liq = x_H2O_guess * mol_H2O / V_liq_guess
    

    return  mole_frac ,x_H2SO4_guess, x_H2O_guess, y_H2SO4_guess, y_H2O_guess, H2SO4_conc_liq, H2O_conc_liq, vap_liq_frac, k_H2SO4, k_H2O



def run_vlce_flash_calculation(mass_percentage_H2SO4, T_system, P_system, model = 'H2SO4' ,max_iter=2000, alpha_h=0.25, thickness = 0.00025):
    

    volume_liq = thickness_to_volof_liquid(thickness)
    
    # 1. Initialization
    mole_frac, x_H2SO4_guess, x_H2O_guess, y_H2SO4_guess, y_H2O_guess, H2SO4_conc_liq, H2O_conc_liq, vap_liq_frac, k_H2SO4, k_H2O = initial_condition(mass_percentage_H2SO4, volume_liq, P_system, T_system)
    
    converged = False
    iteration = 0
    density = 0
    
    # Pre-calculate pure component parameters for Gas Phase (optimization)
    # pure_a, pure_b = np.zeros(num_components), np.zeros(num_components)
    # for i, comp_name in enumerate(components):
    #     pure_a[i], pure_b[i] = calculate_pure_pr_parameters(T_system, comp_data[comp_name])


    while not converged and iteration < max_iter:
        
        # --- A. Liquid Phase Thermodynamics (CRITICAL FIX HERE) ---
        if model == 'H2SO4':
            liq_comp_conc = calculate_sulfuric_equilibrium(
                rxn_equi(A, B, T_system), 
                x_H2SO4_guess, 
                x_H2O_guess
            )
            species = species_H2SO4
        elif model == 'HF':
            K_vals_HF = calculate_hf_rxn_equi(T_system) #TODO: write rate constant function for the HF reaction from the paper. 
            liq_comp_conc = calculate_hf_equilibrium(
                K_vals_HF,
                x_H2SO4_guess, # Acting as x_HF_guess here
                x_H2O_guess
            )
            species = species_HF
        else:
            raise ValueError(f"Unknown model: {model}")

        # Normalize speciation for eNRTL
        total_liq_conc = sum(liq_comp_conc.values())
        x_speciation = np.array(list(liq_comp_conc.values())) / total_liq_conc

        # Calculate Activity Coefficients
        solution = eNRTL_activity_coefficients(species, x_speciation, T_system, P_system, params, mass_percentage_H2SO4, model = model)
        ln_gamma = solution['ln_gamma'] # [H2O, H2SO4, ...]
        density = solution['density']
        
        # --- B. Calculate Liquid Fugacities ---
        
        if model == 'H2SO4':
            P_sat_acid = get_psat_h2so4_extended(T_system)

        elif model == 'HF': # TODO:do validation of the Antoine equation or find dipper. 
            P_sat_acid = get_psat_hf(T_system)

        gamma_H2SO4 = np.exp(ln_gamma[1]) 
        # Note: Using the analytical x_guess for K-value definition consistency
        f_L_H2SO4 = x_H2SO4_guess * gamma_H2SO4 * P_sat_acid 
        
        # H2O
        # P_sat_H2O = antoine_pressure_H2O(T_system) * 133.322 # Convert mmHg to Pa
        P_sat_H2O = get_psat_water(T_system)
        gamma_H2O = np.exp(ln_gamma[0])
        f_L_H2O = x_H2O_guess * gamma_H2O * P_sat_H2O

        # --- C. Calculate Gas Fugacities (Partial) ---
        y_current = np.array([y_H2SO4_guess, y_H2O_guess])
        phi_gas = calculate_partial_fugacity_coeffs(T_system, P_system, y_current)
        
        f_V_H2SO4 = y_H2SO4_guess * phi_gas[0] * P_system
        f_V_H2O   = y_H2O_guess   * phi_gas[1] * P_system

        # --- D. Convergence Check ---
        resid_H2SO4 = np.abs(f_V_H2SO4 - f_L_H2SO4) / (f_L_H2SO4 + 1e-20)
        resid_H2O   = np.abs(f_V_H2O   - f_L_H2O)   / (f_L_H2O + 1e-20)
        max_residual = max(resid_H2SO4, resid_H2O)

        if max_residual < 1e-6:
            converged = True
            break
            
        # --- E. Updates ---
        iteration += 1
        
        # 1. Thermodynamic K-Value Update
        # K = (gamma * Psat) / (phi * P)
        K_target_H2SO4 = (gamma_H2SO4 * P_sat_acid) / (phi_gas[0] * P_system)
        K_target_H2O   = (gamma_H2O   * P_sat_H2O)   / (phi_gas[1] * P_system)
        
        # 2. Dynamic Relaxation
        # If residual is huge, take full steps to move away from bad initial guess
        # If residual is small, damp the steps to converge precisely
        if max_residual > 1.0:
            alpha = 1.0 # Force move
        elif max_residual > 0.1:
            alpha = 0.5
        else:
            alpha = alpha_h # User defined (0.25)

        k_H2SO4 = (1 - alpha) * k_H2SO4 + alpha * K_target_H2SO4
        k_H2O   = (1 - alpha) * k_H2O   + alpha * K_target_H2O
        
        # 3. Rachford-Rice
        z_feed = np.array([mole_frac['mole_fraction_H2SO4'], mole_frac['mole_fraction_H2O']])
        try:
            V_F_new = rachford_rice_psi(z_feed, np.array([k_H2SO4, k_H2O]))
        except:
            V_F_new = V_F_guess # Fallback

        # 4. Update Compositions
        x_H2SO4_new = z_feed[0] / (1 + V_F_new * (k_H2SO4 - 1))
        x_H2O_new   = z_feed[1] / (1 + V_F_new * (k_H2O - 1))
        
        # Normalization
        sum_x = x_H2SO4_new + x_H2O_new
        x_H2SO4_new /= sum_x
        x_H2O_new /= sum_x
        
        y_H2SO4_new = k_H2SO4 * x_H2SO4_new
        y_H2O_new   = k_H2O   * x_H2O_new
        
        sum_y = y_H2SO4_new + y_H2O_new
        y_H2SO4_new /= sum_y
        y_H2O_new /= sum_y
        
        # 5. Apply to Guesses
        x_H2SO4_guess = x_H2SO4_new
        x_H2O_guess   = x_H2O_new
        y_H2SO4_guess = y_H2SO4_new
        y_H2O_guess   = y_H2O_new
        V_F_guess     = V_F_new
        
        # if iteration % 1 == 0:
        #      print(f"Iter {iteration}: Resid={float(max_residual):.3f}, fL_H2O={float(f_L_H2O):.1f}, fV_H2O={float(f_V_H2O):.1f}")

    return np.array([x_H2SO4_guess, x_H2O_guess]), np.array([y_H2SO4_guess, y_H2O_guess]), density

############################################################################################################

def solve_bubble_point_temperature(x_target, P_system, model='H2SO4'):
    """
    Finds the Bubble Point Temperature for a fixed liquid composition x_target.
    Supports dynamic switching between H2SO4 and HF models.
    """
    # 0. Setup dynamic variables based on model
    if model == 'H2SO4':
        MW_acid = MW_H2SO4
        comp_acid = 'H2SO4'
        species = species_H2SO4
    elif model == 'HF':
        MW_acid = mol_weight_hf # Make sure MW_HF is imported from properties!
        comp_acid = 'HF'
        species = species_HF
    else:
        raise ValueError(f"Unknown model: {model}")

    # Pre-calculate Wt%
    mass_acid = x_target[0] * MW_acid
    mass_water = x_target[1] * MW_H2O
    total_mass = mass_acid + mass_water
    wt_percent = (mass_acid / total_mass) * 100.0 if total_mass > 0 else 0.0

    def bubble_error(T):
        n_acid_init = x_target[0]
        n_H2O_init = x_target[1]
        
        # 1. Chemical Equilibrium & Speciation
        if model == 'H2SO4':
            K_eq_vals = rxn_equi(A, B, T)
            spec_dict = calculate_sulfuric_equilibrium(K_eq_vals, n_acid_init, n_H2O_init)
        elif model == 'HF':
            K_eq_vals = calculate_hf_rxn_equi(T)
            spec_dict = calculate_hf_equilibrium(K_eq_vals, n_acid_init, n_H2O_init)

        total_moles = sum(spec_dict.values())
        x_speciation = np.array([spec_dict[s] for s in species]) / total_moles
        
        # 2. Activity Coefficients
        sol = eNRTL_activity_coefficients(species, x_speciation, T, P_system, params, wt_percent, model=model)
        ln_gamma = sol['ln_gamma'] 
        
        gamma_acid = np.exp(ln_gamma[1])
        gamma_H2O  = np.exp(ln_gamma[0])
        
        # 3. Vapor Pressures
        if model == 'H2SO4':
            P_sat_acid = get_psat_h2so4_extended(T)
        elif model == 'HF':
            P_sat_acid = get_psat_hf(T)

        P_sat_H2O = get_psat_water(T) 
        
        # 4. Vapor Composition Estimate
        K_acid = gamma_acid * P_sat_acid / P_system
        K_H2O  = gamma_H2O * P_sat_H2O / P_system
        
        y_acid_est = K_acid * x_target[0]
        y_H2O_est  = K_H2O * x_target[1]
        
        # 5. Fugacity Correction (Dynamic PR Parameters)
        y_sum_est = y_acid_est + y_H2O_est
        if y_sum_est > 0:
            y_norm = np.array([y_acid_est, y_H2O_est]) / y_sum_est
        else:
            y_norm = np.array([0.0, 1.0])
        
        # Dynamically fetch Tc, Pc, omega for the specific Acid and Water
        Tc_arr = np.array([comp_data[comp_acid]['Tc'], comp_data['H2O']['Tc']])
        Pc_arr = np.array([comp_data[comp_acid]['Pc'], comp_data['H2O']['Pc']])
        omega_arr = np.array([comp_data[comp_acid]['omega'], comp_data['H2O']['omega']])
        
        try:  
            phi_gas = calculate_partial_fugacity_coeffs(T, P_system, y_norm, Tc_arr, Pc_arr, omega_arr, kij)
        except Exception as e:
            # Fallback to ideal gas if PR equations fail at extreme temps
            phi_gas = np.array([1.0, 1.0])
        
        # Real y
        y_real_acid = (x_target[0] * gamma_acid * P_sat_acid) / (phi_gas[0] * P_system)
        y_real_H2O  = (x_target[1] * gamma_H2O  * P_sat_H2O)  / (phi_gas[1] * P_system)
        
        return (y_real_acid + y_real_H2O) - 1.0

    # Solve for T
    # HF boils at ~293K. We must lower the min bound significantly compared to H2SO4
    T_min, T_max = 250.0, 1050.0 
    
    try:
        T_sol = brentq(bubble_error, T_min, T_max, xtol=1e-3)
        return T_sol
    except ValueError:
        return None        

############################################################################################################

def generate_Txy_diagram(P_system, num_x_len, model='H2SO4'):
    """
    Generates T, x, y data points across the full composition range for a given acid model.
    """
    if model == 'H2SO4':
        MW_acid = MW_H2SO4
        species = species_H2SO4
    elif model == 'HF':
        MW_acid = mol_weight_hf
        species = species_HF
    else:
        raise ValueError(f"Unknown model: {model}")

    x_acid_points = np.linspace(0.0, 1, num_x_len)
    
    T_list, x_list, y_list, c_x_list, c_y_list = [], [], [], [], []
    
    print(f"Generating T-x-y Diagram at P={P_system} Pa for {model}...")
    
    for x_acid in x_acid_points:
        x_water = 1.0 - x_acid
        x_target = np.array([x_acid, x_water])
        
        # Try to solve for Bubble Point Temperature
        T_bub = solve_bubble_point_temperature(x_target, P_system, model=model)
        
        if T_bub:
            # --- 1. RE-CALCULATE THERMO FOR THIS POINT TO GET Y ---
            mass_acid = x_acid * MW_acid
            total_mass = mass_acid + (x_water * MW_H2O)
            wt_percent = (mass_acid / total_mass) * 100.0 if total_mass > 0 else 0.0
            
            # Run Equilibrium
            if model == 'H2SO4':
                K_eq_vals = rxn_equi(A, B, T_bub)
                spec_dict = calculate_sulfuric_equilibrium(K_eq_vals, x_acid, x_water)
                P_sat_acid = get_psat_h2so4_extended(T_bub)
            elif model == 'HF':
                K_eq_vals = calculate_hf_rxn_equi(T_bub)
                spec_dict = calculate_hf_equilibrium(K_eq_vals, x_acid, x_water)
                P_sat_acid = get_psat_hf(T_bub)

            total_moles = sum(spec_dict.values())
            x_speciation = np.array([spec_dict[s] for s in species]) / total_moles
            
            # Activity Coefficients
            sol = eNRTL_activity_coefficients(species, x_speciation, T_bub, P_system, params, wt_percent, model=model)
            ln_gamma = sol['ln_gamma'] 
            gamma_acid = np.exp(ln_gamma[1])
            gamma_H2O   = np.exp(ln_gamma[0])
            
            # Vapor Pressures
            P_sat_H2O = get_psat_water(T_bub)

            # Gas Phase Partial Pressures (y * P)
            p_partial_acid = x_acid * gamma_acid * P_sat_acid
            p_partial_H2O   = x_water * gamma_H2O   * P_sat_H2O
            
            P_total_calc = p_partial_acid + p_partial_H2O
            
            # Calculate Vapor Mole Fraction (y)
            if P_total_calc > 0:
                y_acid = p_partial_acid / P_total_calc
            else:
                y_acid = 0.0

            y_water = 1 - y_acid
            
            # --- 2. APPEND TO LISTS ---
            T_list.append(T_bub)
            x_list.append(x_acid)
            y_list.append(y_acid)
            
            # Convert mole fractions to mass fractions
            c_x_list.append((x_acid * MW_acid) / ((x_acid * MW_acid) + (x_water * MW_H2O)))
            c_y_list.append((y_acid * MW_acid) / ((y_acid * MW_acid) + (y_water * MW_H2O)))

            print(f"  Converged: x={x_acid:.3f} -> T={T_bub:.2f} K, y={y_acid:.5f}")
        else:
            print(f"  Failed x={x_acid:.3f}")
            
    return np.array(T_list), np.array(x_list), np.array(y_list), np.array(c_x_list), np.array(c_y_list)

if __name__ == '__main__':
    # You can now easily switch between H2SO4 and HF plotting by changing the model argument!
    T, x, y, cx, cy = generate_Txy_diagram(100000, 100, model='HF')    
    plt.figure(figsize=(8,6))
    plt.figure(figsize=(8,6))
    plt.plot(cx* 100, T - 273.15, 'b-', label='Bubble Point (Liquid)')
    plt.plot(cy * 100, T - 273.15, 'r--', label='Dew Point (Vapor)')
    plt.xlabel('Concentration wt% HF')
    plt.ylabel('Temperature (K)')
    plt.title('T-x-y Diagram for H2SO4-H2O')
    plt.legend()
    plt.grid(True)
    plt.savefig('Txy_diagram_HF.png', dpi=300)


# if __name__ == '__main__':
#     print(run_vlce_flash_calculation(86, 400, 100000, 'HF'))

