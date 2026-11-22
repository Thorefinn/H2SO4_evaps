import numpy as np
from scipy.optimize import brentq, root
from utils import h2so4_mole_fraction, thickness_to_volof_liquid
from constants import comp_data, mol_H2SO4, mol_H2O, A, B, Tc, Pc, omega, kij, species_H2SO4, species_HF, species_H2O2, mol_weight_hf, mol_weight_h2o2
from activity_parameters import params
from reaction import (
    calculate_sulfuric_equilibrium,
    rxn_equi,
    calculate_hf_equilibrium,
    calculate_hf_rxn_equi,
    calculate_h2o2_equilibrium,
    calculate_h2o2_rxn_equi,
)
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vapour_pressure import get_psat_h2so4_extended, get_psat_water, wilsons_equation_k, rachford_rice_psi, antoine_pressure_H2O, get_psat_h20_yaws
from properties import (
    calculate_partial_fugacity_coeffs,
    MW_H2O,
    MW_H2SO4,
    MW_HF,
    MW_H2O2,
    calculate_pure_pr_parameters,
    get_psat_hf,
    get_psat_h2o2,
    calculate_hf_vapor_association,
)
import matplotlib.pyplot as plt


#########################################################################################
# Helper: Thermodynamic Evaluation of Liquid & Vapor Fugacities (Iso-Fugacity Model)
#########################################################################################
def _evaluate_thermo_state(x_acid, x_water, y_acid, y_water, T_system, P_system, model='H2SO4'):
    """
    Evaluates chemical speciation, eNRTL activity coefficients, liquid fugacities f_i^L,
    and Peng-Robinson vapor fugacity coefficients phi_i^V for a given state (x, y, T, P).

    Liquid fugacity uses the TRUE free-molecule mole fraction from chemical speciation:
        f_i^L = x_{i,free} * gamma_i * P_i^{sat}(T)
    """
    if model == 'H2SO4':
        MW_acid = MW_H2SO4
        comp_acid = 'H2SO4'
        species = species_H2SO4
    elif model == 'HF':
        MW_acid = MW_HF
        comp_acid = 'HF'
        species = species_HF
    elif model == 'H2O2':
        MW_acid = MW_H2O2
        comp_acid = 'H2O2'
        species = species_H2O2
    else:
        raise ValueError(f"Unknown model: {model}")

    x_acid = float(np.clip(x_acid, 0.0, 1.0))
    x_water = float(np.clip(x_water, 0.0, 1.0))
    sum_x = x_acid + x_water
    if sum_x > 0:
        x_acid /= sum_x
        x_water /= sum_x

    # Weight percentage of acid
    mass_acid = x_acid * MW_acid
    mass_water = x_water * MW_H2O
    total_mass = mass_acid + mass_water
    wt_percent = (mass_acid / total_mass) * 100.0 if total_mass > 0 else 0.0

    # 1. Chemical Speciation Equilibrium
    if model == 'H2SO4':
        K_eq_vals = rxn_equi(A, B, T_system)
        spec_dict = calculate_sulfuric_equilibrium(K_eq_vals, x_acid, x_water)
        P_sat_acid = get_psat_h2so4_extended(T_system)
    elif model == 'HF':
        K_eq_vals = calculate_hf_rxn_equi(T_system)
        spec_dict = calculate_hf_equilibrium(K_eq_vals, x_acid, x_water, T_system=T_system)
        P_sat_acid = get_psat_hf(T_system)
    elif model == 'H2O2':
        K_eq_vals = calculate_h2o2_rxn_equi(T_system)
        spec_dict = calculate_h2o2_equilibrium(K_eq_vals, x_acid, x_water, T_system=T_system)
        P_sat_acid = get_psat_h2o2(T_system)

    P_sat_H2O = get_psat_water(T_system)

    total_moles = sum(spec_dict.values())
    x_speciation = np.array([spec_dict[s] for s in species], dtype=float) / total_moles

    # 2. Liquid Activity Coefficients (eNRTL + PDH + Born)
    sol = eNRTL_activity_coefficients(
        species, x_speciation, T_system, P_system, params, wt_percent, model=model
    )
    ln_gamma = sol['ln_gamma']
    density = sol['density']

    gamma_H2O = float(np.exp(ln_gamma[0]))
    gamma_acid = float(np.exp(ln_gamma[1]))

    # True free-molecule mole fractions in the speciated liquid phase
    x_free_H2O = float(x_speciation[0])
    x_free_acid = float(x_speciation[1])

    # Liquid fugacities: f_i^L = x_{i,free} * gamma_i * P_i^{sat}(T)
    f_L_acid = x_free_acid * gamma_acid * P_sat_acid
    f_L_H2O = x_free_H2O * gamma_H2O * P_sat_H2O

    # 3. Vapor-Phase Partial Fugacity Coefficients & HF Vapor Oligomerization
    y_sum = y_acid + y_water
    if y_sum > 0:
        y_norm = np.array([y_acid, y_water], dtype=float) / y_sum
    else:
        y_norm = np.array([0.0, 1.0], dtype=float)

    if model == 'HF':
        # In the HF-H2O Redlich-Kister reference-state bridge calibrated to Munter et al. (1947)
        # and Brosheer et al. (1947), the vapor-to-saturation fugacity ratio (phi_i^V / phi_i^sat)
        # is absorbed into the effective liquid-phase bridge so that P_i = y_i * P = f_i^L.
        # Simultaneously, the true Schotte (1980) / Lee & Kim (2001) vapor oligomer distribution
        # ((HF)_1, (HF)_2, (HF)_6, (HF)_8) and compressibility factor Z_ch are computed explicitly.
        phi_gas = np.array([1.0, 1.0])
        vap_assoc = calculate_hf_vapor_association(T_system, P_system, y_norm[0])
    elif model == 'H2O2':
        # In the H2O2-H2O Scatchard, Kavanagh & Ticknor (1952) / Manatt & Manatt (2004)
        # Redlich-Kister formulation, the vapor-to-saturation fugacity ratio (phi_i^V / phi_i^sat ~ 1.0)
        # is embedded in the pure-liquid Raoult reference state so that P_i = y_i * P = f_i^L.
        phi_gas = np.array([1.0, 1.0])
        vap_assoc = None
    else:
        Tc_arr = np.array([comp_data[comp_acid]['Tc'], comp_data['H2O']['Tc']])
        Pc_arr = np.array([comp_data[comp_acid]['Pc'], comp_data['H2O']['Pc']])
        omega_arr = np.array([comp_data[comp_acid]['omega'], comp_data['H2O']['omega']])

        try:
            phi_gas = calculate_partial_fugacity_coeffs(
                T_system, P_system, y_norm, Tc_arr, Pc_arr, omega_arr, kij
            )
        except Exception:
            phi_gas = np.array([1.0, 1.0])
        vap_assoc = None

    return {
        'f_L_acid': f_L_acid,
        'f_L_H2O': f_L_H2O,
        'gamma_acid': gamma_acid,
        'gamma_H2O': gamma_H2O,
        'x_free_acid': x_free_acid,
        'x_free_H2O': x_free_H2O,
        'P_sat_acid': P_sat_acid,
        'P_sat_H2O': P_sat_H2O,
        'phi_gas': phi_gas,
        'vapor_association': vap_assoc,
        'density': density,
        'x_speciation': x_speciation,
        'wt_percent': wt_percent,
    }


#########################################################################################
# VLCE Flash Calculation for H2SO4-H2O and HF-H2O Systems (Implicit Nonlinear Solver)
#########################################################################################
def initial_condition(mass_percentage_H2SO4, V_liq_guess, P_system, T_system, model='H2SO4'):
    """
    Computes initial guess for VLCE flash calculation using Wilson's K-value correlation
    and Rachford-Rice phase split.
    """
    if model == 'HF':
        comp_acid = 'HF'
    elif model == 'H2O2':
        comp_acid = 'H2O2'
    else:
        comp_acid = 'H2SO4'
    mole_frac = h2so4_mole_fraction(mass_percentage_H2SO4, T_system, model=model)

    k_acid = wilsons_equation_k(
        comp_data[comp_acid]['Pc'],
        comp_data[comp_acid]['Tc'],
        comp_data[comp_acid]['omega'],
        P_system,
        T_system,
    )
    k_H2O = wilsons_equation_k(
        comp_data["H2O"]['Pc'],
        comp_data["H2O"]['Tc'],
        comp_data["H2O"]['omega'],
        P_system,
        T_system,
    )

    z_feed = np.array([mole_frac['mole_fraction_H2SO4'], mole_frac['mole_fraction_H2O']])
    vap_liq_frac = rachford_rice_psi(z_feed, np.array([k_acid, k_H2O]))

    x_acid_guess = z_feed[0] / (1.0 + vap_liq_frac * (k_acid - 1.0))
    x_H2O_guess = z_feed[1] / (1.0 + vap_liq_frac * (k_H2O - 1.0))

    sum_x = x_acid_guess + x_H2O_guess
    x_acid_guess /= sum_x
    x_H2O_guess /= sum_x

    y_acid_guess = k_acid * x_acid_guess
    y_H2O_guess = k_H2O * x_H2O_guess

    H2SO4_conc_liq = x_acid_guess * mol_H2SO4 / V_liq_guess
    H2O_conc_liq = x_H2O_guess * mol_H2O / V_liq_guess

    return (
        mole_frac,
        x_acid_guess,
        x_H2O_guess,
        y_acid_guess,
        y_H2O_guess,
        H2SO4_conc_liq,
        H2O_conc_liq,
        vap_liq_frac,
        k_acid,
        k_H2O,
    )


def run_vlce_flash_calculation(
    mass_percentage_H2SO4,
    T_system,
    P_system,
    model='H2SO4',
    max_iter=2000,
    alpha_h=0.25,
    thickness=0.00025,
    interfacial=False,
):
    """
    Implicitly solves the Vapor-Liquid-Chemical-Equilibrium (VLCE) iso-fugacity flash problem:
        f_i^V(y, T, P) = f_i^L(x, T, P)   for i in {Acid, H2O}
    coupled with the Rachford-Rice phase split equation using scipy.optimize.root.

    Args:
        mass_percentage_H2SO4 (float): Overall acid weight percent (0-100).
        T_system (float): System temperature in K.
        P_system (float): System pressure in Pa.
        model (str): 'H2SO4' or 'HF'.
        max_iter (int): Maximum nonlinear function evaluations.
        alpha_h (float): Retained for API backwards-compatibility.
        thickness (float): Liquid film thickness in m.
        interfacial (bool): If True and the liquid is subcooled (psi == 0), returns
            un-normalized interfacial gas mole fractions y_i* = f_i^L / (phi_i^V * P_system)
            suitable for film evaporation into air. If False, returns normalized binary y_i.

    Returns:
        tuple: (x_equil, y_equil, density)
    """
    volume_liq = thickness_to_volof_liquid(thickness)

    (
        mole_frac,
        x_acid_init,
        x_H2O_init,
        y_acid_init,
        y_H2O_init,
        _,
        _,
        vap_liq_frac_init,
        _,
        _,
    ) = initial_condition(mass_percentage_H2SO4, volume_liq, P_system, T_system, model=model)

    z_feed = np.array([mole_frac['mole_fraction_H2SO4'], mole_frac['mole_fraction_H2O']], dtype=float)
    z_feed /= np.sum(z_feed)

    # Evaluate initial thermodynamic state at feed composition to seed ln(K)
    init_thermo = _evaluate_thermo_state(
        z_feed[0], z_feed[1], y_acid_init, y_H2O_init, T_system, P_system, model=model
    )
    K_acid_0 = max(
        init_thermo['f_L_acid'] / (max(z_feed[0], 1e-30) * init_thermo['phi_gas'][0] * P_system),
        1e-35,
    )
    K_H2O_0 = max(
        init_thermo['f_L_H2O'] / (max(z_feed[1], 1e-30) * init_thermo['phi_gas'][1] * P_system),
        1e-35,
    )
    u0 = np.log(np.array([K_acid_0, K_H2O_0], dtype=float))

    state_cache = {'x': z_feed.copy(), 'y': np.array([y_acid_init, y_H2O_init]), 'density': init_thermo['density'], 'psi': vap_liq_frac_init}

    def flash_residuals(u):
        """
        Implicit residual in log-K space:
            R_i(u) = ln(K_i) - ln(K_i^{thermo}(u)) = ln(f_i^V / f_i^L) = 0
        """
        u_clipped = np.clip(u, -85.0, 40.0)
        K = np.exp(u_clipped)

        try:
            psi = rachford_rice_psi(z_feed, K)
        except Exception:
            psi = state_cache['psi']

        # Apparent liquid mole fractions from Rachford-Rice
        x_raw = z_feed / (1.0 + psi * (K - 1.0))
        x_norm = x_raw / np.sum(x_raw)

        # Vapor mole fractions
        y_raw = K * x_norm
        sum_y = np.sum(y_raw)
        y_norm = y_raw / sum_y if sum_y > 0 else np.array([0.0, 1.0])

        thermo = _evaluate_thermo_state(
            x_norm[0], x_norm[1], y_norm[0], y_norm[1], T_system, P_system, model=model
        )

        K_target_acid = max(
            thermo['f_L_acid'] / (max(x_norm[0], 1e-30) * thermo['phi_gas'][0] * P_system),
            1e-35,
        )
        K_target_H2O = max(
            thermo['f_L_H2O'] / (max(x_norm[1], 1e-30) * thermo['phi_gas'][1] * P_system),
            1e-35,
        )

        state_cache['x'] = x_norm
        state_cache['y_raw'] = y_raw
        state_cache['y_norm'] = y_norm
        state_cache['density'] = thermo['density']
        state_cache['psi'] = psi

        return np.array([
            u_clipped[0] - np.log(K_target_acid),
            u_clipped[1] - np.log(K_target_H2O),
        ])

    sol = root(flash_residuals, u0, method='hybr', options={'xtol': 1e-8, 'maxfev': max_iter})
    if not sol.success or np.max(np.abs(sol.fun)) > 1e-5:
        sol_lm = root(flash_residuals, u0, method='lm', options={'ftol': 1e-8, 'xtol': 1e-8, 'maxiter': max_iter})
        if np.max(np.abs(sol_lm.fun)) < np.max(np.abs(sol.fun)):
            sol = sol_lm

    # Final evaluation at converged root
    flash_residuals(sol.x)
    x_final = state_cache['x']
    y_final = state_cache['y_raw'] if (interfacial and state_cache['psi'] == 0.0) else state_cache['y_norm']
    density_final = state_cache['density']

    return x_final, y_final, density_final


############################################################################################################
# Bubble Point Temperature & T-x-y Diagram Generation
############################################################################################################
def solve_bubble_point_temperature(x_target, P_system, model='H2SO4', return_y=False):
    """
    Finds the Bubble Point Temperature for a fixed apparent liquid composition x_target
    using the iso-fugacity condition:
        sum_i y_i(T) = sum_i [ x_{i,free}(T) * gamma_i(T) * P_i^{sat}(T) / (phi_i^V(T, P, y) * P) ] = 1.0

    Supports dynamic switching between H2SO4, HF, and H2O2 models.
    If return_y is True, returns (T_bub, y_equil). Otherwise returns T_bub.
    """
    if model not in ('H2SO4', 'HF', 'H2O2'):
        raise ValueError(f"Unknown model: {model}")

    x_acid = float(np.clip(x_target[0], 0.0, 1.0))
    x_water = float(np.clip(x_target[1], 0.0, 1.0))

    # Pure water endpoint (x_acid -> 0)
    if x_acid <= 1e-12:
        def pure_water_err(T):
            thermo = _evaluate_thermo_state(0.0, 1.0, 0.0, 1.0, T, P_system, model=model)
            y_w = (thermo['P_sat_H2O']) / (thermo['phi_gas'][1] * P_system)
            return y_w - 1.0
        try:
            T_sol = brentq(pure_water_err, 250.0, 645.0, xtol=1e-3)
            return (T_sol, np.array([0.0, 1.0])) if return_y else T_sol
        except ValueError:
            return (None, None) if return_y else None

    # Pure HF or pure H2O2 endpoint (x_water -> 0)
    if model in ('HF', 'H2O2') and x_water <= 1e-12:
        def pure_acid_err(T):
            thermo = _evaluate_thermo_state(1.0, 0.0, 1.0, 0.0, T, P_system, model=model)
            y_a = (thermo['P_sat_acid']) / (thermo['phi_gas'][0] * P_system)
            return y_a - 1.0
        try:
            T_max_pure = 460.0 if model == 'HF' else 725.0
            T_sol = brentq(pure_acid_err, 220.0, T_max_pure, xtol=1e-3)
            return (T_sol, np.array([1.0, 0.0])) if return_y else T_sol
        except ValueError:
            return (None, None) if return_y else None

    last_y = {'y': np.array([x_acid, x_water])}

    def bubble_error(T):
        # Start with Raoult-like vapor estimate and refine with Peng-Robinson phi_gas
        y_curr = last_y['y'].copy()
        for _ in range(3):
            thermo = _evaluate_thermo_state(
                x_acid, x_water, y_curr[0], y_curr[1], T, P_system, model=model
            )
            y_real_acid = thermo['f_L_acid'] / (thermo['phi_gas'][0] * P_system)
            y_real_H2O = thermo['f_L_H2O'] / (thermo['phi_gas'][1] * P_system)
            y_sum = y_real_acid + y_real_H2O
            if y_sum > 0:
                y_curr = np.array([y_real_acid, y_real_H2O]) / y_sum

        last_y['y'] = y_curr
        return (y_real_acid + y_real_H2O) - 1.0

    T_min = 240.0 if model == 'HF' else 260.0
    T_max = 460.0 if model == 'HF' else 700.0

    try:
        T_sol = brentq(bubble_error, T_min, T_max, xtol=1e-3)
        bubble_error(T_sol)
        return (T_sol, last_y['y'].copy()) if return_y else T_sol
    except ValueError:
        return (None, None) if return_y else None


def generate_Txy_diagram(P_system, num_x_len, model='H2SO4'):
    """
    Generates T, x, y data points across the full composition range for a given acid model
    using consistent non-ideal liquid (speciated eNRTL) and vapor (Peng-Robinson) fugacities.
    """
    if model == 'H2SO4':
        MW_acid = MW_H2SO4
    elif model == 'HF':
        MW_acid = MW_HF
    elif model == 'H2O2':
        MW_acid = MW_H2O2
    else:
        raise ValueError(f"Unknown model: {model}")

    x_acid_points = np.linspace(0.0, 1.0, num_x_len)

    T_list, x_list, y_list, c_x_list, c_y_list = [], [], [], [], []

    print(f"Generating T-x-y Diagram at P={P_system} Pa for {model}...")

    for x_acid in x_acid_points:
        x_water = 1.0 - x_acid
        x_target = np.array([x_acid, x_water])

        T_bub, y_equil = solve_bubble_point_temperature(
            x_target, P_system, model=model, return_y=True
        )

        if T_bub is not None and y_equil is not None:
            y_acid = float(y_equil[0])
            y_water = float(y_equil[1])

            T_list.append(T_bub)
            x_list.append(x_acid)
            y_list.append(y_acid)

            # Convert mole fractions to mass fractions using consistent g/mol molecular weights
            c_x_list.append((x_acid * MW_acid) / ((x_acid * MW_acid) + (x_water * MW_H2O)))
            c_y_list.append((y_acid * MW_acid) / ((y_acid * MW_acid) + (y_water * MW_H2O)))

            print(f"  Converged: x={x_acid:.3f} -> T={T_bub:.2f} K, y={y_acid:.5f}")
        else:
            print(f"  Failed x={x_acid:.3f}")

    return (
        np.array(T_list),
        np.array(x_list),
        np.array(y_list),
        np.array(c_x_list),
        np.array(c_y_list),
    )


if __name__ == '__main__':
    model_name = 'HF'  # Change to 'HF' for HF-H2O system
    T, x, y, cx, cy = generate_Txy_diagram(100000, 100, model=model_name)
    plt.figure(figsize=(8, 6))
    plt.plot(cx * 100, T - 273.15, 'b-', label='Bubble Point (Liquid)')
    plt.plot(cy * 100, T - 273.15, 'r--', label='Dew Point (Vapor)')
    plt.xlabel(f'Concentration wt% {model_name}')
    plt.ylabel('Temperature (°C)')
    plt.title(f'T-x-y Diagram for {model_name}-H2O')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Txy_diagram_{model_name}.png', dpi=300)
