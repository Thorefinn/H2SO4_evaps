import os
import sys
import numpy as np
from scipy.optimize import brentq, root

_THERMO_DIR_VLE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _THERMO_DIR_VLE not in sys.path:
    sys.path.insert(0, _THERMO_DIR_VLE)
from backend import resolve_backend

from utils import h2so4_mole_fraction, thickness_to_volof_liquid
from constants import (
    comp_data, mol_H2SO4, mol_H2O, A, B, Tc, Pc, omega, kij,
    species_H2SO4, species_HF, species_H2O2, species_CARO,
    mol_weight_hf, mol_weight_h2o2, mol_weight_h2so5,
)
from activity_parameters import params
from reaction import (
    calculate_sulfuric_equilibrium,
    rxn_equi,
    calculate_hf_equilibrium,
    calculate_hf_rxn_equi,
    calculate_h2o2_equilibrium,
    calculate_h2o2_rxn_equi,
    calculate_caro_equilibrium,
    calculate_caro_rxn_equi,
)
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vapour_pressure import get_psat_h2so4_extended, get_psat_water, wilsons_equation_k, rachford_rice_psi, antoine_pressure_H2O, get_psat_h20_yaws
from gas_phase import (
    get_psat_h2so4_que,
    get_psat_so3_que,
    calculate_h2so4_gas_dissociation_kp,
    calculate_rk_pure_fugacity_coeff,
    calculate_rk_mixture_fugacity_coeffs,
)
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
def _evaluate_thermo_state(
    x_acid, x_water, y_acid, y_water, T_system, P_system, model='H2SO4', interfacial=False, backend='auto'
):
    """
    Evaluates self-consistent chemical speciation, liquid activity coefficients
    (eNRTL + PDH + Born + Gibbs-Duhem solvation), pure reference fugacities,
    gas-phase SO3 dissociation (for H2SO4), and HF vapor oligomerization (for HF).
    """
    if model in ('H2SO4', 'HF', 'H2O2'):
        b_mode, cpp_mod = resolve_backend(backend)
        if b_mode == 'cpp':
            return cpp_mod.evaluate_thermo_state(
                float(x_acid), float(x_water), float(y_acid), float(y_water),
                float(T_system), float(P_system), model=model, interfacial=bool(interfacial),
            )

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

    mass_acid = x_acid * MW_acid
    mass_water = x_water * MW_H2O
    total_mass = mass_acid + mass_water
    wt_percent = (mass_acid / total_mass) * 100.0 if total_mass > 0 else 0.0

    # 1. Self-Consistent Chemical Speciation Equilibrium
    if model == 'H2SO4':
        K_eq_vals = rxn_equi(A, B, T_system)
        spec_dict = calculate_sulfuric_equilibrium(
            K_eq_vals, x_acid, x_water, T_system=T_system, use_activity=True, backend='python'
        )
        P_sat_acid = get_psat_h2so4_extended(T_system)
    elif model == 'HF':
        K_eq_vals = calculate_hf_rxn_equi(T_system)
        spec_dict = calculate_hf_equilibrium(K_eq_vals, x_acid, x_water, T_system=T_system, backend='python')
        P_sat_acid = get_psat_hf(T_system)
    elif model == 'H2O2':
        K_eq_vals = calculate_h2o2_rxn_equi(T_system)
        spec_dict = calculate_h2o2_equilibrium(K_eq_vals, x_acid, x_water, T_system=T_system, backend='python')
        P_sat_acid = get_psat_h2o2(T_system)

    P_sat_H2O = get_psat_water(T_system)

    total_moles = sum(spec_dict.values())
    x_speciation = np.array([spec_dict[s] for s in species], dtype=float) / total_moles

    # 2. Liquid Activity Coefficients (eNRTL + PDH + Born + Solvation)
    sol = eNRTL_activity_coefficients(
        species, x_speciation, T_system, P_system, params, wt_percent, model=model, backend='python'
    )
    ln_gamma = sol['ln_gamma']
    density = sol['density']

    gamma_H2O = float(np.exp(ln_gamma[0]))
    gamma_acid = float(np.exp(ln_gamma[1]))

    x_free_H2O = float(x_speciation[0])
    x_free_acid = float(x_speciation[1])

    y_sum = y_acid + y_water
    if y_sum > 0:
        y_norm = np.array([y_acid, y_water], dtype=float) / y_sum
    else:
        y_norm = np.array([0.0, 1.0], dtype=float)

    # 3. Liquid Reference Fugacities & Vapor-Phase Association / Dissociation / EOS
    f_L_SO3 = 0.0
    f_L_H2SO4_mol = 0.0
    if model == 'HF':
        # Explicit Schotte (1980) / Lee & Kim (2001) vapor oligomerization ((HF)_1, (HF)_2, (HF)_6, (HF)_8):
        # f_HF^L = x_{HF,free} * gamma_HF * phi_HF^{sat}(T, P_HF^{sat}) * P_HF^{sat}(T)
        # In open-air interfacial evaporation, y_acid is the true gas-film HF mole fraction in air+vapor.
        phi_sat_hf = calculate_hf_vapor_association(T_system, P_sat_acid, 1.0)['phi_hf_ch']
        f_L_acid = x_free_acid * gamma_acid * phi_sat_hf * P_sat_acid
        f_L_H2O = x_free_H2O * gamma_H2O * P_sat_H2O
        y_hf_gas = float(np.clip(y_acid if interfacial else y_norm[0], 0.0, 1.0))
        vap_assoc = calculate_hf_vapor_association(T_system, P_system, y_hf_gas)
        phi_gas = np.array([vap_assoc['phi_hf_ch'], vap_assoc['phi_h2o_ch']], dtype=float)
    elif model == 'H2O2':
        f_L_acid = x_free_acid * gamma_acid * P_sat_acid
        f_L_H2O = x_free_H2O * gamma_H2O * P_sat_H2O
        phi_gas = np.array([1.0, 1.0], dtype=float)
        vap_assoc = None
    else:
        # H2SO4-H2O-SO3 reactive vapor-liquid equilibrium (Que, Song & Chen, 2011 Eqs. 1-2 & Table 6):
        P_sat_SO3 = get_psat_so3_que(T_system)
        phi_sat_H2O = calculate_rk_pure_fugacity_coeff('H2O', T_system, P_sat_H2O)
        phi_sat_acid = calculate_rk_pure_fugacity_coeff('H2SO4', T_system, P_sat_acid)
        phi_sat_SO3 = calculate_rk_pure_fugacity_coeff('SO3', T_system, P_sat_SO3)

        f_L_H2O = x_free_H2O * gamma_H2O * phi_sat_H2O * P_sat_H2O
        f_L_H2SO4_mol = x_free_acid * gamma_acid * phi_sat_acid * P_sat_acid
        f_L_SO3 = float(x_speciation[6]) * float(np.exp(ln_gamma[6])) * phi_sat_SO3 * P_sat_SO3

        # Mixture Redlich-Kwong vapor fugacity coefficients for [H2SO4, H2O, SO3]
        f_tot_est = max(f_L_H2SO4_mol + f_L_H2O + f_L_SO3, 1e-30)
        y3_est = np.array([f_L_H2SO4_mol, f_L_H2O, f_L_SO3]) / f_tot_est
        try:
            phi_rk3 = calculate_rk_mixture_fugacity_coeffs(T_system, P_system, y3_est)
        except Exception:
            phi_rk3 = np.ones(3, dtype=float)

        # Total sulfur-bearing vapor fugacity normalized to phi_H2SO4^V so y_S = y_H2SO4 + y_SO3:
        f_L_acid = f_L_H2SO4_mol + f_L_SO3 * (phi_rk3[0] / max(phi_rk3[2], 1e-12))
        phi_gas = np.array([phi_rk3[0], phi_rk3[1]], dtype=float)
        vap_assoc = {
            'f_L_H2SO4_molecular': f_L_H2SO4_mol,
            'f_L_SO3': f_L_SO3,
            'phi_SO3': float(phi_rk3[2]),
            'Kp_dissociation_Pa': calculate_h2so4_gas_dissociation_kp(T_system),
        }

    return {
        'f_L_acid': f_L_acid,
        'f_L_H2O': f_L_H2O,
        'f_L_H2SO4_molecular': f_L_H2SO4_mol if model == 'H2SO4' else f_L_acid,
        'f_L_SO3': f_L_SO3,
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
    backend='auto',
):
    """
    Implicitly solves the Vapor-Liquid-Chemical-Equilibrium (VLCE) iso-fugacity flash problem:
        f_i^V(y, T, P) = f_i^L(x, T, P)   for i in {Acid, H2O}
    coupled with the Rachford-Rice phase split equation using scipy.optimize.root
    (or stack-allocated C++17 solver when `backend='auto' | 'cpp'`).

    Args:
        mass_percentage_H2SO4 (float): Overall acid weight percent (0-100).
        T_system (float): System temperature in K.
        P_system (float): System pressure in Pa.
        model (str): 'H2SO4', 'HF', or 'H2O2'.
        max_iter (int): Maximum nonlinear function evaluations.
        alpha_h (float): Retained for API backwards-compatibility.
        thickness (float): Liquid film thickness in m.
        interfacial (bool): If True and the liquid is subcooled (psi == 0), returns
            un-normalized interfacial gas mole fractions y_i* = f_i^L / (phi_i^V * P_system)
            suitable for film evaporation into air. If False, returns normalized binary y_i.
        backend (str): 'auto' (default), 'cpp', or 'python'.

    Returns:
        tuple: (x_equil, y_equil, density)
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.run_vlce_flash_calculation(
            float(mass_percentage_H2SO4),
            float(T_system),
            float(P_system),
            model=model,
            max_iter=int(max_iter),
            alpha_h=float(alpha_h),
            thickness=float(thickness),
            interfacial=bool(interfacial),
        )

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
        z_feed[0], z_feed[1], y_acid_init, y_H2O_init, T_system, P_system, model=model, interfacial=interfacial, backend='python'
    )
    K_acid_0 = max(
        init_thermo['f_L_acid'] / (max(z_feed[0], 1e-30) * init_thermo['phi_gas'][0] * P_system),
        1e-35,
    )
    K_H2O_0 = max(
        init_thermo['f_L_H2O'] / (max(z_feed[1], 1e-30) * init_thermo['phi_gas'][1] * P_system),
        1e-35,
    )
    # Fast exact resolution when feed is subcooled liquid (sum(z_i * K_i) <= 1 => psi == 0, x == z_feed):
    if (z_feed[0] * K_acid_0 + z_feed[1] * K_H2O_0) <= 1.0 - 1e-9:
        y_raw_sub = np.array([K_acid_0 * z_feed[0], K_H2O_0 * z_feed[1]], dtype=float)
        if model == 'HF':
            # Refine vapor association phi_gas(y_HF) at fixed liquid fugacities f_L(z_feed):
            for _ in range(6):
                y_for_hf = y_raw_sub[0] if interfacial else (y_raw_sub[0] / max(np.sum(y_raw_sub), 1e-30))
                vap_sub = calculate_hf_vapor_association(T_system, P_system, float(np.clip(y_for_hf, 0.0, 1.0)))
                y_raw_sub = np.array([
                    init_thermo['f_L_acid'] / (vap_sub['phi_hf_ch'] * P_system),
                    init_thermo['f_L_H2O'] / (vap_sub['phi_h2o_ch'] * P_system),
                ], dtype=float)
        y_out = y_raw_sub if interfacial else (y_raw_sub / max(np.sum(y_raw_sub), 1e-30))
        return z_feed.copy(), y_out, init_thermo['density']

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

        y_for_eos = y_raw if (interfacial and psi == 0.0) else y_norm
        thermo = _evaluate_thermo_state(
            x_norm[0], x_norm[1], y_for_eos[0], y_for_eos[1], T_system, P_system, model=model, interfacial=(interfacial and psi == 0.0), backend='python'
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
def solve_bubble_point_temperature(x_target, P_system, model='H2SO4', return_y=False, backend='auto'):
    """
    Finds the Bubble Point Temperature for a fixed apparent liquid composition x_target
    using the iso-fugacity condition:
        sum_i y_i(T) = sum_i [ x_{i,free}(T) * gamma_i(T) * P_i^{sat}(T) / (phi_i^V(T, P, y) * P) ] = 1.0

    Supports dynamic switching between H2SO4, HF, and H2O2 models.
    If return_y is True, returns (T_bub, y_equil). Otherwise returns T_bub.
    """
    if model not in ('H2SO4', 'HF', 'H2O2'):
        raise ValueError(f"Unknown model: {model}")

    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.solve_bubble_point_temperature(
            np.asarray(x_target, dtype=float), float(P_system), model=model, return_y=bool(return_y)
        )

    x_acid = float(np.clip(x_target[0], 0.0, 1.0))
    x_water = float(np.clip(x_target[1], 0.0, 1.0))

    # Pure water endpoint (x_acid -> 0)
    if x_acid <= 1e-12:
        def pure_water_err(T):
            thermo = _evaluate_thermo_state(0.0, 1.0, 0.0, 1.0, T, P_system, model=model, backend='python')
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
            thermo = _evaluate_thermo_state(1.0, 0.0, 1.0, 0.0, T, P_system, model=model, backend='python')
            y_a = thermo['f_L_acid'] / (thermo['phi_gas'][0] * P_system)
            return y_a - 1.0
        try:
            T_max_pure = 460.0 if model == 'HF' else 725.0
            T_sol = brentq(pure_acid_err, 220.0, T_max_pure, xtol=1e-3)
            return (T_sol, np.array([1.0, 0.0])) if return_y else T_sol
        except ValueError:
            return (None, None) if return_y else None

    last_y = {'y': np.array([x_acid, x_water])}

    def bubble_error(T):
        # Refine vapor composition self-consistently with EOS / vapor association / SO3 dissociation
        y_curr = last_y['y'].copy()
        for _ in range(5):
            thermo = _evaluate_thermo_state(
                x_acid, x_water, y_curr[0], y_curr[1], T, P_system, model=model, backend='python'
            )
            y_real_acid = thermo['f_L_acid'] / (thermo['phi_gas'][0] * P_system)
            y_real_H2O = thermo['f_L_H2O'] / (thermo['phi_gas'][1] * P_system)
            if model == 'H2SO4' and thermo['vapor_association'] is not None:
                va = thermo['vapor_association']
                y_h2so4_mol = va['f_L_H2SO4_molecular'] / (thermo['phi_gas'][0] * P_system)
                y_so3_mol = va['f_L_SO3'] / (va['phi_SO3'] * P_system)
                # Apparent binary acid mole fraction in condensed vapor (exact stoichiometric mapping):
                n_s_vap = y_h2so4_mol + y_so3_mol
                n_w_vap = max(y_real_H2O - y_so3_mol, 0.0)
                y_app_sum = n_s_vap + n_w_vap
                if y_app_sum > 0:
                    y_curr = np.array([n_s_vap / y_app_sum, n_w_vap / y_app_sum])
            else:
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


def generate_Txy_diagram(P_system, num_x_len, model='H2SO4', backend='auto'):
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
            x_target, P_system, model=model, return_y=True, backend=backend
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


def evaluate_caro_vle_state(
    n_H2SO4,
    n_H2O2,
    n_H2O,
    n_H2SO5=0.0,
    T_system=298.15,
    P_system=101325.0,
    equilibrate_caro=True,
    include_full_details=True,
    backend='auto',
):
    """
    Evaluates multicomponent reactive Vapor-Liquid Equilibrium (VLCE) fugacities,
    equilibrium partial pressures [Pa], interfacial gas mole fractions, and bubble-point
    criteria above a 12-species Caro's acid / SPM liquid mixture:
      - Volatile vapor species: H2O(g), H2O2(g), H2SO4(g), SO3(g)
      - Non-volatile liquid peracid species: HSO5-(aq) and strongly H-bonded H2SO5(l)
        (Schumb, Satterfield & Wentworth 1955 ACS Monograph 128; Ullmann's Peroxo Compounds:
        vacuum distillation of H2SO4 + H2O2 + H2O distills only H2O and H2O2 with negligible
        Caro carryover!).
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.evaluate_caro_vle_state(
            float(n_H2SO4),
            float(n_H2O2),
            float(n_H2O),
            n_H2SO5=float(n_H2SO5),
            T_system=float(T_system),
            P_system=float(P_system),
            equilibrate_caro=bool(equilibrate_caro),
            include_full_details=bool(include_full_details),
        )

    T = float(np.clip(T_system, 250.0, 750.0))
    P = max(float(P_system), 100.0)

    spec_dict, det = calculate_caro_equilibrium(
        n_H2SO4,
        n_H2O2,
        n_H2O,
        n_H2SO5_init=n_H2SO5,
        T_system=T,
        equilibrate_caro=equilibrate_caro,
        use_activity=True,
        return_details=True,
        backend='python',
    )
    x12 = np.array([spec_dict[s] for s in species_CARO], dtype=float)
    act = det['activity']
    ln_g = act['ln_gamma']

    P_sat_H2O = get_psat_water(T)
    P_sat_H2O2 = get_psat_h2o2(T)
    P_sat_H2SO4 = get_psat_h2so4_extended(T)
    P_sat_SO3 = get_psat_so3_que(T)

    phi_sat_H2O = calculate_rk_pure_fugacity_coeff('H2O', T, P_sat_H2O)
    phi_sat_H2SO4 = calculate_rk_pure_fugacity_coeff('H2SO4', T, P_sat_H2SO4)
    phi_sat_SO3 = calculate_rk_pure_fugacity_coeff('SO3', T, P_sat_SO3)

    a_H2O = float(x12[0] * np.exp(ln_g[0]))
    a_H2SO4 = float(x12[1] * np.exp(ln_g[1]))
    a_H2O2 = float(x12[2] * np.exp(ln_g[2]))
    a_SO3 = float(x12[8] * np.exp(ln_g[8]))

    f_H2O = a_H2O * phi_sat_H2O * P_sat_H2O
    f_H2O2 = a_H2O2 * P_sat_H2O2
    f_H2SO4 = a_H2SO4 * phi_sat_H2SO4 * P_sat_H2SO4
    f_SO3 = a_SO3 * phi_sat_SO3 * P_sat_SO3

    f_sulf_sum = max(f_H2SO4 + f_H2O + f_SO3, 1e-30)
    y3_rk = np.array([f_H2SO4, f_H2O, f_SO3]) / f_sulf_sum
    try:
        phi_rk3 = calculate_rk_mixture_fugacity_coeffs(T, P, y3_rk)
    except Exception:
        phi_rk3 = np.ones(3, dtype=float)

    P_H2O_Pa = float(f_H2O / max(phi_rk3[1], 1e-12))
    P_H2O2_Pa = float(f_H2O2)
    P_H2SO4_Pa = float(f_H2SO4 / max(phi_rk3[0], 1e-12))
    P_SO3_Pa = float(f_SO3 / max(phi_rk3[2], 1e-12))
    P_total_vap_Pa = P_H2O_Pa + P_H2O2_Pa + P_H2SO4_Pa + P_SO3_Pa

    y_H2O = min(P_H2O_Pa / P, 0.999)
    y_H2O2 = min(P_H2O2_Pa / P, 0.999)
    y_H2SO4_tot = min((P_H2SO4_Pa + P_SO3_Pa) / P, 0.999)

    out_d = {
        'P_H2O_Pa': P_H2O_Pa,
        'P_H2O2_Pa': P_H2O2_Pa,
        'P_H2SO4_Pa': P_H2SO4_Pa,
        'P_SO3_Pa': P_SO3_Pa,
        'P_total_vap_Pa': P_total_vap_Pa,
        'y_H2O_interface': float(y_H2O),
        'y_H2O2_interface': float(y_H2O2),
        'y_acid_interface': float(y_H2SO4_tot),
        'a_H2O': a_H2O,
        'a_H2O2': a_H2O2,
        'a_H2SO4': a_H2SO4,
        'density': float(act['density']),
        'zeta_caro': float(det['zeta_caro']),
    }
    if include_full_details:
        out_d['speciation'] = spec_dict
        out_d['molarity'] = det['molarity']
        out_d['activity'] = act
    return out_d


def solve_caro_bubble_point_temperature(
    n_H2SO4, n_H2O2, n_H2O, P_system=101325.0, equilibrate_caro=True, backend='auto'
):
    """Solves bubble-point temperature T_bub [K] where P_H2O + P_H2O2 + P_H2SO4 + P_SO3 == P_system."""
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp':
        return cpp_mod.solve_caro_bubble_point_temperature(
            float(n_H2SO4), float(n_H2O2), float(n_H2O),
            P_system=float(P_system), equilibrate_caro=bool(equilibrate_caro),
        )

    def _err(T_cand):
        st = evaluate_caro_vle_state(
            n_H2SO4, n_H2O2, n_H2O, T_system=T_cand, P_system=P_system, equilibrate_caro=equilibrate_caro, backend='python'
        )
        return st['P_total_vap_Pa'] - P_system

    T_bub = brentq(_err, 270.0, 650.0, xtol=1e-2)
    st_bub = evaluate_caro_vle_state(
        n_H2SO4, n_H2O2, n_H2O, T_system=T_bub, P_system=P_system, equilibrate_caro=equilibrate_caro, backend='python'
    )
    return float(T_bub), st_bub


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
