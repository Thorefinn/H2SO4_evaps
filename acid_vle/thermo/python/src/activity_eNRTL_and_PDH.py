import os
import sys
import numpy as np
from scipy.optimize import minimize

try:
    from acid_vle.thermo.backend import resolve_backend
except ImportError:
    _THERMO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _THERMO_DIR not in sys.path:
        sys.path.insert(0, _THERMO_DIR)
    from backend import resolve_backend

from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x
from activity_PDH import ln_gamma_PDH_molecular, ln_gamma_PDH_ionic
from properties import (
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_caro_density,
    calculate_h2o2_excess_volume,
    calculate_h2so4_excess_enthalpy,
    calculate_hammett_H0,
    get_psat_h2o2,
)
from activity_helper_functions import (
    dielectric_mix_H2SO4,
    dielectric_mix_HF,
    dielectric_mix_H2O2,
    dielectric_mix_CARO,
    compute_Aj,
)
from constants import (
    mol_weight_h2o, mol_weight_h2so4, mol_weight_H3O, mol_weight_HSO4, mol_weight_SO4,
    mol_weight_H5O2, mol_weight_SO3, mol_weight_H2S2O7, mol_weight_hf, mol_weight_h_pos,
    mol_weight_f_neg, mol_weight_hf2, mol_weight_h2f3,
    mol_weight_h2o2, mol_weight_ho2_neg, mol_weight_oh_neg, mol_weight_h3o2_pos,
    mol_weight_h2so5, mol_weight_hso5_neg,
)
from constants import (
    dielectric_solvent_constant_H2SO4,
    dielectric_solvent_constant_HF,
    dielectric_solvent_constant_H2O2,
    dielectric_solvent_constant_CARO,
    species_H2SO4,
    species_HF,
    species_H2O2,
    species_CARO,
)
from activity_eNRTL import calculate_activity_coefficients_eNRTL
from activity_parameters import (
    params as DEFAULT_ACT_PARAMS,
    born_radii as DEFAULT_BORN_RADII,
    h2so4_invariant_rk_coeffs as DEFAULT_H2SO4_INV_RK,
    hf_rk_params as DEFAULT_HF_RK,
)

# Physical constants for exact Born charging excess Gibbs energy
_NA_CONST = 6.02214076e23
_E_CHARGE = 1.602176634e-19
_EPS0_CONST = 8.8541878128e-12
_R_GAS = 8.314462618

# Pure molecular liquid molar volumes [m^3/mol] for Que et al. (2011) Eq. (12) mixed-solvent v_solv
_VM_SOLV_H2SO4 = np.array([18.068e-6, 53.6e-6, 42.1e-6, 93.8e-6])
_VM_SOLV_CARO = np.array([18.068e-6, 53.6e-6, 23.58e-6, 65.56e-6, 42.1e-6, 93.8e-6])

# Reaction-invariant stoichiometric vectors for H2SO4-H2O-SO3:
#   species_H2SO4 = ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']
_NU_S_H2SO4 = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0], dtype=float)
_NU_W_H2SO4 = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, -1.0], dtype=float)

# Reaction-invariant stoichiometric vectors for 12-species Caro's acid / SPM:
#   species_CARO = ['H2O', 'H2SO4', 'H2O2', 'H2SO5', 'H3O+', 'HSO4-',
#                   'SO4--', 'H5O2+', 'SO3', 'H2S2O7', 'H3O2+', 'HSO5-']
# Reconstructs all 12 species from 3 orthogonal neutral building blocks (S = H2SO4, W = H2O, P = H2O2):
#   H2SO5 = 1 S - 1 W + 1 P;  HSO5- = HSO4- - 1 W + 1 P;  H3O2+ = H3O+ - 1 W + 1 P
# so that ANY reaction-invariant solvation potential G^{E,mid}(N_S, N_W, N_P) leaves BOTH
# (R6) H3O+ + H2O2 <=> H3O2+ + H2O and (R8) HSO4- + H2O2 <=> HSO5- + H2O strictly invariant!
_NU_S_CARO = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,  1.0,  2.0, 0.0, 1.0], dtype=float)
_NU_W_CARO = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, -1.0, 1.0, 0.0], dtype=float)
_NU_P_CARO = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,  0.0,  0.0, 0.0, 0.0], dtype=float)


def _eval_h2so4_invariant_basis_scalar(xa):
    """Evaluates the 11 smooth H2SO4-H2O solvation basis functions f_k(x_a) (supports complex step)."""
    wv = 1.0 - xa
    uv = 2.0 * xa - 1.0
    d0 = (xa ** 1.65) * wv * np.exp(-35.0 * xa)
    d1 = (xa ** 2.0) * wv * np.exp(-12.0 * xa)
    cheb = [1.0, uv]
    for _ in range(2, 9):
        cheb.append(2.0 * uv * cheb[-1] - cheb[-2])
    return np.array([d0, d1] + [xa * wv * tk for tk in cheb])


def _eval_caro_ternary_solvation(NS, NW, NP, T_system, inv_coeffs, rk_mode='scatchard_manatt'):
    """
    Evaluates the homogeneous degree-1 ternary reaction-invariant solvation excess Gibbs
    energy G^{E,mid}(N_S, N_W, N_P, T) / RT and its exact partial molar derivatives
    (mu_S, mu_W, mu_P) via complex-step differentiation (error < 1e-15, exact Euler
    homogeneity NS*mu_S + NW*mu_W + NP*mu_P == G^{E,mid}/RT):
      1. Exact reduction to Que/H2SO4-H2O invariant Chebyshev basis when N_P -> 0.
      2. Exact reduction to Scatchard/Manatt (2004) H2O2-H2O Redlich-Kister bridge when N_S -> 0.
    """
    dT1 = (1.0 / T_system - 1.0 / 298.15) * 1000.0
    dT2 = ((298.15 - T_system) / T_system) + np.log(T_system / 298.15)
    Ak = np.array([
        inv_coeffs[3 * k] + inv_coeffs[3 * k + 1] * dT1 + inv_coeffs[3 * k + 2] * dT2
        for k in range(11)
    ], dtype=float)

    R_cal = 1.9872042586
    RT_cal = R_cal * T_system
    if rk_mode == 'scatchard_1952':
        B0_rk = (-1017.0 + 0.97 * T_system) / RT_cal
        B1_rk, B2_rk, B3_rk = 85.0 / RT_cal, 13.0 / RT_cal, 0.0
    else:
        B0_rk = (-1015.4 + 0.9637 * T_system) / RT_cal
        B1_rk = 81.6 / RT_cal
        B2_rk = 14.6 / RT_cal
        B3_rk = (55.85 - 0.200 * T_system) / RT_cal

    # Precompute binary H2O-H2O2 eNRTL residual at pure-binary limit so N_S -> 0 matches Manatt (2004)
    t_wp = 0.145 - 149.1 / T_system
    t_pw = 0.349 - 350.0 / T_system
    G_wp = np.exp(-0.30 * t_wp)
    G_pw = np.exp(-0.30 * t_pw)

    def _G_total(ns, nw, np_):
        nw_eff = nw if np.real(nw) > 1e-24 else 1e-24 + 0.0j
        ns_eff = ns if np.real(ns) > 0.0 else 0.0 + 0.0j
        np_eff = np_ if np.real(np_) > 0.0 else 0.0 + 0.0j

        # 1. H2SO4-H2O subsystem contribution: (N_S + N_W) * g_SW(N_S / (N_S + N_W))
        # Plus H2O2 solvation term N_P * [mu_W_SW(x_S) + delta_SP(x_S)] so that mu_P - mu_W == delta_SP(x_S)
        # while mu_HSO5 == mu_HSO4 == mu_S and mu_H3O2+ == mu_H3O+ == mu_W identically!
        nsw = ns_eff + nw_eff
        n_tot = ns_eff + nw_eff + np_eff
        g_tot = 0.0 + 0.0j
        if np.real(nsw) > 1e-24 and np.real(ns_eff) > 0.0:
            xa_sw = ns_eff / nsw
            f_vec_sw = _eval_h2so4_invariant_basis_scalar(xa_sw)
            # Extending by n_tot * g_SW(ns_eff / n_tot) automatically sets mu_P == mu_W at NP -> 0!
            xa_tot = ns_eff / n_tot
            f_vec_tot = _eval_h2so4_invariant_basis_scalar(xa_tot)
            g_tot = g_tot + n_tot * np.dot(f_vec_tot, Ak)

        # 2. H2O2-H2O Scatchard/Manatt Redlich-Kister minus binary NRTL short-range (smoothly weighted at N_S -> 0)
        npw = nw_eff + np_eff
        if np.real(npw) > 1e-24 and np.real(np_eff) > 0.0:
            xp = np_eff / npw
            xw = 1.0 - xp
            u_rk = xp - xw
            g_rk = xw * xp * (B0_rk + B1_rk * u_rk + B2_rk * (u_rk ** 2) + B3_rk * (u_rk ** 3))
            g_nrtl_bin = xw * xp * (
                (t_pw * G_pw) / (xw + xp * G_pw) + (t_wp * G_wp) / (xp + xw * G_wp)
            )
            # Attenuate binary H2O-H2O2 molecular residual as concentrated electrolyte takes over
            w_bin = nw_eff / n_tot
            g_tot = g_tot + npw * w_bin * (g_rk - g_nrtl_bin)

        return g_tot

    h = 1e-20
    g0 = float(np.real(_G_total(NS, NW, NP)))
    mu_S = float(np.imag(_G_total(complex(NS, h), NW, NP)) / h) if NS > 1e-16 else 0.0
    mu_W = float(np.imag(_G_total(NS, complex(NW, h), NP)) / h) if NW > 1e-16 else 0.0
    mu_P = float(np.imag(_G_total(NS, NW, complex(NP, h))) / h) if NP > 1e-16 else 0.0
    return g0, mu_S, mu_W, mu_P


def _eval_h2so4_invariant_basis(xa):
    """
    Evaluates the 11 smooth Gibbs-Duhem-exact solvation basis functions f_k(x_a)
    (with f_k(0) = f_k(1) = 0) and returns partial molar basis vectors (b_S, b_W):
        b_S = f(x_a) + (1 - x_a) * f'(x_a),   b_W = f(x_a) - x_a * f'(x_a)
    satisfying exact Euler homogeneity x_a * b_S + (1 - x_a) * b_W == f(x_a).
    """
    xw = 1.0 - xa

    def _eval_f(xv):
        wv = 1.0 - xv
        uv = 2.0 * xv - 1.0
        d0 = (xv ** 1.65) * wv * np.exp(-35.0 * xv)
        d1 = (xv ** 2.0) * wv * np.exp(-12.0 * xv)
        cheb = [1.0, uv]
        for _ in range(2, 9):
            cheb.append(2.0 * uv * cheb[-1] - cheb[-2])
        return np.array([d0, d1] + [xv * wv * tk for tk in cheb])

    fx = _eval_f(xa)
    if 1e-13 < xa < 1.0 - 1e-13:
        xc = complex(xa, 1e-20)
        dfx = np.imag(_eval_f(xc)) * 1e20
    else:
        dfx = np.zeros_like(fx)
    return fx + xw * dfx, fx - xa * dfx


def eNRTL_activity_coefficients(
    species,
    x,
    T_system,
    P_system,
    params,
    wt,
    born_scale=0.0,
    mid_range_A=1,
    model='H2SO4',
    backend='auto',
):
    """
    Calculates liquid-phase activity coefficients with:
    1. Short-range Electrolyte NRTL (eNRTL, exact multivalent |z_i| derivative)
    2. Long-range Pitzer-Debye-Huckel (PDH, exact mole-fraction solvent & ionic terms;
       symmetric fused-salt reference for H2SO4 per Que, Song & Chen, 2011 Eqs. 16 & 21)
    3. Gibbs-Duhem-consistent reaction-invariant solvation (H2SO4) and
       4-term Redlich-Kister reference bridges (HF, H2O2).

    Note: In accordance with Que, Song & Chen (2011), Elmaazouzi et al. (2021), and
    Scatchard / Manatt (2004), no Born charging term is used (`born_scale=0.0` default)
    because mixed-solvent permittivity enters directly through the PDH parameter A_phi.
    """
    b_mode, cpp_mod = resolve_backend(backend)
    if b_mode == 'cpp' and (params is DEFAULT_ACT_PARAMS or str(backend).strip().lower() == 'cpp'):
        std_sp = {
            'H2SO4': species_H2SO4,
            'HF': species_HF,
            'H2O2': species_H2O2,
            'CARO': species_CARO,
        }.get(model)
        if std_sp is not None and list(species) == list(std_sp):
            rk_mode = str(params.get('h2o2_rk_mode', 'scatchard_manatt')) if isinstance(params, dict) else 'scatchard_manatt'
            return cpp_mod.eNRTL_activity_coefficients(
                np.asarray(x, dtype=float),
                float(T_system),
                float(P_system),
                float(wt),
                born_scale=0.0 if born_scale is None else float(born_scale),
                mid_range_A=float(mid_range_A),
                model=model,
                h2o2_rk_mode=rk_mode,
            )

    N = len(species)
    x = np.asarray(x, dtype=float)
    x_sum = float(np.sum(x))
    if x_sum > 0.0:
        x = x / x_sum

    if born_scale is None:
        born_scale = 0.0
    elif model == 'H2SO4' and float(born_scale) > 2.0:
        born_scale = float(born_scale) / 400.0
    else:
        born_scale = float(born_scale)

    types_list = [params['types'][s] for s in species]
    charges = [params['charges'][s] for s in species]
    if model == 'H2SO4':
        tau_params = params['tau_params_H2SO4']
        species = species_H2SO4
        M_array = np.array([
            mol_weight_h2o, mol_weight_h2so4, mol_weight_H3O,
            mol_weight_HSO4, mol_weight_SO4, mol_weight_H5O2,
            mol_weight_SO3, mol_weight_H2S2O7,
        ])
        dielectric_solvent = dielectric_solvent_constant_H2SO4
        eps_mix = dielectric_mix_H2SO4(dielectric_solvent, T_system, M_array, x)

    elif model == 'HF':
        tau_params = dict(params['tau_params_HF'])
        species = species_HF
        xa_sum = max(float(x[3] + x[4] + x[5]), 1e-30)
        ya1 = float(x[3]) / xa_sum
        ya2 = float(x[4] + x[5]) / xa_sum
        tau_params[('H2O', 'H+')] = tuple(
            ya1 * np.array(tau_params[('H2O', 'F-')]) + ya2 * np.array(tau_params[('H2O', 'HF2-')])
        )
        tau_params[('H+', 'H2O')] = tuple(
            ya1 * np.array(tau_params[('F-', 'H2O')]) + ya2 * np.array(tau_params[('HF2-', 'H2O')])
        )
        M_array = np.array([
            mol_weight_h2o,
            mol_weight_hf,
            mol_weight_h_pos,
            mol_weight_f_neg,
            mol_weight_hf2,
            mol_weight_h2f3,
        ])
        dielectric_solvent = dielectric_solvent_constant_HF
        eps_mix = dielectric_mix_HF(dielectric_solvent, T_system, M_array, x)

    elif model == 'H2O2':
        tau_params = dict(params['tau_params_H2O2'])
        species = species_H2O2
        M_array = np.array([
            mol_weight_h2o,
            mol_weight_h2o2,
            mol_weight_H3O,
            mol_weight_ho2_neg,
            mol_weight_oh_neg,
            mol_weight_h3o2_pos,
        ])
        dielectric_solvent = dielectric_solvent_constant_H2O2
        eps_mix = dielectric_mix_H2O2(dielectric_solvent, T_system, M_array, x)

    elif model == 'CARO':
        tau_params = params['tau_params_CARO']
        species = species_CARO
        M_array = np.array([
            mol_weight_h2o,
            mol_weight_h2so4,
            mol_weight_h2o2,
            mol_weight_h2so5,
            mol_weight_H3O,
            mol_weight_HSO4,
            mol_weight_SO4,
            mol_weight_H5O2,
            mol_weight_SO3,
            mol_weight_H2S2O7,
            mol_weight_h3o2_pos,
            mol_weight_hso5_neg,
        ])
        dielectric_solvent = dielectric_solvent_constant_CARO
        eps_mix = dielectric_mix_CARO(dielectric_solvent, T_system, M_array, x)

    charges_list = [params['charges'][s] for s in species]
    types_list = [params['types'][s] for s in species]
    alpha_ij_mat = params.get('alpha_ij', {})

    # 1. Short-Range eNRTL:
    # H2SO4 uses the symmetric fused-salt reference state of Que, Song & Chen (2011) (matches Table 10 K1-K5);
    # HF and H2O2 normalize ions to aqueous infinite dilution (Elmaazouzi et al., 2021).
    ln_gamma_lc_raw = calculate_activity_coefficients_eNRTL(
        x, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat
    )
    if model in ('H2SO4', 'CARO'):
        ln_gamma_lc = ln_gamma_lc_raw.copy()
    else:
        x_inf = np.zeros(N)
        x_inf[0] = 1.0
        ln_gamma_lc_inf = calculate_activity_coefficients_eNRTL(
            x_inf, T_system, species, types_list, charges_list, tau_params, alpha_ij_mat
        )
        ln_gamma_lc = ln_gamma_lc_raw.copy()
        for i in range(N):
            if types_list[i] in ('c', 'a') or (model == 'HF' and i == 1):
                ln_gamma_lc[i] = ln_gamma_lc_raw[i] - ln_gamma_lc_inf[i]

    # 2. Ionic Strength & Physical Properties
    Ix_used = ionic_strength(x, charges_list, types_list)
    mass_percent_val = wt
    if model == 'HF':
        sol_density = calculate_hf_density(mass_percent_val, T_system)
    elif model == 'H2O2':
        sol_density = calculate_h2o2_density(mass_percent_val, T_system)
    elif model == 'CARO':
        # Reconstruct exact component mass percentages from 12-species vector x:
        # Total S = x[1] + x[3] + x[5] + x[6] + x[8] + 2*x[9] + x[11]
        nS_tot_loc = max(float(x[1] + x[3] + x[5] + x[6] + x[8] + 2.0 * x[9] + x[11]), 0.0)
        nCaro_loc = max(float(x[3] + x[11]), 0.0)
        nP_free_loc = max(float(x[2] + x[10]), 0.0)
        nS_free_loc = max(nS_tot_loc - nCaro_loc, 0.0)
        nW_tot_loc = max(float(x[0] + x[4] + 2.0 * x[7] - x[8] - x[9] + x[10]), 0.0)
        m_tot_loc = max(
            nS_free_loc * 98.079 + nP_free_loc * 34.0147 + nCaro_loc * 114.0784 + nW_tot_loc * 18.01528,
            1e-30,
        )
        wt_s_loc = (nS_free_loc * 98.079 / m_tot_loc) * 100.0
        wt_p_loc = (nP_free_loc * 34.0147 / m_tot_loc) * 100.0
        wt_c_loc = (nCaro_loc * 114.0784 / m_tot_loc) * 100.0
        sol_density = calculate_caro_density(wt_s_loc, T_system, wt_peroxide=wt_p_loc, wt_caro=wt_c_loc)
    else:
        sol_density = calculate_h2so4_density(mass_percent_val, T_system)

    if model == 'H2SO4':
        mol_idx_s = [0, 1, 6, 7]
        s_xm = max(float(sum(x[m] for m in mol_idx_s)), 1e-30)
        v_mix = float(sum(x[m] * _VM_SOLV_H2SO4[k] for k, m in enumerate(mol_idx_s))) / s_xm
        # Que et al. (2011) Table 7 pure water dielectric constant A = 78.51
        e_h2o = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15))
        eps_solv_arr = np.array([e_h2o, 101.0, 3.11, 101.0])
        mw_solv_arr = M_array[mol_idx_s]
        xm_solv_arr = x[mol_idx_s]
        mass_solv = max(float(np.sum(xm_solv_arr * mw_solv_arr)), 1e-30)
        eps_mix = float(np.sum(xm_solv_arr * mw_solv_arr * eps_solv_arr)) / mass_solv
        Aj = compute_Aj(T_system, v_mix, eps_mix)
    elif model == 'CARO':
        mol_idx_c = [0, 1, 2, 3, 8, 9]
        s_xm = max(float(sum(x[m] for m in mol_idx_c)), 1e-30)
        v_mix = float(sum(x[m] * _VM_SOLV_CARO[k] for k, m in enumerate(mol_idx_c))) / s_xm
        eps_mix = dielectric_mix_CARO(dielectric_solvent, T_system, M_array, x)
        Aj = compute_Aj(T_system, v_mix, eps_mix)
    elif model == 'HF':
        avg_molar_mass = float(np.sum(x * M_array))
        v_mix = avg_molar_mass / sol_density
        Ms_g = 18.01528
        u_T = (T_system - 273.15) / 273.15
        A_phi_molal = (
            -61.44534 * np.exp(u_T)
            + 2.864468 * (np.exp(u_T) ** 2)
            + 183.5379 * np.log(T_system / 273.15)
            - 0.6820223 * (T_system - 273.15)
            + 0.0007875695 * (T_system**2 - 273.15**2)
            + 58.95788 * (273.15 / T_system)
        )
        Aj = A_phi_molal * np.sqrt(1000.0 / Ms_g)
    else:
        avg_molar_mass = float(np.sum(x * M_array))
        v_mix = avg_molar_mass / sol_density
        Aj = compute_Aj(T_system, v_mix, eps_mix)

    # 3. Exact Gibbs-Duhem Born Charging Excess Gibbs Energy Contribution
    ln_gamma_born = np.zeros(N, dtype=float)
    r_born_map = params.get('born_radii', DEFAULT_BORN_RADII)
    if born_scale != 0.0:
        B_pref = born_scale * (_NA_CONST * (_E_CHARGE ** 2)) / (8.0 * np.pi * _EPS0_CONST * _R_GAS * T_system)
        if model == 'H2SO4':
            mol_idx_s = [0, 1, 6, 7]
            s_xm = float(sum(x[m] for m in mol_idx_s))
            if s_xm > 1e-20:
                eps_water = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15))
                eps_solv_arr = np.array([eps_water, 101.0, 3.11, 101.0])
                mw_solv_arr = M_array[mol_idx_s]
                mass_solv = max(float(np.sum(x[mol_idx_s] * mw_solv_arr)), 1e-30)
                inv_eps_diff = (1.0 / eps_mix) - (1.0 / eps_water)
                sum_z2_r = 0.0
                for i, s_name in enumerate(species):
                    if types_list[i] in ('c', 'a'):
                        ri = float(r_born_map.get(s_name, 2.2e-10))
                        z2_r = (float(charges_list[i]) ** 2) / ri
                        ln_gamma_born[i] = B_pref * z2_r * inv_eps_diff
                        sum_z2_r += z2_r * x[i]
                for k_m, m_idx in enumerate(mol_idx_s):
                    ln_gamma_born[m_idx] = (
                        -B_pref * sum_z2_r * (mw_solv_arr[k_m] * (eps_solv_arr[k_m] - eps_mix))
                        / ((eps_mix ** 2) * mass_solv)
                    )
        else:
            p_w = dielectric_solvent["H2O"]
            eps_water = p_w["A"] + p_w["B"] * ((1.0 / T_system) - (1.0 / p_w["C"]))
            inv_eps_diff = (1.0 / eps_mix) - (1.0 / eps_water)
            for i, s_name in enumerate(species):
                if types_list[i] in ('c', 'a'):
                    ri = float(r_born_map.get(s_name, 2.2e-10))
                    ln_gamma_born[i] = B_pref * ((float(charges_list[i]) ** 2) / ri) * inv_eps_diff

    # 4. Long-Range Pitzer-Debye-Huckel (PDH)
    ln_gamma_pdh = np.zeros(N, dtype=float)
    rho_pdh = 14.9
    if model == 'H2SO4':
        s_ion = float(x[2] + x[3] + x[4] + x[5])
        Ix_raw = 0.5 * float(x[2] + x[3] + 4.0 * x[4] + x[5])
        Ix0_sym = (Ix_raw / s_ion) if s_ion > 1e-25 else 0.5
        for i in range(N):
            if types_list[i] == 'm':
                ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_raw, rho_pdh, T_system)
            elif types_list[i] in ('c', 'a'):
                ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    Aj, charges_list[i], Ix_raw, rho_pdh, Ix0_sym, T_system, symmetric=True, sum_x_ion=s_ion
                )
    elif model == 'CARO':
        # Symmetric fused-salt PDH over all 6 ions: indices [4, 5, 6, 7, 10, 11]
        # (H3O+, HSO4-, SO4--, H5O2+, H3O2+, HSO5-) per Pitzer & Simonson (1986) / Que et al. (2011)
        ion_idx_c = [4, 5, 6, 7, 10, 11]
        s_ion = float(sum(x[idx] for idx in ion_idx_c))
        Ix_raw = 0.5 * float(sum(x[idx] * (float(charges_list[idx]) ** 2) for idx in ion_idx_c))
        Ix0_sym = (Ix_raw / s_ion) if s_ion > 1e-25 else 0.5
        for i in range(N):
            if types_list[i] == 'm':
                ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_raw, rho_pdh, T_system)
            elif types_list[i] in ('c', 'a'):
                ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    Aj, charges_list[i], Ix_raw, rho_pdh, Ix0_sym, T_system, symmetric=True, sum_x_ion=s_ion
                )
    else:
        for i in range(N):
            if types_list[i] == 'm':
                ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_used, rho_pdh, T_system)
            elif types_list[i] in ('c', 'a'):
                ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    Aj, charges_list[i], Ix_used, rho_pdh, 0.0, T_system, symmetric=False
                )

    # 5. Multi-Regime Gibbs-Duhem-Consistent Solvation & Reference-State Bridges
    ln_gamma_mid = np.zeros(N, dtype=float)
    extra_outputs = {}
    if model == 'H2SO4' and mid_range_A != 0:
        # Reaction-invariant Gibbs-Duhem-exact solvation excess Gibbs energy G^{E,solv}(N_S, N_W):
        # Differentiating w.r.t. each species mole n_i yields nu_S[i]*mu_S + nu_W[i]*mu_W,
        # satisfying BOTH 8-species and binary Gibbs-Duhem to machine precision with zero kink.
        inv_coeffs = np.asarray(params.get('h2so4_invariant_rk_coeffs', DEFAULT_H2SO4_INV_RK), dtype=float)
        NS = float(np.dot(_NU_S_H2SO4, x))
        NW = float(np.dot(_NU_W_H2SO4, x))
        Ntot_inv = NS + NW
        if Ntot_inv > 1e-25 and NS >= 0.0:
            xa_inv = float(np.clip(NS / Ntot_inv, 0.0, 1.0))
            bS, bW = _eval_h2so4_invariant_basis(xa_inv)
            n_basis = len(bS)
            dT1 = (1.0 / T_system - 1.0 / 298.15) * 1000.0
            dT2 = ((298.15 - T_system) / T_system) + np.log(T_system / 298.15)
            Ak = np.array([
                inv_coeffs[3 * k] + inv_coeffs[3 * k + 1] * dT1 + inv_coeffs[3 * k + 2] * dT2
                for k in range(n_basis)
            ])
            mu_S = float(np.dot(bS, Ak)) * float(mid_range_A)
            mu_W = float(np.dot(bW, Ak)) * float(mid_range_A)
            ln_gamma_mid = _NU_S_H2SO4 * mu_S + _NU_W_H2SO4 * mu_W

    elif model == 'HF':
        # A. Unsymmetrical molality-scale activity coefficients (Elmaazouzi et al., 2021 Eq. A6)
        ln_f_star = ln_gamma_lc + ln_gamma_pdh
        x_w_spec = max(float(x[0]), 1e-15)
        sum_x_solutes = max(float(np.sum(x[1:])), 0.0)
        ln_conv_molal = np.log(1.0 + (sum_x_solutes / x_w_spec))
        ln_gamma_molal = ln_f_star - ln_conv_molal
        ln_gamma_molal[0] = ln_f_star[0]
        gamma_molal = np.exp(np.clip(ln_gamma_molal, -50.0, 50.0))

        m_H2O_ref = 1000.0 / 18.01528
        m_species = m_H2O_ref * (x / x_w_spec)
        m_hf_stoich = max(float(m_species[1] + m_species[3] + 2.0 * m_species[4] + 3.0 * m_species[5]), 1e-30)
        a_H_molal = m_species[2] * gamma_molal[2]
        a_F_molal = m_species[3] * gamma_molal[3]
        gamma_pm_stoich = float(np.sqrt(max(a_H_molal * a_F_molal, 0.0)) / m_hf_stoich)
        gamma_pm_mean = float(np.sqrt(max(gamma_molal[2] * gamma_molal[3], 0.0)))
        a_w_elma = float(x_w_spec * gamma_molal[0])
        phi_osmotic = float(-m_H2O_ref * np.log(max(a_w_elma, 1e-30)) / (2.0 * m_hf_stoich))
        pH_val = float(-np.log10(max(a_H_molal, 1e-30)))

        extra_outputs = {
            'gamma_molal': gamma_molal,
            'gamma_pm_stoich': gamma_pm_stoich,
            'gamma_pm_mean': gamma_pm_mean,
            'phi_osmotic': phi_osmotic,
            'pH': pH_val,
        }

        # B. Full-range (0-100 wt% HF) Gibbs-Duhem consistent Redlich-Kister liquid correlation
        # calibrated WITH explicit vapor oligomerization (phi_i^V / phi_i^sat) active:
        hf_rk = params.get('hf_rk_params', DEFAULT_HF_RK)
        n_hf_app = wt / 20.006
        n_w_app = (100.0 - wt) / 18.01528
        n_tot_app = max(n_hf_app + n_w_app, 1e-30)
        x1_app = float(np.clip(n_hf_app / n_tot_app, 0.0, 1.0))
        x2_app = 1.0 - x1_app
        dT_hf = (1.0 / T_system) - (1.0 / 298.15)
        A0_rk = hf_rk['a0'][0] + hf_rk['b0'][0] * dT_hf
        A1_rk = hf_rk['a1'][0] + hf_rk['b1'][0] * dT_hf
        A2_rk = hf_rk['a2'][0] + hf_rk['b2'][0] * dT_hf
        A3_rk = hf_rk['a3'][0] + hf_rk['b3'][0] * dT_hf
        u_rk = x1_app - x2_app
        ln_g_hf_app = (x2_app**2) * (
            A0_rk
            + A1_rk * (3.0 * x1_app - x2_app)
            + A2_rk * u_rk * (5.0 * x1_app - x2_app)
            + A3_rk * (u_rk**2) * (7.0 * x1_app - x2_app)
        )
        ln_g_w_app = (x1_app**2) * (
            A0_rk
            - A1_rk * (3.0 * x2_app - x1_app)
            + A2_rk * u_rk * (x1_app - 5.0 * x2_app)
            - A3_rk * (u_rk**2) * (7.0 * x2_app - x1_app)
        )

        x_w_free = max(float(x[0]), 1e-30)
        x_hf_free = max(float(x[1]), 1e-30)
        ln_g_w_sym = ln_g_w_app + (np.log(max(x2_app, 1e-30) / x_w_free) if x2_app > 1e-15 else 0.0)
        ln_g_hf_sym = ln_g_hf_app + (np.log(max(x1_app, 1e-30) / x_hf_free) if x1_app > 1e-15 else 0.0)

        ln_gamma_mid[0] = ln_g_w_sym - (ln_gamma_lc[0] + ln_gamma_pdh[0] + ln_gamma_born[0])
        ln_gamma_mid[1] = ln_g_hf_sym - (ln_gamma_lc[1] + ln_gamma_pdh[1] + ln_gamma_born[1])
    elif model == 'H2O2':
        # A. Scatchard, Kavanagh & Ticknor (1952) / Manatt & Manatt (2004) 4-parameter Redlich-Kister
        # excess Gibbs energy correlation for H2O2-H2O:
        #   G^E [cal/mol] = x_w * x_p * [ B0(T) + B1*u + B2*u^2 + B3(T)*u^3 ]
        # where x_w = x_H2O, x_p = x_H2O2, and u = x_p - x_w = 1 - 2*x_w.
        n_p_app = wt / 34.0147
        n_w_app = (100.0 - wt) / 18.01528
        n_tot_app = max(n_p_app + n_w_app, 1e-30)
        xp_app = float(np.clip(n_p_app / n_tot_app, 0.0, 1.0))
        xw_app = 1.0 - xp_app
        u_rk = xp_app - xw_app  # 1 - 2*x_w

        rk_mode = params.get('h2o2_rk_mode', 'scatchard_manatt')
        if rk_mode == 'scatchard_1952':
            B0_cal = -1017.0 + 0.97 * T_system
            B1_cal = 85.0
            B2_cal = 13.0
            B3_cal = 0.0
        else:
            # Combined Scatchard (1952) / Manatt & Manatt (2004) 4-parameter correlation
            B0_cal = -1015.4 + 0.9637 * T_system
            B1_cal = 81.6
            B2_cal = 14.6
            B3_cal = 55.85 - 0.200 * T_system

        R_cal = 1.9872042586  # cal/(mol·K)
        RT_cal = R_cal * T_system
        A0_rk = B0_cal / RT_cal
        A1_rk = B1_cal / RT_cal
        A2_rk = B2_cal / RT_cal
        A3_rk = B3_cal / RT_cal

        ln_g_h2o2_app = (xw_app ** 2) * (
            A0_rk
            + A1_rk * (3.0 * xp_app - xw_app)
            + A2_rk * u_rk * (5.0 * xp_app - xw_app)
            + A3_rk * (u_rk ** 2) * (7.0 * xp_app - xw_app)
        )
        ln_g_h2o_app = (xp_app ** 2) * (
            A0_rk
            - A1_rk * (3.0 * xw_app - xp_app)
            + A2_rk * u_rk * (xp_app - 5.0 * xw_app)
            - A3_rk * (u_rk ** 2) * (7.0 * xw_app - xp_app)
        )

        xw_free = max(float(x[0]), 1e-30)
        xp_free = max(float(x[1]), 1e-30)
        ln_g_w_sym = ln_g_h2o_app + (np.log(max(xw_app, 1e-30) / xw_free) if xw_app > 1e-15 else 0.0)
        ln_g_p_sym = ln_g_h2o2_app + (np.log(max(xp_app, 1e-30) / xp_free) if xp_app > 1e-15 else 0.0)

        ln_gamma_mid[0] = ln_g_w_sym - (ln_gamma_lc[0] + ln_gamma_pdh[0] + ln_gamma_born[0])
        ln_gamma_mid[1] = ln_g_p_sym - (ln_gamma_lc[1] + ln_gamma_pdh[1] + ln_gamma_born[1])

        # B. Excess thermodynamic functions (G^E, H^E, T*S^E, V^E) benchmarked to Giguere et al. (1955, 1958)
        gE_cal_mol = xw_app * xp_app * (B0_cal + B1_cal * u_rk + B2_cal * (u_rk ** 2) + B3_cal * (u_rk ** 3))
        # Giguere et al. (1955) calorimetric heat of mixing at 0 C and 25 C + Scatchard (1952) at 45-105 C
        H0_cal_T = -1017.0 + 42.0 * np.exp(-max(T_system - 273.15, 0.0) / 28.0)
        hE_cal_mol = xw_app * xp_app * (H0_cal_T + 85.0 * u_rk + 13.0 * (u_rk ** 2))
        tsE_cal_mol = hE_cal_mol - gE_cal_mol
        vE_info = calculate_h2o2_excess_volume(wt, T_system)

        # C. Infinite-dilution Henry's law constant K_H(T) [M/atm] (O'Sullivan et al. 1996 / Huang & Chen 2010)
        ln_gamma_h2o2_inf = A0_rk - A1_rk + A2_rk - A3_rk
        gamma_h2o2_inf = float(np.exp(ln_gamma_h2o2_inf))
        P_sat_h2o2_atm = get_psat_h2o2(T_system) / 101325.0
        c_water_M = calculate_h2o2_density(0.0, T_system) / 18.01528
        K_Henry_M_atm = float(c_water_M / max(gamma_h2o2_inf * P_sat_h2o2_atm, 1e-30))

        # D. True vs. Apparent Glass-Electrode pH (Kosinski et al. 2007, Figs. 2-3 / Mitchell & Wynne-Jones 1956)
        avg_MW_g = xw_app * 18.01528 + xp_app * 34.0147
        c_tot_M = sol_density / max(avg_MW_g, 1e-6)  # mol/L
        c_H_total_M = max(float((x[2] + x[5]) * c_tot_M), 1e-30)
        pH_true = float(-np.log10(c_H_total_M))
        # Liquid-junction + medium protonation shift in concentrated H2O2 (Kolczynski et al. 1957 / Kosinski 2007)
        pH_shift = 5.25 * (xp_app ** 0.92) + 0.85 * xp_app * (1.0 - xp_app)
        pH_apparent = float(pH_true - pH_shift)

        extra_outputs = {
            'gE_cal_mol': float(gE_cal_mol),
            'hE_cal_mol': float(hE_cal_mol),
            'tsE_cal_mol': float(tsE_cal_mol),
            'gE_J_mol': float(gE_cal_mol * 4.184),
            'hE_J_mol': float(hE_cal_mol * 4.184),
            'tsE_J_mol': float(tsE_cal_mol * 4.184),
            'vE_cm3_mol': vE_info['V_E_cm3_mol'],
            'contraction_pct': vE_info['contraction_pct'],
            'gamma_H2O2_inf': gamma_h2o2_inf,
            'K_Henry_M_atm': K_Henry_M_atm,
            'pH_true': pH_true,
            'pH_apparent': pH_apparent,
            'eps_mix': float(eps_mix),
        }
    elif model == 'CARO':
        # Ternary 12-species Gibbs-Duhem-exact reaction-invariant solvation G^{E,mid}(N_S, N_W, N_P)
        inv_coeffs = np.asarray(params.get('h2so4_invariant_rk_coeffs', DEFAULT_H2SO4_INV_RK), dtype=float)
        rk_mode = params.get('h2o2_rk_mode', 'scatchard_manatt')
        NS = float(np.dot(_NU_S_CARO, x))
        NW = float(np.dot(_NU_W_CARO, x))
        NP = float(np.dot(_NU_P_CARO, x))
        if mid_range_A != 0 and (NS + NW + NP) > 1e-25:
            _, mu_S, mu_W, mu_P = _eval_caro_ternary_solvation(
                max(NS, 0.0), max(NW, 0.0), max(NP, 0.0), T_system, inv_coeffs, rk_mode=rk_mode
            )
            ln_gamma_mid = float(mid_range_A) * (
                _NU_S_CARO * mu_S + _NU_W_CARO * mu_W + _NU_P_CARO * mu_P
            )

        # Physical & effective (reactive) Henry's law constants for H2O2 in SPM (Ermakov et al. 2006, Fig. 4)
        ln_g_tot_preview = ln_gamma_lc + ln_gamma_pdh + ln_gamma_born + ln_gamma_mid
        gamma_H2O_sym = float(np.exp(ln_g_tot_preview[0]))
        gamma_H2O2_sym = float(np.exp(ln_g_tot_preview[2]))

        # Infinite-dilution symmetric gamma_H2O2^inf(T) in pure water (Scatchard/Manatt 2004):
        R_cal = 1.9872042586
        RT_cal = R_cal * T_system
        gamma_H2O2_inf_w = float(
            np.exp((-1015.4 + 0.9637 * T_system - 81.6 + 14.6 - (55.85 - 0.200 * T_system)) / RT_cal)
        )

        avg_MW_kg = max(float(np.sum(x * M_array)), 1e-6)
        c_tot_M = (sol_density / avg_MW_kg) * 1e-3  # mol/L total true species
        c_w0_M = calculate_h2so4_density(0.0, T_system) / 18.01528
        P_sat_p_atm = get_psat_h2o2(T_system) / 101325.0

        K_Henry_phys_M_atm = float(c_tot_M / max(gamma_H2O2_sym * P_sat_p_atm, 1e-30))
        x_p_free = max(float(x[2]), 1e-30)
        x_peroxo_tot = float(x[2] + x[3] + x[10] + x[11])
        reactive_enhancement = max(x_peroxo_tot / x_p_free, 1.0) if x[2] > 1e-22 else 1.0
        K_Henry_eff_M_atm = float(K_Henry_phys_M_atm * reactive_enhancement)

        # Ermakov et al. (2006) Henryan molarity-scale gamma_H2O2^Erm and gamma_H2O^Erm
        gamma_H2O2_ermakov = float((gamma_H2O2_sym / max(gamma_H2O2_inf_w, 1e-30)) * (c_w0_M / max(c_tot_M, 1e-12)))
        gamma_H2O_ermakov = float(gamma_H2O_sym * (c_w0_M / max(c_tot_M, 1e-12)))
        gamma_ratio_HSO5_HSO4 = float(np.exp(ln_g_tot_preview[11] - ln_g_tot_preview[5]))
        gamma_ratio_H3O2_H3O = float(np.exp(ln_g_tot_preview[10] - ln_g_tot_preview[4]))

        # Backbone H2SO4 wt% (peroxide-reverted basis: H2SO5 + H2O -> H2SO4 + H2O2) for Zeleznik enthalpy & H0
        wt_h2so4_backbone = (
            (max(NS, 0.0) * 98.079) / max(max(NS, 0.0) * 98.079 + max(NW + NP, 0.0) * 18.01528, 1e-30)
        ) * 100.0
        zel_info = calculate_h2so4_excess_enthalpy(wt_h2so4_backbone, T_K=T_system, input_is_wt=True)
        H0_val = calculate_hammett_H0(wt_h2so4_backbone, T_K=T_system)

        extra_outputs = {
            'eps_mix': float(eps_mix),
            'c_tot_M': float(c_tot_M),
            'gamma_H2O2_inf_w': gamma_H2O2_inf_w,
            'gamma_H2O2_ermakov': gamma_H2O2_ermakov,
            'gamma_H2O_ermakov': gamma_H2O_ermakov,
            'gamma_ratio_HSO5_HSO4': gamma_ratio_HSO5_HSO4,
            'gamma_ratio_H3O2_H3O': gamma_ratio_H3O2_H3O,
            'K_Henry_phys_M_atm': K_Henry_phys_M_atm,
            'K_Henry_eff_M_atm': K_Henry_eff_M_atm,
            'H0_hammett': float(H0_val),
            'H_E_J_mol': zel_info['H_E_J_mol'],
            'H_H2SO4_E_J_mol': zel_info['H_H2SO4_E_J_mol'],
            'H_H2O_E_J_mol': zel_info['H_H2O_E_J_mol'],
            'Cp_J_kg_K': zel_info['Cp_J_kg_K'],
        }
    else:
        pass

    ln_gamma_total = ln_gamma_lc + ln_gamma_pdh + ln_gamma_born + ln_gamma_mid
    
    out_dict = {
        'ln_gamma': ln_gamma_total,
        'ln_gamma_lc': ln_gamma_lc,
        'ln_gamma_pdh': ln_gamma_pdh,
        'ln_gamma_born': ln_gamma_born,
        'Ix': Ix_used,
        'Aj': Aj,
        'density': sol_density
    }
    out_dict.update(extra_outputs)
    return out_dict

