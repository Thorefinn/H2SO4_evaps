"""
Gas-phase chemical equilibria and non-ideal equations of state for reactive acid vapors.

Implements:
1. Gas-phase sulfuric acid thermal dissociation equilibrium:
       H2SO4(g) <=> H2O(g) + SO3(g)
   following Gmitro & Vermeulen (1964, AIChE J. 10, 740 / UCRL-10886 Eq. 25),
   Bodenstein & Katayama (1909), and Que, Song & Chen (2011, J. Chem. Eng. Data 56, 963).
2. Redlich-Kwong (RK) pure saturation and vapor-mixture fugacity coefficients for
   the ternary reactive vapor [H2SO4, H2O, SO3] (Que et al., 2011 Table 6).
3. Supercritical Aspen-style PLXANT vapor-pressure extrapolation for SO3 above Tc = 490.85 K.
"""

import numpy as np

R_GAS = 8.314462618  # J/(mol·K)

# Que et al. (2011) Table 6 Redlich-Kwong critical parameters
RK_PARAMS = {
    "H2O": {"Tc": 647.096, "Pc": 22.064e6},
    "H2SO4": {"Tc": 925.0, "Pc": 6.400e6},
    "SO3": {"Tc": 490.85, "Pc": 8.210e6},
}


def get_psat_h2so4_que(T_K):
    """
    Pure liquid H2SO4 vapor pressure [Pa] from Que, Song & Chen (2011), Table 2 Eq. (50).
    """
    T = float(np.clip(T_K, 250.0, 900.0))
    ln_p = 36.725 - (9544.7 / T) + 0.00022 * T - 1.8261 * np.log(T)
    return float(np.exp(ln_p))


def get_psat_so3_que(T_K):
    """
    Pure liquid SO3 reference vapor pressure [Pa] from Que, Song & Chen (2011), Table 2,
    with smooth supercritical tangent extrapolation in ln(P) vs. 1/T above 0.96 * Tc
    (preventing divergence of the C6 * T^6 DIPPR term above Tc = 490.85 K).
    """
    T = float(np.clip(T_K, 250.0, 900.0))
    Tc = 490.85
    T_match = 1.01 * Tc

    def _ln_p_sub(t):
        return 180.99 - (12060.0 / t) - 22.839 * np.log(t) + 7.235e-17 * (t ** 6)

    if T <= T_match:
        return float(np.exp(_ln_p_sub(T)))

    dlnp_dT = (12060.0 / (T_match ** 2)) - (22.839 / T_match) + 6.0 * 7.235e-17 * (T_match ** 5)
    slope_inv_T = -(T_match ** 2) * dlnp_dT
    ln_p = _ln_p_sub(T_match) + slope_inv_T * ((1.0 / T) - (1.0 / T_match))
    return float(np.exp(ln_p))


def calculate_h2so4_gas_dissociation_kp(T_K):
    """
    Equilibrium constant Kp(T) [Pa] for gas-phase sulfuric acid dissociation:
        H2SO4(g) <=> H2O(g) + SO3(g),   Kp = (f_H2O * f_SO3) / f_H2SO4

    Source: Gmitro & Vermeulen (1964), Eq. (25), calibrated to Bodenstein & Katayama (1909)
    and Giguere spectroscopic free-energy functions.
    """
    T = float(np.clip(T_K, 250.0, 1000.0))
    ln_kp_atm = (
        -6.71464 * np.log(298.15 / T)
        - (8.10161e4 / (T ** 2))
        - (9643.04 / T)
        + 14.74965
        - 9.45779e-3 * T
        + 2.19062e-6 * (T ** 2)
    )
    return float(np.exp(ln_kp_atm) * 101325.0)


def calculate_rk_pure_fugacity_coeff(component, T_K, P_Pa):
    """
    Pure-component vapor fugacity coefficient phi_i^0(T, P) from the Redlich-Kwong EOS
    (Que, Song & Chen, 2011 Eq. 2 & Table 6).
    """
    T = float(max(T_K, 200.0))
    P = float(max(P_Pa, 1e-12))
    props = RK_PARAMS[component]
    Tc, Pc = props["Tc"], props["Pc"]

    a = 0.42748023 * (R_GAS ** 2) * (Tc ** 2.5) / Pc
    b = 0.08664035 * R_GAS * Tc / Pc
    A = a * P / ((R_GAS ** 2) * (T ** 2.5))
    B = b * P / (R_GAS * T)

    roots = np.roots([1.0, -1.0, A - B - (B ** 2), -A * B])
    real_roots = np.sort(np.real(roots[np.isclose(np.imag(roots), 0.0, atol=1e-7)]))
    Z = float(real_roots[-1]) if real_roots.size > 0 else 1.0
    Z = max(Z, B + 1e-12)

    ln_phi = (Z - 1.0) - np.log(Z - B) - (A / max(B, 1e-30)) * np.log(1.0 + B / Z)
    return float(np.exp(np.clip(ln_phi, -15.0, 15.0)))


def calculate_rk_mixture_fugacity_coeffs(T_K, P_Pa, y_vec, components=("H2SO4", "H2O", "SO3")):
    """
    Mixture partial fugacity coefficients phi_i^V(T, P, y) from the Redlich-Kwong EOS
    (Que, Song & Chen, 2011 Eq. 1 & Table 6).
    """
    T = float(max(T_K, 200.0))
    P = float(max(P_Pa, 1e-12))
    y = np.asarray(y_vec, dtype=float)
    y_sum = float(np.sum(y))
    if y_sum <= 0.0:
        return np.ones(len(components), dtype=float)
    y = y / y_sum

    n_c = len(components)
    a_i = np.zeros(n_c)
    b_i = np.zeros(n_c)
    for idx, comp in enumerate(components):
        Tc = RK_PARAMS[comp]["Tc"]
        Pc = RK_PARAMS[comp]["Pc"]
        a_i[idx] = 0.42748023 * (R_GAS ** 2) * (Tc ** 2.5) / Pc
        b_i[idx] = 0.08664035 * R_GAS * Tc / Pc

    aij = np.sqrt(np.outer(a_i, a_i))
    a_mix = float(y @ aij @ y)
    b_mix = float(np.dot(y, b_i))
    if a_mix <= 0.0 or b_mix <= 0.0:
        return np.ones(n_c, dtype=float)

    A = a_mix * P / ((R_GAS ** 2) * (T ** 2.5))
    B = b_mix * P / (R_GAS * T)

    roots = np.roots([1.0, -1.0, A - B - (B ** 2), -A * B])
    real_roots = np.sort(np.real(roots[np.isclose(np.imag(roots), 0.0, atol=1e-7)]))
    Z = float(real_roots[-1]) if real_roots.size > 0 else 1.0
    Z = max(Z, B + 1e-12)

    phi = np.ones(n_c, dtype=float)
    log_term = np.log(1.0 + B / Z)
    for idx in range(n_c):
        sum_y_aij = float(np.dot(y, aij[idx]))
        ln_phi_i = (
            (b_i[idx] / b_mix) * (Z - 1.0)
            - np.log(Z - B)
            - (A / max(B, 1e-30)) * ((2.0 * sum_y_aij / a_mix) - (b_i[idx] / b_mix)) * log_term
        )
        phi[idx] = float(np.exp(np.clip(ln_phi_i, -15.0, 15.0)))
    return phi
