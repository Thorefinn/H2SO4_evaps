import numpy as np


def ln_gamma_PDH_molecular(Aj, Ix, F=14.9, T_system=298.15):
    """
    Calculates Pitzer-Debye-Huckel (PDH) contribution for molecular species m (solvents).

    From G^{E,PDH}/RT = -n_t * (4 * A_x * I_x / rho) * ln(1 + rho * I_x^(1/2)),
    differentiating w.r.t. neutral solvent moles n_m (dI_x/dn_m = -I_x / n_t) gives:
        ln(gamma_m^{PDH}) = + (2 * A_x * I_x^(3/2)) / (1 + rho * I_x^(1/2)) >= 0
    (Pitzer 1980; Song & Chen 2009 Eq. 20; Que et al. 2011 Eq. 20).
    """
    if Ix <= 1e-14:
        return 0.0

    sqrt_Ix = np.sqrt(Ix)
    rho = float(F) if (F is not None and F > 2.0) else 14.9
    numerator = 2.0 * Aj * (Ix ** 1.5)
    denominator = 1.0 + rho * sqrt_Ix
    return float(numerator / denominator)


def ln_gamma_PDH_ionic(Aj, zi, Ix, F=14.9, I0x=0.0, T_system=298.15, symmetric=False, sum_x_ion=0.0):
    """
    Calculates Pitzer-Debye-Huckel (PDH) contribution for ionic species i on the
    mole-fraction scale (preserving exact Euler homogeneity and Gibbs-Duhem).

    - Unsymmetric reference state (symmetric=False, x_H2O -> 1):
        ln(gamma_i^{PDH,*}) = -A_x * [ (2 * z_i^2 / rho) * ln(1 + rho * I_x^(1/2))
                                       + (z_i^2 * I_x^(1/2) - 2 * I_x^(3/2)) / (1 + rho * I_x^(1/2)) ]
    - Symmetric fused-salt reference state (symmetric=True, x_m -> 0, Que et al. 2011 Eq. 21):
        Subtracts the pure fused-salt reference at I_x^0 including n * d(I_x^0)/dn_i.
    """
    rho = float(F) if (F is not None and F > 2.0) else 14.9
    zi2 = float(zi) ** 2

    if not symmetric:
        if Ix <= 1e-14:
            return 0.0
        sqrt_Ix = np.sqrt(Ix)
        term_log = (2.0 * zi2 / rho) * np.log(1.0 + rho * sqrt_Ix)
        term_rat = (zi2 * sqrt_Ix - 2.0 * (Ix ** 1.5)) / (1.0 + rho * sqrt_Ix)
        return float(-Aj * (term_log + term_rat))

    Ix_eff = max(float(Ix), 0.0)
    sqrt_Ix = np.sqrt(Ix_eff)
    Ix0_eff = max(float(I0x), 0.5)
    sqrt_Ix0 = np.sqrt(Ix0_eff)

    term_log = (2.0 * zi2 / rho) * np.log((1.0 + rho * sqrt_Ix) / (1.0 + rho * sqrt_Ix0))
    term_rat = (zi2 * sqrt_Ix - 2.0 * (Ix_eff ** 1.5)) / (1.0 + rho * sqrt_Ix)
    if sum_x_ion > 1e-20 and Ix_eff > 0.0:
        dIx0_term = (
            (2.0 * Ix_eff / sqrt_Ix0)
            / (1.0 + rho * sqrt_Ix0)
            * ((0.5 * zi2 - Ix0_eff) / sum_x_ion)
        )
    else:
        dIx0_term = 0.0

    return float(-Aj * (term_log + term_rat - dIx0_term))
