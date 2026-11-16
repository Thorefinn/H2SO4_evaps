import numpy as np
from constants import mol_weight_air, mol_weight_h2so4, mol_weight_h2o, dif_vol
from utils import water_mole_fraction, reynolds_number_radial, scmidt_number

def D_ij(T, P):
    """
    Calculation of binary gas diffusion coefficients [cm^2/s] using
    the Fuller-Schettler-Giddings correlation for pairs:
    0: Air - H2SO4
    1: Air - H2O
    2: H2SO4 - H2O
    """
    Dij = np.empty(3)
    M_mass_g = np.multiply(np.array([mol_weight_air, mol_weight_h2so4, mol_weight_h2o]), 1000.0)

    # 0: Interaction of Air (0) and H2SO4 (1)
    Dij[0] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[0]) + (1.0 / M_mass_g[1]))**0.5)) / (
        (P / 101325.0) * (((dif_vol[0]**(1.0 / 3.0)) + (dif_vol[1]**(1.0 / 3.0)))**2)
    )
    # 1: Interaction of Air (0) and H2O (2)
    Dij[1] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[0]) + (1.0 / M_mass_g[2]))**0.5)) / (
        (P / 101325.0) * (((dif_vol[0]**(1.0 / 3.0)) + (dif_vol[2]**(1.0 / 3.0)))**2)
    )
    # 2: Interaction of H2SO4 (1) and H2O (2)
    Dij[2] = ((1e-3 * (T**1.75)) * (((1.0 / M_mass_g[1]) + (1.0 / M_mass_g[2]))**0.5)) / (
        (P / 101325.0) * (((dif_vol[1]**(1.0 / 3.0)) + (dif_vol[2]**(1.0 / 3.0)))**2)
    )

    return Dij


def Dif_imix(y, T, P_tot):
    """
    Calculation of effective mixture diffusion coefficients [m^2/s] using Blanc's law.
    y = [y_air, y_H2SO4, y_H2O]
    """
    # Convert cm^2/s to m^2/s
    Dij = np.multiply(D_ij(T, P_tot), 1e-4)
    D_imix = np.empty(3)

    # Air (0) in mixture
    denom_0 = y[1] / Dij[0] + y[2] / Dij[1]
    D_imix[0] = (1.0 - y[0]) / denom_0 if denom_0 > 1e-30 else Dij[1]

    # H2SO4 (1) in mixture
    denom_1 = y[0] / Dij[0] + y[2] / Dij[2]
    D_imix[1] = (1.0 - y[1]) / denom_1 if denom_1 > 1e-30 else Dij[0]

    # H2O (2) in mixture
    denom_2 = y[0] / Dij[1] + y[1] / Dij[2]
    D_imix[2] = (1.0 - y[2]) / denom_2 if denom_2 > 1e-30 else Dij[1]

    return D_imix


# Mass transfer coefficient for laminar or turbulent spinning disk
def mass_transfer_coefficient(density, rpm, diameter, viscosity, T_air, P_air, mode="lam disk", component="H2O"):
    """
    Calculates convective gas-phase mass transfer coefficient k_c [m/s].
    """
    y_H2O, y_air = water_mole_fraction(T_air, RH=0.01, P_total=P_air)
    y_H2SO4 = 0.0
    y = np.array([y_air, y_H2SO4, y_H2O])  # [air, H2SO4, H2O]

    D_mix = Dif_imix(y, T_air, P_air)
    d_i_gas = D_mix[1] if component == "H2SO4" else D_mix[2]

    if mode == "Turb spin":
        N_reynolds = reynolds_number_radial(density, rpm, diameter, viscosity)
        N_schmidt = scmidt_number(viscosity, density, d_i_gas)
        k_mtc = (5.6 * (N_reynolds ** 1.1) * (N_schmidt ** (1.0 / 3.0))) * d_i_gas / diameter
    elif mode == "lam disk":
        k_mtc = (8.0 / np.pi) * (d_i_gas / diameter)
    else:
        raise ValueError(f"Unknown mass transfer mode: {mode}")

    return k_mtc
