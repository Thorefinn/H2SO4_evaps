import numpy as np
from properties import calculate_h2so4_density, calculate_hf_density, calculate_h2o2_density
from constants import mol_weight_h2so4, mol_weight_h2o, mol_weight_hf, mol_weight_h2o2


def h2so4_mole_fraction(
    mass_percent: float,
    T_system: float,
    thickness: float = 0.00025,
    model: str = 'H2SO4',
    diameter: float = 0.30,
) -> dict:
    """
    Calculate mole fractions and absolute moles of acid (H2SO4, HF, or H2O2) and H2O in a solution.

    Parameters:
    -----------
    mass_percent : float
        Mass percentage of acid in solution (0-100).
    T_system : float
        Temperature of the solution in Kelvin.
    thickness : float, optional
        Liquid film thickness in meters (default: 0.00025 m).
    model : str, optional
        Acid model ('H2SO4', 'HF', or 'H2O2').
    diameter : float, optional
        Wafer/substrate diameter in meters (default: 0.30 m = 300 mm wafer).

    Returns:
    --------
    results : dict
        Contains mole fractions, absolute moles [mol], and molar concentrations [mol/m^3].
    """
    if model == 'HF':
        M_acid = mol_weight_hf   # kg/mol
        density_sol = calculate_hf_density(mass_percent, T_system)  # kg/m3
    elif model == 'H2O2':
        M_acid = mol_weight_h2o2  # kg/mol
        density_sol = calculate_h2o2_density(mass_percent, T_system)  # kg/m3
    else:
        M_acid = mol_weight_h2so4  # kg/mol
        density_sol = calculate_h2so4_density(mass_percent, T_system)  # kg/m3

    M_H2O = mol_weight_h2o  # kg/mol

    # Mass fractions
    w_acid = np.clip(mass_percent / 100.0, 0.0, 1.0)
    w_h2o  = 1.0 - w_acid

    volume_m3 = thickness_to_volof_liquid(thickness, diameter=diameter)
    mass_sol = density_sol * volume_m3  # kg

    mass_acid = mass_sol * w_acid
    mass_h2o  = mass_sol * w_h2o

    # Absolute moles [mol]
    n_h2o  = mass_h2o / M_H2O
    n_acid = mass_acid / M_acid

    # Total moles and mole fractions
    total_moles = n_acid + n_h2o
    x_acid = n_acid / total_moles if total_moles > 0 else 0.0
    x_h2o  = 1.0 - x_acid

    # Molar concentrations [mol/m^3]
    c_acid = n_acid / volume_m3 if volume_m3 > 0 else 0.0
    c_h2o  = n_h2o / volume_m3 if volume_m3 > 0 else 0.0

    return {
        "moles_H2SO4": n_acid,
        "moles_H2O": n_h2o,
        "mole_fraction_H2SO4": x_acid,
        "mole_fraction_H2O": x_h2o,
        "concentration_H2SO4_M": c_acid,
        "concentration_H2SO4": c_acid,
        "concentration_H2O_M": c_h2o,
        "volume_m3": volume_m3,
        "density_kg_m3": density_sol
    }


def thickness_to_volof_liquid(thickness, diameter: float = 0.30):
    """Calculate cylindrical liquid film volume V = (pi / 4) * diameter^2 * thickness [m^3]."""
    area_wafer = 0.25 * np.pi * (float(diameter) ** 2)
    return float(thickness) * area_wafer


def water_mole_fraction(T_K, RH=0.01, P_total=101325.0):
    """
    Calculate mole fraction of water vapor and dry air in moist air.

    Parameters:
    -----------
    T_K : float
        Gas temperature in Kelvin (values < 200 are interpreted as Celsius for backwards safety).
    RH : float
        Relative humidity in [0, 1] (default: 0.01 for cleanroom purge air).
    P_total : float
        Total pressure of air [Pa] (default: 101325.0 Pa).

    Returns:
    --------
    y_H2O : float
        Mole fraction of water vapor in air
    y_air : float
        Mole fraction of dry air
    """
    T_val = float(T_K)
    temp_C = (T_val - 273.15) if T_val >= 200.0 else T_val

    A, B, C = 8.14019, 1810.94, 244.485
    P_sat_mmHg = 10.0 ** (A - B / (C + temp_C))
    P_sat = P_sat_mmHg * 133.322368

    P_H2O = float(np.clip(RH, 0.0, 1.0)) * P_sat
    y_H2O = min(P_H2O / max(float(P_total), 1e-6), 0.999)
    y_air = 1.0 - y_H2O

    return float(y_H2O), float(y_air)


# reynolds number
def reynolds_number_radial(density , rpm , diameter , viscosity): # Diameter here is the charecteristic length
    velocity_radian = rpm * 2 * np.pi/ 60 # radial velocity
    velocity = velocity_radian * diameter /2
    return (density * velocity * diameter / viscosity)

# schmidt number
def scmidt_number(viscosity , density , diffusivity):
    return viscosity / (density * diffusivity)