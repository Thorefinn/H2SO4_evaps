import numpy as np
from acid_vle.properties import calculate_h2so4_density
from acid_vle.properties import mol_weight_h2o, mol_weight_h2so4



def h2so4_mole_fraction(mass_percent:float, T_system:float)-> dict:
    """
    Calculate mole fractions and absolute moles of H2SO4 and H2O in a solution.

    Parameters:
    -----------
    mass_percent : float
        Mass percentage of H2SO4 in solution (0-100).
    volume_L : float, optional
        Volume of the solution in liters. Required if you want absolute moles.
    density_g_per_mL : float, optional
        Density of the solution in Kg/m3. Required with volume_L to get absolute moles.

    Returns:
    --------
    results : dict
        Contains mole fractions (H2SO4, H2O) and, if volume & density given, absolute moles.
    """
    # for k, v in enumerate(**kargs):
   
    # Constants
    M_H2SO4 = mol_weight_h2so4   # kg/mol
    M_H2O   = mol_weight_h2o    # kg/mol

    ## Mass fractions
    w_h2so4 = mass_percent / 100.0
    w_h2o   = 1 - w_h2so4

    volume_m3 = thickness_to_volof_liquid(0.00025)

    # Density of H2SO4 
    density_sol = calculate_h2so4_density(mass_percent, T_system) # kg/m3 
    # print( type(density_sol), type(volume_m3)  )
    # print(density_sol*volume_m3  )
    mass_sol = density_sol * volume_m3 # kg 
    
    mass_h2SO4 = mass_sol * (w_h2so4)
    mass_h2o = mass_sol * (w_h2o)



    # Absolute moles of H2O
    n_h2o = mass_h2o / mol_weight_h2o
    n_h2so4 = mass_h2SO4 / mol_weight_h2so4

    # Total moles and mole fractions
    total_moles = n_h2so4 + n_h2o
    x_h2so4 = n_h2so4 / total_moles
    x_h2o   = 1 - x_h2so4

    # Concentrations (mol/l)
    mass = n_h2so4 * M_H2SO4 + n_h2o * M_H2O  # total mass in kg
    density = mass / (volume_m3 / 1000)  # density in kg/m
    volume_m3 = mass / density  # volume in m3
    # volume_m3 = volume_m3 * 1000  # volume in L
    # conc in volume m3
    c_h2so4 = n_h2so4 / volume_m3
    c_h2o   = n_h2o / volume_m3

    
    return {
        "moles_H2SO4": n_h2so4,
        "moles_H2O": n_h2o,
        "mole_fraction_H2SO4": x_h2so4,
        "mole_fraction_H2O": x_h2o,
        "concentration_H2SO4_M": c_h2so4,
        "concentration_H2O_M": c_h2o
    }


def thickness_to_volof_liquid(thickness):
    volume = thickness * np.pi * 0.15 * 0.15 # m3
    return volume


def water_mole_fraction(T_C, RH=0.4, P_total=101325):
    """
    Calculate mole fraction of water vapor and dry air in moist air.

    Parameters:
    -----------
    T_C : float
        Temperature in Celsius
    RH : float
        Relative humidity (0-1)
    P_total : float
        Total pressure of air [Pa] (default: 1 atm = 101325 Pa)

    Returns:
    --------
    y_H2O : float
        Mole fraction of water vapor in air
    y_air : float
        Mole fraction of dry air
    """
    # Antoine coefficients for water 
    A, B, C = 8.14019, 1810.94, 244.485
    
    # Saturation vapor pressure in mmHg
    P_sat_mmHg = 10 ** (A - B / (C + (T_C-273)))  # T_C in °C
    # Convert to Pa
    P_sat = P_sat_mmHg * 133.322
    
    # Partial pressure of water vapor
    P_H2O = RH * P_sat
    
    # Mole fraction
    y_H2O = P_H2O / P_total
    y_air = 1 - y_H2O
    
    return y_H2O, y_air


# reynolds number
def reynolds_number_radial(density , rpm , diameter , viscosity): # Diameter here is the charecteristic length
    velocity_radian = rpm * 2 * np.pi/ 60 # radial velocity
    velocity = velocity_radian * diameter /2
    return (density * velocity * diameter / viscosity)

# schmidt number
def scmidt_number(viscosity , density , diffusivity):
    return viscosity / (density * diffusivity)