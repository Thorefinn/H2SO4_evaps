import numpy as np

# initial condition

R = 8.314462618  # J/(mol·K)

conc_h2so4_final = 86 # wt%

# properties 'H2O':'m','H2SO4':'m','H3O+':'c','HSO4-':'a','SO4--':'a','H5O2+':'c','SO3':'m','H2S2O7':'m'
mol_weight_h2so4 = 98.079 / 1000 # kg/ mol
mol_weight_h2o = 18.0153 / 1000 # kg /mol
mol_weight_air =  28.96 / 1000 # kg/ mol
mol_weight_H3O = 19.018 / 1000
mol_weight_HSO4 = 	97.071 / 1000 # kg/ mol
mol_weight_SO4 =	96.063 / 1000 # kg/ mol
mol_weight_H5O2 =	37.038 / 1000 # kg/ mol
mol_weight_SO3	=	80.066 / 1000 # kg/ mol
mol_weight_H2S2O7 =	178.142 / 1000 # kg/ mol
mol_H2SO4 = 17.9/ 1000 # mol


# properties 'H2O':'m', 'HF':'m', 'H+':'c', 'F-':'a', 'HF2-':'a', 'H2F3-':'a'
mol_weight_h2o   = 18.015 / 1000 # kg/mol
mol_weight_hf    = 20.006 / 1000 # kg/mol
mol_weight_h_pos = 1.008  / 1000 # kg/mol (H+)
mol_weight_f_neg = 18.998 / 1000 # kg/mol (F-)
mol_weight_hf2   = 39.004 / 1000 # kg/mol (HF2-)
mol_weight_h2f3  = 59.010 / 1000 # kg/mol (H2F3-)

# properties 'H2O':'m', 'H2O2':'m', 'H3O+':'c', 'HO2-':'a', 'OH-':'a', 'H3O2+':'c'
mol_weight_h2o2     = 34.0147 / 1000 # kg/mol (H2O2)
mol_weight_ho2_neg  = 33.0067 / 1000 # kg/mol (HO2- / OOH-)
mol_weight_oh_neg   = 17.0073 / 1000 # kg/mol (OH-)
mol_weight_h3o2_pos = 35.0227 / 1000 # kg/mol (H3O2+)

# properties Caro's acid / SPM ('H2SO5':'m', 'HSO5-':'a', 'SO5--':'a', 'O2':'m')
mol_weight_h2so5     = 114.0784 / 1000 # kg/mol (H2SO5, peroxymonosulfuric acid)
mol_weight_hso5_neg  = 113.0704 / 1000 # kg/mol (HSO5-, peroxymonosulfate)
mol_weight_so5_neg2  = 112.0624 / 1000 # kg/mol (SO5--, trace dianion, pKa2 = 9.4)
mol_weight_o2        = 31.9988  / 1000 # kg/mol (O2)

# Fuller-Schettler-Giddings diffusion volumes [cm^3/mol] for [Air, H2SO4, H2O]
dif_vol = np.array([20.1, 51.96, 12.7])

# Critical property and transport data for modular acid registry
comp_data = {
    "H2SO4": {
        "Tc": 925.0,          # K
        "Pc": 64.4e5,         # Pa
        "omega": 0.494,
        "MW": 98.079,         # g/mol
        "mol_weight": 98.079 / 1000.0,  # kg/mol
        "dif_vol": 51.96      # cm^3/mol (Fuller-Schettler-Giddings)
    },
    "H2O": {
        "Tc": 647.13,         # K
        "Pc": 220.55e5,       # Pa
        "omega": 0.344,
        "MW": 18.0153,        # g/mol
        "mol_weight": 18.0153 / 1000.0, # kg/mol
        "dif_vol": 12.7       # cm^3/mol
    },
    "HF": {
        "Tc": 461.15,         # K
        "Pc": 64.85e5,        # Pa
        "omega": 0.383,
        "MW": 20.006,         # g/mol
        "mol_weight": 20.006 / 1000.0,  # kg/mol
        "dif_vol": 14.3       # cm^3/mol
    },
    "H2O2": {
        "Tc": 730.15,         # K (Scatchard et al. 1952 / Manatt & Manatt 2004 / Kuznetsov & Frolov 2006)
        "Pc": 216.8e5,        # Pa (214.0 atm = 216.84 bar)
        "omega": 0.348,       # Pitzer acentric factor
        "MW": 34.0147,        # g/mol
        "mol_weight": 34.0147 / 1000.0, # kg/mol
        "dif_vol": 18.54      # cm^3/mol (Fuller-Schettler-Giddings)
    },
    "H2SO5": {
        "Tc": 860.0,          # K (estimated group-contribution, Kyrki 1963 / DIPPR)
        "Pc": 68.0e5,         # Pa
        "omega": 0.510,
        "MW": 114.0784,       # g/mol
        "mol_weight": 114.0784 / 1000.0, # kg/mol
        "dif_vol": 58.20      # cm^3/mol
    },
    "CARO": {
        "Tc": 860.0,
        "Pc": 68.0e5,
        "omega": 0.510,
        "MW": 114.0784,
        "mol_weight": 114.0784 / 1000.0,
        "dif_vol": 58.20
    },
    "O2": {
        "Tc": 154.58,         # K
        "Pc": 50.43e5,        # Pa
        "omega": 0.022,
        "MW": 31.9988,        # g/mol
        "mol_weight": 31.9988 / 1000.0, # kg/mol
        "dif_vol": 16.3       # cm^3/mol
    },
    "Air": {
        "MW": 28.96,          # g/mol
        "mol_weight": 28.96 / 1000.0,   # kg/mol
        "dif_vol": 20.1       # cm^3/mol
    }
}

# Define the components and their order for array indexing
# components = ["H2SO4", "SO3", "H2O"]
components = ["H2SO4", "H2O"]
num_components = len(components)

species_H2SO4 = ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7']
species_HF    = ['H2O', 'HF', 'H+', 'F-', 'HF2-', 'H2F3-']
species_H2O2  = ['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+']
species_CARO  = [
    'H2O', 'H2SO4', 'H2O2', 'H2SO5',
    'H3O+', 'HSO4-', 'SO4--', 'H5O2+',
    'SO3', 'H2S2O7', 'H3O2+', 'HSO5-',
]

# Standard 298.15 K thermochemical formation properties for S-O-H / Caro's acid species
# Sources: Wagman et al. (1982, NBS Tables); Steele & Appelman (1982, J. Chem. Thermodyn. 14, 337);
# O'Hare, Basile & Appelman (1985, J. Chem. Thermodyn. 17, 473); Balej (1984); Ermakov et al. (2006).
CARO_THERMO_DATA_298 = {
    "H2O(l)":    {"dfH0_kJ_mol": -285.83, "dfG0_kJ_mol": -237.13, "S0_J_molK": 69.91,  "Cp0_J_molK": 75.29},
    "H2O2(l)":   {"dfH0_kJ_mol": -187.78, "dfG0_kJ_mol": -120.35, "S0_J_molK": 109.60, "Cp0_J_molK": 89.10},
    "H2O2(aq)":  {"dfH0_kJ_mol": -191.17, "dfG0_kJ_mol": -134.03, "S0_J_molK": 143.90, "Cp0_J_molK": 89.10},
    "H2SO4(l)":  {"dfH0_kJ_mol": -813.99, "dfG0_kJ_mol": -690.00, "S0_J_molK": 156.90, "Cp0_J_molK": 138.91},
    "HSO4-(aq)": {"dfH0_kJ_mol": -887.34, "dfG0_kJ_mol": -755.91, "S0_J_molK": 131.80, "Cp0_J_molK": -84.00},
    "SO4--(aq)": {"dfH0_kJ_mol": -909.27, "dfG0_kJ_mol": -744.53, "S0_J_molK": 20.10,  "Cp0_J_molK": -293.00},
    "HSO5-(aq)": {"dfH0_kJ_mol": -798.40, "dfG0_kJ_mol": -637.50, "S0_J_molK": 149.80, "Cp0_J_molK": -42.00, "E0_V": 1.82},
    "H2SO5(l)":  {"dfH0_kJ_mol": -726.00, "dfG0_kJ_mol": -572.80, "S0_J_molK": 176.00, "Cp0_J_molK": 154.00},
    "O2(g)":     {"dfH0_kJ_mol":    0.00, "dfG0_kJ_mol":    0.00, "S0_J_molK": 205.14, "Cp0_J_molK": 29.36},
}

# Reaction equilibrium constant parameters
A = np.array([-3.898, -5.393, -1.741, -12.29, -6.307])
B = np.array([3475.0, 1733.1, 853.72, 14245.7, 3122.1])


Tc = [925.00, 647.13]       # K
Pc = [64.00e5, 220.55e5]    # Pa
omega = [0.494, 0.345]      # -

# 4. Binary Interaction (Symmetric)
kij = np.zeros((2,2))
kij[0,1] = 0.0188  # H2SO4-H2O
kij[1,0] = 0.0188  # H2O-H2SO4


# Updated Dielectric Constants (Que et al., 2011 / OLI Systems standard)
dielectric_solvent_constant_H2SO4 = {
    "H2O": {
        "A": 78.54,           # Standard water params (Uematsu & Franck)
        "B": 31989.4,         
        "C": 298.15
    },
    "H2SO4": {
        # High dielectric constant due to polarity/H-bonding
        "A": 101.0,           
        "B": 0.0,             # Assumed T-independent in this model
        "C": 298.15
    },
    "SO3": {
        # Non-polar molecule
        "A": 3.11,           
        "B": 0.0,        
        "C": 298.15
    },
    "H2S2O7": {
        # Assumed similar to H2SO4 for lack of data
        "A": 101.0,           
        "B": 0.0,        
        "C": 298.15
    }
}



# Dielectric Constants for the HF-H2O system
dielectric_solvent_constant_HF = {
    "H2O": {
        "A": 78.54,           # Standard water params
        "B": 31989.4,         
        "C": 298.15
    },
    "HF": {
        # Liquid HF has a high dielectric constant (~83.6 at 273.15 K)
        # B is assumed 0.0 unless you have specific T-dependent data for HF
        "A": 83.6,           
        "B": 0.0,             
        "C": 273.15
    }
}

# Dielectric Constants for the H2O2-H2O system (Gross & Taylor, 1950, JACS 72, 2075):
# Pure H2O2 has eps(25 C) = 70.7, eps(20 C) = 73.1, eps(0 C) = 84.2
dielectric_solvent_constant_H2O2 = {
    "H2O": {
        "A": 78.54,
        "B": 31989.4,
        "C": 298.15
    },
    "H2O2": {
        "A": 70.7,
        "B": 43990.0,
        "C": 298.15
    }
}

# Dielectric Constants for the Ternary Caro's Acid / SPM (H2SO4-H2O2-H2SO5-H2O) System
dielectric_solvent_constant_CARO = {
    "H2O": {
        "A": 78.51,
        "B": 31989.4,
        "C": 298.15
    },
    "H2SO4": {
        "A": 101.0,
        "B": 0.0,
        "C": 298.15
    },
    "H2O2": {
        "A": 70.7,
        "B": 43990.0,
        "C": 298.15
    },
    "H2SO5": {
        "A": 92.0,
        "B": 0.0,
        "C": 298.15
    },
    "SO3": {
        "A": 3.11,
        "B": 0.0,
        "C": 298.15
    },
    "H2S2O7": {
        "A": 101.0,
        "B": 0.0,
        "C": 298.15
    }
}

#####################################################################################




# Physical geometry
Length_plate = 0.06  # 6 cm
diameter = np.sqrt((4.0 * (Length_plate ** 2)) / np.pi)  # Equivalent circular diameter for A = L^2
area = 0.25 * np.pi * (diameter ** 2)

T_air = 298.15  # Ambient cleanroom air temperature [K] (25 deg C)
RH = 0.01       # Ambient purge gas relative humidity (1% RH clean dry air)
T = 473.15      # K
P = 1.01325e5   # Pa

# mol of water calc 
mol_H2SO4 = 17.9/ 1000 # mol
mass_frac_H2SO4 = 0.86 # mol
mol_H2O  = ((mol_H2SO4 * mol_weight_h2so4) - (mass_frac_H2SO4 * mol_H2SO4 *mol_weight_h2so4)) /  (mass_frac_H2SO4 * mol_weight_h2o)



# Initialization (This part is the numerical guess)
V_liq_guess = 1.008 / 1000000 # m3 (1.008 ml)
initial_moles = np.array([mol_H2SO4, mol_H2O])
mass_percentage_H2SO4 = mass_frac_H2SO4 * 100



