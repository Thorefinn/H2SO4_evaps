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

#####################################################################################




# Physical geometry
Length_plate = 0.06 # 6 cm 

diameter = np.sqrt(( Length_plate**2 ) / np.pi)
area = np.pi * diameter**2


T_air  = 273 + 25 # air temperature is 25 deg C. Heat balance not considered. 
T = 473 # K
P = 1.01325*100000 # Pa

# mol of water calc 
mol_H2SO4 = 17.9/ 1000 # mol
mass_frac_H2SO4 = 0.86 # mol
mol_H2O  = ((mol_H2SO4 * mol_weight_h2so4) - (mass_frac_H2SO4 * mol_H2SO4 *mol_weight_h2so4)) /  (mass_frac_H2SO4 * mol_weight_h2o)



# Initialization (This part is the numerical guess)
V_liq_guess = 1.008 / 1000000 # m3 (1.008 ml)
initial_moles = np.array([mol_H2SO4, mol_H2O])
mass_percentage_H2SO4 = mass_frac_H2SO4 * 100



