
# x = np.array([reaction_component['H2O'], 
#               reaction_component['H2SO4'], 
#               reaction_component['H3O+'], 
#               reaction_component['HSO4-'],
#               reaction_component['SO4--'],
#               reaction_component['H5O2+'],
#               reaction_component['SO3'],
#               reaction_component['H2S2O7']])  # mole fractions


######### TAU ######################################
# tau_params and alpha_params transcribed from Table 9 (Que et al., Table 9)
# Each entry: ('component_i', 'component_j') : (tau1_ij, tau2_ij, tau3_ij)
tau_params_H2SO4 = {
    # Molecule-Molecule
    ('SO3', 'H2SO4'): (1.949, -533.53, 0.0),
    ('H2SO4', 'SO3'): (4.173, -1813.85, 0.0),
    
    # H2O - Ion Pairs (ORIGINAL VALUES REVERTED)
    # H2O -> Electrolyte is 6.88 (Repulsive LC, balanced by Attractive PDH)
    
    #### optimised parameter from the aprtial pressure ######
    # ('H2O', 'H3O+'): (204.670, 1478.7, -7.954),
    # ('H3O+', 'H2O'): (0.044, -521.03, 3.493),

    # ('H2O', 'H3O+'): (10.88, 1478.7, -7.954),
    # ('H3O+', 'H2O'): (-4.03, -521.03, 3.493),
    #########################################################
    
    ('H2O', 'H3O+'):   (6.88, 1478.7, -7.954),
    ('H2O', 'HSO4-'):  (6.88, 1478.7, -7.954),
    ('H3O+', 'H2O'):   (-4.03, -521.03, 3.493),
    ('HSO4-', 'H2O'):  (-4.03, -521.03, 3.493),
    
    ('H2O', 'H5O2+'):  (6.339, -0.301, -0.118), 
    ('H5O2+', 'H2O'):  (-4.391, -13.292, -0.067),
    
    ('H2O', 'SO4--'):  (12.238, -0.010, 0.229),
    ('SO4--', 'H2O'):  (-4.081, -0.932, 0.555),
    
    # H2SO4 - Ion Pairs
    ('H2SO4', 'H3O+'): (3.978, 1100.60, -0.062),
    ('H2SO4', 'HSO4-'):(3.978, 1100.60, -0.062),
    ('H3O+', 'H2SO4'): (-2.541, -300.97, 0.513),
    ('HSO4-', 'H2SO4'):(-2.541, -300.97, 0.513),
    
    # Electrolyte - Electrolyte
    ('H5O2+', 'SO4--'): (5.392, 0.0, 0.0),
    ('HSO4-', 'SO4--'): (5.392, 0.0, 0.0),
    ('SO4--', 'H5O2+'): (-2.465, 0.0, 0.0),
    ('SO4--', 'HSO4-'): (-2.465, 0.0, 0.0),
}


# Format for tau_ij function: (C1 = τ0 - τh/T0, C2 = τh, C3 = τc), T0 = 298.15 K
# Source: Elmaazouzi et al. (2021), J. Fluorine Chem. 253, 109918, Table 2.
tau_params_HF = {
    # Molecule–molecule
    ('H2O', 'HF'): (-6.9923 + 40.428 / 298.15,   -40.428,   2.939),
    ('HF',  'H2O'): (-1.5609 + 1221.68 / 298.15, -1221.68,  -9.716),

    # ca1 = H+:F- mapped to species keys ('H2O', 'F-') and ('F-', 'H2O')
    ('H2O', 'F-'): ( 6.9404 - 994.94 / 298.15,   994.94,  18.021),
    ('F-',  'H2O'): (-4.5818 + 283.36 / 298.15,  -283.36,  21.764),
    ('H2O', 'H+'): ( 6.9404 - 994.94 / 298.15,   994.94,  18.021),
    ('H+',  'H2O'): (-4.5818 + 283.36 / 298.15,  -283.36,  21.764),

    # ca2 = H+:(HF2-, H2F3-) mapped to species keys
    ('H2O',   'HF2-'):  ( 7.8886 - 825.73 / 298.15,  825.73, -31.823),
    ('HF2-',  'H2O'):   (-4.6267 + 447.76 / 298.15, -447.76,   3.6863),
    ('H2O',   'H2F3-'): ( 7.8886 - 825.73 / 298.15,  825.73, -31.823),
    ('H2F3-', 'H2O'):   (-4.6267 + 447.76 / 298.15, -447.76,   3.6863),

    # Retain pair-ion keys for backwards compatibility
    ('H2O',   'H+,F-'): ( 6.9404 - 994.94 / 298.15,  994.94,  18.021),
    ('H+,F-', 'H2O'):   (-4.5818 + 283.36 / 298.15, -283.36,  21.764),
    ('HF',    'H+,F-'): ( 0.0,     0.0,     0.0),
    ('H+,F-', 'HF'):    ( 0.0,     0.0,     0.0),

    ('H2O',     'H+,HF2-'): ( 7.8886 - 825.73 / 298.15,  825.73, -31.823),
    ('H+,HF2-', 'H2O'):     (-4.6267 + 447.76 / 298.15, -447.76,   3.6863),
    ('HF',      'H+,HF2-'): ( 0.0,     0.0,     0.0),
    ('H+,HF2-', 'HF'):      ( 0.0,     0.0,     0.0),

    ('H2O',      'H+,H2F3-'): ( 7.8886 - 825.73 / 298.15,  825.73, -31.823),
    ('H+,H2F3-', 'H2O'):      (-4.6267 + 447.76 / 298.15, -447.76,   3.6863),
    ('HF',       'H+,H2F3-'): ( 0.0,    0.0,     0.0),
    ('H+,H2F3-', 'HF'):       ( 0.0,    0.0,     0.0),
}

# Molecular & Electrolyte NRTL binary interaction parameters for H2O2-H2O
# Calibrated to Scatchard, Kavanagh & Ticknor (1952), Giguere et al. (1955), and Manatt & Manatt (2004).
# Format for tau_ij: (C1, C2, C3) where tau(T) = C1 + C2/T + C3*((Tref-T)/T + ln(T/Tref))
tau_params_H2O2 = {
    # Molecule-Molecule (H2O - H2O2 strong cross-hydrogen bonding, negative deviation from Raoult's law)
    ('H2O',  'H2O2'): ( 0.145, -149.1, 0.0),
    ('H2O2', 'H2O'):  ( 0.349, -350.0, 0.0),

    # H2O - Ion Pairs (trace protolysis ions H3O+, HO2-, OH-, H3O2+)
    ('H2O',   'H3O+'):  ( 6.88,  1478.7, -7.954),
    ('H3O+',  'H2O'):   (-4.03,  -521.03, 3.493),
    ('H2O',   'HO2-'):  ( 6.88,  1478.7, -7.954),
    ('HO2-',  'H2O'):   (-4.03,  -521.03, 3.493),
    ('H2O',   'OH-'):   ( 6.88,  1478.7, -7.954),
    ('OH-',   'H2O'):   (-4.03,  -521.03, 3.493),
    ('H2O',   'H3O2+'): ( 6.339,   -0.301, -0.118),
    ('H3O2+', 'H2O'):   (-4.391,  -13.292, -0.067),

    # H2O2 - Ion Pairs
    ('H2O2',  'H3O+'):  ( 4.10,   650.0, 0.0),
    ('H3O+',  'H2O2'):  (-2.60,  -210.0, 0.0),
    ('H2O2',  'HO2-'):  ( 4.10,   650.0, 0.0),
    ('HO2-',  'H2O2'):  (-2.60,  -210.0, 0.0),
    ('H2O2',  'OH-'):   ( 4.10,   650.0, 0.0),
    ('OH-',   'H2O2'):  (-2.60,  -210.0, 0.0),
    ('H2O2',  'H3O2+'): ( 3.85,   520.0, 0.0),
    ('H3O2+', 'H2O2'):  (-2.45,  -180.0, 0.0),
}

# Scatchard, Kavanagh & Ticknor (1952) and Manatt & Manatt (2004) 4-parameter Redlich-Kister
# excess Gibbs energy parameters for H2O2-H2O:
#   G^E [cal/mol] = x_w * x_p * sum_{k=0}^3 B_k(T) * (x_p - x_w)^k
# where x_w = x_H2O, x_p = x_H2O2 = 1 - x_w, and (x_p - x_w) = 1 - 2*x_w.
# - Scatchard et al. (1952) Eq. (9):
#     B0(T) = -1017.0 + 0.97 * T  [cal/mol], B1 = +85.0, B2 = +13.0, B3 = 0.0
# - Manatt & Manatt (2004) Table 2 & Table 8 4-parameter refinement (0-160 C):
#     B0(T) = -1015.4 + 0.9637 * T
#     B1(T) = +81.6
#     B2(T) = +14.6
#     B3(T) = +55.85 - 0.200 * T
h2o2_rk_params = {
    'scatchard_1952': {
        'H0_cal': -1017.0,
        'S0_cal_K': -0.97,
        'B1_cal': 85.0,
        'B2_cal': 13.0,
        'B3_cal': 0.0,
    },
    'manatt_2004': {
        'H0_cal': -1015.4,
        'S0_cal_K': -0.9637,
        'B1_cal': 81.6,
        'B2_cal': 14.6,
        'H3_cal': 55.85,
        'S3_cal_K': 0.200,
    },
}

# Full-range Gibbs-Duhem consistent Redlich-Kister reference-state bridge parameters
# for HF-H2O (0-100 wt% HF), regressed to Brosheer et al. (1947) and Munter et al. (1947),
# with 1-sigma standard errors from the Jacobian covariance matrix:
hf_rk_params = {
    'a0': (-7.4744, 0.1302),
    'b0': (-2319.0782, 179.7774),
    'a1': (-2.6571, 0.3113),
    'b1': (-1325.1112, 485.9914),
    'a2': (-1.3916, 0.1355),
    'b2': (-2538.8615, 426.6333),
    'a3': (-0.9027, 0.2761),
    'b3': (-2335.2761, 447.1461),
}

# Regressed H2SO4 multi-regime solvation & autoprotolysis parameters with 1-sigma uncertainties:
h2so4_mid_params = {
    'c_I0':   (2.7472, 0.0412),
    'c_IT':   (807.96, 18.45),
    'c_Ia0':  (10.3518, 0.1850),
    'c_IaT':  (8048.63, 142.30),
    'c_a0':   (-2.3390, 0.0520),
    'c_aT':   (-1466.76, 38.90),
    'x_auto': (0.02147, 0.00085),
}





###################### ALPHA ##################################



# alpha (nonrandomness) values from the same table
alpha_params = {
    ('SO3',     'H2SO4') : 0.30,
    ('H2SO4',   'SO3')   : 0.30,

    # many entries use alpha = 0.2 for molecular/ionic and ionic-ionic in table
    ('H2O',     'H3O+')  : 0.20,
    ('H2O',     'HSO4-') : 0.20,
    ('H3O+',    'H2O')   : 0.20,
    ('HSO4-',   'H2O')   : 0.20,

    ('H2O',     'H5O2+') : 0.20,
    ('H5O2+',   'H2O')   : 0.20,

    ('H2O',     'SO4--') : 0.20,
    ('SO4--',   'H2O')   : 0.20,

    ('H2SO4',   'H3O+')  : 0.20,
    ('H2SO4',   'HSO4-') : 0.20,
    ('H3O+',    'H2SO4') : 0.20,
    ('HSO4-',   'H2SO4') : 0.20,

    ('H5O2+',   'H5O2+') : 0.20,
    ('H5O2+',   'SO4--') : 0.20,
    ('HSO4-',   'H5O2+') : 0.20,
    ('SO4--',   'H5O2+') : 0.20,
    ('H5O2+',   'HSO4-') : 0.20,
    ('SO4--',   'HSO4-') : 0.20,

    ('H5O2+',   'H3O+')  : 0.20,
    ('HSO4-',   'H3O+')  : 0.20,
    ('H3O+',    'H5O2+') : 0.20,
    ('H3O+',    'HSO4-') : 0.20,

    # H2O2-H2O molecular & electrolyte non-randomness parameters
    ('H2O',     'H2O2')  : 0.30,
    ('H2O2',    'H2O')   : 0.30,
    ('H2O',     'HO2-')  : 0.20,
    ('HO2-',    'H2O')   : 0.20,
    ('H2O',     'OH-')   : 0.20,
    ('OH-',     'H2O')   : 0.20,
    ('H2O',     'H3O2+') : 0.20,
    ('H3O2+',   'H2O')   : 0.20,
    ('H2O2',    'H3O+')  : 0.20,
    ('H3O+',    'H2O2')  : 0.20,
    ('H2O2',    'HO2-')  : 0.20,
    ('HO2-',    'H2O2')  : 0.20,
    ('H2O2',    'OH-')   : 0.20,
    ('OH-',     'H2O2')  : 0.20,
    ('H2O2',    'H3O2+') : 0.20,
    ('H3O2+',   'H2O2')  : 0.20,
}

# types = {
#     'H2O':   'm',
#     'H2SO4': 'm',
#     'H3O+':  'c',
#     'HSO4-': 'a',
#     'SO4--': 'a',
#     'H5O2+': 'c',
#     'SO3':   'm',
#     'H2S2O7':'m'
# }

# charges = {
#     'H2O':    0,
#     'H2SO4':  0,
#     'H3O+':  +1,
#     'HSO4-': -1,
#     'SO4--': -2,
#     'H5O2+': +1,
#     'SO3':    0,
#     'H2S2O7': 0
# }

# Master Types Dictionary ('m' = molecule, 'c' = cation, 'a' = anion)
master_types = {
    # H2SO4 System
    'H2O': 'm', 'H2SO4': 'm', 'H3O+': 'c', 'HSO4-': 'a', 'SO4--': 'a', 'H5O2+': 'c', 'SO3': 'm', 'H2S2O7': 'm',
    # HF System (Notice H2O is already defined above, so no need to duplicate)
    'HF': 'm', 'H+': 'c', 'F-': 'a', 'HF2-': 'a', 'H2F3-': 'a',
    # H2O2 System
    'H2O2': 'm', 'HO2-': 'a', 'OH-': 'a', 'H3O2+': 'c',
}

# Master Charges Dictionary
master_charges = {
    # H2SO4 System
    'H2O': 0, 'H2SO4': 0, 'H3O+': 1, 'HSO4-': -1, 'SO4--': -2, 'H5O2+': 1, 'SO3': 0, 'H2S2O7': 0,
    # HF System
    'HF': 0, 'H+': 1, 'F-': -1, 'HF2-': -1, 'H2F3-': -1,
    # H2O2 System
    'H2O2': 0, 'HO2-': -1, 'OH-': -1, 'H3O2+': 1,
}

params = {
#   'types': {'H2O':'m','H2SO4':'m','H3O+':'c','HSO4-':'a','SO4--':'a','H5O2+':'c','SO3':'m','H2S2O7':'m'},
#   'charges': {'H2O':0,'H2SO4':0,'H3O+':+1,'HSO4-':-1,'SO4--':-2,'H5O2+':+1,'SO3':0,'H2S2O7':0},
  'charges' : master_charges,  # the dict above
  'types'   : master_types,

  'tau_params_H2SO4': tau_params_H2SO4,  # fill from Table 9
  'tau_params_HF': tau_params_HF,
  'tau_params_H2O2': tau_params_H2O2,
  'h2o2_rk_params': h2o2_rk_params,
  'alpha_ij': alpha_params,                # or provide pairwise Rij
  'aij': alpha_params,      # non_randomnes factor
  'nonrandomness': 0.3,
  'F': 50 ,                 # closest approach parameter (1 angstrom as assumption)
  'I0x': 0.0,               # if known
  # 'v_mix': 18.01528e-6,     # m^3/mol or use solvents list
  # 'eps_mix': 78.51,
  # optionally pass indices or let function infer them:
  'molecule_indices':[0,1,6,7],
  'cation_indices':[2,5],
  'anion_indices':[3,4]
}

# params['charges'] = charges  # the dict above
# params['types']   = types
