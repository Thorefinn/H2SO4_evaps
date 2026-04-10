
# x = np.array([reaction_component['H2O'], 
#               reaction_component['H2SO4'], 
#               reaction_component['H3O+'], 
#               reaction_component['HSO4-'],
#               reaction_component['SO4--'],
#               reaction_component['H5O2+'],
#               reaction_component['SO3'],
#               reaction_component['H2S2O7']])  # mole fractions

# tau_params and alpha_params transcribed from Table 9 (Que et al., Table 9)
# Each entry: ('component_i', 'component_j') : (tau1_ij, tau2_ij, tau3_ij)
tau_params = {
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
}

types = {
    'H2O':   'm',
    'H2SO4': 'm',
    'H3O+':  'c',
    'HSO4-': 'a',
    'SO4--': 'a',
    'H5O2+': 'c',
    'SO3':   'm',
    'H2S2O7':'m'
}

charges = {
    'H2O':    0,
    'H2SO4':  0,
    'H3O+':  +1,
    'HSO4-': -1,
    'SO4--': -2,
    'H5O2+': +1,
    'SO3':    0,
    'H2S2O7': 0
}

params = {
#   'types': {'H2O':'m','H2SO4':'m','H3O+':'c','HSO4-':'a','SO4--':'a','H5O2+':'c','SO3':'m','H2S2O7':'m'},
#   'charges': {'H2O':0,'H2SO4':0,'H3O+':+1,'HSO4-':-1,'SO4--':-2,'H5O2+':+1,'SO3':0,'H2S2O7':0},
  'charges' : charges,  # the dict above
  'types'   : types,

  'tau_params': tau_params,  # fill from Table 9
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
