import numpy as np
################################### SHort interaction parameters
# Equation for the tau_ij and G_ij Gibbs energy_short range

def tau_ij(tau_params, i, j, T, Tref=298.15, fallback='zero'):
    key = (i, j)
    if key in tau_params:
        tau1, tau2, tau3 = tau_params[key]
    elif fallback == 'reverse' and (j, i) in tau_params:
        tau1, tau2, tau3 = tau_params[(j, i)]
    elif fallback == 'zero':
        return 0.0
    else:
        raise KeyError(f"Tau parameters not found for pair {i},{j}")
    tau = tau1 + tau2 / T + tau3 * (((Tref - T) / T) + np.log(T / Tref))
    return tau




def G_ij(alpha_ij, tauij):
    """Gij = exp(-alpha_ij * tauij)  (eq 7)"""
    return np.exp(- alpha_ij * tauij)


##################################### Long interaction parameters

def ionic_strength(x, charges_list, types_list):
    """
    x: numpy array
    charges_list: list of integer charges aligned with species order
    types_list: list of 'm'/'c'/'a' aligned with species order
    Returns Ix = 0.5 * sum( zi^2 * xi ) over ion species
    """
    x = np.asarray(x, dtype=float)
    Ix = 0.0
    for i, xi in enumerate(x):
        if types_list[i] in ('c', 'a'):
            zi = float(charges_list[i])
            Ix += xi * (zi**2)
    Ix = 0.5 * float(Ix)
    return max(Ix, 1e-14)


def calculate_fused_salt_I0x(x, charges, types, species):
    total_ionic_moles = 0.0
    weighted_charge_sum = 0.0
    
    for i, (spec, xi) in enumerate(zip(species, x)):
        if types[i] in ('c', 'a'):  # Already ionic
            zi = abs(charges[spec])
            weighted_charge_sum += zi**2 * xi
            total_ionic_moles += xi
        elif spec == 'H2O':  # becomes H3O+
            weighted_charge_sum += 1.0 * xi
            total_ionic_moles += xi
        elif spec == 'H2SO4':  # full dissociation
            weighted_charge_sum += 6.0 * xi  # approximate
            total_ionic_moles += xi
    
    return 0.5 * weighted_charge_sum / total_ionic_moles if total_ionic_moles > 0 else 0.0


# def dielectric_mix(dielectric_dict, T_system, M_array, x_array):
#     """
#     Calculate dielectric constant of a solvent mixture.
    
#     Parameters:
#     dielectric_dict (dict): Dictionary of dielectric parameters {solvent: {A,B,C}}.
#     T_system (float): System temperature (K).
#     M_array (array-like): Array of molar masses of solvents in same order as keys.
#     x_array (array-like): Mole amounts or mole fractions of species:
#                            ['H2O', 'H2SO4', 'H3O+', 'HSO4-', 'SO4--', 'H5O2+', 'SO3', 'H2S2O7'].
#                            Only indices [0,1,6,7] are used for solvents.
    
#     Returns:
#     float: Mixture dielectric constant.
#     """

#     # Extract mole amounts/fractions for solvents
#     solvent_indices = [0, 1, 6, 7]
#     x_solvents = np.array([x_array[i] for i in solvent_indices], dtype=float)
    
#     # Solvent keys must align with M_array order
#     solvent_keys = list(dielectric_dict.keys())  # ['H2O','H2SO4','SO3','H2S2O7']
    
#     # Compute ε_m for each solvent using eq. (14)
#     eps_values = []
#     for i, key in enumerate(solvent_keys):
#         params = dielectric_dict[key]
#         A, B, C = params["A"], params["B"], params["C"]
#         eps_m = A + B * ((1.0 / T_system) - (1.0 / C))
#         eps_values.append(eps_m)
    
#     eps_values = np.array(eps_values)
    
#     # Compute mixture dielectric constant using eq. (13)
#     numerator = np.sum(x_solvents * M_array * eps_values)
#     denominator = np.sum(x_solvents * M_array)
#     eps_mix = numerator / denominator
    
#     return eps_mix

def dielectric_mix_H2SO4(dielectric_dict, T_system, M_array, x_array):
    """
    Calculate mixed-solvent dielectric constant using the Que et al. (2011) mixing rule.
    Eq. 13: eps_mix = sum(x_i * M_i * eps_i) / sum(x_i * M_i)
    """
    # Map species indices to the keys in dielectric_dict
    # Indices: 0=H2O, 1=H2SO4, 6=SO3, 7=H2S2O7
    # Note: Ensure M_array order matches these indices!
    # M_array usually = [MW_H2O, MW_H2SO4, MW_H3O, ..., MW_SO3, MW_H2S2O7]
    
    # Extract mole fractions for the solvents only
    x_H2O     = x_array[0]
    x_H2SO4   = x_array[1]
    x_SO3     = x_array[6]
    x_H2S2O7  = x_array[7]
    
    # Extract Molar Masses (assuming M_array is full 8-component list)
    M_H2O     = M_array[0]
    M_H2SO4   = M_array[1]
    M_SO3     = M_array[6]
    M_H2S2O7  = M_array[7]
    
    # Helper to calc pure epsilon(T)
    def get_eps(comp, T):
        p = dielectric_dict[comp]
        # Standard form: E = A + B * (1/T - 1/C)
        return p['A'] + p['B'] * ((1.0/T) - (1.0/p['C']))

    eps_H2O    = get_eps("H2O", T_system)
    eps_H2SO4  = get_eps("H2SO4", T_system)
    eps_SO3    = get_eps("SO3", T_system)
    eps_H2S2O7 = get_eps("H2S2O7", T_system)
    
    # Mixing Rule (Mass-fraction weighted dielectric constant)
    # Numerator
    num = (x_H2O * M_H2O * eps_H2O) + \
          (x_H2SO4 * M_H2SO4 * eps_H2SO4) + \
          (x_SO3 * M_SO3 * eps_SO3) + \
          (x_H2S2O7 * M_H2S2O7 * eps_H2S2O7)
          
    # Denominator (Total Mass of Solvents)
    den = (x_H2O * M_H2O) + \
          (x_H2SO4 * M_H2SO4) + \
          (x_SO3 * M_SO3) + \
          (x_H2S2O7 * M_H2S2O7)
          
    if den < 1e-20: return 78.54 # Fallback to water
    
    return num / den

def dielectric_mix_HF(dielectric_dict, T_system, M_array, x_array):
    """
    Calculate mixed-solvent dielectric constant using the mass-fraction weighted rule.
    Eq: eps_mix = sum(x_i * M_i * eps_i) / sum(x_i * M_i)
    """
    # species_HF = ['H2O', 'HF', 'H+', 'F-', 'HF2-', 'H2F3-']
    # Solvents are only index 0 (H2O) and index 1 (HF)
    
    # Extract mole fractions for the solvents
    x_H2O = x_array[0]
    x_HF  = x_array[1]
    
    # Extract Molar Masses
    M_H2O = M_array[0]
    M_HF  = M_array[1]
    
    # Helper to calc pure epsilon(T)
    def get_eps(comp, T):
        p = dielectric_dict[comp]
        return p['A'] + p['B'] * ((1.0 / T) - (1.0 / p['C']))

    # Calculate pure solvent dielectric constants at T_system
    eps_H2O = get_eps("H2O", T_system)
    eps_HF  = get_eps("HF", T_system)
    
    # Mixing Rule (Mass-fraction weighted dielectric constant)
    # Numerator
    num = (x_H2O * M_H2O * eps_H2O) + (x_HF * M_HF * eps_HF)
          
    # Denominator (Total Mass of Solvents)
    den = (x_H2O * M_H2O) + (x_HF * M_HF)
          
    if den < 1e-20: 
        return eps_H2O # Fallback to pure water if solvent mass approaches zero
    
    return num / den


def dielectric_mix_H2O2(dielectric_dict, T_system, M_array, x_array):
    """
    Calculate mixed-solvent dielectric constant of H2O2-H2O mixtures.
    Incorporates pure-component temperature dependence and the Gross & Taylor (1950),
    J. Am. Chem. Soc. 72, 2075-2080 excess dielectric polarization term (+6.2 * w * (1 - w)).
    """
    x_H2O = float(x_array[0])
    x_H2O2 = float(x_array[1])

    M_H2O = float(M_array[0])
    M_H2O2 = float(M_array[1])

    def get_eps(comp, T):
        p = dielectric_dict[comp]
        return p['A'] + p['B'] * ((1.0 / T) - (1.0 / p['C']))

    eps_H2O = get_eps("H2O", T_system)
    eps_H2O2 = get_eps("H2O2", T_system)

    m_w = x_H2O * M_H2O
    m_p = x_H2O2 * M_H2O2
    den = m_w + m_p
    if den < 1e-20:
        return eps_H2O

    w_p = m_p / den
    w_w = 1.0 - w_p
    eps_id = w_w * eps_H2O + w_p * eps_H2O2
    # Gross & Taylor (1950) positive dielectric deviation in H2O2-H2O mixtures
    eps_excess = 6.2 * w_w * w_p * (298.15 / max(T_system, 250.0))
    return float(max(eps_id + eps_excess, 5.0))


def dielectric_mix_CARO(dielectric_dict, T_system, M_array, x_array):
    """
    Calculate mixed-solvent dielectric constant of the 12-species Caro's acid / SPM
    system over the 6 neutral molecular solvents:
      indices [0, 1, 2, 3, 8, 9] = ['H2O', 'H2SO4', 'H2O2', 'H2SO5', 'SO3', 'H2S2O7']
    using the Que et al. (2011) Eq. (13) mass-fraction mixing rule plus the
    Gross & Taylor (1950) H2O-H2O2 excess polarization contribution.
    """
    mol_idx = [0, 1, 2, 3, 8, 9]
    solv_names = ["H2O", "H2SO4", "H2O2", "H2SO5", "SO3", "H2S2O7"]

    def get_eps(comp, T):
        p = dielectric_dict[comp]
        return p["A"] + p["B"] * ((1.0 / T) - (1.0 / p["C"]))

    masses = np.array([float(x_array[idx]) * float(M_array[idx]) for idx in mol_idx], dtype=float)
    den = float(np.sum(masses))
    if den < 1e-25:
        return float(get_eps("H2O", T_system))

    eps_vals = np.array([get_eps(name, T_system) for name in solv_names], dtype=float)
    eps_id = float(np.sum(masses * eps_vals) / den)

    w_w = masses[0] / den
    w_p = masses[2] / den
    eps_excess = 6.2 * w_w * w_p * (298.15 / max(T_system, 250.0))
    return float(max(eps_id + eps_excess, 5.0))



def compute_Aj(T_system, v_mix, eps_mix):
    """
    Calculates the Debye-Huckel parameter A_phi (Aj) in SI units.
    
    Correction: Added (4 * pi) to the electrostatic term.
    Ref: Que et al. Eq 10 requires 4*pi*epsilon in the denominator for SI units.
    """
    # Vacuum permittivity
    eps0 = 8.8541878128e-12
    eps = eps_mix * eps0
    
    # Constants
    NA = 6.02214076e23
    e_charge = 1.602176634e-19
    kB = 1.380649e-23
    
    # Term 1: Density/Volume dependence
    # (2*pi*NA / v)^0.5
    prefac = (2.0 * np.pi * NA / v_mix)**0.5
    
    # Term 2: Temperature/Dielectric dependence
    # (e^2 / (4 * pi * eps * kB * T))^1.5  <-- ADDED 4*PI HERE
    electrostatic_term = (e_charge**2) / (4.0 * np.pi * eps * kB * T_system)
    inside = electrostatic_term**1.5
    
    # Result
    Aj = (1.0/3.0) * prefac * inside
    
    return Aj




