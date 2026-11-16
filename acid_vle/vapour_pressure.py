import numpy as np
from scipy.optimize import brentq
from properties import R

# Antoine function for general use
def antopine_pressure(C1,C2,C3,C4,C5,C6,C7,T):
    ln_p_i=C1 + C2/(T+C3) + C4*T + C5*np.log(T) + C6*(T**C7)
    return np.exp(ln_p_i)

# Antoine function for water
def antoine_pressure_H2O(temp):
    """
    Vapor pressure of water using the standard Antoine equation.
    temp: Temperature in Kelvin (K)
    Returns: Vapor pressure in Pascals (Pa)
    """
    temp_C = temp - 273.15
    log10_P_mmHg = 8.14019 - (1810.94 / (temp_C + 244.485))
    return (10.0 ** log10_P_mmHg) * 133.322

# DIPPR 101 function for water
def get_psat_water(T):
    """
    Vapor Pressure of Water using DIPPR 101 Equation.
    Range: 273.15 K to 647 K.
    Returns Pressure in Pascals (Pa).
    """
    # Clamp T to valid liquid range to prevent math errors
    T = max(273.16, min(T, 647.0))
    
    # Coefficients for Water (Pa, K)
    # P = exp(A + B/T + C*ln(T) + D*T^2)
    A = 73.649
    B = -7258.2
    C = -7.3037
    D = 4.1653e-6
    E = 2.0
    
    ln_P = A + B/T + C*np.log(T) + D*(T**E)
    return np.exp(ln_P)

# DIPPR 101 function for H2SO4
def get_psat_h2so4_extended(T):
    """
    Calculate Vapor Pressure of Pure H2SO4.
    Equation: log10(P_mmHg) = A + (B/T) + C*log10(T) + D*T + E*T^2
    
    Units:
      Input T: Kelvin
      Output P: mmHg
    """
    
    T = max(283.15, min(T, 700.0))

    
    # A = 2.0582
    A = 1.01
    B = -4192.9
    C = 3.2578
    D = -1.1224e-3
    E = 5.537e-7

    # Calculate log10(P)
    log_p = A + (B / T) + (C * np.log10(T)) + (D * T) + (E * T**2)
    
    # Convert from log10(mmHg) to mmHg
    P_mmHg = 10**log_p
    
    return P_mmHg*133.332

# Alternative function for H2SO4 vapor pressure using Yaws' data
def get_psat_h20_yaws(T):
    """
    Calculate Vapor Pressure of Pure H2SO4.
    Equation: log10(P_mmHg) = A + (B/T) + C*log10(T) + D*T + E*T^2
    
    Units:
      Input T: Kelvin
      Output P: mmHg
    """
    
    T = max(273, min(T, 647))

    
    A = 29.8605
    B = -3152.2
    C = -7.3037
    D = 0.0000000024247
    E = 0.000001809

    # Calculate log10(P)
    log_p = A + (B / T) + (C * np.log10(T)) + (D * T) + (E * T**2)
    
    # Convert from log10(mmHg) to mmHg
    P_mmHg = 10**log_p
    
    return P_mmHg*133.332


#  Peng-Robinson EOS solver for molar volume and fugacity coefficient
def peng_robinson_solve_vm_lnphi(T, P, amix, bmix, phase="liquid"):
    """
    Solve Peng-Robinson EOS for molar volume Vm and fugacity coefficient
    for a pure fluid, given T, P, amix, and bmix.
    """
    A = amix * P / (R**2 * T**2)
    B = bmix * P / (R * T)

    # Cubic coefficients for Z
    coeffs = [
        1.0,
        -(1.0 - B),
        A - 3.0*B**2 - 2.0*B,
        -(A*B - B**2 - B**3)
    ]

    roots = np.roots(coeffs)
    real_roots = np.real(roots[np.isreal(roots)])
    real_roots = np.sort(real_roots)

    if real_roots.size == 1:
        # Only one physical root
        Z = real_roots[0]
    elif phase == "vapor":
        Z = real_roots[-1]  # largest root
    elif phase == "liquid":
        Z = real_roots[0]   # smallest root
    else:
        raise ValueError("phase must be 'vapor' or 'liquid'")

    Vm = Z * R * T / P

    # Fugacity coefficient
    sqrt2 = np.sqrt(2.0)
    lnphi = (Z - 1.0) - np.log(Z - B) - (A / (2.0 * sqrt2 * B)) * np.log(
        (Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B)
    )

    return Vm, Z, lnphi


def wilsons_equation_k(p_c, t_c, omega, P, T):

    k = (p_c/P)*(np.exp(5.37*(1+omega)*(1- (t_c/T))))
    return k


def rachford_rice_psi(z: np.ndarray, K: np.ndarray) -> float:
    """
    Calculates the vapor fraction (psi) for a flash distillation problem
    by solving the non-linear Rachford-Rice equation.

    The Rachford-Rice equation is:
    Σ [ z_i * (K_i - 1) ] / [ 1 + ψ * (K_i - 1) ] = 0

    Args:
        z (np.ndarray): An array of overall mole fractions for each component.
                        The sum of z must equal 1.
        K (np.ndarray): An array of vapor-liquid equilibrium ratios (K-values)
                        for each component. Must have the same length as z.

    Returns:
        float: The vapor fraction (psi), which is the fraction of the feed
               that becomes vapor.
               Returns 0.0 if the solution is all liquid (no vapor).
               Returns 1.0 if the solution is all vapor (no liquid).

    Raises:
        ValueError: If the sum of the mole fractions z is not close to 1,
                    or if the input arrays have different lengths.
    """
    # Validate inputs
    if not np.isclose(np.sum(z), 1.0):
        raise ValueError("The sum of the overall mole fractions (z) must equal 1.")
    if len(z) != len(K):
        raise ValueError("The number of components in z and K must be the same.")

    # Define the Rachford-Rice function to be solved
    # This function takes psi as a variable and returns the sum.
    def func_to_solve(psi):
        # We need to handle the case where psi is outside the valid range
        # to prevent division by zero or other errors in the solver.
        denominator = 1 + psi * (K - 1)
        return np.sum(z * (K - 1) / denominator)

    # Check for boundary conditions (all liquid or all vapor)
    # The sum of the function at psi=0 determines the vapor-liquid state.
    # If the sum is positive, there is a vapor phase.
    if func_to_solve(0.0) < 0:
        return 0.0  # All liquid, no vapor phase.
    
    # Check the function at psi=1.
    if func_to_solve(1.0) > 0:
        return 1.0  # All vapor, no liquid phase.

    # If the solution is a two-phase mixture, we find the root of the function.
    # The brentq solver requires a bracket [a, b] where the function changes sign.
    # The valid range for psi is between 0 and 1. We use a small epsilon
    # to avoid numerical issues at the boundaries where the function
    # has vertical asymptotes.
    psi_solution = brentq(func_to_solve, 1e-9, 1 - 1e-9)

    return psi_solution