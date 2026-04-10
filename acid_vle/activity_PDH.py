import numpy as np

def ln_gamma_PDH_molecular(Aj, Ix, F, T_system):
    """
    Calculates PDH contribution for Molecular species (Solvent).
    Eq (20) with Negative Sign for stability.
    """
    if Ix <= 1e-12:
        return 0.0
        
    sqrt_Ix = np.sqrt(Ix)
    rho = 14.9 # Closest approach parameter
    
    # Formula: - (2 * Aj * Ix^1.5) / (1 + rho * Ix^0.5)
    numerator = 2.0 * Aj * (Ix**(1.5))
    denominator = 1.0 + rho * sqrt_Ix
    
    # CRITICAL: Return NEGATIVE value. 
    # Ions stabilize the water -> Lower Activity -> Negative ln(gamma)
    return - (numerator / denominator)

def ln_gamma_PDH_ionic(Aj, zi, Ix, F, I0x, T_system, derivative_term=0.0):
    """
    Calculates PDH contribution for Ions.
    """
    if Ix <= 1e-12:
        return 0.0
        
    sqrt_Ix = np.sqrt(Ix)
    rho = 14.9
    
    # Standard Pitzer-Debye-Huckel for Ions
    # ln_gamma = -Aj * z^2 * (sqrt(I)/(1+rho*sqrt(I)) + (2/rho)*ln(1+rho*sqrt(I)))
    
    term1 = sqrt_Ix / (1.0 + rho * sqrt_Ix)
    term2 = (2.0 / rho) * np.log(1.0 + rho * sqrt_Ix)
    
    # CRITICAL: Return NEGATIVE value.
    return - Aj * (zi**2) * (term1 + term2)
