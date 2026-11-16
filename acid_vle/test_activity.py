import numpy as np
import matplotlib.pyplot as plt
from reaction import calculate_hf_rxn_equi, calculate_hf_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from activity_parameters import params
from constants import species_HF, mol_weight_hf, mol_weight_h2o

# 1. Experimental Data from Table (m_HF_init = 1.0113 mol/kg)
T_exp = np.array([298.15, 303.15, 308.15, 313.15, 323.15, 333.15, 343.15, 353.15])
gamma_pm_exp = np.array([0.0818, 0.0768, 0.0721, 0.0679, 0.0605, 0.0543, 0.0491, 0.0446])

# 2. Simulation
m_HF_init = 1.0113
m_H2O_init = 55.508
wt_percent = (m_HF_init * 20.006) / (m_HF_init * 20.006 + 1000) * 100
P_sys = 101325

gamma_pm_sim = []

for T in T_exp:
    # A. Speciation
    K_vals = calculate_hf_rxn_equi(T)
    spec = calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init)
    
    # B. eNRTL Activity Coefficients
    moles = np.array([spec[s] for s in species_HF])
    x_spec = moles / np.sum(moles)
    
    results = eNRTL_activity_coefficients(species_HF, x_spec, T, P_sys, params, wt_percent, model='HF')
    ln_gamma = results['ln_gamma']
    
    # C. Conversion from mole fraction scale (x) to molality scale (m)
    # ln_gamma_m = ln_gamma_x - ln(1 + sum(m_solutes * M_solvent / 1000))
    # For HF-H2O, the conversion factor is: ln(x_solvent_binary / x_solvent_speciated)
    # Or simply: activity_i = x_i * gamma_x_i
    a_H = x_spec[2] * np.exp(ln_gamma[2])
    a_F = x_spec[3] * np.exp(ln_gamma[3])
    
    # Stoichiometric mean activity coefficient (referenced to initial molality)
    # Note: We divide the activities by the initial mole fraction of HF if 
    # comparing to stoichiometric experimental data.
    x_HF_stoic = m_HF_init / (m_HF_init + m_H2O_init)
    gamma_pm = np.sqrt(a_H * a_F) / x_HF_stoic
    
    # The paper uses molality scale gamma_pm. If your results differ by a 
    # constant factor (~55.5), adjust the scaling between mole fraction and molality.
    gamma_pm_sim.append(gamma_pm)

# 3. Plotting Comparison
plt.figure(figsize=(10, 6))
plt.plot(T_exp, gamma_pm_exp, 'ks', label='Experimental $\gamma_{\pm, HF}$')
plt.plot(T_exp, gamma_pm_sim, 'r-o', label='Simulated $\gamma_{\pm, HF}$')
plt.xlabel('Temperature (K)')
plt.ylabel('Mean Activity Coefficient')
plt.title('Thermodynamic Validation: Activity Coefficients')
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig('hf_activity_comparison.png', dpi=300)