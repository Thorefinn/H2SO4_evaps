import numpy as np
import matplotlib.pyplot as plt
from reaction import calculate_hf_rxn_equi, calculate_hf_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from activity_parameters import params
from constants import species_HF, mol_weight_hf, mol_weight_h2o

# 1. Reference Data from Elmaazouzi et al. (2021) Table 4 & Hamer & Wu (1970) (m_HF = 1.000 mol/kg)
T_exp = np.array([273.15, 283.15, 298.15, 308.15, 313.15, 333.15, 353.15])
gamma_st_elmaazouzi = np.array([0.0300, 0.0276, 0.0243, 0.0222, 0.0211, 0.0174, 0.0141])
T_hamer = np.array([273.15, 283.15, 298.15, 308.15])
gamma_st_hamer = np.array([0.0309, 0.0285, 0.0249, 0.0224])

# 2. Simulation
m_HF_init = 1.000
m_H2O_init = 1000.0 / 18.01528
wt_percent = (m_HF_init * 20.0063) / (m_HF_init * 20.0063 + 1000.0) * 100.0
P_sys = 101325.0

T_grid = np.linspace(273.15, 353.15, 40)
gamma_pm_sim = []

for T in T_grid:
    # A. Speciation
    K_vals = calculate_hf_rxn_equi(T)
    spec = calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init, T_system=T)
    
    # B. eNRTL Activity Coefficients
    moles = np.array([spec[s] for s in species_HF])
    x_spec = moles / np.sum(moles)
    
    results = eNRTL_activity_coefficients(species_HF, x_spec, T, P_sys, params, wt_percent, model='HF')
    
    # C. Stoichiometric mean ionic activity coefficient on molality scale
    # (Elmaazouzi et al., 2021 Table 4: gamma_st = sqrt(m_H+ * gamma_H+ * m_F- * gamma_F-) / m_HF^0)
    gamma_pm_sim.append(results['gamma_pm_stoich'])

# 3. Plotting Comparison
plt.figure(figsize=(10, 6))
plt.plot(T_exp, gamma_st_elmaazouzi, 'ks', markersize=7, label=r'Elmaazouzi et al. (2021) $\gamma_{\pm, st}$')
plt.plot(T_hamer, gamma_st_hamer, 'b^', markersize=7, label=r'Hamer & Wu (1970) Exp. $\gamma_{\pm, st}$')
plt.plot(T_grid, gamma_pm_sim, 'r-', linewidth=2, label=r'Simulated $\gamma_{\pm, st}$ (This Work)')
plt.xlabel('Temperature (K)')
plt.ylabel(r'Stoichiometric Mean Activity Coefficient ($\gamma_{\pm, st}$)')
plt.title(r'Thermodynamic Validation: HF Stoichiometric Activity Coefficient ($m_{HF}^0 = 1.000$ mol/kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('hf_activity_comparison.png', dpi=300)