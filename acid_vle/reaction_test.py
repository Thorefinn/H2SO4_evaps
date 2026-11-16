import numpy as np
import matplotlib.pyplot as plt
from reaction import calculate_hf_rxn_equi, calculate_hf_equilibrium

# 1. Experimental Data from Table (m_HF_init = 1.0113 mol/kg)
T_exp = np.array([298.15, 303.15, 308.15, 313.15, 323.15, 333.15, 343.15, 353.15])
m_H_exp = np.array([0.0436, 0.0416, 0.0397, 0.0380, 0.0350, 0.0325, 0.0305, 0.0287])
m_F_exp = np.array([0.0176, 0.0173, 0.0170, 0.0167, 0.0161, 0.0156, 0.0153, 0.0150])
m_HF2_exp = np.array([0.0247, 0.0232, 0.0217, 0.0204, 0.0181, 0.0161, 0.0145, 0.0131])

# 2. Simulation Settings
m_HF_init = 1.0113
m_H2O_init = 1000 / 18.015  # 55.508 mol (fixed for 1kg water to match molality)

m_H_sim, m_F_sim, m_HF2_sim = [], [], []

for T in T_exp:
    K_vals = calculate_hf_rxn_equi(T)
    spec = calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init)
    
    m_H_sim.append(spec['H+'])
    m_F_sim.append(spec['F-'])
    m_HF2_sim.append(spec['HF2-'])

# 3. Plotting Comparison
plt.figure(figsize=(10, 6))
plt.plot(T_exp, m_H_exp, 'ro', label='Exp H+')
plt.plot(T_exp, m_H_sim, 'r-', label='Sim H+')
plt.plot(T_exp, m_F_exp, 'bs', label='Exp F-')
plt.plot(T_exp, m_F_sim, 'b-', label='Sim F-')
plt.plot(T_exp, m_HF2_exp, 'g^', label='Exp HF2-')
plt.plot(T_exp, m_HF2_sim, 'g-', label='Sim HF2-')

plt.xlabel('Temperature (K)')
plt.ylabel('Molality (mol/kg solvent)')
plt.title('Speciation Validation: HF-H2O System (m_init = 1.0113)')
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig('hf_speciation_comparison.png', dpi=300)