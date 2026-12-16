import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_THERMO_PY_SRC = os.path.join(_HERE, "thermo", "python", "src")
for _p in (_THERMO_PY_SRC, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reaction import calculate_hf_rxn_equi, calculate_hf_equilibrium


def run_hf_speciation_demo():
    T_exp = np.array([273.15, 298.15, 323.15, 373.15, 423.15, 473.15])
    m_H_exp = np.array([0.10207, 0.09494, 0.08307, 0.05471, 0.03136, 0.01682])
    m_F_exp = np.array([0.01421, 0.01151, 0.00907, 0.00525, 0.00289, 0.00158])
    m_HF2_exp = np.array([0.06129, 0.05831, 0.05133, 0.03360, 0.01914, 0.01028])
    m_H2F3_exp = np.array([0.02657, 0.02511, 0.02267, 0.01587, 0.00933, 0.00495])

    m_HF_init = 1.000
    m_H2O_init = 1000.0 / 18.01528

    T_grid = np.linspace(273.15, 473.15, 50)
    m_H_sim, m_F_sim, m_HF2_sim, m_H2F3_sim = [], [], [], []

    for T in T_grid:
        K_vals = calculate_hf_rxn_equi(T)
        spec = calculate_hf_equilibrium(K_vals, m_HF_init, m_H2O_init, T_system=T)
        m_H_sim.append(spec['H+'])
        m_F_sim.append(spec['F-'])
        m_HF2_sim.append(spec['HF2-'])
        m_H2F3_sim.append(spec['H2F3-'])

    plt.figure(figsize=(10, 6))
    plt.plot(T_exp, m_H_exp, 'ro', markersize=7, label=r'Elmaazouzi et al. (2021) $H^+$')
    plt.plot(T_grid, m_H_sim, 'r-', linewidth=2, label=r'Simulated $H^+$')
    plt.plot(T_exp, m_HF2_exp, 'g^', markersize=7, label=r'Elmaazouzi et al. (2021) $HF_2^-$')
    plt.plot(T_grid, m_HF2_sim, 'g-', linewidth=2, label=r'Simulated $HF_2^-$')
    plt.plot(T_exp, m_H2F3_exp, 'md', markersize=7, label=r'Elmaazouzi et al. (2021) $H_2F_3^-$')
    plt.plot(T_grid, m_H2F3_sim, 'm-', linewidth=2, label=r'Simulated $H_2F_3^-$')
    plt.plot(T_exp, m_F_exp, 'bs', markersize=7, label=r'Elmaazouzi et al. (2021) $F^-$')
    plt.plot(T_grid, m_F_sim, 'b-', linewidth=2, label=r'Simulated $F^-$')

    plt.xlabel('Temperature (K)')
    plt.ylabel('Molality (mol/kg solvent)')
    plt.title(r'Speciation Validation: HF-H$_2$O System ($m_{HF}^0 = 1.000$ mol/kg, Elmaazouzi et al., 2021)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(_HERE, 'media', 'hf_speciation_comparison.png')
    plt.savefig(out, dpi=300)
    plt.close()


if __name__ == '__main__':
    run_hf_speciation_demo()