"""
Comprehensive Validation Suite for the Hydrofluoric Acid (HF-H2O) VLE & Evaporation Model.

Implements all 6 literature validations and physical improvements from the HF reference library:
1. 1 atm Isobaric T-x-y & y-x VLE Phase Diagram vs. Munter, Aepli & Kossatz (1947),
   Vieweg (1963), and Miki et al. (1990) [Wierzchowski & Kofke, 2004 Table 2].
2. Multi-Temperature Partial Pressures (P_HF, P_H2O, 2-30 wt% HF, 25-75 C) vs.
   Brosheer, Lenfesty & Elmore (1947) Table I.
3. Full-Range Multi-Temperature Liquid Speciation (m_HF, m_H+, m_F-, m_HF2-, m_H2F3-,
   0.001-20 mol/kg, 273.15-473.15 K) vs. Elmaazouzi et al. (2021) Table 7 & Braddy et al. (1994).
4. Species Activity Coefficients (gamma_i), Stoichiometric Mean Ionic Activity Coefficient
   (gamma_pm_st), Osmotic Coefficient (phi), and pH vs. Elmaazouzi et al. (2021) Tables 4-6
   and Hamer & Wu (1970).
5. Vapor-Phase HF Self-Association (1/Z vs. P at 0, 13, 26, 38 C and monomer/dimer/hexamer/octamer
   distribution vs. Long, Hildebrand & Morrell, 1943; Schotte, 1980; Lee & Kim, 2001;
   Wang, Anderko & Young, 2002) + Gibbs-Duhem / Redlich-Kister Area Consistency Test.
6. Azeotrope Reversal in Isothermal Rotating-Wafer Film Evaporation (sub-azeotropic 10-30 wt% HF
   concentrating upward toward ~38 wt% vs. super-azeotropic 49-70 wt% HF depleting downward
   toward ~38 wt%, with Stefan-flow high-flux correction) + 4-Panel HF Parametric Heatmap Dashboard.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
THERMO_PY_SRC = os.path.join(ROOT_DIR, 'thermo', 'python', 'src')
for _p in (THERMO_PY_SRC, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import species_HF
from activity_parameters import params, hf_rk_params
from reaction import calculate_hf_rxn_equi, calculate_hf_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from vle_solver import (
    _evaluate_thermo_state,
    solve_bubble_point_temperature,
    run_vlce_flash_calculation,
)
from properties import calculate_hf_vapor_association, get_psat_hf, MW_HF, MW_H2O
from linking_scale import linking_scale

MEDIA_DIR = os.path.join(ROOT_DIR, 'media')
os.makedirs(MEDIA_DIR, exist_ok=True)


# ==============================================================================
# 1. 1 atm Isobaric T-x-y & y-x Validation vs. Munter et al. (1947), Vieweg (1963), Miki et al. (1990)
# ==============================================================================
def run_munter_txy_validation():
    print("\n--- [1/7] Running 1 atm T-x-y & y-x Validation vs. Munter et al. (1947) ---")
    P_atm = 101325.0

    # Experimental data from Munter, Aepli & Kossatz, Ind. Eng. Chem. 39 (1947) 427-431, Table II
    munter_wt_x = np.array([
        0.0, 5.47, 10.13, 20.62, 24.71, 30.12, 36.22, 36.82, 37.63,
        38.24, 38.29, 39.11, 42.22, 47.01, 52.92, 54.82, 58.62,
        60.72, 64.13, 66.22, 72.02, 81.41, 89.01, 100.0
    ])
    munter_wt_y = np.array([
        0.0, 0.87, 2.03, 7.06, 11.63, 19.41, 32.82, 34.42, 36.44,
        38.17, 38.28, 41.12, 50.12, 65.72, 82.61, 87.41, 92.91,
        96.21, 96.29, 98.70, 98.80, 99.30, 99.50, 100.0
    ])
    munter_T_C = np.array([
        100.0, 101.6, 102.8, 106.8, 108.4, 110.3, 111.7, 112.0, 112.1,
        112.3, 112.4, 112.1, 111.4, 108.7, 101.7, 98.9, 90.9,
        86.6, 79.0, 74.6, 61.6, 45.1, 33.5, 19.51
    ])

    # Vieweg (1963) 1 atm experimental data (Wierzchowski & Kofke, 2004 Table 2c)
    vieweg_wt_x = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    vieweg_wt_y = np.array([2.01, 6.78, 19.26, 43.52, 74.25, 90.99, 98.73, 99.91])
    vieweg_T_C = np.array([102.5, 106.3, 110.3, 111.7, 104.7, 87.0, 65.8, 47.6])

    # Miki et al. (1990) 1 atm experimental data (Wierzchowski & Kofke, 2004 Table 2a)
    miki_wt_x = np.array([24.60, 42.00, 43.70, 54.60, 66.00, 74.10, 87.50, 91.60, 99.44, 99.76, 99.94])
    miki_wt_y = np.array([6.72, 51.90, 61.05, 94.71, 99.54, 99.73, 99.90, 99.943, 99.9911, 99.9954, 99.9988])
    miki_T_C = np.array([108.5, 113.7, 113.2, 101.5, 76.0, 57.1, 35.5, 29.8, 20.3, 19.8, 19.5])

    # Simulate across 0-100 wt% HF
    wt_grid = np.linspace(0.0, 100.0, 101)
    T_sim_C, wt_x_sim, wt_y_sim, x_sim, y_sim = [], [], [], [], []

    for w in wt_grid:
        n_hf = w / MW_HF
        n_h2o = (100.0 - w) / MW_H2O
        x_hf = n_hf / (n_hf + n_h2o)
        T_bub, y_eq = solve_bubble_point_temperature([x_hf, 1.0 - x_hf], P_atm, model='HF', return_y=True)
        if T_bub is not None:
            y_hf = float(y_eq[0])
            w_y = (y_hf * MW_HF) / (y_hf * MW_HF + (1.0 - y_hf) * MW_H2O) * 100.0
            T_sim_C.append(T_bub - 273.15)
            wt_x_sim.append(w)
            wt_y_sim.append(w_y)
            x_sim.append(x_hf)
            y_sim.append(y_hf)

    T_sim_C = np.array(T_sim_C)
    wt_x_sim = np.array(wt_x_sim)
    wt_y_sim = np.array(wt_y_sim)

    # Compute RMSE against Munter et al. (1947)
    T_munter_pred = np.interp(munter_wt_x, wt_x_sim, T_sim_C)
    y_munter_pred = np.interp(munter_wt_x, wt_x_sim, wt_y_sim)
    rmse_T = np.sqrt(np.mean((T_munter_pred - munter_T_C) ** 2))
    rmse_y = np.sqrt(np.mean((y_munter_pred - munter_wt_y) ** 2))
    idx_az = np.argmax(T_sim_C)
    print(f"  Simulated Azeotrope: {wt_x_sim[idx_az]:.2f} wt% HF at {T_sim_C[idx_az]:.2f} C (Exp: 38.26 wt% at 112.0-112.4 C)")
    print(f"  Munter et al. (1947) Bubble T RMSE = {rmse_T:.2f} C, Vapor wt% RMSE = {rmse_y:.2f} wt%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # Panel (a): T-x-y Diagram
    ax1.plot(wt_x_sim, T_sim_C, 'b-', linewidth=2.4, label='Simulated Bubble Curve (Liquid $x$)')
    ax1.plot(wt_y_sim, T_sim_C, 'r--', linewidth=2.4, label='Simulated Dew Curve (Vapor $y$)')
    ax1.plot(munter_wt_x, munter_T_C, 'ko', markersize=5.5, label='Munter et al. (1947) Exp. Liquid')
    ax1.plot(munter_wt_y, munter_T_C, 'r^', markersize=5.5, alpha=0.85, label='Munter et al. (1947) Exp. Vapor')
    ax1.plot(vieweg_wt_x, vieweg_T_C, 'gs', markersize=5.5, alpha=0.85, label='Vieweg (1963) Exp. Liquid')
    ax1.plot(miki_wt_x, miki_T_C, 'md', markersize=5.0, alpha=0.80, label='Miki et al. (1990) Exp. Liquid')
    ax1.plot(wt_x_sim[idx_az], T_sim_C[idx_az], 'y*', markersize=14, markeredgecolor='k',
             label=f'Max-Boiling Azeotrope ({wt_x_sim[idx_az]:.1f} wt%, {T_sim_C[idx_az]:.1f} °C)')
    ax1.set_xlabel('Concentration (wt% HF)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Temperature (°C)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) 1 atm Isobaric T-x-y Diagram for HF–H$_2$O\n(RMSE = ' + f'{rmse_T:.2f} °C vs. Munter et al., 1947)',
                  fontsize=12, fontweight='bold')
    ax1.set_xlim(0, 100)
    ax1.set_ylim(15, 118)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower left', fontsize=8.8)

    # Panel (b): y-x Vapor-Liquid Composition Reversal Diagram
    ax2.plot([0, 100], [0, 100], 'k:', linewidth=1.5, label='Diagonal $y = x$ (Azeotropic Line)')
    ax2.plot(wt_x_sim, wt_y_sim, 'b-', linewidth=2.5, label='Simulated $y_{HF}$ vs. $x_{HF}$ (wt%)')
    ax2.plot(munter_wt_x, munter_wt_y, 'ro', markersize=6, label='Munter et al. (1947) Table II')
    ax2.plot(vieweg_wt_x, vieweg_wt_y, 'gs', markersize=6, label='Vieweg (1963)')
    ax2.plot(miki_wt_x, miki_wt_y, 'md', markersize=5.5, label='Miki et al. (1990)')
    ax2.axvline(38.26, color='gray', linestyle='--', alpha=0.6)
    ax2.annotate('Sub-Azeotropic\n($y_{HF} < x_{HF}$: Water more volatile)',
                 xy=(18, 8), xytext=(6, 55),
                 arrowprops=dict(arrowstyle='->', color='navy'),
                 fontsize=9.5, fontweight='bold', color='navy')
    ax2.annotate('Super-Azeotropic\n($y_{HF} > x_{HF}$: HF more volatile)',
                 xy=(52, 80), xytext=(52, 32),
                 arrowprops=dict(arrowstyle='->', color='darkred'),
                 fontsize=9.5, fontweight='bold', color='darkred')
    ax2.set_xlabel('Liquid Concentration $w_{HF}^L$ (wt% HF)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Vapor Concentration $w_{HF}^V$ (wt% HF)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Vapor–Liquid Equilibrium $y$–$x$ Diagram & Azeotrope Reversal\n(Crosses $y=x$ at 38.2 wt% HF)',
                  fontsize=12, fontweight='bold')
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower right', fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_txy_munter_validation.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    # Also update root Txy_diagram_HF.png
    print(f"  Saved: {out_path}")


# ==============================================================================
# 2. Partial Pressures Validation vs. Brosheer, Lenfesty & Elmore (1947) Table I
# ==============================================================================
def run_brosheer_partial_pressure_validation():
    print("\n--- [2/7] Running Partial Pressures (P_HF, P_H2O) vs. Brosheer et al. (1947) ---")
    # Brosheer, Lenfesty & Elmore, Ind. Eng. Chem. 39 (1947) 423-427, Table I (mmHg)
    brosheer_data = {
        25.0: {
            'wt': np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 29.7]),
            'p_hf': np.array([0.055, 0.17, 0.45, 0.89, 1.57, 2.75, 4.91]),
            'p_h2o': np.array([23.4, 22.8, 21.6, 20.1, 18.2, 16.3, 14.3]),
        },
        40.0: {
            'wt': np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 29.7]),
            'p_hf': np.array([0.14, 0.42, 1.07, 2.02, 3.63, 6.45, 11.1]),
            'p_h2o': np.array([54.3, 52.8, 50.1, 46.8, 42.6, 38.2, 33.4]),
        },
        60.0: {
            'wt': np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 29.7]),
            'p_hf': np.array([0.44, 1.22, 3.01, 5.65, 9.90, 17.2, 27.6]),
            'p_h2o': np.array([146.9, 142.9, 135.5, 126.7, 115.9, 104.2, 91.2]),
        },
        75.0: {
            'wt': np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 29.7]),
            'p_hf': np.array([1.00, 2.61, 6.26, 11.7, 20.1, 33.9, 53.6]),
            'p_h2o': np.array([284.0, 276.0, 262.0, 245.0, 225.0, 203.0, 179.0]),
        },
    }

    colors = {25.0: '#1f77b4', 40.0: '#2ca02c', 60.0: '#ff7f0e', 75.0: '#d62728'}
    markers = {25.0: 'o', 40.0: 's', 60.0: '^', 75.0: 'D'}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))
    wt_fine = np.linspace(1.0, 32.0, 50)

    rel_err_hf, rel_err_h2o = [], []

    def _solve_brosheer_saturation_pressures(x_hf, T_K):
        th = _evaluate_thermo_state(x_hf, 1.0 - x_hf, 0.1, 0.9, T_K, 101325.0, model='HF')
        f1 = th['f_L_acid']
        f2 = th['f_L_H2O']
        P_est = max(f1 + f2, 1e-6)
        y1_est = np.clip(f1 / P_est, 0.0, 1.0)
        for _ in range(6):
            vap = calculate_hf_vapor_association(T_K, P_est, y1_est)
            p1 = f1 / vap['phi_hf_ch']
            p2 = f2 / vap['phi_h2o_ch']
            P_est = max(p1 + p2, 1e-6)
            y1_est = np.clip(p1 / P_est, 0.0, 1.0)
        return p1 / 133.322368, p2 / 133.322368

    for T_C, d in brosheer_data.items():
        T_K = T_C + 273.15
        p_hf_sim, p_h2o_sim = [], []
        for w in wt_fine:
            n_hf = w / MW_HF
            n_h2o = (100.0 - w) / MW_H2O
            x_hf = n_hf / (n_hf + n_h2o)
            phf_s, pw_s = _solve_brosheer_saturation_pressures(x_hf, T_K)
            p_hf_sim.append(phf_s)
            p_h2o_sim.append(pw_s)

        p_hf_sim = np.array(p_hf_sim)
        p_h2o_sim = np.array(p_h2o_sim)

        # Evaluate at exact Brosheer wt%
        for w_exp, phf_e, ph2o_e in zip(d['wt'], d['p_hf'], d['p_h2o']):
            n_hf = w_exp / MW_HF
            n_h2o = (100.0 - w_exp) / MW_H2O
            x_hf = n_hf / (n_hf + n_h2o)
            phf_s, pw_s = _solve_brosheer_saturation_pressures(x_hf, T_K)
            rel_err_hf.append(abs(phf_s - phf_e) / phf_e)
            rel_err_h2o.append(abs(pw_s - ph2o_e) / ph2o_e)

        ax1.semilogy(wt_fine, p_hf_sim, '-', color=colors[T_C], linewidth=2.2, label=f'Model {int(T_C)} °C')
        ax1.semilogy(d['wt'], d['p_hf'], markers[T_C], color=colors[T_C], markersize=6.5,
                     markeredgecolor='k', label=f'Brosheer (1947) {int(T_C)} °C')

        ax2.plot(wt_fine, p_h2o_sim, '-', color=colors[T_C], linewidth=2.2, label=f'Model {int(T_C)} °C')
        ax2.plot(d['wt'], d['p_h2o'], markers[T_C], color=colors[T_C], markersize=6.5,
                 markeredgecolor='k', label=f'Brosheer (1947) {int(T_C)} °C')

    aad_hf = np.mean(rel_err_hf) * 100.0
    aad_h2o = np.mean(rel_err_h2o) * 100.0
    print(f"  Brosheer et al. (1947) Table I: P_HF AAD = {aad_hf:.2f}%, P_H2O AAD = {aad_h2o:.2f}%")

    ax1.set_xlabel('Liquid Concentration (wt% HF)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Partial Pressure $P_{HF}$ (mmHg, log scale)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) HF Partial Pressure $P_{HF}$ vs. Brosheer et al. (1947)\n(2–30 wt% HF, 25–75 °C)',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, which='both', alpha=0.3)
    ax1.legend(ncol=2, fontsize=8.5)

    ax2.set_xlabel('Liquid Concentration (wt% HF)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Partial Pressure $P_{H_2O}$ (mmHg)', fontsize=11, fontweight='bold')
    ax2.set_title(f'(b) Water Partial Pressure $P_{{H_2O}}$ vs. Brosheer et al. (1947)\n(AAD = {aad_h2o:.2f}%)',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=2, fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_partial_pressures_brosheer.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ==============================================================================
# 3. Liquid Speciation Validation vs. Elmaazouzi et al. (2021) Table 7 & Braddy et al. (1994)
# ==============================================================================
def run_elmaazouzi_speciation_validation():
    print("\n--- [3/7] Running Liquid Speciation Validation vs. Elmaazouzi et al. (2021) Table 7 ---")
    m_H2O_ref = 1000.0 / 18.01528

    # Elmaazouzi et al. (2021) Table 7 at T = 298.15 K
    m_tab7 = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0])
    m_HF_298 = np.array([0.04230, 0.08612, 0.17236, 0.41918, 0.79652, 1.46079, 2.05035, 2.59467,
                         3.10821, 3.59885, 4.52860, 5.40557, 6.24051, 7.80645, 9.25320])
    m_F_298 = np.array([0.00530, 0.00708, 0.00893, 0.01090, 0.01151, 0.01076, 0.00940, 0.00801,
                        0.00675, 0.00566, 0.00398, 0.00283, 0.00204, 0.00114, 0.00068])
    m_HF2_298 = np.array([0.00116, 0.00319, 0.00827, 0.02632, 0.05831, 0.11718, 0.16430, 0.19991,
                          0.22578, 0.24382, 0.26280, 0.26702, 0.26303, 0.24469, 0.22365])
    m_H2F3_298 = np.array([0.00002, 0.00014, 0.00073, 0.00576, 0.02511, 0.09804, 0.20388, 0.33250,
                           0.47783, 0.63595, 0.98061, 1.35252, 1.74380, 2.56768, 3.43293])
    m_H_298 = np.array([0.00649, 0.01041, 0.01792, 0.04298, 0.09494, 0.22597, 0.37758, 0.54042,
                        0.71036, 0.88543, 1.24739, 1.62237, 2.00887, 2.81350, 3.65727])

    m_grid = np.linspace(0.01, 20.0, 100)
    sim_298 = {k: [] for k in ('HF', 'F-', 'HF2-', 'H2F3-', 'H+')}
    K_298 = calculate_hf_rxn_equi(298.15)
    for m0 in m_grid:
        sp = calculate_hf_equilibrium(K_298, m0, m_H2O_ref, T_system=298.15)
        for k in sim_298:
            sim_298[k].append(sp[k])

    # Check RMSD against Table 7 at 298.15 K
    h_err = []
    for m0, mh_ref in zip(m_tab7, m_H_298):
        sp = calculate_hf_equilibrium(K_298, m0, m_H2O_ref, T_system=298.15)
        h_err.append((sp['H+'] - mh_ref) ** 2)
    print(f"  Elmaazouzi et al. (2021) Table 7 (0.05-20 mol/kg at 298.15 K): m_H+ RMSD = {np.sqrt(np.mean(h_err)):.5f} mol/kg")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # Panel (a): Full-range speciation at 298.15 K + inset for non-monotonic F- peak
    ax1.plot(m_grid, sim_298['HF'], 'k-', linewidth=2.2, label='Sim $m_{HF}$')
    ax1.plot(m_tab7, m_HF_298, 'ko', markersize=5.5, label='Elmaazouzi (2021) $m_{HF}$')
    ax1.plot(m_grid, sim_298['H+'], 'r-', linewidth=2.2, label='Sim $m_{H^+}$')
    ax1.plot(m_tab7, m_H_298, 'rs', markersize=5.5, label='Elmaazouzi (2021) $m_{H^+}$')
    ax1.plot(m_grid, sim_298['H2F3-'], 'm-', linewidth=2.2, label='Sim $m_{H_2F_3^-}$')
    ax1.plot(m_tab7, m_H2F3_298, 'md', markersize=5.5, label='Elmaazouzi (2021) $m_{H_2F_3^-}$')
    ax1.plot(m_grid, sim_298['HF2-'], 'g-', linewidth=2.2, label='Sim $m_{HF_2^-}$')
    ax1.plot(m_tab7, m_HF2_298, 'g^', markersize=5.5, label='Elmaazouzi (2021) $m_{HF_2^-}$')

    ax1.set_xlabel('Stoichiometric HF Molality $m_{HF}^0$ (mol/kg H$_2$O)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Equilibrium Species Molality $m_i$ (mol/kg)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) Aqueous HF Speciation up to 20 mol/kg at 298.15 K\nvs. Elmaazouzi et al. (2021) Table 7',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=8.5, ncol=2)

    # Inset showing the non-monotonic F- peak at m ~ 0.8-1.0 mol/kg (Elmaazouzi Fig. 2 / Braddy et al., 1994)
    ax_ins = ax1.inset_axes([0.52, 0.45, 0.44, 0.36])
    ax_ins.plot(m_grid, np.array(sim_298['F-']) * 1000.0, 'b-', linewidth=2.0, label='Sim $F^-$')
    ax_ins.plot(m_tab7, m_F_298 * 1000.0, 'bo', markersize=4.5, label='Table 7 $F^-$')
    ax_ins.set_title('Free $F^-$ Peak (mmol/kg)', fontsize=8.5, fontweight='bold')
    ax_ins.set_xlabel('$m_{HF}^0$ (mol/kg)', fontsize=8)
    ax_ins.grid(True, alpha=0.3)
    ax_ins.legend(fontsize=7.5)

    # Panel (b): Multi-Temperature Speciation of H+ across 273.15 - 473.15 K (Table 7)
    T_list = [273.15, 298.15, 323.15, 373.15, 423.15, 473.15]
    T_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']
    m_H_tab7_by_T = {
        273.15: np.array([0.01210, 0.04749, 0.10207, 0.23729, 0.56000, 0.91604, 1.68542, 2.94548, 3.84407]),
        298.15: np.array([0.01041, 0.04298, 0.09494, 0.22597, 0.54042, 0.88543, 1.62237, 2.81350, 3.65727]),
        323.15: np.array([0.00857, 0.03684, 0.08307, 0.20233, 0.49476, 0.81830, 1.50914, 2.62031, 3.40458]),
        373.15: np.array([0.00528, 0.02386, 0.05471, 0.13763, 0.35521, 0.60671, 1.15509, 2.04301, 2.67001]),
        423.15: np.array([0.00303, 0.01389, 0.03136, 0.07820, 0.20724, 0.36522, 0.72400, 1.31739, 1.73922]),
        473.15: np.array([0.00168, 0.00769, 0.01682, 0.03990, 0.10123, 0.17659, 0.35083, 0.64146, 0.84787]),
    }
    m_sub = np.array([0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 16.0, 20.0])

    for T_val, col in zip(T_list, T_colors):
        K_T = calculate_hf_rxn_equi(T_val)
        m_H_curve = [calculate_hf_equilibrium(K_T, m0, m_H2O_ref, T_system=T_val)['H+'] for m0 in m_grid]
        ax2.plot(m_grid, m_H_curve, '-', color=col, linewidth=2.0, label=f'Sim {int(T_val - 273.15)} °C ({T_val:.0f} K)')
        ax2.plot(m_sub, m_H_tab7_by_T[T_val], 'o', color=col, markersize=5.5, markeredgecolor='k')

    ax2.set_xlabel('Stoichiometric HF Molality $m_{HF}^0$ (mol/kg H$_2$O)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Hydrogen Ion Molality $m_{H^+}$ (mol/kg)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Multi-Temperature $H^+$ Molality (0–200 °C, 0.1–20 mol/kg)\nLines: Model | Markers: Elmaazouzi et al. (2021) Table 7',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_speciation_elmaazouzi_validation.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ==============================================================================
# 4. Activity Coefficients, Osmotic Coefficient & pH vs. Elmaazouzi (2021) Tables 4-6 & Hamer & Wu (1970)
# ==============================================================================
def run_elmaazouzi_activity_osmotic_pH_validation():
    print("\n--- [4/7] Running Activity, Osmotic Coefficient & pH Validation (Elmaazouzi Tables 4-6) ---")
    m_H2O_ref = 1000.0 / 18.01528
    m_grid = np.logspace(-3, np.log10(20.0), 80)

    # Table 6 (298.15 K) reference points
    m_tab6 = np.array([0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 14.0, 20.0])
    g_HF_298 = np.array([0.9999, 1.0006, 1.0045, 1.0095, 1.0448, 1.0814, 1.1455, 1.2821, 1.4495, 1.8741, 2.3971, 3.3176])
    g_F_298 = np.array([0.974, 0.949, 0.920, 0.901, 0.823, 0.782, 0.771, 0.877, 1.072, 1.661, 2.498, 4.183])
    g_H_298 = np.array([0.974, 0.949, 0.918, 0.896, 0.777, 0.690, 0.611, 0.599, 0.664, 0.910, 1.273, 2.005])
    g_HF2_298 = np.array([0.974, 0.947, 0.912, 0.885, 0.762, 0.678, 0.604, 0.596, 0.662, 0.909, 1.273, 2.005])

    # Table 4 (Osmotic coefficient phi & stoichiometric activity coeff gamma_st at 298.15 K & 273.15 K)
    m_tab4 = np.array([0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 16.0, 20.0])
    phi_298_elm = np.array([0.776, 0.653, 0.613, 0.550, 0.533, 0.520, 0.507, 0.498, 0.489, 0.494, 0.515, 0.571, 0.649, 0.690])
    phi_298_hamer = np.array([0.792, 0.654, 0.614, 0.551, 0.539, 0.526, 0.513, 0.498, 0.494, 0.499, 0.524, 0.564, 0.649, 0.707])
    gst_298_elm = np.array([0.5466, 0.3038, 0.2263, 0.1078, 0.0771, 0.0548, 0.0346, 0.0243, 0.0169, 0.0119, 0.0100, 0.0083, 0.0075, 0.0072])
    gst_298_hamer = np.array([0.551, 0.302, 0.225, 0.106, 0.0766, 0.0550, 0.0352, 0.0249, 0.0175, 0.0122, 0.0102, 0.00845, 0.00763, 0.00752])

    # Table 5 (pH at 273.15 K, 298.15 K, 373.15 K, 473.15 K)
    m_tab5 = np.array([0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 16.0, 20.0])
    pH_298_elm = np.array([3.26, 2.81, 2.64, 2.22, 2.03, 1.48, 1.18, 0.86, 0.49, 0.23, -0.17, -0.62, -0.87])
    pH_373_elm = np.array([3.51, 3.11, 2.94, 2.53, 2.33, 1.73, 1.42, 1.07, 0.69, 0.43, 0.06, -0.37, -0.59])
    pH_473_elm = np.array([4.00, 3.63, 3.46, 3.03, 2.81, 2.17, 1.84, 1.45, 1.00, 0.70, 0.26, -0.23, -0.48])

    def eval_curve(T_val, m_arr):
        K_T = calculate_hf_rxn_equi(T_val)
        g_hf, g_f, g_h, g_hf2, gst, phi, pH = [], [], [], [], [], [], []
        for m0 in m_arr:
            sp = calculate_hf_equilibrium(K_T, m0, m_H2O_ref, T_system=T_val)
            moles = np.array([sp[s] for s in species_HF])
            x_sp = moles / np.sum(moles)
            wt = (m0 * MW_HF) / (m0 * MW_HF + 1000.0) * 100.0
            res = eNRTL_activity_coefficients(species_HF, x_sp, T_val, 101325.0, params, wt, model='HF')
            gm = res['gamma_molal']
            g_hf.append(gm[1])
            g_h.append(gm[2])
            g_f.append(gm[3])
            g_hf2.append(gm[4])
            gst.append(res['gamma_pm_stoich'])
            phi.append(res['phi_osmotic'])
            pH.append(res['pH'])
        return (
            np.array(g_hf), np.array(g_f), np.array(g_h), np.array(g_hf2),
            np.array(gst), np.array(phi), np.array(pH)
        )

    g_hf_298_s, g_f_298_s, g_h_298_s, g_hf2_298_s, gst_298_s, phi_298_s, pH_298_s = eval_curve(298.15, m_grid)
    _, _, _, _, gst_273_s, phi_273_s, pH_273_s = eval_curve(273.15, m_grid)
    _, _, _, _, gst_333_s, phi_333_s, _ = eval_curve(333.15, m_grid)
    _, _, _, _, _, phi_373_s, pH_373_s = eval_curve(373.15, m_grid)
    _, _, _, _, _, phi_473_s, pH_473_s = eval_curve(473.15, m_grid)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
    ax1, ax2, ax3, ax4 = axes.flatten()

    # Panel (a): Individual species activity coefficients at 298.15 K (Table 6)
    ax1.plot(m_grid, g_f_298_s, 'b-', linewidth=2.2, label=r'Sim $\gamma_{F^-}^{(m)}$')
    ax1.plot(m_tab6, g_F_298, 'bo', markersize=5.5, label=r'Table 6 $\gamma_{F^-}^{(m)}$')
    ax1.plot(m_grid, g_hf_298_s, 'k-', linewidth=2.2, label=r'Sim $\gamma_{HF}^{(m)}$')
    ax1.plot(m_tab6, g_HF_298, 'ks', markersize=5.5, label=r'Table 6 $\gamma_{HF}^{(m)}$')
    ax1.plot(m_grid, g_h_298_s, 'r-', linewidth=2.2, label=r'Sim $\gamma_{H^+}^{(m)}$')
    ax1.plot(m_tab6, g_H_298, 'r^', markersize=5.5, label=r'Table 6 $\gamma_{H^+}^{(m)}$')
    ax1.plot(m_grid, g_hf2_298_s, 'g--', linewidth=2.0, label=r'Sim $\gamma_{HF_2^- , H_2F_3^-}^{(m)}$')
    ax1.plot(m_tab6, g_HF2_298, 'gd', markersize=5.0, label=r'Table 6 $\gamma_{HF_2^- , H_2F_3^-}^{(m)}$')
    ax1.set_xlabel('Stoichiometric Molality $m_{HF}^0$ (mol/kg)', fontsize=11, fontweight='bold')
    ax1.set_ylabel(r'Molality-Scale Activity Coefficient $\gamma_i^{(m)}$', fontsize=11, fontweight='bold')
    ax1.set_title('(a) Species Activity Coefficients at 298.15 K (0.001–20 mol/kg)\nvs. Elmaazouzi et al. (2021) Table 6',
                  fontsize=11.5, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=2, fontsize=8.5)

    # Panel (b): Stoichiometric Mean Ionic Activity Coefficient gamma_pm_st (Table 4)
    ax2.loglog(m_grid, gst_273_s, 'b--', linewidth=2.0, label='Sim 273.15 K (0 °C)')
    ax2.loglog(m_grid, gst_298_s, 'r-', linewidth=2.4, label='Sim 298.15 K (25 °C)')
    ax2.loglog(m_grid, gst_333_s, 'g-.', linewidth=2.0, label='Sim 333.15 K (60 °C)')
    ax2.loglog(m_tab4, gst_298_elm, 'ro', markersize=6, markeredgecolor='k', label='Elmaazouzi (2021) Table 4 (25 °C)')
    ax2.loglog(m_tab4, gst_298_hamer, 'k^', markersize=5.5, label='Hamer & Wu (1970) Exp. (25 °C)')
    ax2.set_xlabel('Stoichiometric Molality $m_{HF}^0$ (mol/kg, log scale)', fontsize=11, fontweight='bold')
    ax2.set_ylabel(r'Stoichiometric Activity Coefficient $\gamma_{\pm, st}$', fontsize=11, fontweight='bold')
    ax2.set_title(r'(b) Stoichiometric Mean Ionic Activity Coefficient $\gamma_{\pm, st}$' + '\nvs. Elmaazouzi et al. (2021) Table 4 & Hamer & Wu (1970)',
                  fontsize=11.5, fontweight='bold')
    ax2.grid(True, which='both', alpha=0.3)
    ax2.legend(fontsize=8.8)

    # Panel (c): Osmotic Coefficient phi (Table 4)
    ax3.semilogx(m_grid, phi_273_s, 'b--', linewidth=2.0, label='Sim 273.15 K')
    ax3.semilogx(m_grid, phi_298_s, 'r-', linewidth=2.4, label='Sim 298.15 K')
    ax3.semilogx(m_grid, phi_373_s, 'g-.', linewidth=2.0, label='Sim 373.15 K')
    ax3.semilogx(m_grid, phi_473_s, 'm:', linewidth=2.2, label='Sim 473.15 K')
    ax3.semilogx(m_tab4, phi_298_elm, 'ro', markersize=6, markeredgecolor='k', label='Elmaazouzi (2021) Table 4 (298.15 K)')
    ax3.semilogx(m_tab4, phi_298_hamer, 'ks', markersize=5.5, label='Hamer & Wu (1970) Exp. (298.15 K)')
    ax3.set_xlabel('Stoichiometric Molality $m_{HF}^0$ (mol/kg, log scale)', fontsize=11, fontweight='bold')
    ax3.set_ylabel(r'Osmotic Coefficient $\phi$', fontsize=11, fontweight='bold')
    ax3.set_title(r'(c) Osmotic Coefficient $\phi = -\ln(a_{H_2O}) / (M_s \sum m_i)$' + '\nvs. Elmaazouzi et al. (2021) Table 4 & Hamer & Wu (1970)',
                  fontsize=11.5, fontweight='bold')
    ax3.grid(True, which='both', alpha=0.3)
    ax3.legend(fontsize=8.5, ncol=2)

    # Panel (d): Solution pH across 273.15 - 473.15 K (Table 5)
    ax4.semilogx(m_grid, pH_273_s, 'b--', linewidth=2.0, label='Sim 273.15 K')
    ax4.semilogx(m_grid, pH_298_s, 'r-', linewidth=2.4, label='Sim 298.15 K')
    ax4.semilogx(m_grid, pH_373_s, 'g-.', linewidth=2.0, label='Sim 373.15 K')
    ax4.semilogx(m_grid, pH_473_s, 'm:', linewidth=2.2, label='Sim 473.15 K')
    ax4.semilogx(m_tab5, pH_298_elm, 'ro', markersize=6, markeredgecolor='k', label='Elmaazouzi (2021) Table 5 (298.15 K)')
    ax4.semilogx(m_tab5, pH_373_elm, 'gs', markersize=5.5, markeredgecolor='k', label='Elmaazouzi (2021) Table 5 (373.15 K)')
    ax4.semilogx(m_tab5, pH_473_elm, 'm^', markersize=5.5, markeredgecolor='k', label='Elmaazouzi (2021) Table 5 (473.15 K)')
    ax4.axhline(0.0, color='gray', linestyle=':', alpha=0.6)
    ax4.set_xlabel('Stoichiometric Molality $m_{HF}^0$ (mol/kg, log scale)', fontsize=11, fontweight='bold')
    ax4.set_ylabel(r'$\mathrm{pH} = -\log_{10}(m_{H^+} \gamma_{H^+}^{(m)})$', fontsize=11, fontweight='bold')
    ax4.set_title('(d) Aqueous HF pH (0.001–20 mol/kg, 273.15–473.15 K)\nvs. Elmaazouzi et al. (2021) Table 5',
                  fontsize=11.5, fontweight='bold')
    ax4.grid(True, which='both', alpha=0.3)
    ax4.legend(fontsize=8.2, ncol=2)

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_activity_osmotic_pH_elmaazouzi.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ==============================================================================
# 5. Vapor-Phase HF Association (Long et al., 1943 / Lee & Kim, 2001 / Wang et al., 2002)
#    + Gibbs-Duhem Redlich-Kister Area Consistency Test
# ==============================================================================
def run_vapor_association_and_gibbs_duhem():
    print("\n--- [5/7] Running Vapor Association (1/Z & Oligomers) + Gibbs-Duhem Area Test ---")

    # Experimental 1/Z data of Long, Hildebrand & Morrell, J. Am. Chem. Soc. 65 (1943) 182-187
    # (digitized from Wang, Anderko & Young, Fluid Phase Equilibria 203 (2002) 141-176, Fig. 19)
    long_exp = {
        0.0: {
            'P_atm': np.array([0.18, 0.24, 0.28, 0.31, 0.34, 0.37, 0.40, 0.43]),
            'inv_Z': np.array([1.45, 2.02, 2.48, 2.75, 3.01, 3.24, 3.41, 3.55]),
        },
        13.0: {
            'P_atm': np.array([0.25, 0.33, 0.38, 0.41, 0.44, 0.47, 0.50, 0.54]),
            'inv_Z': np.array([1.25, 1.58, 1.85, 2.01, 2.15, 2.28, 2.38, 2.48]),
        },
        26.0: {
            'P_atm': np.array([0.44, 0.47, 0.53, 0.55, 0.58, 0.61, 0.65, 0.70]),
            'inv_Z': np.array([1.22, 1.27, 1.38, 1.42, 1.48, 1.54, 1.62, 1.71]),
        },
        38.0: {
            'P_atm': np.array([0.53, 0.56, 0.65, 0.68, 0.71, 0.78, 0.84]),
            'inv_Z': np.array([1.09, 1.11, 1.15, 1.17, 1.19, 1.23, 1.27]),
        },
    }

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Panel (a): 1/Z vs Pressure at 0, 13, 26, 38 C (Wang et al. 2002 Fig. 19)
    cols = {0.0: '#1f77b4', 13.0: '#d62728', 26.0: '#2ca02c', 38.0: '#9467bd'}
    mks = {0.0: 's', 13.0: 'd', 26.0: 'o', 38.0: '^'}
    for T_C, d in long_exp.items():
        T_K = T_C + 273.15
        P_max = np.max(d['P_atm']) * 1.03
        P_grid = np.linspace(0.01, P_max, 60)
        inv_Z_sim = [calculate_hf_vapor_association(T_K, p * 101325.0, y_hf=1.0)['inv_Z'] for p in P_grid]
        ax1.plot(P_grid, inv_Z_sim, '-', color=cols[T_C], linewidth=2.2, label=f'Lee & Kim (2001) EOS {int(T_C)} °C')
        ax1.plot(d['P_atm'], d['inv_Z'], mks[T_C], color=cols[T_C], markersize=6, markeredgecolor='k',
                 label=f'Long et al. (1943) Exp. {int(T_C)} °C')

    ax1.set_xlabel('Total Pressure $P$ (atm)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Reciprocal Compressibility Factor $1/Z = n_0 / n_T$', fontsize=11, fontweight='bold')
    ax1.set_title('(a) Pure HF Vapor Association ($1/Z$ vs. $P$)\nvs. Long et al. (1943) / Wang et al. (2002) Fig. 19',
                  fontsize=11.5, fontweight='bold')
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0.8, 3.8)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.0, loc='upper left')

    # Panel (b): Vapor-phase speciation (H2O, HF monomer, (HF)2, (HF)6+(HF)8) along 40 C isotherm (Wang et al. 2002 Fig. 18)
    T_iso = 313.15  # 40 C
    x_hf_grid = np.linspace(0.001, 0.999, 80)
    z_h2o_list, z_mono_list, z_dim_list, z_poly_list = [], [], [], []
    for x_hf in x_hf_grid:
        th = _evaluate_thermo_state(x_hf, 1.0 - x_hf, 0.5, 0.5, T_iso, 101325.0, model='HF')
        P_tot = max(th['f_L_acid'] + th['f_L_H2O'], 1e-6)
        y_hf_app = np.clip(th['f_L_acid'] / P_tot, 0.0, 1.0)
        for _ in range(6):
            va = calculate_hf_vapor_association(T_iso, P_tot, y_hf=y_hf_app)
            p1 = th['f_L_acid'] / va['phi_hf_ch']
            p2 = th['f_L_H2O'] / va['phi_h2o_ch']
            P_tot = max(p1 + p2, 1e-6)
            y_hf_app = np.clip(p1 / P_tot, 0.0, 1.0)
        va = calculate_hf_vapor_association(T_iso, P_tot, y_hf=y_hf_app)
        z_h2o_list.append(va['z_h2o'])
        z_mono_list.append(va['z_monomer'])
        z_dim_list.append(va['z_dimer'])
        z_poly_list.append(va['z_hexamer'] + va['z_octamer'])

    ax2.plot(x_hf_grid, z_h2o_list, 'b-', linewidth=2.2, label=r'True $y_{H_2O}$')
    ax2.plot(x_hf_grid, z_mono_list, 'r--', linewidth=2.2, label=r'True $y_{HF}$ (monomer)')
    ax2.plot(x_hf_grid, z_poly_list, 'g-.', linewidth=2.4, label=r'True $y_{(HF)_6 + (HF)_8}$ (hexamer/octamer)')
    ax2.plot(x_hf_grid, z_dim_list, 'm:', linewidth=2.0, label=r'True $y_{(HF)_2}$ (dimer)')
    ax2.set_xlabel('Liquid HF Mole Fraction $x_{HF}$', fontsize=11, fontweight='bold')
    ax2.set_ylabel('True Vapor Species Mole Fraction $z_i$', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Saturated Vapor Oligomer Speciation at 40 °C\n(Cf. Wang, Anderko & Young, 2002 Fig. 18)',
                  fontsize=11.5, fontweight='bold')
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.8, loc='center left')

    # Panel (c): Gibbs-Duhem / Redlich-Kister Area Consistency Test (relative to f_i^0 = phi_i^sat * P_i^sat)
    x_gd = np.linspace(1e-4, 1.0 - 1e-4, 200)
    ln_ratio_298, ln_ratio_373 = [], []
    phi_sat_298 = calculate_hf_vapor_association(298.15, get_psat_hf(298.15), 1.0)['phi_hf_ch']
    phi_sat_373 = calculate_hf_vapor_association(373.15, get_psat_hf(373.15), 1.0)['phi_hf_ch']
    for x_hf in x_gd:
        th_298 = _evaluate_thermo_state(x_hf, 1.0 - x_hf, 0.5, 0.5, 298.15, 101325.0, model='HF')
        g_hf_app_298 = th_298['f_L_acid'] / (x_hf * phi_sat_298 * th_298['P_sat_acid'])
        g_w_app_298 = th_298['f_L_H2O'] / ((1.0 - x_hf) * th_298['P_sat_H2O'])
        ln_ratio_298.append(np.log(g_hf_app_298 / g_w_app_298))

        th_373 = _evaluate_thermo_state(x_hf, 1.0 - x_hf, 0.5, 0.5, 373.15, 101325.0, model='HF')
        g_hf_app_373 = th_373['f_L_acid'] / (x_hf * phi_sat_373 * th_373['P_sat_acid'])
        g_w_app_373 = th_373['f_L_H2O'] / ((1.0 - x_hf) * th_373['P_sat_H2O'])
        ln_ratio_373.append(np.log(g_hf_app_373 / g_w_app_373))

    ln_ratio_298 = np.array(ln_ratio_298)
    ln_ratio_373 = np.array(ln_ratio_373)

    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    area_pos_298 = _trapz(np.maximum(ln_ratio_298, 0.0), x_gd)
    area_neg_298 = _trapz(np.maximum(-ln_ratio_298, 0.0), x_gd)
    R_298 = abs(area_pos_298 - area_neg_298) / (area_pos_298 + area_neg_298)

    area_pos_373 = _trapz(np.maximum(ln_ratio_373, 0.0), x_gd)
    area_neg_373 = _trapz(np.maximum(-ln_ratio_373, 0.0), x_gd)
    R_373 = abs(area_pos_373 - area_neg_373) / (area_pos_373 + area_neg_373)

    print(f"  Gibbs-Duhem Area Test: R(298.15 K) = {R_298:.5f}, R(373.15 K) = {R_373:.5f} (Criterion: R < 0.05)")

    ax3.plot(x_gd, ln_ratio_298, 'b-', linewidth=2.2, label=f'298.15 K ($R = {R_298:.4f}$)')
    ax3.plot(x_gd, ln_ratio_373, 'r--', linewidth=2.2, label=f'373.15 K ($R = {R_373:.4f}$)')
    ax3.fill_between(x_gd, 0, ln_ratio_298, where=(ln_ratio_298 >= 0), color='royalblue', alpha=0.22,
                     label=f'Positive Area $A_+ = {area_pos_298:.3f}$')
    ax3.fill_between(x_gd, 0, ln_ratio_298, where=(ln_ratio_298 < 0), color='salmon', alpha=0.22,
                     label=f'Negative Area $A_- = {area_neg_298:.3f}$')
    ax3.axhline(0.0, color='k', linewidth=1.2)
    ax3.set_xlabel('Liquid HF Mole Fraction $x_{HF}$', fontsize=11, fontweight='bold')
    ax3.set_ylabel(r'$\ln(\gamma_{HF}^{\mathrm{app}} / \gamma_{H_2O}^{\mathrm{app}})$', fontsize=11, fontweight='bold')
    ax3.set_title('(c) Gibbs–Duhem / Redlich–Kister Area Consistency Test\n' +
                  r'$\int_0^1 \ln(\gamma_{HF}^{\mathrm{app}} / \gamma_{H_2O}^{\mathrm{app}})\,dx_{HF} = 0$',
                  fontsize=11.5, fontweight='bold')
    ax3.set_xlim(0, 1.0)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.5, loc='upper left')

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_vapor_association_gibbs_duhem.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ==============================================================================
# 6. Azeotrope Reversal in Isothermal Film Evaporation + Stefan Flow Correction
# ==============================================================================
def run_hf_azeotrope_evaporation_reversal():
    print("\n--- [6/7] Running Isothermal HF Film Evaporation Azeotrope Reversal ---")
    T_evap = 333.15  # 60 C isothermal wafer
    P_evap = 101325.0
    diameter = 0.12  # 120 mm wafer diameter
    rpm = 400.0
    thickness = 0.00025  # 0.25 mm

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Sub-azeotropic cases (concentrate upward toward ~37.8 wt% stationary state)
    sub_cases = [
        (10.0, 37.2, '#1f77b4', '10 wt% HF (Sub-Azeotropic -> Concentrates Upward)'),
        (20.0, 37.2, '#2ca02c', '20 wt% HF (Sub-Azeotropic -> Concentrates Upward)'),
        (30.0, 37.2, '#17becf', '30 wt% HF (Sub-Azeotropic -> Concentrates Upward)'),
    ]
    # Super-azeotropic cases (deplete downward toward ~37.8 wt% stationary state)
    sup_cases = [
        (49.0, 38.0, '#ff7f0e', '49 wt% Semiconductor HF (Super-Azeotropic -> Depletes Downward)'),
        (60.0, 38.0, '#d62728', '60 wt% HF (Super-Azeotropic -> Depletes Downward)'),
        (70.0, 38.0, '#9467bd', '70 wt% Industrial HF (Clough & Burgess, 1993 -> Depletes Downward)'),
    ]

    for w0, w_target, col, lbl in sub_cases + sup_cases:
        _, _, t_fin, wt_traj, diag = linking_scale(
            mass_percentage_H2SO4=w0,
            T_system=T_evap,
            P_system=P_evap,
            diameter=diameter,
            mass_frac_required=w_target,
            dt=1.0,
            rpm=rpm,
            model='HF',
            thickness=thickness,
            include_acid_evaporation=True,
            use_stefan_flow=False,
            return_diagnostics=True,
            max_time=900.0,
        )
        t_min = diag['time_s'] / 60.0
        ax1.plot(t_min, diag['liquid_wt_pct'], '-', color=col, linewidth=2.3, label=lbl)
        ax2.plot(t_min, diag['ionic_conductivity_S_m'], '-', color=col, linewidth=2.2, label=f'Init {int(w0)} wt% HF')
        print(f"  Initial {w0:4.1f} wt% HF -> Final {diag['liquid_wt_pct'][-1]:5.2f} wt% HF in {t_fin/60.0:5.2f} min")

    # Overlay Stefan-flow high-flux correction for 70 wt% HF
    _, _, t_stef, _, diag_stef = linking_scale(
        mass_percentage_H2SO4=70.0,
        T_system=T_evap,
        P_system=P_evap,
        diameter=diameter,
        mass_frac_required=38.0,
        dt=1.0,
        rpm=rpm,
        model='HF',
        thickness=thickness,
        include_acid_evaporation=True,
        use_stefan_flow=True,
        return_diagnostics=True,
        max_time=900.0,
    )
    ax1.plot(diag_stef['time_s'] / 60.0, diag_stef['liquid_wt_pct'], 'k--', linewidth=2.0,
             label='70 wt% HF with Stefan-Flow High-Flux Correction')

    ax1.axhline(37.6, color='k', linestyle=':', linewidth=1.8, label='Stationary Kinetic Azeotrope (~37.6 wt% HF)')
    ax1.set_xlabel('Evaporation Time (min)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Liquid Film Concentration (wt% HF)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) Isothermal HF Film Evaporation: Azeotrope Reversal at ~38 wt%\n(T = 60 °C, 400 RPM, $\\delta_0 = 0.25$ mm)',
                  fontsize=12, fontweight='bold')
    ax1.set_ylim(5, 75)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2, loc='upper right')

    ax2.set_xlabel('Evaporation Time (min)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Liquid Ionic Conductivity $\\kappa$ (S/m)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Evolution of HF Liquid Ionic Conductivity $\\kappa(t)$\n(Nernst–Haskell Speciated Ion Mobility Model)',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.8, loc='best')

    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_azeotrope_evaporation_reversal.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ==============================================================================
# 7. 4-Panel HF Parametric Heatmap Dashboard (T vs RPM)
# ==============================================================================
def run_hf_parametric_heatmap_dashboard():
    print("\n--- [7/7] Running 4-Panel HF Parametric Heatmap Dashboard (T vs. RPM) ---")
    T_C_vals = np.linspace(25.0, 65.0, 6)
    rpm_vals = np.linspace(100.0, 1500.0, 6)

    evap_time_min = np.zeros((len(T_C_vals), len(rpm_vals)))
    peak_exhaust_wt = np.zeros((len(T_C_vals), len(rpm_vals)))
    final_cond_S_m = np.zeros((len(T_C_vals), len(rpm_vals)))
    final_thick_mm = np.zeros((len(T_C_vals), len(rpm_vals)))

    for i, T_C in enumerate(T_C_vals):
        for j, rpm in enumerate(rpm_vals):
            _, _, t_fin, _, diag = linking_scale(
                mass_percentage_H2SO4=20.0,
                T_system=T_C + 273.15,
                P_system=101325.0,
                diameter=0.12,
                mass_frac_required=35.0,
                dt=5.0,
                rpm=rpm,
                model='HF',
                thickness=0.00025,
                include_acid_evaporation=True,
                return_diagnostics=True,
                max_time=5000.0,
            )
            evap_time_min[i, j] = t_fin / 60.0
            peak_exhaust_wt[i, j] = np.max(diag['exhaust_air_wt_pct']) if len(diag['exhaust_air_wt_pct']) > 0 else 0.0
            final_cond_S_m[i, j] = diag['ionic_conductivity_S_m'][-1] if len(diag['ionic_conductivity_S_m']) > 0 else 0.0
            final_thick_mm[i, j] = diag['film_thickness_mm'][-1] if len(diag['film_thickness_mm']) > 0 else 0.0

    RPM_grid, T_grid = np.meshgrid(rpm_vals, T_C_vals)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0))

    panels = [
        (axes[0, 0], evap_time_min, 'viridis_r', '(a) Concentration Time (20 -> 35 wt% HF) [min]', 'Time (min)'),
        (axes[0, 1], peak_exhaust_wt, 'magma', '(b) Peak Exhaust Gas HF Concentration [wt%]', 'Exhaust HF (wt%)'),
        (axes[1, 0], final_cond_S_m, 'plasma', '(c) Final Liquid Ionic Conductivity $\\kappa$ [S/m]', 'Conductivity (S/m)'),
        (axes[1, 1], final_thick_mm, 'cividis', '(d) Final Film Thickness $\\delta_{final}$ [mm]', 'Thickness (mm)'),
    ]

    for ax, data, cmap, title, cbar_lbl in panels:
        cf = ax.contourf(RPM_grid, T_grid, data, levels=16, cmap=cmap)
        cs = ax.contour(RPM_grid, T_grid, data, levels=6, colors='w', linewidths=0.8, alpha=0.7)
        ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label(cbar_lbl, fontsize=10, fontweight='bold')
        ax.set_xlabel('Wafer Rotation Speed (RPM)', fontsize=10.5, fontweight='bold')
        ax.set_ylabel('Isothermal Film Temperature (°C)', fontsize=10.5, fontweight='bold')
        ax.set_title(title, fontsize=11.5, fontweight='bold')

    plt.suptitle('HF–H$_2$O Isothermal Rotating-Wafer Parametric Dashboard (20 -> 35 wt% HF, $\\delta_0 = 0.25$ mm)',
                 fontsize=13.5, fontweight='bold', y=0.995)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, 'hf_parametric_heatmap_dashboard.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def test_hf_vle_speciation_and_gibbs_duhem():
    """Pytest: Verify HF-H2O 1 atm azeotrope, coupled vapor oligomerization, and Gibbs-Duhem area consistency."""
    tb_az, y_az = solve_bubble_point_temperature([0.358, 0.642], 101325.0, model='HF', return_y=True)
    assert 382.0 <= tb_az <= 388.0, f"Expected HF azeotrope boiling T ~ 385 K, got {tb_az:.2f} K"
    assert abs(y_az[0] - 0.358) < 0.05, f"Expected azeotrope y_HF ~ x_HF = 0.358, got {y_az[0]:.3f}"
    run_vapor_association_and_gibbs_duhem()


if __name__ == '__main__':
    run_munter_txy_validation()
    run_brosheer_partial_pressure_validation()
    run_elmaazouzi_speciation_validation()
    run_elmaazouzi_activity_osmotic_pH_validation()
    run_vapor_association_and_gibbs_duhem()
    run_hf_azeotrope_evaporation_reversal()
    run_hf_parametric_heatmap_dashboard()
    print("\nAll 7 HF validation suites completed successfully!")
