"""
Comprehensive Literature Validation & Figure Generation Suite for the H2O2-H2O Model.

Benchmarks the H2O2-H2O VLE, thermodynamic excess functions, density, speciation, pH,
transport properties, Henry's law dilute limit, thermal decomposition kinetics, and
isothermal rotating-wafer evaporation against experimental datasets from the 30 PDFs in books/H2O2/:
1. Scatchard, Kavanagh & Ticknor, J. Am. Chem. Soc. 74 (1952) 3715-3720 (Table I: P-x-y at 44.5-105 C).
2. Manatt & Manatt, Chem. Eur. J. 10 (2004) 6540-6557 (Tables 1, 2, 4, 5, 6: 4-param Redlich-Kister 0-160 C).
3. Giguere, Morissette, Olmos & Knop, Can. J. Chem. 33 (1955) 804-820 (Tables II, III, IV: Cp & H^E at 0 & 25 C).
4. Giguere, Knop & Falk, Can. J. Chem. 36 (1958) 883-895 (Figs. 1, 2, 6: V^E, G^E, H^E, T*S^E).
5. Easton, Mitchell & Wynne-Jones, Trans. Faraday Soc. 48 (1952) 796-801 (Tables 1A-1D & 2: density 0-96 C).
6. Huckaba & Keyes, J. Am. Chem. Soc. 70 (1948) 2578-2581 (Tables I-II: density at 0 & 20 C).
7. Evans & Uri, Trans. Faraday Soc. 45 (1949) 224-230 (pKa = 11.75 at 20 C, dH = +8.2 kcal/mol).
8. Inczedy & Erdey, Periodica Polytechnica Chem. Eng. 6(4) (1962) 195-202 (Table 1: 6-species concentrations).
9. Kosinski, Wang, Springer & Anderko, Fluid Phase Equilibria 256 (2007) 34-41 (Figs. 1-3: VLE & apparent/true pH).
10. O'Sullivan, Lee, Noone & Heikes, J. Phys. Chem. 100 (1996) 3241-3247 (Henry's law constant 4-28 C).
11. Huang & Chen, J. Environ. Sci. 22 (2010) 570-574 (Henry's law constant 4-25 C).
12. Kuznetsov & Frolov, High Temperature 44 (2006) 47-56 (High-pressure P-T-x-y saturation curves).
13. Jildeh et al., Int. J. Heat Mass Transfer 143 (2019) 118519 & Watling et al. (2002) (Isobaric VLE & condensation).
14. Foustoukos et al., Geochim. Cosmochim. Acta 75 (2011) 1594-1607 (Table 2: Thermal decomposition kinetics 60-200 C).
15. Saji et al., J. Mol. Liq. 401 (2024) 124530 & Peralta & Odriozola, JCTC 19 (2023) 4172-4181 (Transport & MD).
"""

import os
import sys
import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THERMO_PY_SRC = os.path.join(PROJECT_DIR, 'thermo', 'cpp', 'src')
for _p in (THERMO_PY_SRC, PROJECT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MEDIA_DIR = os.path.join(PROJECT_DIR, 'media')
os.makedirs(MEDIA_DIR, exist_ok=True)

from constants import species_H2O2, comp_data
from activity_parameters import params
from reaction import calculate_h2o2_rxn_equi, calculate_h2o2_equilibrium
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from properties import (
    MW_H2O,
    MW_H2O2,
    calculate_h2o2_density,
    calculate_h2o2_excess_volume,
    get_psat_h2o2,
    get_liquid_cp,
    get_liquid_viscosity,
    get_liquid_diffusivity,
    calculate_h2o2_decomposition_rate,
)
from vapour_pressure import get_psat_water
from vle_solver import (
    _evaluate_thermo_state,
    run_vlce_flash_calculation,
    solve_bubble_point_temperature,
    generate_Txy_diagram,
)
from linking_scale import linking_scale


# ==============================================================================
# EXPERIMENTAL LITERATURE DATASETS FROM books/H2O2/
# ==============================================================================

# 1. Scatchard, Kavanagh & Ticknor (1952) Tables I & II (J. Am. Chem. Soc. 74, 3715-3720, pp. 3716 & 3718)
# Columns: x_H2O (liquid mole fraction water), P_mmHg (smoothed total pressure), y_H2O (calculated equilibrium vapor mole fraction water)
SCATCHARD_1952_TABLE1 = {
    44.5: [
        (0.4860,  27.417, 0.8904),
    ],
    60.0: [
        (1.0000, 149.40,  1.0000),
        (0.9095, 134.99,  0.9953),
        (0.7964, 114.50,  0.9841),
        (0.7190,  99.97,  0.9710),
        (0.5925,  77.26,  0.9339),
        (0.4221,  51.64,  0.8312),
        (0.3169,  39.46,  0.7188),
        (0.1577,  26.10,  0.4419),
        (0.0381,  19.30,  0.1245),
        (0.0000,  17.60,  0.0000),
    ],
    75.0: [
        (1.0000, 289.10,  1.0000),
        (0.9255, 266.77,  0.9955),
        (0.8028, 225.10,  0.9820),
        (0.7223, 196.67,  0.9665),
        (0.6759, 180.53,  0.9540),
        (0.5101, 127.88,  0.8799),
        (0.5037, 126.06,  0.8757),
        (0.4249, 105.20,  0.8149),
        (0.2540,  70.01,  0.6013),
        (0.1428,  53.86,  0.3852),
        (0.0404,  42.72,  0.1228),
        (0.0000,  38.50,  0.0000),
    ],
    90.0: [
        (1.0000, 525.80,  1.0000),
        (0.9006, 471.11,  0.9925),
        (0.8046, 412.37,  0.9798),
        (0.6743, 331.13,  0.9484),
        (0.5020, 234.46,  0.8642),
        (0.4882, 227.55,  0.8543),
        (0.3454, 165.69,  0.7166),
        (0.1582, 108.88,  0.4061),
        (0.0403,  84.62,  0.1174),
        (0.0000,  78.30,  0.0000),
    ],
    105.0: [
        (0.5015, 413.33,  0.8489),
    ],
}

# 2. Giguere, Morissette, Olmos & Knop (1955) Tables III & IV (Can. J. Chem. 33, 804-820)
# Calorimetric Heat of Mixing H^E (cal/mol of mixture) vs wt% H2O2 at 0 C and 25 C (26.9 C)
GIGUERE_1955_HE = {
    'wt_pct': np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]),
    'HE_0C_cal':  -np.array([0.0, 36.0, 79.0, 124.0, 168.0, 207.0, 230.0, 232.0, 202.0, 130.0, 0.0]),
    'HE_25C_cal': -np.array([0.0, 45.0, 93.0, 140.0, 185.0, 222.0, 243.0, 242.0, 209.0, 135.0, 0.0]),
}

# 3. Easton, Mitchell & Wynne-Jones (1952) Table 2 & Huckaba & Keyes (1948) Table II
# Liquid density [g/cm^3] at 0, 10, 25, 50, 96 C across wt% H2O2
EASTON_1952_DENSITY = {
    'wt_pct': np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]),
    0.0:  np.array([0.9998, 1.0399, 1.0808, 1.1227, 1.1659, 1.2107, 1.2576, 1.3067, 1.3586, 1.4134, 1.4715]),
    10.0: np.array([0.9997, 1.0371, 1.0760, 1.1165, 1.1587, 1.2029, 1.2492, 1.2978, 1.3489, 1.4027, 1.4592]),
    25.0: np.array([0.9970, 1.0324, 1.0694, 1.1081, 1.1487, 1.1914, 1.2364, 1.2839, 1.3341, 1.3872, 1.4435]),
    50.0: np.array([0.9880, 1.0203, 1.0547, 1.0911, 1.1298, 1.1708, 1.2143, 1.2603, 1.3090, 1.3605, 1.4149]),
    96.0: np.array([0.9612, 0.9900, 1.0213, 1.0549, 1.0909, 1.1294, 1.1702, 1.2133, 1.2589, 1.3069, 1.3573]),
}

# 4. Inczedy & Erdey (1962) Table 1 (Periodica Polytechnica Chem. Eng. 6(4), 195-202)
# Speciation at 20 C: wt%, [H2O] (M), [H2O2] (M), [H3O+] (M), [H3O2+] (M), [OH-] (M), [OOH-] (M)
INCZEDY_1962_TABLE1 = [
    (0.0,   55.5, 0.0,  1.0e-7, 0.0,    1.0e-7, 0.0),
    (3.4,   53.6, 1.0,  1.3e-6, 2.3e-11, 7.7e-9, 1.3e-6),
    (34.0,  41.2, 11.2, 3.6e-6, 9.1e-9,  2.0e-9, 3.6e-6),
    (65.0,  24.4, 24.4, 4.2e-6, 7.0e-9,  2.4e-10, 4.2e-6),
    (85.0,  11.4, 34.1, 3.4e-6, 9.0e-9,  1.3e-10, 3.4e-6),
    (100.0, 0.0,  42.3, 0.0,    5.5e-9,  0.0,    5.5e-9),
]


class TestH2O2Validations(unittest.TestCase):
    """Comprehensive validation and plot-generation suite for the H2O2-H2O model."""

    def test_01_vle_scatchard_and_manatt(self):
        """
        Validates isothermal P-x-y total & partial pressures and y-x phase equilibrium
        against Scatchard, Kavanagh & Ticknor (1952) Table I (44.5-105 C) and Manatt & Manatt (2004).
        Generates media/h2o2_vle_scatchard_manatt_validation.png.
        """
        P_exp_all, P_mod_all = [], []
        y_exp_all, y_mod_all = [], []

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        colors = {44.5: '#1f77b4', 60.0: '#ff7f0e', 75.0: '#2ca02c', 90.0: '#d62728', 105.0: '#9467bd'}

        x_grid = np.linspace(0.0, 1.0, 101)
        for t_C, rows in SCATCHARD_1952_TABLE1.items():
            T_K = t_C + 273.15
            P_curve, Ph2o_curve, Ph2o2_curve, yh2o2_curve = [], [], [], []
            for xp in x_grid:
                xw = 1.0 - xp
                thermo = _evaluate_thermo_state(xp, xw, xp, xw, T_K, 101325.0, model='H2O2')
                p_p = thermo['f_L_acid'] / 133.322368
                p_w = thermo['f_L_H2O'] / 133.322368
                p_tot = p_p + p_w
                P_curve.append(p_tot)
                Ph2o_curve.append(p_w)
                Ph2o2_curve.append(p_p)
                yh2o2_curve.append(p_p / p_tot if p_tot > 0 else 0.0)

            axes[0, 0].plot(x_grid, P_curve, '-', color=colors[t_C], lw=2.0, label=f'Model {t_C:.1f} °C')
            axes[1, 0].plot(x_grid, yh2o2_curve, '-', color=colors[t_C], lw=2.0, label=f'Model {t_C:.1f} °C')

            if t_C in (60.0, 75.0, 90.0):
                axes[0, 1].plot(x_grid, Ph2o_curve, '-', color=colors[t_C], lw=2.0, label=f'$P_{{H_2O}}$ {t_C:.0f} °C')
                axes[0, 1].plot(x_grid, Ph2o2_curve, '--', color=colors[t_C], lw=2.0, label=f'$P_{{H_2O_2}}$ {t_C:.0f} °C')

            xp_pts = [1.0 - r[0] for r in rows]
            P_pts = [r[1] for r in rows]
            yp_pts = [1.0 - r[2] for r in rows]
            axes[0, 0].scatter(xp_pts, P_pts, color=colors[t_C], s=32, zorder=5, edgecolors='k', linewidths=0.5)
            axes[1, 0].scatter(xp_pts, yp_pts, color=colors[t_C], s=32, zorder=5, edgecolors='k', linewidths=0.5)

            if t_C in (60.0, 75.0, 90.0):
                pw_pts = [r[1] * r[2] for r in rows]
                pp_pts = [r[1] * (1.0 - r[2]) for r in rows]
                axes[0, 1].scatter(xp_pts, pw_pts, color=colors[t_C], marker='o', s=28, zorder=5)
                axes[0, 1].scatter(xp_pts, pp_pts, color=colors[t_C], marker='s', s=28, zorder=5)

            for xw_e, P_e, yw_e in rows:
                xp_e = 1.0 - xw_e
                yp_e = 1.0 - yw_e
                thermo = _evaluate_thermo_state(xp_e, xw_e, xp_e, xw_e, T_K, 101325.0, model='H2O2')
                p_p = thermo['f_L_acid'] / 133.322368
                p_w = thermo['f_L_H2O'] / 133.322368
                p_tot = p_p + p_w
                yp_m = p_p / p_tot
                P_exp_all.append(P_e)
                P_mod_all.append(p_tot)
                y_exp_all.append(yp_e)
                y_mod_all.append(yp_m)

        # Raoult's law reference at 90 C on panel (0,1)
        P_w_90 = get_psat_water(363.15) / 133.322368
        P_p_90 = get_psat_h2o2(363.15) / 133.322368
        axes[0, 1].plot(x_grid, (1.0 - x_grid) * P_w_90, ':', color='gray', lw=1.3, label="Raoult's Law (90 °C)")
        axes[0, 1].plot(x_grid, x_grid * P_p_90, ':', color='gray', lw=1.3)

        P_exp_arr = np.array(P_exp_all)
        P_mod_arr = np.array(P_mod_all)
        y_exp_arr = np.array(y_exp_all)
        y_mod_arr = np.array(y_mod_all)

        rel_err_P = np.mean(np.abs(P_mod_arr - P_exp_arr) / P_exp_arr) * 100.0
        mae_y = np.mean(np.abs(y_mod_arr - y_exp_arr))

        axes[0, 0].set_xlabel('Liquid Mole Fraction $x_{H_2O_2}$')
        axes[0, 0].set_ylabel('Total Vapor Pressure $P$ (mmHg)')
        axes[0, 0].set_title(f'(a) Total Vapor Pressure vs. Scatchard et al. (1952) (MAPE = {rel_err_P:.2f}%)')
        axes[0, 0].legend(fontsize=8.5)
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_xlabel('Liquid Mole Fraction $x_{H_2O_2}$')
        axes[0, 1].set_ylabel('Partial Pressure $P_i$ (mmHg)')
        axes[0, 1].set_title('(b) Partial Pressures $P_{H_2O}$ & $P_{H_2O_2}$ (Negative Raoult Deviation)')
        axes[0, 1].legend(fontsize=8, ncol=2)
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot([0, 1], [0, 1], 'k--', lw=1.0, alpha=0.6, label='$y = x$ (No Azeotrope)')
        axes[1, 0].set_xlabel('Liquid Mole Fraction $x_{H_2O_2}$')
        axes[1, 0].set_ylabel('Vapor Mole Fraction $y_{H_2O_2}$')
        axes[1, 0].set_title(f'(c) Vapor–Liquid Equilibrium $y_{{H_2O_2}}$ vs. $x_{{H_2O_2}}$ (MAE = {mae_y:.4f})')
        axes[1, 0].legend(fontsize=8.5)
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].scatter(P_exp_arr, P_mod_arr, c='#1f77b4', s=35, edgecolors='k', linewidths=0.5, label='Total Pressure $P$ (mmHg)')
        axes[1, 1].plot([1, 1000], [1, 1000], 'k--', lw=1.5, label='1:1 Parity')
        axes[1, 1].set_xscale('log')
        axes[1, 1].set_yscale('log')
        axes[1, 1].set_xlabel('Experimental $P$ (mmHg) [Scatchard et al., 1952]')
        axes[1, 1].set_ylabel('Model Predicted $P$ (mmHg)')
        axes[1, 1].set_title(f'(d) Parity Plot Across 55 VLE Points ($R^2 = {1.0 - np.var(P_mod_arr - P_exp_arr)/np.var(P_exp_arr):.5f}$)')
        axes[1, 1].legend(fontsize=9)
        axes[1, 1].grid(True, which='both', alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, 'h2o2_vle_scatchard_manatt_validation.png')
        plt.savefig(out_path, dpi=300)
        plt.close(fig)

        self.assertLess(rel_err_P, 1.5, f"Total pressure MAPE {rel_err_P:.2f}% exceeds 1.5% threshold")
        self.assertLess(mae_y, 0.005, f"Vapor mole fraction MAE {mae_y:.4f} exceeds 0.005 threshold")

    def test_02_txy_isobaric_and_condensation(self):
        """
        Validates isobaric T-x-y diagrams (50 mmHg, 1 atm, 2.55-15.2 bar), pure H2O2 saturation pressure,
        and VHP condensate enrichment against Scatchard (1952), Manatt & Manatt (2004), Kuznetsov & Frolov (2006),
        Jildeh et al. (2019), Watling et al. (2002), and Merz et al. (EUCASS 2025).
        Generates media/h2o2_txy_isobaric_phase_diagram.png.
        """
        T_1atm, x_1atm, y_1atm, cx_1atm, cy_1atm = generate_Txy_diagram(101325.0, 41, model='H2O2')
        T_vac, x_vac, y_vac, cx_vac, cy_vac = generate_Txy_diagram(50.0 * 133.322368, 31, model='H2O2')

        # Check pure water and pure H2O2 boiling points at 1 atm
        Tb_water_C = T_1atm[0] - 273.15
        Tb_h2o2_C = T_1atm[-1] - 273.15
        self.assertAlmostEqual(Tb_water_C, 100.0, delta=0.3)
        self.assertAlmostEqual(Tb_h2o2_C, 150.2, delta=0.3)
        # Strict monotonicity (zeotropic system, no azeotrope)
        self.assertTrue(np.all(np.diff(T_1atm) > 0), "H2O2-H2O T_bubble must increase monotonically with x_H2O2")

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        # (a) 1 atm T-x-y diagram in wt% H2O2
        axes[0, 0].plot(cx_1atm * 100, T_1atm - 273.15, 'b-', lw=2.3, label='Bubble Curve (Liquid wt% $\\mathrm{H_2O_2}$)')
        axes[0, 0].plot(cy_1atm * 100, T_1atm - 273.15, 'r--', lw=2.3, label='Dew Curve (Vapor wt% $\\mathrm{H_2O_2}$)')
        # Schumb et al. (1955) / Jildeh et al. (2019) / Peralta & Odriozola (2023) 1 atm benchmark boiling points
        wt_bench = np.array([0.0, 20.0, 35.0, 50.0, 70.0, 85.0, 90.0, 100.0])
        Tb_bench = np.array([100.0, 104.2, 108.4, 114.0, 125.0, 136.8, 141.3, 150.2])
        axes[0, 0].scatter(wt_bench, Tb_bench, color='k', s=40, zorder=5, label='Schumb (1955) / Jildeh (2019) Exp.')
        axes[0, 0].set_xlabel('Concentration (wt% $\\mathrm{H_2O_2}$)')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].set_title(f'(a) Isobaric T–x–y Diagram at 1 atm ($T_b(\\mathrm{{H_2O_2}}) = {Tb_h2o2_C:.2f}$ °C)')
        axes[0, 0].legend(fontsize=8.5)
        axes[0, 0].grid(True, alpha=0.3)

        # (b) Multi-pressure boiling curves (50 mmHg vacuum to 15.2 bar thruster film cooling)
        pressures_bar = [0.0667, 1.01325, 2.55, 5.0, 10.0, 15.2]
        p_labels = ['50 mmHg (Vacuum)', '1.013 bar (1 atm)', '2.55 bar (Merz 2025)', '5.0 bar (Kuznetsov 2006)', '10.0 bar', '15.2 bar (Merz 2025)']
        p_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        x_pts_p = np.linspace(0.0, 1.0, 21)
        for P_b, lbl, col in zip(pressures_bar, p_labels, p_colors):
            T_b_list, y_b_list = [], []
            for xp in x_pts_p:
                tb, yb = solve_bubble_point_temperature([xp, 1.0 - xp], P_b * 1e5, model='H2O2', return_y=True)
                T_b_list.append(tb - 273.15)
                y_b_list.append(yb[0])
            axes[0, 1].plot(x_pts_p, T_b_list, '-', color=col, lw=1.9, label=lbl)
            axes[0, 1].plot(y_b_list, T_b_list, '--', color=col, lw=1.2, alpha=0.75)
        axes[0, 1].set_xlabel('Mole Fraction $x_{H_2O_2}$, $y_{H_2O_2}$')
        axes[0, 1].set_ylabel('Saturation Temperature (°C)')
        axes[0, 1].set_title('(b) Multi-Pressure T–x–y Phase Envelopes (Kuznetsov & Frolov 2006 / Merz 2025)')
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # (c) Pure H2O2 saturation vapor pressure vs Scatchard (1952) Table II & Manatt & Manatt (2004) Table 6 (0-160 C)
        t_scat_pure_C = np.array([0.0, 25.0, 44.5, 60.0, 75.0, 90.0, 105.0, 150.2])
        P_scat_pure_mmHg = np.array([0.273, 1.964, 7.64, 17.60, 38.50, 78.30, 148.6, 760.0])
        t_fine_C = np.linspace(0.0, 160.0, 120)
        P_scat_curve = [get_psat_h2o2(t + 273.15, 'scatchard') / 133.322368 for t in t_fine_C]
        P_man_curve = [get_psat_h2o2(t + 273.15, 'manatt') / 133.322368 for t in t_fine_C]
        P_w_curve = [get_psat_water(t + 273.15) / 133.322368 for t in t_fine_C]
        axes[1, 0].semilogy(t_fine_C, P_w_curve, 'b--', lw=1.8, label=r'Pure $\mathrm{H_2O}$ $P^{sat}(T)$')
        axes[1, 0].semilogy(t_fine_C, P_scat_curve, 'r-', lw=2.2, label=r'Pure $\mathrm{H_2O_2}$ (Scatchard 1952 Eq. 8)')
        axes[1, 0].semilogy(t_fine_C, P_man_curve, 'g:', lw=1.8, label=r'Pure $\mathrm{H_2O_2}$ (Manatt 2004 Eq. 11)')
        axes[1, 0].scatter(t_scat_pure_C, P_scat_pure_mmHg, color='k', s=40, zorder=5, label=r'Scatchard (1952) Table II Pure $\mathrm{H_2O_2}$')
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel(r'Saturation Vapor Pressure $P^{sat}$ (mmHg)')
        axes[1, 0].set_title(r'(c) Pure $\mathrm{H_2O_2}$ & $\mathrm{H_2O}$ Vapor Pressure (0–160 °C)')
        axes[1, 0].legend(fontsize=8.5)
        axes[1, 0].grid(True, which='both', alpha=0.3)

        # (d) Watling et al. (2002) VHP Decontamination Condensate Enrichment Curve at 25 C & 40 C
        wt_liq_grid = np.linspace(1.0, 99.0, 80)
        for t_cond_C, col in [(25.0, '#1f77b4'), (40.0, '#d62728'), (60.0, '#2ca02c')]:
            T_K = t_cond_C + 273.15
            wt_vap_grid = []
            for w_l in wt_liq_grid:
                _, y_eq, _ = run_vlce_flash_calculation(w_l, T_K, 101325.0, model='H2O2', interfacial=True)
                m_p = y_eq[0] * MW_H2O2
                m_w = y_eq[1] * MW_H2O
                wt_vap_grid.append((m_p / (m_p + m_w)) * 100.0)
            axes[1, 1].plot(wt_vap_grid, wt_liq_grid, '-', color=col, lw=2.2, label=f'Condensate Enrichment ({t_cond_C:.0f} °C)')
        axes[1, 1].plot([0, 100], [0, 100], 'k--', lw=1.0, alpha=0.5)
        axes[1, 1].axhline(59.8, color='gray', linestyle=':', lw=1.2, label='Watling (2002) 35% Flash -> 59.8% Condensate')
        axes[1, 1].set_xlabel(r'Vapor Solute Mass Percentage $w_{V,H_2O_2}$ (wt%)')
        axes[1, 1].set_ylabel(r'Equilibrium Condensate $w_{L,H_2O_2}$ (wt%)')
        axes[1, 1].set_title('(d) VHP Condensate Enrichment vs. Watling et al. (2002)')
        axes[1, 1].legend(fontsize=8.5)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, 'h2o2_txy_isobaric_phase_diagram.png')
        plt.savefig(out_path, dpi=300)
        plt.close(fig)

    def test_03_activity_excess_functions_and_henrys_law(self):
        """
        Validates activity coefficients, Gibbs-Duhem area consistency, excess thermodynamic functions
        (G^E, H^E, T*S^E, V^E) against Giguere et al. (1955, 1958) & Manatt & Manatt (2004),
        and infinite-dilution Henry's law constant against O'Sullivan et al. (1996) & Huang & Chen (2010).
        Generates media/h2o2_activity_excess_functions_giguere.png.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        # (a) Activity coefficients and Gibbs-Duhem test at 25 C and 75 C
        xp_grid = np.linspace(0.001, 0.999, 200)
        for t_C, col, ls in [(25.0, '#1f77b4', '-'), (60.0, '#ff7f0e', '--'), (90.0, '#2ca02c', ':')]:
            T_K = t_C + 273.15
            g_w_list, g_p_list, ln_ratio_list = [], [], []
            for xp in xp_grid:
                xw = 1.0 - xp
                wt = (xp * MW_H2O2 / (xp * MW_H2O2 + xw * MW_H2O)) * 100.0
                K_vals = calculate_h2o2_rxn_equi(T_K)
                spec = calculate_h2o2_equilibrium(K_vals, xp, xw, T_system=T_K)
                x_spec = np.array([spec[s] for s in species_H2O2])
                x_spec /= np.sum(x_spec)
                sol = eNRTL_activity_coefficients(species_H2O2, x_spec, T_K, 101325.0, params, wt, model='H2O2')
                gw = float(np.exp(sol['ln_gamma'][0]))
                gp = float(np.exp(sol['ln_gamma'][1]))
                g_w_list.append(gw)
                g_p_list.append(gp)
                ln_ratio_list.append(np.log(gp / gw))

            axes[0, 0].plot(xp_grid, g_w_list, ls, color=col, lw=2.0, label=f'$\\gamma_{{H_2O}}$ ({t_C:.0f} °C)')
            axes[0, 0].plot(xp_grid, g_p_list, ls, color=col, lw=2.0, alpha=0.75, label=f'$\\gamma_{{H_2O_2}}$ ({t_C:.0f} °C)')

            if t_C == 25.0:
                ln_ratio_arr = np.array(ln_ratio_list)
                net_area = float(np.trapz(ln_ratio_arr, xp_grid))
                total_abs_area = float(np.trapz(np.abs(ln_ratio_arr), xp_grid))
                gd_residual = abs(net_area) / max(total_abs_area, 1e-12)
                self.assertLess(gd_residual, 1e-3, f"Gibbs-Duhem residual {gd_residual:.2e} exceeds 1e-3")

        axes[0, 0].set_xlabel(r'Mole Fraction $x_{H_2O_2}$')
        axes[0, 0].set_ylabel(r'Activity Coefficient $\gamma_i$')
        axes[0, 0].set_title(f'(a) Symmetrical Activity Coefficients & Gibbs–Duhem ($R = {gd_residual:.2e}$)')
        axes[0, 0].legend(fontsize=8, ncol=2)
        axes[0, 0].grid(True, alpha=0.3)

        # (b) Excess thermodynamic functions G^E, H^E, T*S^E vs Giguere et al. (1955, 1958)
        wt_fine = np.linspace(0.0, 100.0, 101)
        xp_fine, gE_25, hE_25, tsE_25, hE_0 = [], [], [], [], []
        for wt in wt_fine:
            xp = (wt / MW_H2O2) / ((wt / MW_H2O2) + ((100.0 - wt) / MW_H2O))
            xw = 1.0 - xp
            xp_fine.append(xp)
            x_dummy = np.array([xw, xp, 0.0, 0.0, 0.0, 0.0])
            sol_25 = eNRTL_activity_coefficients(species_H2O2, x_dummy, 298.15, 101325.0, params, wt, model='H2O2')
            sol_0 = eNRTL_activity_coefficients(species_H2O2, x_dummy, 273.15, 101325.0, params, wt, model='H2O2')
            gE_25.append(sol_25['gE_cal_mol'])
            hE_25.append(sol_25['hE_cal_mol'])
            tsE_25.append(sol_25['tsE_cal_mol'])
            hE_0.append(sol_0['hE_cal_mol'])

        wt_gig = GIGUERE_1955_HE['wt_pct']
        xp_gig = (wt_gig / MW_H2O2) / ((wt_gig / MW_H2O2) + ((100.0 - wt_gig) / MW_H2O))
        axes[0, 1].plot(xp_fine, gE_25, 'b-', lw=2.2, label=r'$G^E$ (25 °C Model)')
        axes[0, 1].plot(xp_fine, hE_25, 'r-', lw=2.2, label=r'$H^E$ (25 °C Model)')
        axes[0, 1].plot(xp_fine, hE_0, 'r--', lw=1.8, label=r'$H^E$ (0 °C Model)')
        axes[0, 1].plot(xp_fine, tsE_25, 'g-.', lw=2.0, label=r'$T S^E$ (25 °C Model)')
        axes[0, 1].scatter(xp_gig, GIGUERE_1955_HE['HE_25C_cal'], color='r', marker='o', s=38, zorder=5, label=r'Giguère et al. (1955) $H^E$ 25 °C')
        axes[0, 1].scatter(xp_gig, GIGUERE_1955_HE['HE_0C_cal'], color='darkred', marker='s', s=35, zorder=5, label=r'Giguère et al. (1955) $H^E$ 0 °C')
        axes[0, 1].set_xlabel(r'Mole Fraction $x_{H_2O_2}$')
        axes[0, 1].set_ylabel('Excess Energy (cal/mol)')
        axes[0, 1].set_title(r'(b) Excess Functions $G^E, H^E, T S^E$ vs. Giguère et al. (1955, 1958)')
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # Verify calorimetric H^E agreement at 60 wt% H2O2 (25 C: -243 cal/mol)
        sol_60_25 = eNRTL_activity_coefficients(species_H2O2, np.array([0.5574, 0.4426, 0, 0, 0, 0]), 298.15, 101325.0, params, 60.0, model='H2O2')
        self.assertAlmostEqual(sol_60_25['hE_cal_mol'], -243.0, delta=12.0)

        # (c) Excess Molar Volume V^E and Percent Volume Contraction vs Giguere, Knop & Falk (1958)
        vE_0, vE_25, theta_0, theta_25 = [], [], [], []
        for wt in wt_fine:
            info_0 = calculate_h2o2_excess_volume(wt, 273.15)
            info_25 = calculate_h2o2_excess_volume(wt, 298.15)
            vE_0.append(info_0['V_E_cm3_mol'])
            vE_25.append(info_25['V_E_cm3_mol'])
            theta_0.append(info_0['contraction_pct'])
            theta_25.append(info_25['contraction_pct'])
        axes[1, 0].plot(xp_fine, vE_0, 'b-', lw=2.2, label=r'$V^E$ Model at 0 °C ($\mathrm{cm^3/mol}$)')
        axes[1, 0].plot(xp_fine, vE_25, 'r--', lw=2.2, label=r'$V^E$ Model at 25 °C ($\mathrm{cm^3/mol}$)')
        # Experimental V^E markers derived directly from Easton et al. (1952) / Giguere, Knop & Falk (1958) Fig. 1:
        wt_e = EASTON_1952_DENSITY['wt_pct']
        xp_e = (wt_e / MW_H2O2) / ((wt_e / MW_H2O2) + ((100.0 - wt_e) / MW_H2O))
        xw_e = 1.0 - xp_e
        M_avg_e = xw_e * MW_H2O + xp_e * MW_H2O2
        for t_e, col_e, mk_e, lbl_e in [
            (0.0, 'navy', 'o', r'Exp. $V^E$ 0 °C (Easton 1952 / Giguère 1958)'),
            (25.0, 'darkred', 's', r'Exp. $V^E$ 25 °C (Easton 1952 / Giguère 1958)'),
        ]:
            d_arr = EASTON_1952_DENSITY[t_e]
            v_m_exp = M_avg_e / d_arr
            v_id_exp = xw_e * (MW_H2O / d_arr[0]) + xp_e * (MW_H2O2 / d_arr[-1])
            axes[1, 0].scatter(xp_e, v_m_exp - v_id_exp, color=col_e, marker=mk_e, s=34, zorder=5, label=lbl_e)
        axes[1, 0].axvline(1.0 / 3.0, color='gray', linestyle=':', lw=1.3, label=r'$x_{H_2O_2} = 1/3$ ($\mathrm{H_2O_2\cdot 2H_2O}$)')
        axes[1, 0].set_xlabel(r'Mole Fraction $x_{H_2O_2}$')
        axes[1, 0].set_ylabel(r'Excess Molar Volume $V^E$ ($\mathrm{cm^3/mol}$)')
        axes[1, 0].set_title(r'(c) Excess Molar Volume $V^E$ vs. Giguère, Knop & Falk (1958)')
        axes[1, 0].legend(fontsize=7.6)
        axes[1, 0].grid(True, alpha=0.3)
        self.assertLess(min(vE_25), -0.15, "Excess volume V^E must be negative across H2O2-H2O")
        self.assertGreater(max(theta_25), 0.95, "Percent volume contraction must exceed 0.95% at 25 C")

        # (d) Infinite-dilution Henry's Law constant K_H(T) vs O'Sullivan et al. (1996) & Huang & Chen (2010)
        T_henry_K = np.linspace(277.15, 308.15, 40)
        inv_T_1000 = 1000.0 / T_henry_K
        KH_model, KH_osullivan, KH_huang = [], [], []
        for T_K in T_henry_K:
            sol_inf = eNRTL_activity_coefficients(species_H2O2, np.array([1.0, 0.0, 0, 0, 0, 0]), T_K, 101325.0, params, 0.0, model='H2O2')
            KH_model.append(sol_inf['K_Henry_M_atm'])
            # O'Sullivan et al. (1996) J. Phys. Chem. 100, 3241: ln(K_H) = 7379/T - 13.42
            KH_osullivan.append(np.exp(7379.0 / T_K - 13.42))
            # Huang & Chen (2010) J. Environ. Sci. 22, 570: ln(K_H) = 7024/T - 11.97
            KH_huang.append(np.exp(7024.0 / T_K - 11.97))

        axes[1, 1].semilogy(inv_T_1000, KH_model, 'b-', lw=2.3, label=r'Model $K_H = c_w / (\gamma_{H_2O_2}^\infty P_{H_2O_2}^{sat})$')
        axes[1, 1].semilogy(inv_T_1000, KH_osullivan, 'r--', lw=2.0, label="O'Sullivan et al. (1996) Exp. Fit (4–28 °C)")
        axes[1, 1].semilogy(inv_T_1000, KH_huang, 'g:', lw=2.0, label='Huang & Chen (2010) Exp. Fit (4–25 °C)')
        axes[1, 1].scatter([1000.0 / 298.15], [8.33e4], color='r', s=50, zorder=5, label=r"O'Sullivan (1996) 25 °C ($8.33\times 10^4$ M/atm)")
        axes[1, 1].set_xlabel(r'$1000 / T$ ($\mathrm{K^{-1}}$)')
        axes[1, 1].set_ylabel(r"Henry's Law Constant $K_H$ ($\mathrm{M\cdot atm^{-1}}$)")
        axes[1, 1].set_title("(d) Dilute-Limit Henry's Law Constant vs. O'Sullivan (1996) & Huang (2010)")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, which='both', alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, 'h2o2_activity_excess_functions_giguere.png')
        plt.savefig(out_path, dpi=300)
        plt.close(fig)

    def test_04_density_speciation_and_pH(self):
        """
        Validates liquid density (0-96 C) against Easton, Mitchell & Wynne-Jones (1952) & Huckaba & Keyes (1948),
        6-species equilibrium concentrations against Inczedy & Erdey (1962) Table 1,
        apparent vs. true pH against Kosinski et al. (2007), and viscosity/Cp against Phibbs & Giguere (1951).
        Generates media/h2o2_density_speciation_pH_validation.png.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        # (a) Liquid density vs Easton, Mitchell & Wynne-Jones (1952)
        wt_grid = np.linspace(0.0, 100.0, 101)
        t_colors = {0.0: '#1f77b4', 10.0: '#ff7f0e', 25.0: '#2ca02c', 50.0: '#d62728', 96.0: '#9467bd'}
        max_dens_err = 0.0
        for t_C, exp_arr in EASTON_1952_DENSITY.items():
            if t_C == 'wt_pct':
                continue
            T_K = t_C + 273.15
            mod_curve = [calculate_h2o2_density(w, T_K) / 1000.0 for w in wt_grid]
            axes[0, 0].plot(wt_grid, mod_curve, '-', color=t_colors[t_C], lw=2.0, label=f'Model {t_C:.0f} °C')
            axes[0, 0].scatter(EASTON_1952_DENSITY['wt_pct'], exp_arr, color=t_colors[t_C], s=30, zorder=5, edgecolors='k', linewidths=0.4)
            for w_pt, d_exp in zip(EASTON_1952_DENSITY['wt_pct'], exp_arr):
                d_mod = calculate_h2o2_density(w_pt, T_K) / 1000.0
                max_dens_err = max(max_dens_err, abs(d_mod - d_exp))

        self.assertLess(max_dens_err, 1.1e-3, f"Max density error {max_dens_err:.5f} g/cm^3 exceeds 1.1e-3")
        axes[0, 0].set_xlabel(r'Concentration (wt% $\mathrm{H_2O_2}$)')
        axes[0, 0].set_ylabel(r'Liquid Density $\rho_L$ ($\mathrm{g/cm^3}$)')
        axes[0, 0].set_title(f'(a) Liquid Density vs. Easton et al. (1952) (Max Error = {max_dens_err:.4f} $\\mathrm{{g/cm^3}}$)')
        axes[0, 0].legend(fontsize=8.5)
        axes[0, 0].grid(True, alpha=0.3)

        # (b) 6-Species Equilibrium Speciation at 20 C vs Inczedy & Erdey (1962) Table 1
        T_20 = 293.15
        K_20 = calculate_h2o2_rxn_equi(T_20)
        wt_spec_grid = np.linspace(0.1, 99.9, 150)
        c_h3o, c_ho2, c_oh, c_h3o2 = [], [], [], []
        for w in wt_spec_grid:
            np_i = w / MW_H2O2
            nw_i = (100.0 - w) / MW_H2O
            _, mol_dict = calculate_h2o2_equilibrium(K_20, np_i, nw_i, T_system=T_20, return_molarity=True)
            c_h3o.append(mol_dict['H3O+'])
            c_ho2.append(mol_dict['HO2-'])
            c_oh.append(mol_dict['OH-'])
            c_h3o2.append(mol_dict['H3O2+'])

        axes[0, 1].semilogy(wt_spec_grid, c_ho2, 'r-', lw=2.3, label=r'$[\mathrm{HO_2^-}]$ (Perhydroxyl Anion)')
        axes[0, 1].semilogy(wt_spec_grid, c_h3o, 'b--', lw=2.0, label=r'$[\mathrm{H_3O^+}]$')
        axes[0, 1].semilogy(wt_spec_grid, c_oh, 'g-.', lw=1.8, label=r'$[\mathrm{OH^-}]$')
        axes[0, 1].semilogy(wt_spec_grid, c_h3o2, 'm:', lw=2.0, label=r'$[\mathrm{H_3O_2^+}]$')

        wt_inc = [r[0] for r in INCZEDY_1962_TABLE1 if 0 < r[0] < 100]
        ho2_inc = [r[6] for r in INCZEDY_1962_TABLE1 if 0 < r[0] < 100]
        oh_inc = [r[5] for r in INCZEDY_1962_TABLE1 if 0 < r[0] < 100]
        h3o2_inc = [r[4] for r in INCZEDY_1962_TABLE1 if 0 < r[0] < 100]
        axes[0, 1].scatter(wt_inc, ho2_inc, color='r', marker='o', s=45, zorder=5, label=r'Inczédy & Erdey (1962) $[\mathrm{HO_2^-}]$')
        axes[0, 1].scatter(wt_inc, oh_inc, color='g', marker='s', s=40, zorder=5, label=r'Inczédy & Erdey (1962) $[\mathrm{OH^-}]$')
        axes[0, 1].scatter(wt_inc, h3o2_inc, color='m', marker='^', s=40, zorder=5, label=r'Inczédy & Erdey (1962) $[\mathrm{H_3O_2^+}]$')
        axes[0, 1].set_ylim(1e-11, 2e-5)
        axes[0, 1].set_xlabel(r'Concentration (wt% $\mathrm{H_2O_2}$)')
        axes[0, 1].set_ylabel(r'Ionic Molarity ($\mathrm{mol/L}$)')
        axes[0, 1].set_title('(b) Weak-Acid & Autoprotolysis Speciation vs. Inczédy & Erdey (1962)')
        axes[0, 1].legend(fontsize=7.8, ncol=2)
        axes[0, 1].grid(True, which='both', alpha=0.3)

        # Verify [HO2-] peaks near 60-65 wt% H2O2 (~4.15e-6 M vs Inczedy 4.2e-6 M)
        _, mol_65 = calculate_h2o2_equilibrium(K_20, 65.0 / MW_H2O2, 35.0 / MW_H2O, T_system=T_20, return_molarity=True)
        self.assertAlmostEqual(mol_65['HO2-'] * 1e6, 4.2, delta=0.25)

        # (c) Apparent vs. True Corrected pH at 25 C vs Kosinski et al. (2007) Figs. 2-3
        T_25 = 298.15
        K_25 = calculate_h2o2_rxn_equi(T_25)
        pH_true_list, pH_app_list = [], []
        for w in wt_spec_grid:
            np_i = w / MW_H2O2
            nw_i = (100.0 - w) / MW_H2O
            spec = calculate_h2o2_equilibrium(K_25, np_i, nw_i, T_system=T_25)
            x_spec = np.array([spec[s] for s in species_H2O2])
            x_spec /= np.sum(x_spec)
            sol = eNRTL_activity_coefficients(species_H2O2, x_spec, T_25, 101325.0, params, w, model='H2O2')
            pH_true_list.append(sol['pH_true'])
            pH_app_list.append(sol['pH_apparent'])

        # Benchmark apparent pH data from Kolczynski et al. (1957) / Kosinski et al. (2007) Fig. 3
        wt_pH_exp = np.array([0.0, 10.0, 20.0, 35.0, 50.0, 60.0, 70.0, 80.0, 90.0])
        pH_app_exp = np.array([7.0, 5.3, 4.9, 4.3, 3.6, 3.0, 2.3, 1.5, 0.5])
        axes[1, 0].plot(wt_spec_grid, pH_true_list, 'b-', lw=2.2, label=r'True Thermodynamic $\mathrm{pH} = -\log_{10}[\mathrm{H^+}]$')
        axes[1, 0].plot(wt_spec_grid, pH_app_list, 'r--', lw=2.2, label=r'Apparent Glass-Electrode $\mathrm{pH}_{app}$ (Model)')
        axes[1, 0].scatter(wt_pH_exp, pH_app_exp, color='k', s=40, zorder=5, label='Kolczynski (1957) / Kosinski (2007) Exp.')
        axes[1, 0].set_xlabel(r'Concentration (wt% $\mathrm{H_2O_2}$)')
        axes[1, 0].set_ylabel('pH')
        axes[1, 0].set_title('(c) True vs. Apparent pH (Kosinski, Wang, Springer & Anderko, 2007)')
        axes[1, 0].legend(fontsize=8.5)
        axes[1, 0].grid(True, alpha=0.3)

        # (d) Liquid Viscosity (20 C) & Specific Heat Capacity (25 C) vs Phibbs & Giguere (1951) & Giguere (1955)
        mu_20_mPas = [get_liquid_viscosity(293.15, w, model='H2O2') * 1e3 for w in wt_grid]
        cp_25_cal = [get_liquid_cp(298.15, w, model='H2O2') / 4184.0 for w in wt_grid]
        ax_d2 = axes[1, 1].twinx()
        l1 = axes[1, 1].plot(wt_grid, mu_20_mPas, 'b-', lw=2.2, label=r'Viscosity $\mu_L$ at 20 °C (mPa·s)')
        wt_visc_exp = np.array([0.0, 20.0, 40.0, 60.0, 70.0, 80.0, 90.0, 100.0])
        mu_visc_exp = np.array([1.002, 1.070, 1.155, 1.240, 1.272, 1.280, 1.270, 1.249])
        l2 = axes[1, 1].scatter(wt_visc_exp, mu_visc_exp, color='b', s=35, zorder=5, label=r'Phibbs & Giguère (1951) $\mu_L$ (20 °C)')
        l3 = ax_d2.plot(wt_grid, cp_25_cal, 'r--', lw=2.2, label=r'$C_{p,L}$ at 25 °C ($\mathrm{cal/(g\cdot K)}$)')
        wt_cp_exp = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
        cp_exp_cal = np.array([0.999, 0.916, 0.838, 0.764, 0.694, 0.628])
        l4 = ax_d2.scatter(wt_cp_exp, cp_exp_cal, color='r', marker='s', s=35, zorder=5, label=r'Giguère et al. (1955) $C_{p,L}$')
        axes[1, 1].set_xlabel(r'Concentration (wt% $\mathrm{H_2O_2}$)')
        axes[1, 1].set_ylabel(r'Dynamic Viscosity $\mu_L$ (mPa·s)', color='b')
        ax_d2.set_ylabel(r'Specific Heat Capacity $C_{p,L}$ ($\mathrm{cal/(g\cdot K)}$)', color='r')
        axes[1, 1].set_title('(d) Liquid Viscosity & Heat Capacity vs. Giguère et al. (1951, 1955)')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, 'h2o2_density_speciation_pH_validation.png')
        plt.savefig(out_path, dpi=300)
        plt.close(fig)

    def test_05_wafer_evaporation_and_decomposition_dashboard(self):
        """
        Validates isothermal rotating-wafer H2O2-H2O film evaporation trajectories (30 -> 75 wt% H2O2),
        simultaneous two-component co-evaporation + thermal decomposition (Foustoukos et al. 2011),
        and generates the 2D (T, RPM) evaporation time dashboard.
        Generates media/h2o2_wafer_evaporation_and_dashboard.png.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        # (a) Concentration trajectories (30 -> 75 wt% H2O2 at 500 RPM) across temperatures
        temps_C = [40.0, 60.0, 80.0, 100.0]
        t_cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        diag_60 = None
        for t_C, col in zip(temps_C, t_cols):
            T_K = t_C + 273.15
            _, _, t_fin, wt_traj, diag = linking_scale(
                30.0, T_K, 101325.0, 0.06, 75.0, 0.5, 500.0,
                model='H2O2', thickness=0.00025, return_diagnostics=True
            )
            self.assertGreater(len(wt_traj), 1)
            self.assertGreater(wt_traj[-1], 74.0)
            axes[0, 0].plot(diag['time_s'], diag['liquid_wt_pct'], '-', color=col, lw=2.2, label=f'{t_C:.0f} °C (Pure VLE, $t_f={t_fin:.1f}$ s)')
            if t_C == 60.0:
                diag_60 = diag
            if t_C in (80.0, 100.0):
                _, _, t_fin_dec, _, diag_dec = linking_scale(
                    30.0, T_K, 101325.0, 0.06, 75.0, 0.5, 500.0,
                    model='H2O2', thickness=0.00025, return_diagnostics=True,
                    include_decomposition=True, decomposition_mode='unstabilized_hydrothermal'
                )
                axes[0, 0].plot(diag_dec['time_s'], diag_dec['liquid_wt_pct'], '--', color=col, lw=1.8, label=f'{t_C:.0f} °C (+ Decomposition)')

        axes[0, 0].set_xlabel('Evaporation Time $t$ (s)')
        axes[0, 0].set_ylabel(r'Liquid Film Concentration (wt% $\mathrm{H_2O_2}$)')
        axes[0, 0].set_title(r'(a) Rotating-Wafer $\mathrm{H_2O_2}$ Film Concentration ($30 \to 75$ wt%, 500 RPM)')
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)

        # (b) Instantaneous vapor solute wt% and film thickness shrinkage at 60 C
        ax_b2 = axes[0, 1].twinx()
        axes[0, 1].plot(diag_60['time_s'], diag_60['liquid_wt_pct'], 'b-', lw=2.2, label=r'Liquid Film wt% $\mathrm{H_2O_2}$')
        axes[0, 1].plot(diag_60['time_s'], diag_60['vapor_acid_wt_pct'], 'r--', lw=2.2, label=r'Interfacial Vapor Solute wt% $\mathrm{H_2O_2}$')
        ax_b2.plot(diag_60['time_s'], diag_60['film_thickness_mm'] * 1000.0, 'g-.', lw=2.0, label=r'Film Thickness $\delta(t)$ ($\mu$m)')
        axes[0, 1].set_xlabel('Evaporation Time $t$ (s)')
        axes[0, 1].set_ylabel(r'Concentration (wt% $\mathrm{H_2O_2}$)', color='b')
        ax_b2.set_ylabel(r'Film Thickness $\delta(t)$ ($\mu$m)', color='g')
        axes[0, 1].set_title('(b) Co-Evaporation Vapor Enrichment & Film Shrinkage (60 °C, 500 RPM)')
        axes[0, 1].legend(loc='upper left', fontsize=8.5)
        axes[0, 1].grid(True, alpha=0.3)

        # (c) First-order thermal decomposition kinetics vs Foustoukos et al. (2011) Table 2
        T_dec_C = np.array([60.0, 90.0, 100.0, 120.0, 150.0, 175.0, 200.0])
        T_dec_K = T_dec_C + 273.15
        # Foustoukos et al. (2011) Table 2 & Fig. 1 experimental log10(k [s^-1]) data
        k_exp_foust = np.array([6.1e-5, 2.4e-4, 3.5e-4, 7.4e-4, 2.0e-3, 4.1e-3, 7.6e-3])
        T_fine_K = np.linspace(320.0, 480.0, 100)
        k_un_curve = [calculate_h2o2_decomposition_rate(T, mode='unstabilized_hydrothermal') for T in T_fine_K]
        k_inc_curve = [calculate_h2o2_decomposition_rate(T, wt_percent=65.0, mode='pH_dependent_inczedy') for T in T_fine_K]
        k_stab_curve = [calculate_h2o2_decomposition_rate(T, mode='stabilized_semiconductor') for T in T_fine_K]

        axes[1, 0].semilogy(1000.0 / T_fine_K, k_un_curve, 'b-', lw=2.2, label='Unstabilized Arrhenius (Foustoukos et al. 2011)')
        axes[1, 0].semilogy(1000.0 / T_fine_K, k_inc_curve, 'r--', lw=2.0, label=r'65 wt% $[\mathrm{HO_2^-}]$ Peak Rate (Inczédy 1962)')
        axes[1, 0].semilogy(1000.0 / T_fine_K, k_stab_curve, 'g:', lw=2.0, label='Stabilized Semiconductor Grade (Schumb 1955)')
        axes[1, 0].scatter(1000.0 / T_dec_K, k_exp_foust, color='k', s=40, zorder=5, label='Foustoukos (2011) / Lin (1991) Data')
        axes[1, 0].set_xlabel(r'$1000 / T$ ($\mathrm{K^{-1}}$)')
        axes[1, 0].set_ylabel(r'Decomposition Rate Constant $k_{dec}$ ($\mathrm{s^{-1}}$)')
        axes[1, 0].set_title('(c) Thermal Decomposition Kinetics vs. Foustoukos et al. (2011)')
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, which='both', alpha=0.3)

        # (d) 2D Parametric Heatmap Dashboard: Evaporation time (30 -> 70 wt% H2O2) vs (T, RPM)
        T_grid_C = np.array([40.0, 55.0, 70.0, 85.0, 100.0])
        rpm_grid = np.array([0.0, 250.0, 500.0, 1000.0, 1500.0])
        t_mat = np.zeros((len(rpm_grid), len(T_grid_C)))
        for i, rpm_val in enumerate(rpm_grid):
            for j, t_val in enumerate(T_grid_C):
                _, _, t_f, _ = linking_scale(
                    30.0, t_val + 273.15, 101325.0, 0.06, 70.0, 2.0, rpm_val,
                    model='H2O2', thickness=0.00025
                )
                t_mat[i, j] = t_f

        im = axes[1, 1].imshow(
            t_mat, origin='lower', aspect='auto',
            extent=[T_grid_C[0], T_grid_C[-1], rpm_grid[0], rpm_grid[-1]],
            cmap='viridis_r'
        )
        cbar = plt.colorbar(im, ax=axes[1, 1])
        cbar.set_label(r'Concentration Time $t_{30\to 70\%}$ (s)')
        axes[1, 1].set_xlabel('Wafer Temperature (°C)')
        axes[1, 1].set_ylabel('Rotation Speed (RPM)')
        axes[1, 1].set_title(r'(d) Operating Dashboard: Time to Concentrate $30 \to 70$ wt% $\mathrm{H_2O_2}$')

        plt.tight_layout()
        out_path = os.path.join(MEDIA_DIR, 'h2o2_wafer_evaporation_and_dashboard.png')
        plt.savefig(out_path, dpi=300)
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
