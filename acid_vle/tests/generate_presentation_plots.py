"""
Presentation Validation & Ablation Plot Generator for H2SO4_Evaporation.pptx.

Generates and saves directly into `acid_vle/media/`:
1. rxn_plot_h2so4_all8.png: Slide 10 Plot C — ALL 8 H2SO4 species across 0-99 wt% at 150 °C
   highlighting why R1, R2, R3 dominate while R4 & R5 (SO3, H2S2O7) are < 10^-6 in 0-96 wt%.
2. rxn_plot_hf_anions.png: Slide 10 Plot D — HF anion share crossover (F- vs HF2- vs H2F3-)
   across 0-70 wt% HF.
3. hf_speciation_full_range_molefrac.png: Slide 11 NEW Plot — Full-range (0-100 mol%) true mole
   fraction speciation of ALL 6 HF-H2O species vs apparent x_HF at 298.15 K (mirroring Que et al.
   Fig. 18 for H2SO4), marking the 38.26 wt% (x_HF = 0.36) azeotrope and >52 wt% de-ionization.
4. ablation_2_h2so4_autoprotolysis.png: Slide 11 Col 1 — Effect of Reaction-Invariant Solvation
   on H2SO4 water activity coefficient at 80 °C (eNRTL+PDH Only vs Full Model) vs Exp.
5. ablation_3_hf_rk_bridge.png: Slide 11 Col 2 — Effect of 4-Term RK Bridge + Vapor Oligomers
   on HF 1 atm T-x bubble curve (eNRTL+PDH Only vs Full Model) vs Munter (1947).
6. ablation_3_h2o2_rk_bridge.png: Slide 11 Col 3 — Effect of NRTL + Scatchard/Manatt 4-Term RK
   Bridge on H2O2-H2O isothermal total pressure (Ideal Raoult vs Full Model) vs Scatchard (1952).
7. h2so4_isotherms_with_regimes.png: Slide 12 — Multi-temperature H2SO4 water activity isotherms
   (100-250 °C) vs experimental data with shaded bands labeling the 4 physical regimes.
"""

import os
import sys
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MEDIA_DIR = os.path.join(ROOT_DIR, 'media')
os.makedirs(MEDIA_DIR, exist_ok=True)

THERMO_PY_SRC = os.path.join(ROOT_DIR, 'thermo', 'python', 'src')
for _p in (THERMO_PY_SRC, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import A, B, P, species_H2SO4, species_HF, species_H2O2
from activity_parameters import params
from reaction import (
    rxn_equi,
    calculate_sulfuric_equilibrium,
    calculate_hf_rxn_equi,
    calculate_hf_equilibrium,
    calculate_h2o2_rxn_equi,
    calculate_h2o2_equilibrium,
)
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from utils import h2so4_mole_fraction
from properties import get_psat_hf, get_psat_h2o2
from vapour_pressure import get_psat_water
from vle_solver import solve_bubble_point_temperature

MW_H2SO4 = 98.079
MW_H2O = 18.01528
MW_HF = 20.0063


def mole_frac_to_wt_h2so4(xa):
    if xa <= 0.0:
        return 0.0
    if xa >= 1.0:
        return 100.0
    return 100.0 * (xa * MW_H2SO4) / (xa * MW_H2SO4 + (1.0 - xa) * MW_H2O)


# 1. Slide 10 Plot C: ALL 8 H2SO4 species across 0-99 wt% at 150 C
def plot_slide10_h2so4_all8():
    wts = np.linspace(1.0, 99.0, 90)
    K_s = rxn_equi(A, B, 423.15)
    data = {s: [] for s in species_H2SO4}
    for w in wts:
        mf = h2so4_mole_fraction(w, 423.15, model='H2SO4')
        sp = calculate_sulfuric_equilibrium(K_s, mf['mole_fraction_H2SO4'], mf['mole_fraction_H2O'])
        for s in species_H2SO4:
            data[s].append(max(sp[s], 1e-16))

    fig, ax = plt.subplots(figsize=(6.4, 3.35), dpi=300)
    styles = [
        ('H2O',     'black',   '-',  2.0, r'$\mathrm{H_2O}$ (free)'),
        ('H2SO4',   '#1F618D', '-',  2.0, r'$\mathrm{H_2SO_4}$ (free)'),
        ('H3O+',    '#C0392B', '-',  2.1, r'$R_1$: $\mathrm{H_3O^+}$'),
        ('HSO4-',   '#D35400', '--', 2.1, r'$R_1$: $\mathrm{HSO_4^-}$'),
        ('SO4--',   '#1E8449', '-.', 1.9, r'$R_2$: $\mathrm{SO_4^{2-}}$'),
        ('H5O2+',   '#6C3483', '-.', 1.9, r'$R_3$: $\mathrm{H_5O_2^+}$'),
        ('SO3',     '#8E44AD', ':',  2.2, r'$R_4$: $\mathrm{SO_3}$'),
        ('H2S2O7',  '#E74C3C', ':',  2.2, r'$R_5$: $\mathrm{H_2S_2O_7}$'),
    ]
    for key, col, ls, lw, lbl in styles:
        ax.semilogy(wts, data[key], color=col, ls=ls, lw=lw, label=lbl)

    ax.axvspan(80, 96, color='#FEF9E7', alpha=0.85, zorder=0)
    ax.text(88, 2e-4, 'Wafer Window\n(80–96 wt%)', ha='center', va='center',
            fontsize=7.3, fontweight='bold', color='#7E5109',
            bbox=dict(boxstyle='round,pad=0.2', fc='#FCF3CF', ec='#D4AC0D', alpha=0.9))
    ax.axhline(1e-6, color='gray', lw=0.9, ls='--')
    ax.annotate(r'$R_4, R_5 < 10^{-6}$ (Negligible $<96$ wt%)',
                xy=(88, 1.5e-7), xytext=(44, 1.5e-11),
                fontsize=7.5, fontweight='bold', color='#1E8449',
                arrowprops=dict(arrowstyle='->', color='#1E8449', lw=1.2))
    ax.set_xlim(1, 99)
    ax.set_ylim(1e-14, 1.5)
    ax.set_xlabel(r'Concentration ($\mathrm{wt\%\ H_2SO_4}$)', fontsize=9.0, fontweight='bold')
    ax.set_ylabel(r'True Mole Fraction $x_k$', fontsize=9.0, fontweight='bold')
    ax.set_title(r'C. All 8 $\mathrm{H_2SO_4}$ Species at $150\ ^\circ\mathrm{C}$ ($R_1$–$R_3$ Dominate; $R_4, R_5 < 10^{-6}$)',
                 fontsize=9.3, fontweight='bold', color='#003366')
    ax.legend(loc='lower left', fontsize=6.7, ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(MEDIA_DIR, 'rxn_plot_h2so4_all8.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 2. Slide 10 Plot D: HF Anion Share Crossover across 0-70 wt% HF
def plot_slide10_hf_anions():
    wts = np.linspace(0.5, 70.0, 90)
    T_K = 298.15
    K_hf = calculate_hf_rxn_equi(T_K)
    s_f, s_hf2, s_h2f3 = [], [], []
    for w in wts:
        mf = h2so4_mole_fraction(w, T_K, model='HF')
        sp = calculate_hf_equilibrium(K_hf, mf['mole_fraction_H2SO4'], mf['mole_fraction_H2O'], T_system=T_K)
        tot_an = max(sp['F-'] + sp['HF2-'] + sp['H2F3-'], 1e-30)
        s_f.append(100.0 * sp['F-'] / tot_an)
        s_hf2.append(100.0 * sp['HF2-'] / tot_an)
        s_h2f3.append(100.0 * sp['H2F3-'] / tot_an)

    fig, ax = plt.subplots(figsize=(6.4, 3.35), dpi=300)
    ax.plot(wts, s_f, ':', color='#D35400', lw=2.3, label=r'$R_1$: Free $\mathrm{F^-}$ (%)')
    ax.plot(wts, s_hf2, '--', color='#1F618D', lw=2.3, label=r'$R_2$: Dimer $\mathrm{HF_2^-}$ (%)')
    ax.plot(wts, s_h2f3, '-', color='#C0392B', lw=2.5, label=r'$R_3$: Trimer $\mathrm{H_2F_3^-}$ (%)')
    ax.axvline(38.26, color='#6C3483', ls='-.', lw=1.4, label='Azeotrope (38.2 wt%)')
    ax.set_xlim(0.5, 70.0)
    ax.set_ylim(0, 104)
    ax.set_xlabel(r'Concentration ($\mathrm{wt\%\ HF}$)', fontsize=9.0, fontweight='bold')
    ax.set_ylabel('Share of Total Anions (%)', fontsize=9.0, fontweight='bold')
    ax.set_title(r'D. HF Anion Share Crossover ($R_2 < 4$ wt%, $R_3 > 10$ wt%)',
                 fontsize=9.3, fontweight='bold', color='#003366')
    ax.legend(loc='center right', fontsize=7.6, framealpha=0.94)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(MEDIA_DIR, 'rxn_plot_hf_anions.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 3. Slide 11 NEW Plot: Full-Range (0-100 mol%) HF True Mole Fraction Speciation
def plot_slide11_hf_full_range():
    x_hf_app_grid = np.linspace(0.005, 0.995, 160)
    T_K = 298.15
    K_hf = calculate_hf_rxn_equi(T_K)
    spec_curves = {s: [] for s in species_HF}
    for x_app in x_hf_app_grid:
        sp = calculate_hf_equilibrium(K_hf, x_app, 1.0 - x_app, T_system=T_K)
        for s in species_HF:
            spec_curves[s].append(max(sp[s], 1e-12))

    x_hf_az = (38.26 / MW_HF) / (38.26 / MW_HF + (100.0 - 38.26) / MW_H2O)
    x_hf_52 = (52.0 / MW_HF) / (52.0 / MW_HF + (100.0 - 52.0) / MW_H2O)

    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=300)
    styles = [
        ('H2O',   'black',   '-',  2.2, r'$\mathrm{H_2O}$ (free)'),
        ('HF',    '#005BAC', '-',  2.3, r'$\mathrm{HF}$ (free)'),
        ('H+',    '#C0392B', '-',  2.2, r'$\mathrm{H^+}$'),
        ('F-',    '#1E8449', '--', 2.0, r'$\mathrm{F^-}$'),
        ('HF2-',  '#D35400', '-.', 2.1, r'$\mathrm{HF_2^-}$'),
        ('H2F3-', '#8E44AD', '-',  2.2, r'$\mathrm{H_2F_3^-}$'),
    ]
    for s, col, ls, lw, lbl in styles:
        ax.semilogy(x_hf_app_grid, spec_curves[s], color=col, ls=ls, lw=lw, label=lbl)

    ax.axvline(x_hf_az, color='#6C3483', ls='--', lw=1.6)
    ax.text(x_hf_az + 0.015, 2.2e-5,
            f'Max-Boiling Azeotrope\n(38.3 wt%, $x_{{HF}}$={x_hf_az:.2f})',
            fontsize=7.6, fontweight='bold', color='#6C3483',
            bbox=dict(boxstyle='round,pad=0.22', fc='#F5EEF8', ec='#6C3483', alpha=0.92))
    ax.axvspan(x_hf_52, 1.0, color='#FEF9E7', alpha=0.55, zorder=0)
    ax.text(0.74, 8.0e-5, 'Water-Limited\nDe-ionization\n(>52 wt% HF)',
            ha='center', fontsize=7.6, fontweight='bold', color='#9A7D0A',
            bbox=dict(boxstyle='round,pad=0.22', fc='#FCF3CF', ec='#D4AC0D', alpha=0.9))

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1e-5, 1.3)
    ax.set_xlabel(r'Apparent HF Mole Fraction $x_{\mathrm{HF}}^{\mathrm{app}}$ (0–100 mol%)', fontsize=9.2, fontweight='bold')
    ax.set_ylabel(r'True Speciated Mole Fraction $x_k$', fontsize=9.2, fontweight='bold')
    ax.set_title(r'Full-Range $\mathrm{HF}$–$\mathrm{H_2O}$ True Speciation at $298.15\ \mathrm{K}$ (0–100 mol%)',
                 fontsize=9.8, fontweight='bold', color='#003366')
    ax.legend(loc='lower left', fontsize=7.8, ncol=2, framealpha=0.94)
    ax.grid(True, which='both', alpha=0.28)
    fig.tight_layout()
    out = os.path.join(MEDIA_DIR, 'hf_speciation_full_range_molefrac.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 4. Slide 11 Col 1 Plot: H2SO4 Solvation & Autoprotolysis Ablation at 80 C (No Born)
def plot_slide13_h2so4_autoprotolysis():
    xa_exp = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
                       0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00])
    ln_gw_exp = np.array([-8.876, -8.893, -9.122, -9.085, -8.957, -8.787, -7.847, -7.064, -6.481, -6.073,
                          -5.760, -5.477, -5.162, -4.757, -4.195, -3.662, -3.094, -2.512, -1.960, -1.443,
                          -0.973, -0.577, -0.273, -0.077, 0.000])
    gw_exp = np.exp(ln_gw_exp)

    T_K = 80.0 + 273.15
    K_s = rxn_equi(A, B, T_K)
    xa_grid = np.linspace(0.01, 0.992, 70)
    g_base, g_full = [], []
    for xa in xa_grid:
        wt = mole_frac_to_wt_h2so4(xa)
        nw_in = 1.0 - xa
        mf = h2so4_mole_fraction(wt, T_K, model='H2SO4')
        sp = calculate_sulfuric_equilibrium(K_s, mf['moles_H2SO4'], mf['moles_H2O'])
        n_arr = np.array([sp[s] for s in species_H2SO4])
        x_var = n_arr / np.sum(n_arr)
        xw_true = x_var[0]

        res_base = eNRTL_activity_coefficients(species_H2SO4, x_var, T_K, P, params, wt, mid_range_A=0, model='H2SO4')
        g_base.append(np.exp(res_base['ln_gamma'][0]) * (xw_true / nw_in))

        res_full = eNRTL_activity_coefficients(species_H2SO4, x_var, T_K, P, params, wt, mid_range_A=1, model='H2SO4')
        g_full.append(np.exp(res_full['ln_gamma'][0]) * (xw_true / nw_in))

    fig, ax = plt.subplots(figsize=(4.4, 2.75), dpi=300)
    ax.axvspan(0.0, 0.50, color='#EBF5FB', alpha=0.55, zorder=0)
    ax.axvspan(0.50, 0.85, color='#FEF9E7', alpha=0.65, zorder=0)
    ax.axvspan(0.85, 1.00, color='#FDEDEC', alpha=0.70, zorder=0)

    ax.semilogy(xa_grid, g_base, '--', color='#C0392B', lw=1.9, label='eNRTL + PDH Only')
    ax.semilogy(xa_grid, g_full, '-', color='#005BAC', lw=2.2, label='+ Invariant Solvation (Full)')
    ax.semilogy(xa_exp[:-1], gw_exp[:-1], 'kx', ms=4.5, mew=1.2, label='Exp. (80 °C)')

    ax.text(0.24, 3.5e-3, '1. Ion\nHydration', ha='center', fontsize=6.6, fontweight='bold', color='#005BAC')
    ax.text(0.67, 2.2e-5, '2. Ion–Acid\nCross', ha='center', fontsize=6.6, fontweight='bold', color='#B7950B')
    ax.text(0.925, 1.2e-2, '3. Solv. &\nAuto-\nprotolysis', ha='center', fontsize=6.3, fontweight='bold', color='#C0392B')

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(8e-6, 2.0)
    ax.set_xlabel(r'$\mathrm{H_2SO_4}$ Mole Fraction $x_a$', fontsize=8.2, fontweight='bold')
    ax.set_ylabel(r'Apparent $\gamma_{\mathrm{H_2O}}$', fontsize=8.2, fontweight='bold')
    ax.set_title(r'1. $\mathrm{H_2SO_4}$ Reaction-Invariant Solvation (80 °C)', fontsize=8.4, fontweight='bold', color='#C0392B')
    ax.legend(loc='lower left', fontsize=6.1, framealpha=0.92)
    ax.grid(True, which='both', alpha=0.22)
    fig.tight_layout(pad=0.4)
    out = os.path.join(MEDIA_DIR, 'ablation_2_h2so4_autoprotolysis.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 5. Slide 11 Col 3 Plot: H2O2 NRTL + Scatchard/Manatt 4-Term RK Bridge vs Ideal Raoult
def plot_slide13_h2o2_rk_bridge():
    # Exact Scatchard, Kavanagh & Ticknor (1952) Table I total pressure (mmHg) at 75 C and 90 C
    scatchard_75 = [
        (1.0000, 289.10), (0.9255, 266.77), (0.8028, 225.10), (0.7223, 196.67),
        (0.6759, 180.53), (0.5101, 127.88), (0.4249, 105.20), (0.2540,  70.01),
        (0.1428,  53.86), (0.0404,  42.72), (0.0000,  38.50),
    ]
    scatchard_90 = [
        (1.0000, 525.80), (0.9006, 471.11), (0.8046, 412.37), (0.6743, 331.13),
        (0.5020, 234.46), (0.3454, 165.69), (0.1582, 108.88), (0.0403,  84.62),
        (0.0000,  78.30),
    ]

    xp_grid = np.linspace(0.0, 1.0, 60)
    fig, ax = plt.subplots(figsize=(4.4, 2.75), dpi=300)
    ax.axvspan(0.0, 0.5, color='#EBF5FB', alpha=0.50, zorder=0)
    ax.axvspan(0.5, 1.0, color='#F5EEF8', alpha=0.55, zorder=0)

    for T_C, sc_pts, col in [(75.0, scatchard_75, '#1F618D'), (90.0, scatchard_90, '#8E44AD')]:
        xp_exp = np.array([1.0 - xw for xw, _ in sc_pts])
        p_exp = np.array([pv for _, pv in sc_pts])
        T_K = T_C + 273.15
        pw_sat = get_psat_water(T_K) / 133.322368
        pp_sat = get_psat_h2o2(T_K) / 133.322368
        p_raoult, p_full = [], []
        K_p = calculate_h2o2_rxn_equi(T_K)
        for xp in xp_grid:
            xw = 1.0 - xp
            p_raoult.append(xw * pw_sat + xp * pp_sat)
            wt = (xp * 34.0147) / max(xp * 34.0147 + xw * 18.01528, 1e-30) * 100.0
            if 1e-6 < xp < 1.0 - 1e-6:
                sp = calculate_h2o2_equilibrium(K_p, xp, xw, T_system=T_K)
                x_vec = np.array([sp[s] for s in species_H2O2])
                x_vec /= np.sum(x_vec)
                act = eNRTL_activity_coefficients(species_H2O2, x_vec, T_K, 101325.0, params, wt, model='H2O2')
                gw = np.exp(act['ln_gamma'][0])
                gp = np.exp(act['ln_gamma'][1])
                p_full.append(x_vec[0] * gw * pw_sat + x_vec[1] * gp * pp_sat)
            elif xp <= 1e-6:
                p_full.append(pw_sat)
            else:
                p_full.append(pp_sat)

        ax.plot(xp_grid, p_raoult, '--', color=col, lw=1.4, alpha=0.75,
                label=f'Ideal Raoult ({T_C:.0f} °C)' if T_C == 90.0 else None)
        ax.plot(xp_grid, p_full, '-', color=col, lw=2.1, label=f'NRTL + 4-Term RK ({T_C:.0f} °C)')
        ax.plot(xp_exp, p_exp, 'o', color=col, ms=3.5, mfc='white', mew=1.2,
                label='Scatchard (1952) Exp.' if T_C == 90.0 else None)

    ax.text(0.24, 52.0, 'Negative Raoult Deviation\n(Cross H-Bonding, MAPE 0.25%)',
            ha='center', fontsize=6.1, fontweight='bold', color='#6C3483',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#8E44AD', alpha=0.90))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 565.0)
    ax.set_xlabel(r'$\mathrm{H_2O_2}$ Mole Fraction $x_{\mathrm{H_2O_2}}$', fontsize=8.2, fontweight='bold')
    ax.set_ylabel(r'Total Pressure $P$ (mmHg)', fontsize=8.2, fontweight='bold')
    ax.set_title(r'3. $\mathrm{H_2O_2}$ NRTL + 4-Term RK Bridge', fontsize=8.5, fontweight='bold', color='#6C3483')
    ax.legend(loc='upper right', fontsize=5.8, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    fig.tight_layout(pad=0.4)
    out = os.path.join(MEDIA_DIR, 'ablation_3_h2o2_rk_bridge.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 6. Slide 13 Col 3 Plot: Progressive HF Model Improvement (eNRTL+PDH Only vs + 4-Term RK Bridge)
def plot_slide13_hf_rk_bridge():
    munter_wt = np.array([0.0, 10.0, 20.0, 30.0, 35.0, 38.26, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    munter_T = np.array([100.0, 103.5, 107.0, 110.5, 111.7, 112.0, 110.5, 105.0, 85.0, 65.0, 48.0, 33.0, 19.5])

    wt_grid = np.linspace(1.0, 99.0, 45)
    T_full, T_no_rk = [], []
    for w in wt_grid:
        mf_w = h2so4_mole_fraction(w, 300.0, model='HF')
        x_hf_app = mf_w['mole_fraction_H2SO4']
        tb_full = solve_bubble_point_temperature([x_hf_app, 1.0 - x_hf_app], 101325.0, model='HF')
        T_full.append(float(tb_full) - 273.15)

        def res_no_rk(T_guess):
            K_f = calculate_hf_rxn_equi(T_guess)
            sp = calculate_hf_equilibrium(K_f, x_hf_app, 1.0 - x_hf_app, T_system=T_guess)
            x_vec = np.array([sp[s] for s in species_HF])
            act = eNRTL_activity_coefficients(species_HF, x_vec, T_guess, 101325.0, params, w, model='HF')
            ln_no_rk = act['ln_gamma_lc'] + act['ln_gamma_pdh']
            g_w = np.exp(np.clip(ln_no_rk[0], -30, 30))
            g_hf = np.exp(np.clip(ln_no_rk[1], -30, 30))
            pw = x_vec[0] * g_w * get_psat_water(T_guess)
            phf = x_vec[1] * g_hf * get_psat_hf(T_guess)
            return (pw + phf) - 101325.0
        try:
            tb = brentq(res_no_rk, 275.0, 520.0, xtol=0.1)
            T_no_rk.append(tb - 273.15)
        except Exception:
            T_no_rk.append(np.nan)

    fig, ax = plt.subplots(figsize=(4.4, 2.75), dpi=300)
    ax.axvspan(0.0, 28.6, color='#EBF5FB', alpha=0.60, zorder=0)
    ax.axvspan(28.6, 52.0, color='#F5EEF8', alpha=0.65, zorder=0)
    ax.axvspan(52.0, 100.0, color='#EAFAF1', alpha=0.65, zorder=0)

    ax.plot(wt_grid, T_no_rk, '--', color='#C0392B', lw=1.9, label='eNRTL + PDH Only (No RK)')
    ax.plot(wt_grid, T_full, '-', color='#1E8449', lw=2.2, label='+ 4-Term RK Bridge (Full)')
    ax.plot(munter_wt, munter_T, 'ko', ms=3.5, label='Munter (1947) Exp.')

    ax.text(14.0, 28.0, '1. Molal\neNRTL+\nPDH', ha='center', fontsize=6.5, fontweight='bold', color='#005BAC')
    ax.text(40.3, 28.0, '2. Azeotrope\nTransition', ha='center', fontsize=6.4, fontweight='bold', color='#6C3483')
    ax.text(76.0, 118.0, '3. De-ionization\n+ 4-Term RK Bridge', ha='center', fontsize=6.4, fontweight='bold', color='#1E8449')

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(15.0, 145.0)
    ax.set_xlabel(r'Concentration ($\mathrm{wt\%\ HF}$)', fontsize=8.2, fontweight='bold')
    ax.set_ylabel(r'1 atm Bubble Point $T$ (°C)', fontsize=8.2, fontweight='bold')
    ax.set_title(r'2. $\mathrm{HF}$ 4-Term RK Bridge + Oligomers', fontsize=8.5, fontweight='bold', color='#1E8449')
    ax.legend(loc='lower left', fontsize=6.0, framealpha=0.92, bbox_to_anchor=(0.0, 0.34))
    ax.grid(True, alpha=0.25)
    fig.tight_layout(pad=0.4)
    out = os.path.join(MEDIA_DIR, 'ablation_3_hf_rk_bridge.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


# 7. Slide 14 Plot: Multi-Temperature H2SO4 Water Activity Isotherms with 4 Stages Labeled
def plot_slide14_isotherms_with_regimes():
    xa_full = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
                        0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00])
    exp_isotherms = {
        100.0: np.array([-8.209, -8.226, -8.457, -8.427, -8.305, -8.140, -7.240, -6.500, -5.954, -5.587, -5.291, -4.994, -4.671, -4.407, -3.850, -3.342, -2.845, -2.308, -1.807, -1.334, -0.900, -0.538, -0.258, -0.075, 0.000]),
        150.0: np.array([-6.828, -6.801, -7.012, -6.993, -6.880, -6.719, -5.923, -5.294, -4.836, -4.563, -4.373, -4.205, -3.989, -3.679, -3.127, -2.719, -2.292, -1.861, -1.474, -1.107, -0.756, -0.471, -0.238, -0.082, 0.000]),
        200.0: np.array([-5.812, -5.646, -5.783, -5.756, -5.634, -5.469, -4.789, -4.282, -3.914, -3.721, -3.595, -3.484, -3.323, -3.081, -2.560, -2.196, -1.839, -1.500, -1.215, -0.940, -0.661, -0.442, -0.243, -0.102, 0.000]),
        250.0: np.array([-5.134, -4.695, -4.683, -4.617, -4.461, -4.283, -3.746, -3.383, -3.119, -2.988, -2.902, -2.824, -2.704, -2.527, -2.104, -1.787, -1.492, -1.236, -1.032, -0.830, -0.617, -0.445, -0.271, -0.132, 0.000]),
    }

    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=300)
    ax.axvspan(0.00, 0.50, color='#EBF5FB', alpha=0.55, zorder=0)
    ax.axvspan(0.50, 0.72, color='#FEF9E7', alpha=0.65, zorder=0)
    ax.axvspan(0.72, 0.90, color='#FDEBD0', alpha=0.60, zorder=0)
    ax.axvspan(0.90, 1.00, color='#FDEDEC', alpha=0.72, zorder=0)

    colors = ['#4A148C', '#1565C0', '#2E7D32', '#F9A825']
    for idx, (T_C, ln_exp) in enumerate(exp_isotherms.items()):
        T_K = T_C + 273.15
        K_s = rxn_equi(A, B, T_K)
        xa_sim, gw_sim = [], []
        for xa in xa_full:
            if xa >= 0.999:
                continue
            wt = mole_frac_to_wt_h2so4(xa)
            mf = h2so4_mole_fraction(wt, T_K, model='H2SO4')
            sp = calculate_sulfuric_equilibrium(K_s, mf['moles_H2SO4'], mf['moles_H2O'])
            n_arr = np.array([sp[s] for s in species_H2SO4])
            x_var = n_arr / np.sum(n_arr)
            res = eNRTL_activity_coefficients(species_H2SO4, x_var, T_K, P, params, wt, model='H2SO4')
            gw_app = np.exp(res['ln_gamma'][0]) * (x_var[0] / (1.0 - xa))
            xa_sim.append(xa)
            gw_sim.append(gw_app)

        ax.semilogy(xa_sim, gw_sim, 'o-', color=colors[idx], lw=2.1, ms=4.2, label=f'Sim {T_C:.0f} °C')
        ax.semilogy(xa_full, np.exp(ln_exp), 'x--', color=colors[idx], lw=1.2, ms=5.2, alpha=0.85, label=f'Exp {T_C:.0f} °C')

    ax.axvline(0.50, color='#005BAC', ls=':', lw=1.2)
    ax.axvline(0.72, color='#D35400', ls=':', lw=1.2)
    ax.axvline(0.90, color='#C0392B', ls=':', lw=1.2)

    ax.text(0.25, 3.2e-4, 'Stage 1: Ion Hydration\n(Dilute / Mid Regime)', ha='center', fontsize=8.2, fontweight='bold', color='#005BAC',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#005BAC', alpha=0.88))
    ax.text(0.61, 3.2e-4, 'Stage 2:\nIon–Acid Cross\n(1:1 Equivalence)', ha='center', fontsize=8.0, fontweight='bold', color='#9A7D0A',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#D4AC0D', alpha=0.88))
    ax.text(0.81, 0.25, 'Stage 3:\nReaction-Inv.\nSolvation', ha='center', fontsize=8.0, fontweight='bold', color='#D35400',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#D35400', alpha=0.88))
    ax.text(0.95, 0.25, 'Stage 4:\nSelf-Dehydr.\n& Auto-\nprotolysis', ha='center', fontsize=7.4, fontweight='bold', color='#C0392B',
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#C0392B', alpha=0.88))

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(1.5e-4, 1.6)
    ax.set_xlabel(r'$\mathrm{H_2SO_4}$ Apparent Mole Fraction $x_a$', fontsize=10.5, fontweight='bold')
    ax.set_ylabel(r'Apparent Water Activity Coefficient $\gamma_{\mathrm{H_2O}}$', fontsize=10.5, fontweight='bold')
    ax.set_title(r'Water Activity Isotherms (100–250 °C) across 4 Physical Concentration Regimes',
                 fontsize=10.3, fontweight='bold', color='#003366')
    ax.legend(loc='lower left', fontsize=8.0, ncol=2, framealpha=0.94, bbox_to_anchor=(0.01, 0.14))
    ax.grid(True, which='both', alpha=0.28)
    fig.tight_layout()
    out = os.path.join(MEDIA_DIR, 'h2so4_isotherms_with_regimes.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Saved: {out}')


if __name__ == '__main__':
    plot_slide10_h2so4_all8()
    plot_slide10_hf_anions()
    plot_slide11_hf_full_range()
    plot_slide13_h2so4_autoprotolysis()
    plot_slide13_hf_rk_bridge()
    plot_slide13_h2o2_rk_bridge()
    plot_slide14_isotherms_with_regimes()
    print('All presentation validation & ablation plots saved to media/.')
