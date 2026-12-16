"""
Comprehensive Literature Validation & Figure Generation Suite for Caro's Acid / SPM (`model='CARO'`).

Benchmarks the 12-species Caro's acid / SPM (`H2SO4 + H2O2 <-> H2SO5 + H2O`) thermodynamics,
Gibbs-Duhem activity formulation (`born_scale = 0.0`), physical & effective Henry's law,
Zeleznik (1991) excess/partial molar enthalpies & heat capacities, adiabatic SPM mixing
temperature spikes, Hammett acidity H_0(w, T) kinetics, radical speciation, Vogt (1987)
bubble-induced mass transfer, and stationary (`RPM = 0`) single-droplet-into-H2SO4-puddle
dynamics against experimental datasets from the papers in `books/Caros Acid/`:

1. Ermakov, Larin, Kozlov & Purmal', Russ. J. Phys. Chem. A 80(12) (2006) 1895-1901
   (Figs. 1-4: K1 = 8.0e-4, K2 = 1.2e-2, Caro conversion zeta vs wt% H2SO4, [H3O2+]/[H2O2],
   and effective Henry's law log10 K_H* across 0-96 wt% H2SO4).
2. Larin & Yermakov, Int. J. Remote Sens. 31(2) (2010) 531-542 (78 & 95 wt% H2SO4 cross-checks).
3. Monger & Redlich, J. Phys. Chem. 60(6) (1956) 797-799 (Raman & titration equilibrium
   conversions and formation half-times across concentrated H2SO4-H2O2-H2O at 25-75 C).
4. Steele & Appelman, J. Chem. Thermodyn. 14 (1982) 337-344 & O'Hare, Basile & Appelman,
   J. Chem. Thermodyn. 17 (1985) 473-480 (dfH0(HSO5-, aq) = -798.4 kJ/mol, dH_r0 ~ -5.7 kJ/mol).
5. Zeleznik, J. Phys. Chem. Ref. Data 20(6) (1991) 1157-1200, Table 7 (exact H^E, H_1^E, H_2^E, Cp).
6. Christenson, Butterbaugh, Wagener, Lee, Schwab, Fussy & Diedrick, Solid State Phenom. 134 (2008) 109-112
   (adiabatic SPM mixing temperature spikes 10:1 to 1:1 from 20 C).
7. Wu, Chen, Cheng, Lee & Shu, J. Therm. Anal. Calorim. 93 (2008) 115-120 (96% H2SO4 + H2O2 calorimetry).
8. Dalleska, Colussi, Hyldahl & Hoffmann, J. Phys. Chem. A 104 (2000) & Johnson, Katritzky & Shapiro,
   J. Am. Chem. Soc. 91 (1969) 6654-6657 (H_0(w, T) and acid-catalyzed H2SO5 kinetics).
9. Ball & Edwards, J. Am. Chem. Soc. 78 (1956) 1125-1129 (pKa2 = 9.40; negligible [SO5^2-] in SPM).
10. Vogt, Electrochim. Acta 32(4) (1987) 633-636 (O2 micro-bubble mass-transfer enhancement).
"""

import os
import sys
import unittest
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THERMO_PY_SRC = os.path.join(PROJECT_DIR, "thermo", "python", "src")
for _p in (THERMO_PY_SRC, PROJECT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MEDIA_DIR = os.path.join(PROJECT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

from constants import species_CARO, CARO_THERMO_DATA_298, R
from activity_parameters import params
from activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from reaction import calculate_caro_rxn_equi, calculate_caro_equilibrium
from properties import (
    calculate_h2so4_excess_enthalpy,
    calculate_caro_density,
    calculate_hammett_H0,
    calculate_o2_solubility_h2so4,
    calculate_caro_kinetics_and_radicals,
)
from heat_transfer import compute_adiabatic_spm_mixing, compute_caro_thermal_sources
from mass_transfer import vogt_bubble_mass_transfer_coefficient
from vle_solver import evaluate_caro_vle_state, solve_caro_bubble_point_temperature
from linking_scale import simulate_caro_droplet_puddle


# ==============================================================================
# EXPERIMENTAL LITERATURE BENCHMARKS FROM `books/Caros Acid/`
# ==============================================================================

# 1. Ermakov, Larin, Kozlov & Purmal' (2006) Figs. 1 & 4 + Larin & Yermakov (2010):
#    (wt_H2SO4, zeta_Caro_exp, log10_KH_eff_exp) at 298.15 K (trace H2O2 limit)
ERMAKOV_2006_BENCHMARKS = [
    (0.0,  0.000, 4.92),
    (20.0, 0.001, 4.40),
    (42.7, 0.025, 3.96),   # Salting-out solubility minimum (Fig. 4)
    (60.0, 0.160, 3.82),
    (70.0, 0.380, 4.02),
    (78.0, 0.650, 4.45),   # Larin & Yermakov (2010) 78 wt% anchor
    (84.1, 0.860, 5.15),   # Ermakov (2006) Fig. 4 point
    (90.2, 0.935, 5.85),   # Ermakov (2006) Fig. 4 point
    (94.0, 0.950, 6.35),   # Ermakov (2006) Fig. 1 plateau & Fig. 4 inset
]

# 2. Monger & Redlich (1956), J. Phys. Chem. 60(6), 797-799 & Ullmann's Peroxo Compounds:
#    Macroscopic equilibrium conversion of H2O2 to Caro's acid at 25 C for industrial H2SO4:H2O2 mixes:
#    (vol_96pct_H2SO4, vol_30pct_H2O2, zeta_exp_25C, tolerance)
MONGER_REDLICH_MACRO_YIELDS = [
    (1.0, 1.0, 0.25, 0.12),   # ~64 wt% H2SO4 backbone -> low Caro conversion
    (2.0, 1.0, 0.63, 0.10),   # ~76 wt% H2SO4 backbone -> moderate conversion
    (4.0, 1.0, 0.85, 0.08),   # ~84.5 wt% H2SO4 backbone (standard 4:1 SPM) -> ~85-88% conversion
    (8.0, 1.0, 0.93, 0.06),   # ~90 wt% H2SO4 backbone -> >90% conversion
]

# 3. Zeleznik (1991), J. Phys. Chem. Ref. Data 20(6), 1157-1200, Table 7 at 298.15 K:
#    (x_H2SO4, H_r_over_RT_exp, Cp_over_R_exp)
ZELEZNIK_1991_TABLE7_298 = [
    (0.00,  0.0000,  9.0620),
    (0.10, -2.7912,  9.2342),
    (0.20, -4.6341,  9.2227),
    (0.30, -5.6317, 10.0326),
    (0.40, -5.9183, 11.5259),
    (0.50, -5.6117, 12.8604),
    (0.60, -4.8501, 13.5236),
    (0.70, -3.7834, 13.7362),
    (0.80, -2.5508, 14.1973),
    (0.90, -1.2636, 15.2194),
    (1.00,  0.0000, 16.7420),
]

# 4. Christenson et al. (2008) Fig. 1 & Reinhardt & Kern (2008/2018):
#    Adiabatic peak mixing temperatures when 98 wt% H2SO4 (20 C) is mixed with 30 wt% H2O2 (20 C):
#    (H2SO4_to_H2O2_vol_ratio, T_peak_exp_C, tolerance_C)
CHRISTENSON_2008_MIXING_SPIKES = [
    (10.0,  72.0, 8.0),
    (6.0,   93.0, 8.0),
    (4.0,  112.0, 8.0),
    (3.0,  124.0, 8.0),
    (2.0,  138.0, 8.0),
]


class TestCaroAcidValidations(unittest.TestCase):
    """Comprehensive validation tests for Caro's acid (`model='CARO'`) and droplet-puddle kinetics."""

    def test_01_hess_law_and_equilibrium_constants(self):
        """Verifies Steele & Appelman (1982) / Wagman (1982) Hess's law enthalpy & Ermakov (2006) K1, K2."""
        d = CARO_THERMO_DATA_298
        dh_rxn = (
            d["HSO5-(aq)"]["dfH0_kJ_mol"]
            + d["H2O(l)"]["dfH0_kJ_mol"]
            - d["HSO4-(aq)"]["dfH0_kJ_mol"]
            - d["H2O2(aq)"]["dfH0_kJ_mol"]
        )
        # Steele & Appelman (1982): -798.40 - 285.83 - (-887.34) - (-191.17) = -5.72 kJ/mol
        self.assertAlmostEqual(dh_rxn, -5.72, places=2)

        k298 = calculate_caro_rxn_equi(298.15)
        self.assertAlmostEqual(k298["K1_ermakov"], 8.0e-4, places=7)
        self.assertAlmostEqual(k298["K2_ermakov"], 1.2e-2, places=6)
        self.assertAlmostEqual(k298["Ka2_molal"], 10.0 ** (-9.40), places=12)

        # Verify weak temperature dependence of K2_ermakov between 25 C and 150 C (~2x shift, NOT 100x!)
        k423 = calculate_caro_rxn_equi(423.15)
        ratio_K2 = k298["K2_ermakov"] / k423["K2_ermakov"]
        self.assertTrue(1.5 < ratio_K2 < 2.6, f"Expected ~2x van 't Hoff shift, got {ratio_K2:.3f}")

    def test_02_exact_4_element_conservation_and_modes(self):
        """Verifies S, H, non-redundant O, and Charge conservation in both equilibrate_caro=True & False modes."""
        ns_in, np_in, nw_in, nc_in = 0.85, 0.12, 0.65, 0.05
        S_in = ns_in + nc_in
        H_in = 2.0 * (ns_in + np_in + nw_in + nc_in)
        O_in = 4.0 * ns_in + 2.0 * np_in + 1.0 * nw_in + 5.0 * nc_in

        for eq_mode in (True, False):
            spec, det = calculate_caro_equilibrium(
                ns_in, np_in, nw_in, n_H2SO5_init=nc_in, T_system=323.15,
                equilibrate_caro=eq_mode, use_activity=True, return_details=True,
            )
            # Multiply equilibrium mole fractions by total equilibrium moles per input mole
            n_tot_in = ns_in + np_in + nw_in + nc_in
            n_scale = det["n_equil_per_input_mol"] * n_tot_in
            n = {k: spec[k] * n_scale for k in species_CARO}

            S_calc = n["H2SO4"] + n["H2SO5"] + n["HSO4-"] + n["SO4--"] + n["SO3"] + 2.0 * n["H2S2O7"] + n["HSO5-"]
            H_calc = (
                2.0 * n["H2O"] + 2.0 * n["H2SO4"] + 2.0 * n["H2O2"] + 2.0 * n["H2SO5"]
                + 3.0 * n["H3O+"] + n["HSO4-"] + 5.0 * n["H5O2+"] + 2.0 * n["H2S2O7"]
                + 3.0 * n["H3O2+"] + n["HSO5-"]
            )
            O_calc = (
                1.0 * n["H2O"] + 4.0 * n["H2SO4"] + 2.0 * n["H2O2"] + 5.0 * n["H2SO5"]
                + 1.0 * n["H3O+"] + 4.0 * n["HSO4-"] + 4.0 * n["SO4--"] + 2.0 * n["H5O2+"]
                + 3.0 * n["SO3"] + 7.0 * n["H2S2O7"] + 2.0 * n["H3O2+"] + 5.0 * n["HSO5-"]
            )
            chg_calc = (n["H3O+"] + n["H5O2+"] + n["H3O2+"]) - (n["HSO4-"] + 2.0 * n["SO4--"] + n["HSO5-"])

            self.assertAlmostEqual(S_calc, S_in, places=6)
            self.assertAlmostEqual(H_calc, H_in, places=6)
            self.assertAlmostEqual(O_calc, O_in, places=6)
            self.assertAlmostEqual(chg_calc, 0.0, places=7)

            if not eq_mode:
                # Family conservation when Caro reaction is frozen
                self.assertAlmostEqual(n["H2SO5"] + n["HSO5-"], nc_in, places=6)
                self.assertAlmostEqual(n["H2O2"] + n["H3O2+"], np_in, places=6)

    def test_03_gibbs_duhem_and_ermakov_2006_benchmarks(self):
        """Verifies eNRTL+solvation Gibbs-Duhem exactness, ion-ratio unity, Ermakov Figs 1-4, and SO5^2- trap."""
        T = 298.15
        # 1. Exact short-range + ternary invariant solvation Gibbs-Duhem check:
        spec_gd, _ = calculate_caro_equilibrium(0.80, 0.08, 0.45, T_system=T, return_details=True)
        n_vec = np.maximum(np.array([spec_gd[s] for s in species_CARO]), 1e-5)
        n_vec /= np.sum(n_vec)
        eps = 1e-7
        for k in range(12):
            np_v = n_vec.copy(); np_v[k] += eps
            nm_v = n_vec.copy(); nm_v[k] -= eps
            out_p = eNRTL_activity_coefficients(species_CARO, np_v / np.sum(np_v), T, 101325.0, params, 85.0, model="CARO")
            out_m = eNRTL_activity_coefficients(species_CARO, nm_v / np.sum(nm_v), T, 101325.0, params, 85.0, model="CARO")
            dlng_lc = (out_p["ln_gamma_lc"] - out_m["ln_gamma_lc"]) / (2.0 * eps)
            dlng_mid = (
                (out_p["ln_gamma"] - out_p["ln_gamma_lc"] - out_p["ln_gamma_pdh"])
                - (out_m["ln_gamma"] - out_m["ln_gamma_lc"] - out_m["ln_gamma_pdh"])
            ) / (2.0 * eps)
            self.assertLess(abs(float(np.dot(n_vec, dlng_lc))), 1e-7)
            self.assertLess(abs(float(np.dot(n_vec, dlng_mid))), 1e-7)

        # 2. Ermakov et al. (2006) Figs. 1, 3, 4 benchmarks across 0-94 wt% H2SO4:
        kh_vals = []
        for wt, zeta_exp, log_kh_exp in ERMAKOV_2006_BENCHMARKS:
            ns = max(wt, 0.05) / 98.079
            nw = (100.0 - max(wt, 0.05)) / 18.01528
            _, det = calculate_caro_equilibrium(ns, 1e-4, nw, T_system=T, return_details=True)
            act = det["activity"]
            m = det["molarity"]
            # Ermakov Fig. 3: gamma_HSO5- / gamma_HSO4- == 1.000 and gamma_H3O2+ / gamma_H3O+ == 1.000
            self.assertAlmostEqual(act["gamma_ratio_HSO5_HSO4"], 1.0, places=9)
            self.assertAlmostEqual(act["gamma_ratio_H3O2_H3O"], 1.0, places=9)
            self.assertAlmostEqual(det["zeta_caro"], zeta_exp, delta=0.06)
            log_kh_mod = np.log10(act["K_Henry_eff_M_atm"])
            self.assertAlmostEqual(log_kh_mod, log_kh_exp, delta=0.32)
            kh_vals.append((wt, log_kh_mod))

            # Verify pH 9.4 trap avoidance: in >= 78 wt% H2SO4, [SO5^2-]/[HSO5-] < 1e-15!
            if wt >= 78.0:
                self.assertLess(det["SO5--_M"] / max(m["HSO5-"], 1e-30), 1e-15)

        # Verify salting-out minimum of K_H* occurs at intermediate H2SO4 (~40-60 wt%) before rising >100x
        self.assertLess(kh_vals[2][1], kh_vals[0][1] - 0.7)
        self.assertGreater(kh_vals[-1][1], kh_vals[2][1] + 2.0)

        # 3. Monger & Redlich (1956) macroscopic SPM equilibrium yields at 25 C:
        for v_s, v_p, zeta_ref, tol in MONGER_REDLICH_MACRO_YIELDS:
            ms = v_s * 1.8355
            mp = v_p * 1.110
            _, det_mr = calculate_caro_equilibrium(
                (0.96 * ms) / 98.079, (0.30 * mp) / 34.0147, (0.04 * ms + 0.70 * mp) / 18.01528,
                T_system=298.15, return_details=True,
            )
            self.assertAlmostEqual(det_mr["zeta_caro"], zeta_ref, delta=tol)

    def test_04_zeleznik_1991_enthalpy_and_adiabatic_spm_spikes(self):
        """Verifies Zeleznik (1991) Table 7 H^E, Cp, Euler identity, and Christenson (2008) T_ad spikes."""
        for x1, hr_rt_exp, cp_r_exp in ZELEZNIK_1991_TABLE7_298:
            z = calculate_h2so4_excess_enthalpy(x1, T_K=298.15, input_is_wt=False)
            hr_rt_mod = z["H_E_J_mol"] / (R * 298.15)
            cp_r_mod = z["Cp_J_mol_K"] / R
            self.assertAlmostEqual(hr_rt_mod, hr_rt_exp, places=3)
            self.assertAlmostEqual(cp_r_mod, cp_r_exp, places=3)
            # Exact Euler identity: x1 * H_1^E + (1 - x1) * H_2^E == H^E
            h_euler = x1 * z["H_H2SO4_E_J_mol"] + (1.0 - x1) * z["H_H2O_E_J_mol"]
            self.assertAlmostEqual(h_euler, z["H_E_J_mol"], places=6)

        # Partial molar excess enthalpy of water in 96 wt% H2SO4 is strongly exothermic (~ -31 kJ/mol)
        z96 = calculate_h2so4_excess_enthalpy(96.0, T_K=298.15, input_is_wt=True)
        self.assertTrue(-35000.0 < z96["H_H2O_E_J_mol"] < -27000.0)

        # Christenson et al. (2008) Fig. 1 adiabatic SPM mixing temperature spikes (10:1 to 2:1):
        for ratio_sp, T_exp_C, tol_C in CHRISTENSON_2008_MIXING_SPIKES:
            ad = compute_adiabatic_spm_mixing(ratio_sp, 1.0, wt_h2so4=98.0, wt_h2o2=30.0, T_init_K=293.15)
            self.assertAlmostEqual(ad["T_adiabatic_C"], T_exp_C, delta=tol_C)

    def test_05_caro_vle_and_distillation_selectivity(self):
        """Verifies multicomponent Caro VLCE and Schumb/Ullmann vapor selectivity (H2O + H2O2 >> H2SO4)."""
        vle_85 = evaluate_caro_vle_state(0.85 / 98.079, 0.03 / 34.0147, 0.12 / 18.01528, T_system=373.15)
        self.assertGreater(vle_85["P_H2O_Pa"], vle_85["P_H2O2_Pa"])
        self.assertGreater(vle_85["P_H2O2_Pa"], vle_85["P_H2SO4_Pa"])
        self.assertTrue(0.5 < vle_85["zeta_caro"] < 0.98)

        T_bub, st_bub = solve_caro_bubble_point_temperature(0.75 / 98.079, 0.05 / 34.0147, 0.20 / 18.01528)
        self.assertTrue(390.0 < T_bub < 520.0)
        self.assertAlmostEqual(st_bub["P_total_vap_Pa"], 101325.0, delta=250.0)

    def test_06_stationary_droplet_into_h2so4_puddle_simulations(self):
        """Verifies stationary (RPM = 0) droplet-puddle kinetics for both CARO and H2O2 droplets."""
        # Case A: 1 droplet of Caro's acid dropped into a 96 wt% H2SO4 puddle at 130 C (RPM = 0)
        sim_caro = simulate_caro_droplet_puddle(
            droplet_type="CARO",
            puddle_volume_mL=1.5,
            puddle_wt_h2so4=96.0,
            T_puddle_init_K=403.15,
            droplet_volume_uL=35.0,
            T_droplet_init_K=298.15,
            total_time_s=180.0,
        )
        self.assertEqual(sim_caro["rpm"], 0.0)
        self.assertGreater(np.max(sim_caro["c_SO4_rad_M"]), np.max(sim_caro["c_OH_rad_M"]))
        self.assertGreater(sim_caro["n_radicals_cum_mol"][-1], 1e-9)
        self.assertGreater(sim_caro["V_O2_gas_cum_uL"][-1], 20.0)
        self.assertGreater(np.max(sim_caro["O2_supersaturation"]), 1.2)
        self.assertGreater(np.max(sim_caro["vogt_k_L_enhancement"]), 2.0)
        # Caro concentration decays over time due to thermal radical homolysis + puddle entrainment
        self.assertLess(sim_caro["n_Caro_zone_mol"][-1], np.max(sim_caro["n_Caro_zone_mol"]))

        # Case B: 1 droplet of 30 wt% H2O2 dropped into a 96 wt% H2SO4 puddle at 80 C (RPM = 0)
        sim_h2o2 = simulate_caro_droplet_puddle(
            droplet_type="H2O2",
            puddle_volume_mL=1.5,
            puddle_wt_h2so4=96.0,
            T_puddle_init_K=353.15,
            droplet_volume_uL=35.0,
            T_droplet_init_K=298.15,
            droplet_wt_h2o2=30.0,
            total_time_s=180.0,
        )
        self.assertEqual(sim_h2o2["rpm"], 0.0)
        # Violent exothermic hydration + decomposition spike well above initial 80 C puddle!
        self.assertGreater(np.max(sim_h2o2["T_zone_C"]), 125.0)
        # Rapid in-situ Caro's acid synthesis from 0 initial Caro moles
        self.assertEqual(sim_h2o2["n_Caro_zone_mol"][0], 0.0)
        self.assertGreater(np.max(sim_h2o2["n_Caro_zone_mol"]), 2.0e-5)
        # Vigorous bubbling & Vogt micro-convection enhancement
        self.assertGreater(sim_h2o2["V_O2_gas_cum_uL"][-1], 200.0)
        self.assertGreater(np.max(sim_h2o2["vogt_k_L_enhancement"]), 5.0)

    def test_07_generate_all_caro_validation_and_puddle_plots(self):
        """Generates all 4 publication-grade Caro's acid validation & stationary droplet-puddle figures."""
        paths = generate_all_caro_figures()
        for p in paths:
            self.assertTrue(os.path.isfile(p), f"Missing generated plot: {p}")
            self.assertGreater(os.path.getsize(p), 40_000, f"Plot file suspiciously small: {p}")


def generate_all_caro_figures():
    """Generates 4 multi-panel publication figures in `acid_vle/media/`."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 220,
    })
    saved_paths = []

    # ==========================================================================
    # FIGURE 1: Ermakov (2006) & Monger-Redlich (1956) Speciation & Henry's Law
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.5))
    wt_grid = np.linspace(1.0, 97.0, 65)
    zeta_25, zeta_75 = [], []
    log_kh_phys, log_kh_eff = [], []
    r_h3o2_arr = []
    x_species_mat = []

    for wt in wt_grid:
        ns = wt / 98.079
        nw = (100.0 - wt) / 18.01528
        sp25, d25 = calculate_caro_equilibrium(ns, 1e-4, nw, T_system=298.15, return_details=True)
        _, d75 = calculate_caro_equilibrium(ns, 1e-4, nw, T_system=348.15, return_details=True)
        zeta_25.append(d25["zeta_caro"] * 100.0)
        zeta_75.append(d75["zeta_caro"] * 100.0)
        log_kh_phys.append(np.log10(d25["activity"]["K_Henry_phys_M_atm"]))
        log_kh_eff.append(np.log10(d25["activity"]["K_Henry_eff_M_atm"]))
        m25 = d25["molarity"]
        r_h3o2_arr.append(m25["H3O2+"] / max(m25["H2O2"], 1e-30))

        # Macroscopic 0.5 M total peroxide speciation across wt% H2SO4
        sp_mac, d_mac = calculate_caro_equilibrium(ns, 0.03, nw, T_system=298.15, return_details=True)
        mm = d_mac["molarity"]
        p_tot_m = max(mm["H2O2"] + mm["H3O2+"] + mm["H2SO5"] + mm["HSO5-"], 1e-30)
        x_species_mat.append([
            mm["H2O2"] / p_tot_m * 100.0,
            mm["H3O2+"] / p_tot_m * 100.0,
            mm["HSO5-"] / p_tot_m * 100.0,
            mm["H2SO5"] / p_tot_m * 100.0,
        ])
    x_species_mat = np.array(x_species_mat)

    # Panel (a): Caro equilibrium yield vs wt% H2SO4
    ax = axes[0, 0]
    ax.plot(wt_grid, zeta_25, "b-", lw=2.2, label="Model (25 °C, trace $\\mathrm{H_2O_2}$)")
    ax.plot(wt_grid, zeta_75, "r--", lw=2.0, label="Model (75 °C, $\\Delta_r H^\\circ = -5.72$ kJ/mol)")
    erm_wt = [p[0] for p in ERMAKOV_2006_BENCHMARKS]
    erm_z = [p[1] * 100.0 for p in ERMAKOV_2006_BENCHMARKS]
    ax.scatter(erm_wt, erm_z, c="navy", s=48, zorder=5, label="Ermakov et al. (2006) / Larin (2010)")
    # Add Monger & Redlich (1956) macroscopic SPM points
    mr_wt_eq = [64.0, 76.2, 84.6, 90.0]
    mr_z_exp = [p[2] * 100.0 for p in MONGER_REDLICH_MACRO_YIELDS]
    ax.scatter(mr_wt_eq, mr_z_exp, marker="s", c="darkorange", edgecolors="k", s=55, zorder=6,
               label="Monger & Redlich (1956) SPM mixes")
    ax.set_xlabel("Sulfuric Acid Backbone Concentration (wt% $\\mathrm{H_2SO_4}$)")
    ax.set_ylabel("Equilibrium Caro's Acid Conversion $\\zeta$ (%)")
    ax.set_title("(a) Equilibrium Conversion to Caro's Acid ($\\mathrm{HSO_5^- + H_2SO_5}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Panel (b): Peroxo-family speciation breakdown
    ax = axes[0, 1]
    ax.plot(wt_grid, x_species_mat[:, 0], color="#1f77b4", lw=2.2, label="Free $\\mathrm{H_2O_2(aq)}$")
    ax.plot(wt_grid, x_species_mat[:, 2], color="#2ca02c", lw=2.3, label="Ionic $\\mathrm{HSO_5^-}$ (Caro anion)")
    ax.plot(wt_grid, x_species_mat[:, 3], color="#d62728", lw=2.2, label="Molecular $\\mathrm{H_2SO_5}$ (active peracid)")
    ax.plot(wt_grid, x_species_mat[:, 1], color="#9467bd", lw=2.0, ls="--", label="Peroxonium $\\mathrm{H_3O_2^+}$")
    ax.set_xlabel("Sulfuric Acid Concentration (wt% $\\mathrm{H_2SO_4}$)")
    ax.set_ylabel("Share of Total Peroxo Inventory (%)")
    ax.set_title("(b) 12-Species Peroxide Partitioning at 25 °C (`born_scale = 0.0`)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left")

    # Panel (c): Physical vs Effective Henry's Law (Ermakov 2006 Fig. 4)
    ax = axes[1, 0]
    ax.plot(wt_grid, log_kh_eff, "k-", lw=2.3, label="Effective $\\log_{10} K_H^*$ (with $\\mathrm{HSO_5^- + H_3O_2^+}$)")
    ax.plot(wt_grid, log_kh_phys, "b--", lw=1.9, label="Physical $\\log_{10} K_{H,\\mathrm{phys}}$ (free $\\mathrm{H_2O_2}$)")
    ax.scatter(erm_wt, [p[2] for p in ERMAKOV_2006_BENCHMARKS], c="crimson", s=50, zorder=5,
               label="Ermakov et al. (2006) Fig. 4 Data")
    ax.set_xlabel("Sulfuric Acid Concentration (wt% $\\mathrm{H_2SO_4}$)")
    ax.set_ylabel("$\\log_{10}(K_H \\ / \\ [\\mathrm{M \\cdot atm^{-1}}])$")
    ax.set_title("(c) Salting-Out Minimum & Reactive Henry's Law Uptake")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Panel (d): Peroxonium protonation [H3O2+]/[H2O2] & Hammett H_0
    ax = axes[1, 1]
    wt_hi = wt_grid[wt_grid >= 55.0]
    r_hi = np.array(r_h3o2_arr)[wt_grid >= 55.0]
    ax.semilogy(wt_hi, r_hi, color="purple", lw=2.3, label="Model $[\\mathrm{H_3O_2^+}]/[\\mathrm{H_2O_2}]$ (25 °C)")
    ax.scatter([78.0, 84.1, 90.2, 94.0], [0.13, 0.65, 5.0, 20.0], c="purple", edgecolors="k", s=52, zorder=5,
               label="Ermakov (2006) Fig. 4 Inset")
    ax2 = ax.twinx()
    h0_curve = [calculate_hammett_H0(w, 298.15) for w in wt_hi]
    ax2.plot(wt_hi, h0_curve, color="teal", ls=":", lw=2.0, label="Hammett $H_0(w, 25\\ ^\\circ\\mathrm{C})$")
    ax.set_xlabel("Sulfuric Acid Concentration (wt% $\\mathrm{H_2SO_4}$)")
    ax.set_ylabel("Protonation Ratio $[\\mathrm{H_3O_2^+}]/[\\mathrm{H_2O_2}]$")
    ax2.set_ylabel("Hammett Acidity Function $H_0$", color="teal")
    ax.set_title("(d) Peroxonium Protonation & Hammett Acidity (Johnson 1969)")
    ax.grid(True, alpha=0.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.suptitle("Caro's Acid (model='CARO') Thermodynamic Speciation & Henry's Law Validation", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = os.path.join(MEDIA_DIR, "caro_speciation_henry_ermakov_validation.png")
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # ==========================================================================
    # FIGURE 2: Zeleznik (1991) Thermochemistry & Adiabatic SPM Calorimetry
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.5))
    x1_dense = np.linspace(0.0, 1.0, 101)
    he_dense, h1e_dense, h2e_dense, cp_dense = [], [], [], []
    for xv in x1_dense:
        z = calculate_h2so4_excess_enthalpy(xv, T_K=298.15, input_is_wt=False)
        he_dense.append(z["H_E_J_mol"] * 1e-3)
        h1e_dense.append(z["H_H2SO4_E_J_mol"] * 1e-3)
        h2e_dense.append(z["H_H2O_E_J_mol"] * 1e-3)
        cp_dense.append(z["Cp_J_mol_K"])

    # Panel (a): Zeleznik (1991) H^E and partial molar H_1^E, H_2^E
    ax = axes[0, 0]
    ax.plot(x1_dense, he_dense, "b-", lw=2.3, label="Integral $H^E$ (Model)")
    ax.plot(x1_dense, h2e_dense, "g--", lw=2.0, label="Partial Molar $\\bar{H}_{\\mathrm{H_2O}}^E$")
    ax.plot(x1_dense, h1e_dense, "r:", lw=2.0, label="Partial Molar $\\bar{H}_{\\mathrm{H_2SO_4}}^E$")
    zx = [p[0] for p in ZELEZNIK_1991_TABLE7_298]
    zhe = [p[1] * R * 298.15 * 1e-3 for p in ZELEZNIK_1991_TABLE7_298]
    ax.scatter(zx, zhe, c="navy", s=45, zorder=5, label="Zeleznik (1991) Table 7 (298.15 K)")
    ax.set_xlabel("Mole Fraction $x_{\\mathrm{H_2SO_4}}$")
    ax.set_ylabel("Excess / Partial Molar Enthalpy (kJ/mol)")
    ax.set_title("(a) Zeleznik (1991) Dilution & Hydration Enthalpies")
    ax.set_ylim(-90, 5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    # Panel (b): Zeleznik (1991) Isobaric Heat Capacity Cp
    ax = axes[0, 1]
    ax.plot(x1_dense, cp_dense, "darkorange", lw=2.3, label="Model $C_p(x_1, 298.15\\ \\mathrm{K})$")
    cp_350 = [calculate_h2so4_excess_enthalpy(xv, T_K=350.0, input_is_wt=False)["Cp_J_mol_K"] for xv in x1_dense]
    ax.plot(x1_dense, cp_350, "crimson", ls="--", lw=1.9, label="Model $C_p(x_1, 350.0\\ \\mathrm{K})$")
    zcp = [p[2] * R for p in ZELEZNIK_1991_TABLE7_298]
    ax.scatter(zx, zcp, c="k", s=45, zorder=5, label="Zeleznik (1991) Table 7")
    ax.set_xlabel("Mole Fraction $x_{\\mathrm{H_2SO_4}}$")
    ax.set_ylabel("Molar Heat Capacity $C_p$ ($\\mathrm{J \\cdot mol^{-1} \\cdot K^{-1}}$)")
    ax.set_title("(b) Mixture Isobaric Heat Capacity Validation")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Panel (c): Adiabatic SPM Mixing Spike vs H2SO4:H2O2 Volume Ratio (Christenson 2008 Fig. 1)
    ax = axes[1, 0]
    ratios_grid = np.linspace(1.0, 12.0, 45)
    t_ad_eq, t_ad_dec15, caro_ad_M = [], [], []
    for rv in ratios_grid:
        r0 = compute_adiabatic_spm_mixing(rv, 1.0, wt_h2so4=98.0, wt_h2o2=30.0, T_init_K=293.15, decomposition_fraction=0.0)
        r15 = compute_adiabatic_spm_mixing(rv, 1.0, wt_h2so4=98.0, wt_h2o2=30.0, T_init_K=293.15, decomposition_fraction=0.15)
        t_ad_eq.append(r0["T_adiabatic_C"])
        t_ad_dec15.append(r15["T_adiabatic_C"])
        caro_ad_M.append(r0["Caro_M"])
    ax.plot(ratios_grid, t_ad_eq, "b-", lw=2.3, label="Adiabatic Mixing + Caro Equil. (0% decomp.)")
    ax.plot(ratios_grid, t_ad_dec15, "r--", lw=2.0, label="With 15% Fast $\\mathrm{H_2O_2}$ Runaway (Wu 2008)")
    ax.scatter([p[0] for p in CHRISTENSON_2008_MIXING_SPIKES], [p[1] for p in CHRISTENSON_2008_MIXING_SPIKES],
               c="darkgreen", marker="D", s=52, zorder=5, label="Christenson (2008) / Reinhardt & Kern")
    ax.set_xlabel("Volume Ratio $\\mathrm{H_2SO_4(98\\%) : H_2O_2(30\\%)}$ (from 20 °C)")
    ax.set_ylabel("Adiabatic Peak Temperature (°C)")
    ax.set_title("(c) Exothermic SPM Mixing Spike Benchmark")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    # Panel (d): Formation half-time vs wt% H2SO4 & Temperature (Monger & Redlich 1956; Dalleska 2000)
    ax = axes[1, 1]
    wt_k_grid = np.linspace(60.0, 96.0, 40)
    for Tc_k, col_k, ls_k in [(25.0, "navy", "-"), (60.0, "darkorange", "--"), (110.0, "crimson", "-.")]:
        t_half_s = []
        for wk in wt_k_grid:
            rho_k = calculate_h2so4_density_safe(wk, 273.15 + Tc_k)
            cS_k = (wk / 98.079) / (100.0 / rho_k)
            cW_k = ((100.0 - wk) / 18.01528) / (100.0 / rho_k)
            kin_k = calculate_caro_kinetics_and_radicals(273.15 + Tc_k, cS_k, 0.2, 0.0, cW_k, wk)
            k_relax = kin_k["k_f_M_s"] * cS_k + kin_k["k_b_M_s"] * cW_k
            t_half_s.append(np.log(2.0) / max(k_relax, 1e-12))
        ax.semilogy(wt_k_grid, t_half_s, color=col_k, ls=ls_k, lw=2.2, label=f"$T = {Tc_k:.0f}\\ ^\\circ\\mathrm{{C}}$")
    ax.axhline(1.0, color="gray", ls=":", lw=1.2, label="1 s Single-Wafer Scale")
    ax.set_xlabel("Sulfuric Acid Concentration (wt% $\\mathrm{H_2SO_4}$)")
    ax.set_ylabel("Equilibration Half-Time $t_{1/2}$ (s)")
    ax.set_title("(d) $H_0$-Catalyzed Caro Formation Half-Time (Dalleska 2000)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right")

    fig.suptitle("Zeleznik (1991) Enthalpy of Dilution, SPM Calorimetry & Formation Kinetics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = os.path.join(MEDIA_DIR, "caro_calorimetry_zeleznik_spm_mixing.png")
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # ==========================================================================
    # FIGURE 3: Stationary (RPM = 0) Single CARO Droplet into H2SO4 Puddle
    # ==========================================================================
    sim_c130 = simulate_caro_droplet_puddle(
        droplet_type="CARO", puddle_volume_mL=1.5, puddle_wt_h2so4=96.0,
        T_puddle_init_K=403.15, droplet_volume_uL=35.0, T_droplet_init_K=298.15, total_time_s=180.0
    )
    sim_c90 = simulate_caro_droplet_puddle(
        droplet_type="CARO", puddle_volume_mL=1.5, puddle_wt_h2so4=96.0,
        T_puddle_init_K=363.15, droplet_volume_uL=35.0, T_droplet_init_K=298.15, total_time_s=180.0
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    t_c = sim_c130["time_s"]

    # Panel (a): Peroxide & Caro molar inventory evolution vs time
    ax = axes[0, 0]
    ax.plot(t_c, sim_c130["n_Caro_zone_mol"] * 1e6, "g-", lw=2.3, label="$\\mathrm{H_2SO_5/HSO_5^-}$ (130 °C Puddle)")
    ax.plot(t_c, sim_c130["n_H2O2_zone_mol"] * 1e6, "b--", lw=2.0, label="$\\mathrm{H_2O_2}$ Remaining (130 °C Puddle)")
    ax.plot(sim_c90["time_s"], sim_c90["n_Caro_zone_mol"] * 1e6, "g:", lw=2.0, label="$\\mathrm{H_2SO_5/HSO_5^-}$ (90 °C Puddle)")
    ax.plot(sim_c90["time_s"], sim_c90["n_H2O2_zone_mol"] * 1e6, "b:", lw=1.7, label="$\\mathrm{H_2O_2}$ Remaining (90 °C Puddle)")
    ax.set_xlabel("Time after Droplet Impact $t$ (s)  [Stationary, RPM = 0]")
    ax.set_ylabel("Reactive Zone Molar Inventory ($\\mu\\mathrm{mol}$)")
    ax.set_title("(a) Caro's Acid Re-Equilibration & Thermal Decay in $\\mathrm{H_2SO_4}$ Puddle")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # Panel (b): Radical concentrations vs time (SO4•-, OH•, HO2•, 1O2)
    ax = axes[0, 1]
    ax.semilogy(t_c, np.maximum(sim_c130["c_SO4_rad_M"], 1e-16), color="crimson", lw=2.3, label="Sulfate Radical $\\mathrm{SO_4^{\\bullet -} / HSO_4^\\bullet}$")
    ax.semilogy(t_c, np.maximum(sim_c130["c_HO2_rad_M"], 1e-16), color="darkorange", lw=2.1, label="Hydroperoxyl Radical $\\mathrm{HO_2^\\bullet}$")
    ax.semilogy(t_c, np.maximum(sim_c130["c_1O2_M"], 1e-16), color="purple", ls="--", lw=2.0, label="Singlet Oxygen ${}^1\\mathrm{O_2}$")
    ax.semilogy(t_c, np.maximum(sim_c130["c_OH_rad_M"], 1e-16), color="navy", ls="-.", lw=2.0, label="Hydroxyl Radical $\\mathrm{OH^\\bullet}$")
    ax.set_xlabel("Time after Droplet Impact $t$ (s)  [RPM = 0]")
    ax.set_ylabel("Quasi-Steady Radical Concentration (mol/L)")
    ax.set_title("(b) Radical Speciation Trajectory (130 °C $\\mathrm{H_2SO_4}$ Puddle)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right")

    # Panel (c): Temperature & Cumulative Radicals Generated
    ax = axes[1, 0]
    ax.plot(t_c, sim_c130["T_zone_C"], "r-", lw=2.3, label="Plume Zone $T_{\\mathrm{zone}}(t)$ (130 °C Puddle)")
    ax.plot(t_c, sim_c130["T_puddle_C"], "k--", lw=1.8, label="Bulk Puddle $T_{\\mathrm{puddle}}(t)$")
    ax2 = ax.twinx()
    ax2.plot(t_c, sim_c130["n_radicals_cum_mol"] * 1e6, color="purple", ls="-.", lw=2.2,
             label="Cumulative Radicals Generated ($\\mu\\mathrm{mol}$)")
    ax.set_xlabel("Time after Droplet Impact $t$ (s)  [RPM = 0]")
    ax.set_ylabel("Temperature (°C)")
    ax2.set_ylabel("Cumulative Radical Dose ($\\mu\\mathrm{mol}$)", color="purple")
    ax.set_title("(c) Thermal Coupling & Cumulative Radical Generation")
    ax.grid(True, alpha=0.3)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right")

    # Panel (d): O2 Supersaturation, Bubble Volume & Vogt k_L Enhancement
    ax = axes[1, 1]
    ax.plot(t_c, sim_c130["V_O2_gas_cum_uL"], color="teal", lw=2.3, label="Evolved $\\mathrm{O_2}$ Gas Volume ($\\mu\\mathrm{L}$)")
    ax.plot(sim_c90["time_s"], sim_c90["V_O2_gas_cum_uL"], color="teal", ls="--", lw=1.8, label="Evolved $\\mathrm{O_2}$ at 90 °C ($\\mu\\mathrm{L}$)")
    ax2 = ax.twinx()
    ax2.plot(t_c, sim_c130["vogt_k_L_enhancement"], color="firebrick", ls="-.", lw=2.0,
             label="Vogt (1987) Bubble $k_L / k_{L,0}$")
    ax.set_xlabel("Time after Droplet Impact $t$ (s)  [RPM = 0]")
    ax.set_ylabel("Cumulative $\\mathrm{O_2}$ Bubble Volume ($\\mu\\mathrm{L}$)")
    ax2.set_ylabel("Bubble Micro-Convection Enhancement $k_L / k_{L,0}$", color="firebrick")
    ax.set_title("(d) Dissolved $\\mathrm{O_2}$ Nucleation & Bubble-Agitated Transport")
    ax.grid(True, alpha=0.3)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right")

    fig.suptitle("Stationary (RPM = 0) Single Caro's Acid Droplet ($35\\ \\mu\\mathrm{L}$) into 96 wt% $\\mathrm{H_2SO_4}$ Puddle", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = os.path.join(MEDIA_DIR, "caro_droplet_on_h2so4_puddle_radicals.png")
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(p3)

    # ==========================================================================
    # FIGURE 4: Violent Exothermic Bubbling — H2O2 Droplet vs CARO Droplet Comparison
    # ==========================================================================
    sim_p_hot = simulate_caro_droplet_puddle(
        droplet_type="H2O2", puddle_volume_mL=1.5, puddle_wt_h2so4=96.0,
        T_puddle_init_K=353.15, droplet_volume_uL=35.0, T_droplet_init_K=298.15,
        droplet_wt_h2o2=30.0, total_time_s=120.0
    )
    sim_p_rt = simulate_caro_droplet_puddle(
        droplet_type="H2O2", puddle_volume_mL=1.5, puddle_wt_h2so4=96.0,
        T_puddle_init_K=298.15, droplet_volume_uL=35.0, T_droplet_init_K=298.15,
        droplet_wt_h2o2=30.0, total_time_s=120.0
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # Panel (a): Exothermic Temperature Spike upon H2O2 Droplet Impact
    ax = axes[0, 0]
    ax.semilogx(np.maximum(sim_p_hot["time_s"], 1e-3), sim_p_hot["T_zone_C"], "r-", lw=2.4,
                label="30% $\\mathrm{H_2O_2}$ Drop onto 80 °C 96% $\\mathrm{H_2SO_4}$")
    ax.semilogx(np.maximum(sim_p_rt["time_s"], 1e-3), sim_p_rt["T_zone_C"], "b--", lw=2.2,
                label="30% $\\mathrm{H_2O_2}$ Drop onto 25 °C 96% $\\mathrm{H_2SO_4}$")
    ax.set_xlabel("Time after Droplet Impact $t$ (s, log scale)  [RPM = 0]")
    ax.set_ylabel("Reaction Plume Temperature $T_{\\mathrm{zone}}$ (°C)")
    ax.set_title("(a) Violent Exothermic Hydration + Decomposition Temperature Spike")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right")

    # Panel (b): In-Situ Caro's Acid Formation vs H2O2 Depletion
    ax = axes[0, 1]
    ax.semilogx(np.maximum(sim_p_rt["time_s"], 1e-3), sim_p_rt["n_H2O2_zone_mol"] * 1e6, "b-", lw=2.2,
                label="$\\mathrm{H_2O_2}$ (25 °C Puddle)")
    ax.semilogx(np.maximum(sim_p_rt["time_s"], 1e-3), sim_p_rt["n_Caro_zone_mol"] * 1e6, "g-", lw=2.3,
                label="Formed Caro's Acid (25 °C Puddle)")
    ax.semilogx(np.maximum(sim_p_hot["time_s"], 1e-3), sim_p_hot["n_Caro_zone_mol"] * 1e6, "r--", lw=2.1,
                label="Formed Caro's Acid (80 °C Puddle — Thermal Loss)")
    ax.set_xlabel("Time after Droplet Impact $t$ (s, log scale)  [RPM = 0]")
    ax.set_ylabel("Molar Amount in Plume ($\\mu\\mathrm{mol}$)")
    ax.set_title("(b) Fast Caro Synthesis vs. Exothermic Peroxide Decomposition")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="center right")

    # Panel (c): Violent O2 Bubble Eruption Rate [uL/s]
    ax = axes[1, 0]
    ax.semilogx(np.maximum(sim_p_hot["time_s"], 1e-3), sim_p_hot["O2_bubble_rate_uL_s"], " crimson"[1:], lw=2.3,
                label="$\\mathrm{O_2}$ Eruption Rate (80 °C Puddle)")
    ax.semilogx(np.maximum(sim_p_rt["time_s"], 1e-3), sim_p_rt["O2_bubble_rate_uL_s"], "navy", ls="--", lw=2.1,
                label="$\\mathrm{O_2}$ Eruption Rate (25 °C Puddle)")
    ax.set_xlabel("Time after Droplet Impact $t$ (s, log scale)  [RPM = 0]")
    ax.set_ylabel("Volumetric $\\mathrm{O_2}$ Bubble Eruption Rate ($\\mu\\mathrm{L/s}$)")
    ax.set_title("(c) Violent $\\mathrm{O_2}$ Micro-Bubble Eruption Transient")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right")

    # Panel (d): Radical Burst Comparison (80 C vs 25 C Puddle)
    ax = axes[1, 1]
    ax.loglog(np.maximum(sim_p_hot["time_s"], 1e-3), np.maximum(sim_p_hot["c_SO4_rad_M"], 1e-16), "r-", lw=2.3,
              label="$\\mathrm{SO_4^{\\bullet -}}$ (80 °C Puddle)")
    ax.loglog(np.maximum(sim_p_hot["time_s"], 1e-3), np.maximum(sim_p_hot["c_OH_rad_M"], 1e-16), "r:", lw=2.0,
              label="$\\mathrm{OH^\\bullet}$ (80 °C Puddle)")
    ax.loglog(np.maximum(sim_p_rt["time_s"], 1e-3), np.maximum(sim_p_rt["c_SO4_rad_M"], 1e-16), "b--", lw=2.1,
              label="$\\mathrm{SO_4^{\\bullet -}}$ (25 °C Puddle)")
    ax.loglog(np.maximum(sim_p_rt["time_s"], 1e-3), np.maximum(sim_p_rt["c_OH_rad_M"], 1e-16), "b-.", lw=1.8,
              label="$\\mathrm{OH^\\bullet}$ (25 °C Puddle)")
    ax.set_xlabel("Time after Droplet Impact $t$ (s, log scale)  [RPM = 0]")
    ax.set_ylabel("Radical Concentration (mol/L)")
    ax.set_title("(d) Prompt Free-Radical Burst During Droplet Bubbling")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="lower left")

    fig.suptitle("Violent Exothermic Bubbling: Single 30 wt% $\\mathrm{H_2O_2}$ Droplet ($35\\ \\mu\\mathrm{L}$) onto Stationary 96 wt% $\\mathrm{H_2SO_4}$ Puddle", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p4 = os.path.join(MEDIA_DIR, "caro_h2o2_droplet_violent_bubbling.png")
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def calculate_h2so4_density_safe(wt, T_K):
    from properties import calculate_h2so4_density
    return calculate_h2so4_density(wt, T_K)


if __name__ == "__main__":
    unittest.main()
