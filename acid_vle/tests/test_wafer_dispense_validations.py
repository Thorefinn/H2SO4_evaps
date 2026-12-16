"""
Comprehensive Rotating-Disk Hydrodynamic, Wetting & Axisymmetric 1D+1D (`1D1D`)
Linking-Scale Validation and Figure Generation Suite.

Validates `solve_wafer_1d_hydrodynamics`, `solve_wafer_1d1d_linking_scale`,
`solve_conjugate_wafer_temperature_1d`, `compute_radial_dispersion_and_damkohler`,
and 0D `linking_scale(..., thermal_mode='conjugate_wafer')` against experimental
datasets from `books/Liquid_dispense_on_wafer/`:

1. Ozar, Cetegen & Faghri, Exp. Fluids 34 (2003) 556-565 (Figs. 9-11: laser-measured
   h(r)/delta_i profiles at Re_i = 238, 555, 1188 across 50-300 RPM, non-monotonic
   supercritical peak h_max, and hydraulic jump washout above ~60-100 RPM).
2. Thomas, Faghri & Hankey, ASME J. Fluids Eng. 113 (1991) 73-80 (Figs. 3, 5-8:
   capacitance-probe stationary circular hydraulic jump radii for Q = 7-15 L/min
   and rotational jump washout across 0-300 RPM).
3. Burns, Ramshaw & Jachuck, Chem. Eng. Sci. 58 (2003) 2245-2253 (Figs. 6-8 & Eq. 29:
   spinning-disk radial velocity profiles, asymptotic Nusselt convergence, and
   empirical spin-up zone radius r_S = 6.4 cm at 94 rad/s, Q = 30 mL/s, nu = 1.3 cSt).
4. Bhagat, Jha, Linden & Wilson, J. Fluid Mech. 851 (2018) R5 (Fig. 4 & Eq. 5.8:
   capillary-dominated thin-film circular hydraulic jump radius r_j vs. flow rate Q).
5. Axisymmetric 1D1D 10 RPM hydrophilic vs. hydrophobic 300 mm silicon wafer analysis
   (full-wafer puddle vs. contact-line tearing/rivulets vs. captive zero-outlet puddle),
   multi-RPM (0-1500 RPM) film thickness & rim outlet Q_out, Taylor-Aris radial
   dispersion & Damköhler numbers, non-fixed conjugate Si wafer heat conduction, and
   all four chemical systems (`H2SO4`, `HF`, `H2O2`, and `CARO`/SPM).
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

from properties import (
    get_surface_tension,
    get_silicon_wafer_properties,
    get_wafer_contact_angle_deg,
)
from heat_transfer import solve_conjugate_wafer_temperature_1d
from mass_transfer import compute_radial_dispersion_and_damkohler
from linking_scale import (
    DEFAULT_N_RADIAL,
    IPATOVA_VM,
    classify_ipatova_fixed_point,
    ipatova_2021_simplified_static_jump,
    linking_scale,
    solve_ipatova_2021_ode,
    solve_wafer_1d_hydrodynamics,
    solve_wafer_1d1d_linking_scale,
)

# Unified radial discretization imported from linking_scale.DEFAULT_N_RADIAL
N_RADIAL = DEFAULT_N_RADIAL


class TestWaferDispenseValidations(unittest.TestCase):
    """Literature benchmarks & physics verification for top-jet rotating-wafer dispense."""

    def test_01_thomas_1991_and_bhagat_2018_hydraulic_jumps(self):
        """
        Validates stationary & capillary circular hydraulic jump radii against
        Thomas, Faghri & Hankey (1991, Fig. 3) and Bhagat et al. (2018, Fig. 4).
        """
        # 1. Thomas et al. (1991) Fig. 3: D = 610 mm, r_i = 50.8 mm, h_i = 0.254 mm, 0 RPM
        thomas_benchmarks = [(7.0, 115.0), (9.0, 135.0), (11.0, 155.0), (13.0, 175.0), (15.0, 198.0)]
        for Q_lpm, rj_exp_mm in thomas_benchmarks:
            res = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=Q_lpm / 60000.0,
                rpm=0.0,
                diameter=0.610,
                inlet_type="collar",
                r_inlet_m=0.0508,
                h_inlet_m=0.000254,
                rho_L=998.0,
                mu_L=1.0e-3,
                sigma_L=0.0728,
                include_capillary_jump=False,
                rim_height_m=0.00265,
            )
            self.assertIsNotNone(res["r_jump_m"])
            rj_mod_mm = res["r_jump_m"] * 1.0e3
            rel_err = abs(rj_mod_mm - rj_exp_mm) / rj_exp_mm
            self.assertLess(rel_err, 0.08, msg=f"Thomas Q={Q_lpm}: {rj_mod_mm:.1f} vs {rj_exp_mm:.1f} mm")

        # 2. Bhagat et al. (2018) Fig. 4: top jet d_noz = 2 mm, 0 RPM, water capillary jump
        bhagat_benchmarks = [(0.6, 17.5), (1.0, 26.0), (1.5, 35.5), (2.0, 43.0)]
        for Q_lpm, rj_exp_mm in bhagat_benchmarks:
            res = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=Q_lpm / 60000.0,
                rpm=0.0,
                diameter=0.300,
                inlet_type="top_jet",
                nozzle_diameter_m=0.002,
                rho_L=998.0,
                mu_L=1.0e-3,
                sigma_L=0.072,
            )
            self.assertIsNotNone(res["r_jump_m"])
            rj_mod_mm = res["r_jump_m"] * 1.0e3
            self.assertLess(abs(rj_mod_mm - rj_exp_mm) / rj_exp_mm, 0.12)

    def test_02_ozar_2003_and_burns_2003_rotating_disk_benchmarks(self):
        """
        Validates non-monotonic supercritical crest + jump washout against Ozar et al. (2003,
        Fig. 10) and spin-up radius + asymptotic Nusselt thickness against Burns et al. (2003).
        """
        # 1. Ozar et al. (2003) Fig. 10: Re_i = 555, r_i = 50.8 mm, delta_i = 0.254 mm, D = 400 mm
        Q_ozar = 555.0 * 2.0 * np.pi * 0.0508 * 1.0e-6
        res_50 = solve_wafer_1d_hydrodynamics(
            Q_in_m3_s=Q_ozar,
            rpm=50.0,
            diameter=0.400,
            inlet_type="collar",
            r_inlet_m=0.0508,
            h_inlet_m=0.000254,
            rho_L=998.0,
            mu_L=9.98e-4,
            sigma_L=0.072,
            rim_height_m=0.00265,
        )
        res_200 = solve_wafer_1d_hydrodynamics(
            Q_in_m3_s=Q_ozar,
            rpm=200.0,
            diameter=0.400,
            inlet_type="collar",
            r_inlet_m=0.0508,
            h_inlet_m=0.000254,
            rho_L=998.0,
            mu_L=9.98e-4,
            sigma_L=0.072,
            rim_height_m=0.00265,
        )
        # 50 RPM exhibits both a non-monotonic supercritical crest (h_max/d_i > 1.5) and a hydraulic jump
        self.assertGreater(float(np.max(res_50["h_sup_m"])) / 0.000254, 1.55)
        self.assertIsNotNone(res_50["r_jump_m"])
        # By 200 RPM, centrifugal acceleration washes out the hydraulic jump completely
        self.assertIsNone(res_200["r_jump_m"])
        self.assertLess(float(np.max(res_200["h_sup_m"])), float(np.max(res_50["h_sup_m"])))

        # 2. Burns, Ramshaw & Jachuck (2003) Fig. 8 & Eq. (29):
        #    Q = 30 mL/s, nu = 1.3e-6 m^2/s, omega = 94 rad/s, d_noz = 5 mm -> r_S = 6.4 cm
        rpm_burns = 94.0 * 60.0 / (2.0 * np.pi)
        res_burns = solve_wafer_1d_hydrodynamics(
            Q_in_m3_s=30.0e-6,
            rpm=rpm_burns,
            diameter=0.320,
            inlet_type="top_jet",
            nozzle_diameter_m=0.005,
            rho_L=1000.0,
            mu_L=1.3e-3,
            sigma_L=0.072,
        )
        r_s_cm = res_burns["r_spinup_burns_m"] * 100.0
        self.assertAlmostEqual(r_s_cm, 6.48, delta=0.25)
        # Beyond spin-up (at disk edge R = 16 cm > r_S), film thickness matches Nusselt within 5%
        rel_nusselt = abs(res_burns["h_m"][-1] - res_burns["h_nusselt_m"][-1]) / res_burns["h_nusselt_m"][-1]
        self.assertLess(rel_nusselt, 0.05)

    def test_03_10rpm_hydrophilic_vs_hydrophobic_and_puddle_regimes(self):
        """
        Tests 10 RPM 300 mm wafer behavior across hydrophilic, dry hydrophobic,
        prewetted hydrophobic, and ultra-low-flow zero-outlet captive puddle regimes.
        """
        Q_nom = 150.0e-6 / 60.0  # 150 mL/min
        philic = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_nom,
            rpm=10.0,
            wt_inlet=70.0,
            T_inlet_K=353.15,
            model="H2SO4",
            surface_state="hydrophilic",
            prewetted=False,
            n_radial=N_RADIAL,
        )
        phobic_dry = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_nom,
            rpm=10.0,
            wt_inlet=70.0,
            T_inlet_K=353.15,
            model="H2SO4",
            surface_state="hydrophobic",
            prewetted=False,
            n_radial=N_RADIAL,
        )
        phobic_prewet = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_nom,
            rpm=10.0,
            wt_inlet=70.0,
            T_inlet_K=353.15,
            model="H2SO4",
            surface_state="hydrophobic",
            prewetted=True,
            n_radial=N_RADIAL,
        )

        self.assertTrue(philic["converged"])
        self.assertTrue(phobic_dry["converged"])
        self.assertTrue(phobic_prewet["converged"])

        # Contact angle contrast
        self.assertLess(philic["contact_angle_deg"], 18.0)
        self.assertGreater(phobic_dry["contact_angle_deg"], 55.0)

        # Hydrophilic wets 100% of wafer in a continuous subcritical puddle; dry hydrophobic tears!
        self.assertAlmostEqual(float(philic["f_wet"][-1]), 1.0, places=4)
        self.assertEqual(phobic_dry["flow_regime"], "hydrophobic_puddle_rivulets")
        self.assertLess(float(phobic_dry["f_wet"][-1]), 0.15)

        # Prewetted hydrophobic rim meniscus sustains > 2x larger standing puddle holdup than hydrophilic!
        self.assertGreater(phobic_prewet["holdup_volume_mL"], 2.0 * philic["holdup_volume_mL"])

        # Ultra-low micro-dispense hot water/HF case -> complete evaporative dryout (Q_out == 0, captive puddle!)
        captive = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=0.35e-6 / 60.0,  # 0.35 mL/min
            rpm=10.0,
            wt_inlet=30.0,
            T_inlet_K=348.15,
            model="H2O2",
            surface_state="hydrophilic",
            q_ext_bot_W_m2=800.0,
            n_radial=N_RADIAL,
        )
        self.assertEqual(captive["Q_out_m3_s"], 0.0)
        self.assertGreater(captive["evaporated_mass_fraction"], 0.90)

    def test_04_conjugate_wafer_energy_balance_and_all_four_acids(self):
        """
        Verifies non-fixed conjugate wafer thermal conservation (both 1D and 0D) and
        full 1D1D convergence across H2SO4, HF, H2O2, and reactive CARO (SPM).
        """
        # 1. Exact global steady-state wafer energy conservation in 1D tridiagonal solver:
        #    Q_top_net_W == Q_bot_loss_W + Q_rim_loss_W -> within < 2% (rim loss is small)
        r_test = np.linspace(0.002, 0.150, N_RADIAL)
        T_L_test = 360.0 - 15.0 * (r_test / 0.150) ** 2
        h_Lw_test = np.full_like(r_test, 2500.0)
        conj = solve_conjugate_wafer_temperature_1d(
            r_test,
            T_L_test,
            h_Lw_test,
            T_air_top_K=298.15,
            rpm=100.0,
            diameter=0.300,
            T_amb_bot_K=298.15,
            backside_mode="free_spinning_air",
        )
        # Wafer temperature floats strictly between ambient (298.15 K) and max T_L (360 K)
        self.assertTrue(np.all(conj["T_wafer_K"] > 298.15))
        self.assertTrue(np.all(conj["T_wafer_K"] < 360.0))

        # 2. 0D `linking_scale(..., thermal_mode='conjugate_wafer')` evolves T_wafer freely
        _, _, t_fin, wt_plot, diag = linking_scale(
            mass_percentage_H2SO4=49.0,
            T_system=298.15,
            P_system=101325.0,
            diameter=0.300,
            mass_frac_required=40.0,
            dt=2.0,
            rpm=100.0,
            model="HF",
            thickness=0.0003,
            thermal_mode="conjugate_wafer",
            return_diagnostics=True,
            max_time=40.0,
        )
        self.assertGreater(len(diag["wafer_temp_K"]), 2)
        # Evaporative cooling of volatile 49% HF cools the non-fixed silicon wafer below 298.15 K!
        self.assertLess(float(diag["wafer_temp_K"][-1]), 298.0)

        # 3. Multi-acid 1D1D linking-scale runs across H2SO4, HF, H2O2, and CARO + Taylor-Aris Da checks
        cases = [
            ("H2SO4", 80.0, 363.15),
            ("HF", 49.0, 298.15),
            ("H2O2", 30.0, 338.15),
            ("CARO", 96.0, 298.15),
        ]
        for mdl, wt0, Tin in cases:
            out = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=200.0e-6 / 60.0,
                rpm=10.0,
                wt_inlet=wt0,
                T_inlet_K=Tin,
                model=mdl,
                surface_state="hydrophilic",
                n_radial=N_RADIAL,
            )
            self.assertTrue(out["converged"], msg=f"1D1D failed to converge for {mdl}")
            self.assertTrue(np.all(out["D_r_eff_m2_s"] >= out["D_L_m2_s"]))
            self.assertTrue(np.all(out["Pe_r"] >= 0.0))
            self.assertTrue(np.all(out["Da_I_evap"] >= 0.0))
            if mdl == "CARO":
                # Exothermic SPM dilution + Caro synthesis heats the non-fixed silicon wafer > 110 C
                # and generates > 1.0 M H2SO5!
                self.assertGreater(float(np.max(out["T_wafer_C"])), 110.0)
                self.assertGreater(float(np.max(out["c_Caro_M"])), 1.0)

    def test_05_generate_all_rotating_wafer_validation_and_1d1d_plots(self):
        """
        Generates the 4 comprehensive publication-grade validation and 1D1D multi-acid
        figures in `acid_vle/media/`.
        """
        plt.rcParams.update({
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "figure.dpi": 180,
        })

        # =====================================================================
        # FIGURE 1: Experimental Rotating & Stationary Disk Validations
        # =====================================================================
        fig1, axes1 = plt.subplots(2, 2, figsize=(13.5, 10.0))

        # (a) Ozar, Cetegen & Faghri (2003) Fig. 10 (Re_i = 555, r_i = 50.8 mm, d_i = 0.254 mm)
        ax = axes1[0, 0]
        Q_oz = 555.0 * 2.0 * np.pi * 0.0508 * 1.0e-6
        ozar_exp = {
            50: (np.array([1.15, 1.50, 2.00, 2.50, 3.05, 3.45]), np.array([1.10, 1.32, 1.58, 1.73, 1.79, 1.72])),
            100: (np.array([1.15, 1.50, 2.00, 2.50, 2.90, 3.45]), np.array([1.08, 1.25, 1.41, 1.46, 1.40, 1.25])),
            200: (np.array([1.15, 1.50, 1.95, 2.40, 3.00, 3.50]), np.array([1.04, 1.12, 1.15, 1.09, 0.96, 0.84])),
            300: (np.array([1.15, 1.50, 2.00, 2.50, 3.00, 3.50]), np.array([1.01, 1.03, 0.96, 0.86, 0.75, 0.66])),
        }
        colors_oz = {50: "#1f77b4", 100: "#ff7f0e", 200: "#2ca02c", 300: "#d62728"}
        for rpm_v in [50, 100, 200, 300]:
            res_o = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=Q_oz,
                rpm=rpm_v,
                diameter=0.400,
                inlet_type="collar",
                r_inlet_m=0.0508,
                h_inlet_m=0.000254,
                rho_L=998.0,
                mu_L=9.98e-4,
                sigma_L=0.072,
                rim_height_m=0.00265,
                n_radial=N_RADIAL,
            )
            ax.plot(
                res_o["r_m"] / 0.0508,
                res_o["h_sup_m"] / 0.000254,
                color=colors_oz[rpm_v],
                lw=2.0,
                label=f"Model {rpm_v} RPM" + (" (jump @ r/r_i=2.45)" if res_o["r_jump_m"] else " (washed out)"),
            )
            rx_e, hy_e = ozar_exp[rpm_v]
            ax.scatter(rx_e, hy_e, color=colors_oz[rpm_v], marker="o", s=28, zorder=5, label=f"Ozar (2003) {rpm_v} RPM")
        ax.set_xlim(1.0, 3.85)
        ax.set_ylim(0.5, 2.35)
        ax.set_xlabel("Dimensionless Radius $r / r_i$ ($r_i = 50.8$ mm)")
        ax.set_ylabel("Supercritical Thickness $h(r) / \\delta_i$")
        ax.set_title("(a) Ozar, Cetegen & Faghri (2003) Fig. 10 ($Re_i = 555$)")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=7.2)

        # (b) Thomas, Faghri & Hankey (1991) Fig. 3: Jump Radius vs Flow Rate & Rotational Washout
        ax = axes1[0, 1]
        Q_grid_lpm = np.linspace(6.0, 16.0, 25)
        rj_mod_0 = []
        rj_mod_15 = []
        for qv in Q_grid_lpm:
            r0 = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=qv / 60000.0, rpm=0.0, diameter=0.610, inlet_type="collar",
                r_inlet_m=0.0508, h_inlet_m=0.000254, rho_L=998.0, mu_L=1.0e-3,
                sigma_L=0.0728, include_capillary_jump=False, rim_height_m=0.00265,
            )["r_jump_m"]
            r15 = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=qv / 60000.0, rpm=15.0, diameter=0.610, inlet_type="collar",
                r_inlet_m=0.0508, h_inlet_m=0.000254, rho_L=998.0, mu_L=1.0e-3,
                sigma_L=0.0728, include_capillary_jump=False, rim_height_m=0.00265,
            )["r_jump_m"]
            rj_mod_0.append(r0 * 1e3 if r0 else np.nan)
            rj_mod_15.append(r15 * 1e3 if r15 else np.nan)
        Q_th_exp = np.array([7.0, 9.0, 11.0, 13.0, 15.0])
        rj_th_exp = np.array([115.0, 135.0, 155.0, 175.0, 198.0])
        ax.plot(Q_grid_lpm, rj_mod_0, "#1f77b4", lw=2.2, label="1D Shock Model (0 RPM)")
        ax.plot(Q_grid_lpm, rj_mod_15, "#2ca02c", lw=2.0, ls="--", label="1D Shock Model (15 RPM, outward shift)")
        ax.scatter(Q_th_exp, rj_th_exp, color="#d62728", s=45, zorder=5, label="Thomas et al. (1991) Fig. 3 Exp. (0 RPM)")
        ax.annotate("Complete jump washout\nfor $\\Omega \\geq 35$ RPM", xy=(6.5, 195), fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#c0a040"))
        ax.set_xlabel("Volumetric Dispense Rate $Q$ [L/min]")
        ax.set_ylabel("Hydraulic Jump Radius $r_j$ [mm]")
        ax.set_title("(b) Thomas, Faghri & Hankey (1991) Hydraulic Jump & Washout")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

        # (c) Burns, Ramshaw & Jachuck (2003) Fig. 8: Radial Velocity & Spin-Up Radius r_S
        ax = axes1[1, 0]
        burns_exp_94 = (np.array([2.5, 4.0, 6.0, 8.0, 10.0, 12.0, 14.5]), np.array([86.0, 95.0, 98.5, 96.0, 91.0, 85.0, 79.0]))
        burns_exp_52 = (np.array([2.5, 4.0, 6.0, 8.0, 10.0, 12.0, 14.5]), np.array([72.0, 67.0, 63.5, 61.0, 58.0, 54.5, 51.0]))
        for om_val, col_b, exp_pair in [(94.0, "#d62728", burns_exp_94), (73.0, "#ff7f0e", None), (52.0, "#1f77b4", burns_exp_52), (31.0, "#2ca02c", None)]:
            rpm_b = om_val * 60.0 / (2.0 * np.pi)
            rb = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=30.0e-6, rpm=rpm_b, diameter=0.320, inlet_type="top_jet",
                nozzle_diameter_m=0.005, rho_L=1000.0, mu_L=1.3e-3, sigma_L=0.072, n_radial=N_RADIAL,
            )
            mask_b = rb["r_m"] >= 0.015
            ax.plot(rb["r_m"][mask_b] * 100.0, rb["u_r_m_s"][mask_b] * 100.0, color=col_b, lw=2.0,
                    label=f"Model $\\omega={om_val:.0f}$ rad/s ($r_S={rb['r_spinup_burns_m']*100:.1f}$ cm)")
            if exp_pair is not None:
                ax.scatter(exp_pair[0], exp_pair[1], color=col_b, marker="s", s=28, zorder=5,
                           label=f"Burns (2003) Fig. 8 ($\\omega={om_val:.0f}$ rad/s)")
        ax.axvline(6.48, color="#d62728", ls=":", lw=1.4, label="Burns Eq. (29) $r_S = 6.4$ cm ($94$ rad/s)")
        ax.set_xlabel("Radial Position $r$ [cm]")
        ax.set_ylabel("Mean Radial Film Velocity $\\bar{u}_r$ [cm/s]")
        ax.set_title("(c) Burns, Ramshaw & Jachuck (2003) Fig. 8 ($Q=30$ mL/s, $1.3$ cSt)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3)

        # (d) Bhagat, Jha, Linden & Wilson (2018) Fig. 4: Surface-Tension Capillary Hydraulic Jump
        ax = axes1[1, 1]
        Q_bh_lpm = np.linspace(0.35, 2.30, 28)
        rj_water = []
        rj_hf49 = []
        for qv in Q_bh_lpm:
            rw = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=qv / 60000.0, rpm=0.0, diameter=0.300, inlet_type="top_jet",
                nozzle_diameter_m=0.002, rho_L=998.0, mu_L=1.0e-3, sigma_L=0.072,
            )["r_jump_m"]
            rhf = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=qv / 60000.0, rpm=0.0, diameter=0.300, inlet_type="top_jet",
                nozzle_diameter_m=0.002, rho_L=1150.0, mu_L=8.5e-4, sigma_L=get_surface_tension(298.15, 49.0, "HF"),
            )["r_jump_m"]
            rj_water.append(rw * 1e3 if rw else np.nan)
            rj_hf49.append(rhf * 1e3 if rhf else np.nan)
        Q_bh_exp = np.array([0.6, 1.0, 1.5, 2.0])
        rj_bh_exp = np.array([17.5, 26.0, 35.5, 43.0])
        ax.plot(Q_bh_lpm, rj_water, "#1f77b4", lw=2.2, label="Model DI Water ($\\sigma = 72.0$ mN/m)")
        ax.plot(Q_bh_lpm, rj_hf49, "#9467bd", lw=2.0, ls="--", label="Model 49 wt% HF ($\\sigma = 32.1$ mN/m, larger $r_j$)")
        ax.scatter(Q_bh_exp, rj_bh_exp, color="#d62728", s=45, zorder=5, label="Bhagat et al. (2018) Fig. 4 Water Data")
        ax.set_xlabel("Top-Jet Flow Rate $Q$ [L/min] ($d_{\\mathrm{noz}} = 2$ mm, 0 RPM)")
        ax.set_ylabel("Capillary Hydraulic Jump Radius $r_j$ [mm]")
        ax.set_title("(d) Bhagat et al. (2018) Capillary Jump ($We = 1$) & Acid $\\sigma$ Shift")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

        fig1.suptitle("Rotating & Stationary Disk Hydrodynamic Validations Against Literature Benchmarks", fontsize=12.5, fontweight="bold")
        fig1.tight_layout(rect=[0, 0, 1, 0.965])
        fig1_path = os.path.join(MEDIA_DIR, "wafer_rotating_disk_validations.png")
        fig1.savefig(fig1_path, dpi=200)
        plt.close(fig1)

        # =====================================================================
        # FIGURE 2: 10 RPM Hydrophilic vs. Hydrophobic Puddle & Thermodynamics
        # =====================================================================
        Q_10 = 150.0e-6 / 60.0  # 150 mL/min
        s_phil = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_10, rpm=10.0, wt_inlet=75.0, T_inlet_K=353.15,
            model="H2SO4", surface_state="hydrophilic", prewetted=False, n_radial=N_RADIAL,
        )
        s_phob_dry = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_10, rpm=10.0, wt_inlet=75.0, T_inlet_K=353.15,
            model="H2SO4", surface_state="hydrophobic", prewetted=False, n_radial=N_RADIAL,
        )
        s_phob_pre = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_10, rpm=10.0, wt_inlet=75.0, T_inlet_K=353.15,
            model="H2SO4", surface_state="hydrophobic", prewetted=True, n_radial=N_RADIAL,
        )

        fig2, axes2 = plt.subplots(2, 3, figsize=(16.0, 9.8))

        # (a) Steady-state film thickness h(r) [mm] at 10 RPM
        ax = axes2[0, 0]
        ax.plot(s_phil["r_mm"], s_phil["h_mm"], "#1f77b4", lw=2.3,
                label=f"Hydrophilic $\\mathrm{{SiO_2}}$ ($\\theta_e={s_phil['contact_angle_deg']:.1f}^\\circ$, full puddle)")
        ax.plot(s_phob_pre["r_mm"], s_phob_pre["h_mm"], "#2ca02c", lw=2.3,
                label=f"Hydrophobic Pre-Wetted ($\\theta_e={s_phob_pre['contact_angle_deg']:.1f}^\\circ$, deep dam)")
        ax.plot(s_phob_dry["r_mm"], s_phob_dry["h_mm"], "#d62728", lw=2.2, ls="--",
                label=f"Hydrophobic Dry-Start (rivulet ridge $h_{{\\mathrm{{riv}}}}$)")
        ax.plot(s_phob_dry["r_mm"], s_phob_dry["h_mm"] * s_phob_dry["f_wet"], "#d62728", lw=1.6, ls=":",
                label="Hydrophobic Dry-Start Area-Mean $\\langle h \\rangle = f_{\\mathrm{wet}} h$")
        ax.set_xlabel("Wafer Radius $r$ [mm] (300 mm Wafer, 10 RPM)")
        ax.set_ylabel("Steady-State Film / Puddle Thickness $h(r)$ [mm]")
        ax.set_title("(a) 10 RPM Steady-State Film / Puddle Thickness $h(r)$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3)

        # (b) Wetted fraction f_wet(r) across flow rates on dry hydrophobic vs hydrophilic @ 10 RPM
        ax = axes2[0, 1]
        ax.plot(s_phil["r_mm"], s_phil["f_wet"] * 100.0, "#1f77b4", lw=2.4, label="Hydrophilic (150 mL/min): 100% Stable Puddle")
        ax.plot(s_phob_pre["r_mm"], s_phob_pre["f_wet"] * 100.0, "#2ca02c", lw=1.8, ls="-.", label="Hydrophobic Pre-Wetted: 100% Pinned Puddle")
        for q_mlm, col_q in [(50.0, "#8c564b"), (150.0, "#d62728"), (500.0, "#ff7f0e"), (1200.0, "#9467bd")]:
            sq = solve_wafer_1d_hydrodynamics(
                Q_in_m3_s=(q_mlm * 1e-6) / 60.0, rpm=10.0, diameter=0.300,
                rho_L=1620.0, mu_L=4.5e-3, sigma_L=0.062, surface_state="hydrophobic",
                prewetted=False, model="H2SO4", wt_percent=75.0, T_L_K=353.15, n_radial=N_RADIAL,
            )
            rt_mm = sq["r_tear_m"] * 1e3 if sq["r_tear_m"] else 150.0
            ax.plot(sq["r_m"] * 1e3, sq["f_wet"] * 100.0, color=col_q, lw=1.9,
                    label=f"Hydrophobic Dry ($Q={q_mlm:.0f}$ mL/min, $r_{{\\mathrm{{puddle}}}}={rt_mm:.0f}$ mm)")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Wetted Circumferential Coverage $f_{\\mathrm{wet}}(r)$ [%]")
        ax.set_title("(b) 10 RPM Central Puddle Radius & Dewetting / Rivulet Map")
        ax.set_ylim(-3, 106)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, loc="center right")

        # (c) Steady-state rim outlet Q_out vs Q_in at 10 RPM (including zero-outlet captive puddle regime!)
        ax = axes2[0, 2]
        Q_in_sweep_mlm = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 150.0])
        Q_out_phil_hot = []
        Q_out_phob_dry_hot = []
        for qm in Q_in_sweep_mlm:
            o1 = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=(qm * 1e-6) / 60.0, rpm=10.0, wt_inlet=30.0, T_inlet_K=343.15,
                model="H2O2", surface_state="hydrophilic", q_ext_bot_W_m2=400.0, n_radial=N_RADIAL,
            )
            o2 = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=(qm * 1e-6) / 60.0, rpm=10.0, wt_inlet=30.0, T_inlet_K=343.15,
                model="H2O2", surface_state="hydrophobic", prewetted=False, q_ext_bot_W_m2=400.0, n_radial=N_RADIAL,
            )
            Q_out_phil_hot.append(o1["Q_out_mL_min"])
            Q_out_phob_dry_hot.append(o2["Q_out_mL_min"])
        ax.plot(Q_in_sweep_mlm, Q_in_sweep_mlm, "k:", lw=1.3, label="Zero-Evaporation Line ($Q_{\\mathrm{out}} = Q_{\\mathrm{in}}$)")
        ax.plot(Q_in_sweep_mlm, Q_out_phil_hot, "#1f77b4", marker="o", lw=2.1, label="Hydrophilic ($Q_{\\mathrm{out}}=0$ captive dryout $< 2$ mL/min)")
        ax.plot(Q_in_sweep_mlm, Q_out_phob_dry_hot, "#d62728", marker="s", lw=2.0, ls="--", label="Hydrophobic Dry (less evap due to $f_{\\mathrm{wet}}<1$)")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_ylim(0.0, 220.0)
        ax.set_xlabel("Inlet Top-Jet Dispense Rate $Q_{\\mathrm{in}}$ [mL/min]")
        ax.set_ylabel("Steady-State Wafer Rim Outlet $Q_{\\mathrm{out}}(R)$ [mL/min]")
        ax.set_title("(c) Steady-State Rim Outlet $Q_{\\mathrm{out}}$ & Zero-Outlet Puddle Threshold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2, loc="upper left")

        # (d) Coupled Liquid T_L(r) & Non-Fixed Conjugate Silicon Wafer T_w(r)
        ax = axes2[1, 0]
        ax.plot(s_phil["r_mm"], s_phil["T_L_C"], "#1f77b4", lw=2.2, label="Hydrophilic $T_L(r)$")
        ax.plot(s_phil["r_mm"], s_phil["T_wafer_C"], "#1f77b4", lw=1.8, ls=":", label="Hydrophilic Conjugate $T_{\\mathrm{Si}}(r)$")
        ax.plot(s_phob_pre["r_mm"], s_phob_pre["T_L_C"], "#2ca02c", lw=2.1, label="Hydrophobic Pre-Wet $T_L(r)$")
        ax.plot(s_phob_dry["r_mm"], s_phob_dry["T_L_C"], "#d62728", lw=2.0, ls="--", label="Hydrophobic Dry $T_L(r)$ (in rivulets)")
        ax.plot(s_phob_dry["r_mm"], s_phob_dry["T_wafer_C"], "#8c1d40", lw=2.2, ls="-.", label="Hydrophobic Dry Conjugate $T_{\\mathrm{Si}}(r)$ (radial Si cooling!)")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Temperature [°C] (No Fixed Wafer Boundary)")
        ax.set_title("(d) Coupled Film $T_L(r)$ & Non-Fixed Conjugate Si Wafer $T_w(r)$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.1)

        # (e) Local & Wetted-Area-Weighted Evaporation Flux [g/(m^2*s)]
        ax = axes2[1, 1]
        ax.plot(s_phil["r_mm"], s_phil["evap_mass_flux_kg_m2_s"] * s_phil["f_wet"] * 1e3, "#1f77b4", lw=2.2,
                label=f"Hydrophilic ($\\dot{{m}}_{{\\mathrm{{evap}}}}$ = {s_phil['m_dot_evap_total_kg_s']*6e4:.2f} g/min)")
        ax.plot(s_phob_pre["r_mm"], s_phob_pre["evap_mass_flux_kg_m2_s"] * s_phob_pre["f_wet"] * 1e3, "#2ca02c", lw=2.1,
                label=f"Hydrophobic Pre-Wet ($\\dot{{m}}_{{\\mathrm{{evap}}}}$ = {s_phob_pre['m_dot_evap_total_kg_s']*6e4:.2f} g/min)")
        ax.plot(s_phob_dry["r_mm"], s_phob_dry["evap_mass_flux_kg_m2_s"] * s_phob_dry["f_wet"] * 1e3, "#d62728", lw=2.1, ls="--",
                label=f"Hydrophobic Dry ($\\dot{{m}}_{{\\mathrm{{evap}}}}$ = {s_phob_dry['m_dot_evap_total_kg_s']*6e4:.2f} g/min)")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Effective Evaporation Rate $f_{\\mathrm{wet}} \\dot{m}_{\\mathrm{evap}}''$ [g/(m²·s)]")
        ax.set_title("(e) Radial Evaporation Flux Profile (75 wt% $\\mathrm{H_2SO_4}$ @ 80 °C, 10 RPM)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

        # (f) Holdup Volume, Mean Residence Time & Acid Concentration Shift Summary
        ax = axes2[1, 2]
        labels_bar = ["Hydrophilic\n($\\theta_e=10.9^\\circ$)", "Hydrophobic\nDry-Start", "Hydrophobic\nPre-Wetted"]
        holdups = [s_phil["holdup_volume_mL"], s_phob_dry["holdup_volume_mL"], s_phob_pre["holdup_volume_mL"]]
        taus = [s_phil["residence_time_s"], s_phob_dry["residence_time_s"], s_phob_pre["residence_time_s"]]
        x_pos = np.arange(3)
        bars1 = ax.bar(x_pos - 0.18, holdups, width=0.34, color=["#1f77b4", "#d62728", "#2ca02c"], alpha=0.88, label="Liquid Holdup $V_{\\mathrm{hold}}$ [mL]")
        ax_t = ax.twinx()
        bars2 = ax_t.bar(x_pos + 0.18, taus, width=0.34, color=["#6baed6", "#fc9272", "#74c476"], edgecolor="k", lw=0.7, label="Mean Residence Time $\\tau_{\\mathrm{res}}$ [s]")
        for b in bars1:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f} mL", ha="center", fontsize=8.0, fontweight="bold")
        for b in bars2:
            ax_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f} s", ha="center", fontsize=8.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels_bar)
        ax.set_ylabel("Wafer Liquid Holdup Volume [mL]")
        ax_t.set_ylabel("Mean Residence Time $\\tau_{\\mathrm{res}}$ [s]")
        ax.set_ylim(0, max(holdups) * 1.22)
        ax_t.set_ylim(0, max(taus) * 1.22)
        ax.set_title("(f) 10 RPM Puddle Holdup Volume & Residence Time Contrast")
        ax.grid(True, axis="y", alpha=0.25)

        fig2.suptitle("10 RPM 300 mm Silicon Wafer: Hydrophilic vs. Hydrophobic Puddle Stability, Rim Outlet & Conjugate Thermodynamics", fontsize=12.2, fontweight="bold")
        fig2.tight_layout(rect=[0, 0, 1, 0.962])
        fig2_path = os.path.join(MEDIA_DIR, "wafer_10rpm_hydrophilic_vs_hydrophobic.png")
        fig2.savefig(fig2_path, dpi=200)
        plt.close(fig2)

        # =====================================================================
        # FIGURE 3: Multi-RPM Sweep, Steady Outlet, Taylor-Aris Dispersion & Da
        # =====================================================================
        rpm_list = [0.0, 10.0, 30.0, 60.0, 150.0, 500.0, 1000.0, 1500.0]
        Q_rpm_test = 200.0e-6 / 60.0  # 200 mL/min, 49 wt% HF at 25 C (volatile acid + water!)
        rpm_results_phil = {}
        rpm_results_phob = {}
        for rv in rpm_list:
            rpm_results_phil[rv] = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=Q_rpm_test, rpm=rv, wt_inlet=49.0, T_inlet_K=298.15,
                model="HF", surface_state="hydrophilic", n_radial=N_RADIAL,
            )
            rpm_results_phob[rv] = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=Q_rpm_test, rpm=rv, wt_inlet=49.0, T_inlet_K=298.15,
                model="HF", surface_state="hydrophobic", prewetted=True, n_radial=N_RADIAL,
            )

        fig3, axes3 = plt.subplots(2, 3, figsize=(16.0, 9.8))
        cmap_rpm = plt.cm.viridis(np.linspace(0.05, 0.95, len(rpm_list)))

        # (a) Steady-state film thickness h(r) [um] across 0-1500 RPM
        ax = axes3[0, 0]
        for idx_r, rv in enumerate(rpm_list):
            o = rpm_results_phil[rv]
            m_r = o["r_mm"] >= 3.5
            ax.plot(o["r_mm"][m_r], o["h_um"][m_r], color=cmap_rpm[idx_r], lw=2.0, label=f"{rv:.0f} RPM")
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Steady-State Film Thickness $h(r)$ [$\\mu$m]")
        ax.set_title("(a) Steady-State Film Thickness $h(r)$ Across 0–1500 RPM")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(ncol=2, fontsize=7.5)

        # (b) Steady-State Rim Outlet Q_out & Evaporated Mass Rate vs RPM
        ax = axes3[0, 1]
        q_out_phil = [rpm_results_phil[rv]["Q_out_mL_min"] for rv in rpm_list]
        q_out_phob = [rpm_results_phob[rv]["Q_out_mL_min"] for rv in rpm_list]
        evap_g_min = [rpm_results_phil[rv]["m_dot_evap_total_kg_s"] * 6.0e4 for rv in rpm_list]
        ax.plot(rpm_list, q_out_phil, "#1f77b4", marker="o", lw=2.2, label="Hydrophilic $Q_{\\mathrm{out}}(R)$ [mL/min]")
        ax.plot(rpm_list, q_out_phob, "#2ca02c", marker="s", lw=1.9, ls="--", label="Hydrophobic Pre-Wet $Q_{\\mathrm{out}}(R)$ [mL/min]")
        ax2b = ax.twinx()
        ax2b.plot(rpm_list, evap_g_min, "#d62728", marker="^", lw=2.0, ls="-.", label="Total Evaporation Rate $\\dot{m}_{\\mathrm{evap}}$ [g/min]")
        ax.set_xlabel("Wafer Rotation Speed [RPM] ($Q_{\\mathrm{in}} = 200$ mL/min, 49 wt% HF)")
        ax.set_ylabel("Steady-State Rim Liquid Outlet $Q_{\\mathrm{out}}$ [mL/min]", color="#1f77b4")
        ax2b.set_ylabel("Total Wafer Evaporation Rate [g/min]", color="#d62728")
        ax.set_title("(b) Steady-State Rim Outlet $Q_{\\mathrm{out}}$ & Levich Evaporation vs. RPM")
        ax.grid(True, alpha=0.3)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.3, loc="center right")

        # (c) Taylor-Aris Radial Dispersion D_r,eff(r) vs Molecular D_L(r)
        ax = axes3[0, 2]
        for rv, col_d in [(10.0, "#1f77b4"), (60.0, "#2ca02c"), (500.0, "#ff7f0e"), (1500.0, "#d62728")]:
            o = rpm_results_phil[rv]
            ax.plot(o["r_mm"], o["D_r_eff_m2_s"], color=col_d, lw=2.1, label=f"$D_{{r,\\mathrm{{eff}}}}$ ({rv:.0f} RPM)")
        ax.plot(rpm_results_phil[10.0]["r_mm"], rpm_results_phil[10.0]["D_L_m2_s"], "k:", lw=1.8, label="Molecular Diffusivity $D_L$")
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Radial Dispersion Coefficient $D_{r,\\mathrm{eff}}$ [m²/s]")
        ax.set_title("(c) Taylor–Aris Radial Dispersion $D_L + \\frac{2}{105}\\frac{\\bar{u}_r^2 h^2}{D_L}$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5)

        # (d) Radial Péclet Pe_r(r) and Transverse Film Péclet Pe_z(r)
        ax = axes3[1, 0]
        for rv, col_d in [(10.0, "#1f77b4"), (60.0, "#2ca02c"), (500.0, "#ff7f0e"), (1500.0, "#d62728")]:
            o = rpm_results_phil[rv]
            ax.plot(o["r_mm"], o["Pe_r"], color=col_d, lw=2.1, label=f"Radial $Pe_r = \\bar{{u}}_r r / D_{{r,\\mathrm{{eff}}}}$ ({rv:.0f} RPM)")
            ax.plot(o["r_mm"], o["Pe_z_transverse"], color=col_d, lw=1.4, ls="--")
        ax.axhline(1.0, color="k", ls=":", lw=1.1)
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Dimensionless Péclet Number (Solid: $Pe_r$, Dashed: $Pe_z$)")
        ax.set_title("(d) Radial Dispersion $Pe_r$ & Vertical Mixing $Pe_z$ Across RPM")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.2)

        # (e) Advective (Da_I) & Radial-Dispersion (Da_II,disp) Damköhler Numbers
        ax = axes3[1, 1]
        for rv, col_d in [(10.0, "#1f77b4"), (60.0, "#2ca02c"), (500.0, "#ff7f0e"), (1500.0, "#d62728")]:
            o = rpm_results_phil[rv]
            ax.plot(o["r_mm"], o["Da_II_disp_evap"], color=col_d, lw=2.1, label=f"$Da_{{II,\\mathrm{{disp}}}}$ ({rv:.0f} RPM)")
            ax.plot(o["r_mm"], o["Da_I_evap"], color=col_d, lw=1.5, ls="--", label=f"$Da_{{I,\\mathrm{{adv}}}}$ ({rv:.0f} RPM)")
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Evaporative Damköhler Numbers $Da_I$ (dashed), $Da_{II,\\mathrm{disp}}$ (solid)")
        ax.set_title("(e) Advective & Radial-Dispersion Damköhler Profiles")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(ncol=2, fontsize=6.9)

        # (f) Non-Fixed Conjugate Wafer Backside Boundary Modes & Transient Thermal Evolution
        ax = axes3[1, 2]
        for bmode, col_m, lbl_m in [
            ("free_spinning_air", "#1f77b4", "Open Spin Air Backside"),
            ("n2_cushion_chuck", "#d62728", "Bernoulli $\\mathrm{N_2}$ Gap Chuck (1 mm)"),
            ("insulated", "#2ca02c", "Insulated / Radiative Backside"),
        ]:
            ob = solve_wafer_1d1d_linking_scale(
                Q_in_m3_s=150.0e-6 / 60.0, rpm=300.0, wt_inlet=85.0, T_inlet_K=393.15,
                model="H2SO4", wafer_backside_mode=bmode, n_radial=N_RADIAL,
            )
            ax.plot(ob["r_mm"], ob["T_wafer_C"], color=col_m, lw=2.2, label=f"$T_{{\\mathrm{{Si}}}}(r)$: {lbl_m}")
            ax.plot(ob["r_mm"], ob["T_L_C"], color=col_m, lw=1.3, ls=":")
        ax.set_xlabel("Wafer Radius $r$ [mm] (Hot 85 wt% $\\mathrm{H_2SO_4}$ @ 120 °C, 300 RPM)")
        ax.set_ylabel("Temperature [°C] (Solid: $T_{\\mathrm{Si}}(r)$, Dotted: $T_L(r)$)")
        ax.set_title("(f) Effect of Non-Fixed Wafer Backside Coupling on $T_{\\mathrm{Si}}(r)$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3)

        fig3.suptitle("Spin-Speed Scaling (0–1500 RPM): Film Thickness, Rim Outlet, Taylor–Aris Dispersion, Damköhler & Conjugate Si Thermal Response", fontsize=12.0, fontweight="bold")
        fig3.tight_layout(rect=[0, 0, 1, 0.962])
        fig3_path = os.path.join(MEDIA_DIR, "wafer_rpm_sweep_outlet_damkohler.png")
        fig3.savefig(fig3_path, dpi=200)
        plt.close(fig3)

        # =====================================================================
        # FIGURE 4: Unified 1D1D Multi-Acid & Reactive CARO (SPM) Comparison
        # =====================================================================
        Q_chem = 200.0e-6 / 60.0  # 200 mL/min
        c_h2so4 = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_chem, rpm=10.0, wt_inlet=85.0, T_inlet_K=363.15, model="H2SO4", n_radial=N_RADIAL
        )
        c_hf = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_chem, rpm=10.0, wt_inlet=49.0, T_inlet_K=298.15, model="HF", n_radial=N_RADIAL
        )
        c_h2o2 = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_chem, rpm=10.0, wt_inlet=30.0, T_inlet_K=343.15, model="H2O2", n_radial=N_RADIAL
        )
        c_caro_10 = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_chem, rpm=10.0, wt_inlet=96.0, T_inlet_K=298.15, model="CARO", spm_vol_ratio=(4.0, 1.0), n_radial=N_RADIAL
        )
        c_caro_300 = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=Q_chem, rpm=300.0, wt_inlet=96.0, T_inlet_K=298.15, model="CARO", spm_vol_ratio=(4.0, 1.0), n_radial=N_RADIAL
        )

        fig4, axes4 = plt.subplots(2, 3, figsize=(16.0, 9.8))

        # (a) Steady-state film thickness h(r) across all 4 chemistries at 10 RPM (+ CARO @ 300 RPM)
        ax = axes4[0, 0]
        m_c = c_h2so4["r_mm"] >= 4.0
        ax.plot(c_h2so4["r_mm"][m_c], c_h2so4["h_mm"][m_c], "#1f77b4", lw=2.2, label="85 wt% $\\mathrm{H_2SO_4}$ (90 °C, 10 RPM)")
        ax.plot(c_hf["r_mm"][m_c], c_hf["h_mm"][m_c], "#9467bd", lw=2.2, label="49 wt% HF (25 °C, low $\\sigma$, 10 RPM)")
        ax.plot(c_h2o2["r_mm"][m_c], c_h2o2["h_mm"][m_c], "#2ca02c", lw=2.2, label="30 wt% $\\mathrm{H_2O_2}$ (70 °C, 10 RPM)")
        ax.plot(c_caro_10["r_mm"][m_c], c_caro_10["h_mm"][m_c], "#d62728", lw=2.3, label="4:1 SPM / Caro's Acid (10 RPM)")
        ax.plot(c_caro_300["r_mm"][m_c], c_caro_300["h_mm"][m_c] * 10.0, "#ff7f0e", lw=2.0, ls="--", label="4:1 SPM / Caro (300 RPM $\\times 10$)")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Steady-State Film Thickness $h(r)$ [mm]")
        ax.set_title("(a) Film Thickness $h(r)$ Across All 4 Acid Chemistries")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3)

        # (b) Radial Mass Flow Ratio m_dot(r)/m_dot_in & Rim Mass/Volumetric Outlet
        ax = axes4[0, 1]
        for obj, col_c, nm in [
            (c_h2so4, "#1f77b4", f"85% H2SO4 (evap {c_h2so4['evaporated_mass_fraction']*100:.2f}%)"),
            (c_hf, "#9467bd", f"49% HF (evap {c_hf['evaporated_mass_fraction']*100:.2f}%)"),
            (c_h2o2, "#2ca02c", f"30% H2O2 (evap {c_h2o2['evaporated_mass_fraction']*100:.2f}%)"),
            (c_caro_10, "#d62728", f"4:1 CARO 10 RPM (evap {c_caro_10['evaporated_mass_fraction']*100:.2f}%)"),
            (c_caro_300, "#ff7f0e", f"4:1 CARO 300 RPM (evap {c_caro_300['evaporated_mass_fraction']*100:.2f}%)"),
        ]:
            m_rat = (obj["Q_r_m3_s"] * obj["rho_L_r"]) / obj["m_dot_in_kg_s"] * 100.0
            ax.plot(obj["r_mm"], m_rat, color=col_c, lw=2.1, label=nm)
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Remaining Liquid Mass Flow $\\dot{m}_L(r) / \\dot{m}_{\\mathrm{in}}$ [%]")
        ax.set_title("(b) Radial Liquid Mass Depletion & Steady Rim Outlet")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3)

        # (c) Conjugate Wafer & Liquid Temperatures Across All 4 Chemistries
        ax = axes4[0, 2]
        for obj, col_c, nm in [
            (c_h2so4, "#1f77b4", "85% $\\mathrm{H_2SO_4}$ (feed 90 °C)"),
            (c_hf, "#9467bd", "49% HF (feed 25 °C, evap cooling)"),
            (c_h2o2, "#2ca02c", "30% $\\mathrm{H_2O_2}$ (feed 70 °C)"),
            (c_caro_10, "#d62728", "4:1 SPM / CARO 10 RPM (feed 25 °C $\\to$ exotherm!)"),
            (c_caro_300, "#ff7f0e", "4:1 SPM / CARO 300 RPM (feed 25 °C)"),
        ]:
            ax.plot(obj["r_mm"], obj["T_wafer_C"], color=col_c, lw=2.2, label=f"$T_{{\\mathrm{{Si}}}}$: {nm}")
            ax.plot(obj["r_mm"], obj["T_L_C"], color=col_c, lw=1.3, ls=":")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Temperature [°C] (Solid: $T_{\\mathrm{Si}}(r)$, Dotted: $T_L(r)$)")
        ax.set_title("(c) Non-Fixed Conjugate Wafer Temperature Across Chemistries")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0)

        # (d) Local Evaporation Mass Flux [g/(m^2*s)] Across All 4 Chemistries
        ax = axes4[1, 0]
        ax.plot(c_h2so4["r_mm"], c_h2so4["evap_mass_flux_kg_m2_s"] * 1e3, "#1f77b4", lw=2.1, label="85% $\\mathrm{H_2SO_4}$ ($\\mathrm{H_2O}$ evap)")
        ax.plot(c_hf["r_mm"], c_hf["evap_mass_flux_kg_m2_s"] * 1e3, "#9467bd", lw=2.1, label="49% HF (HF + $\\mathrm{H_2O}$ co-evap)")
        ax.plot(c_h2o2["r_mm"], c_h2o2["evap_mass_flux_kg_m2_s"] * 1e3, "#2ca02c", lw=2.1, label="30% $\\mathrm{H_2O_2}$ ($\\mathrm{H_2O}$ + $\\mathrm{H_2O_2}$ evap)")
        ax.plot(c_caro_10["r_mm"], c_caro_10["evap_mass_flux_kg_m2_s"] * 1e3, "#d62728", lw=2.2, label="4:1 CARO 10 RPM")
        ax.plot(c_caro_300["r_mm"], c_caro_300["evap_mass_flux_kg_m2_s"] * 1e3, "#ff7f0e", lw=2.0, ls="--", label="4:1 CARO 300 RPM (enhanced $k_G$)")
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Total Evaporation Mass Flux $\\dot{m}_{\\mathrm{evap}}''(r)$ [g/(m²·s)]")
        ax.set_title("(d) Radial Iso-Fugacity VLE Evaporation Flux Profiles")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.2)

        # (e) Reactive CARO (SPM) Radial H2SO5, H2O2 & Oxidizing Radical Profiles (10 vs 300 RPM)
        ax = axes4[1, 1]
        ax.plot(c_caro_10["r_mm"], c_caro_10["c_Caro_M"], "#d62728", lw=2.3, label="$[\\mathrm{H_2SO_5}]$ 10 RPM (puddle)")
        ax.plot(c_caro_10["r_mm"], c_caro_10["c_H2O2_M"], "#1f77b4", lw=2.0, label="$[\\mathrm{H_2O_2}]$ 10 RPM")
        ax.plot(c_caro_300["r_mm"], c_caro_300["c_Caro_M"], "#d62728", lw=2.0, ls="--", label="$[\\mathrm{H_2SO_5}]$ 300 RPM (thin film)")
        ax.plot(c_caro_300["r_mm"], c_caro_300["c_H2O2_M"], "#1f77b4", lw=1.8, ls="--", label="$[\\mathrm{H_2O_2}]$ 300 RPM")
        ax_rad = ax.twinx()
        ax_rad.plot(c_caro_10["r_mm"], c_caro_10["c_SO4_rad_M"] * 1e9, "#2ca02c", lw=1.7, ls=":", label="$[\\mathrm{SO_4^{\\bullet-}}]$ 10 RPM [nM]")
        ax_rad.plot(c_caro_300["r_mm"], c_caro_300["c_SO4_rad_M"] * 1e9, "#9467bd", lw=1.7, ls="-.", label="$[\\mathrm{SO_4^{\\bullet-}}]$ 300 RPM [nM]")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Peracid / Peroxide Molarity [mol/L]")
        ax_rad.set_ylabel("Sulfate Radical $[\\mathrm{SO_4^{\\bullet-}}]$ [nmol/L]", color="#2ca02c")
        ax.set_title("(e) Reactive 4:1 SPM Radial $\\mathrm{H_2SO_5}$, $\\mathrm{H_2O_2}$ & Radical Profiles")
        ax.grid(True, alpha=0.3)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax_rad.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=6.9, loc="center right")

        # (f) Reaction & Evaporation Damköhler Numbers in Reactive H2O2 & CARO
        ax = axes4[1, 2]
        ax.plot(c_caro_10["r_mm"], c_caro_10["Da_I_rxn"], "#d62728", lw=2.2, label="CARO 10 RPM $Da_{I,\\mathrm{rxn}}$ (near-equilibrated)")
        ax.plot(c_caro_300["r_mm"], c_caro_300["Da_I_rxn"], "#ff7f0e", lw=2.1, label="CARO 300 RPM $Da_{I,\\mathrm{rxn}}$ (kinetically developing)")
        ax.plot(c_caro_300["r_mm"], c_caro_300["Da_II_disp_rxn"], "#ff7f0e", lw=1.6, ls="--", label="CARO 300 RPM $Da_{II,\\mathrm{disp,rxn}}$")
        ax.plot(c_h2o2["r_mm"], c_h2o2["Da_I_rxn"], "#2ca02c", lw=2.0, label="30% $\\mathrm{H_2O_2}$ 10 RPM $Da_{I,\\mathrm{decomp}}$")
        ax.axhline(1.0, color="k", ls=":", lw=1.1, label="$Da = 1$ Transition")
        ax.set_yscale("log")
        ax.set_xlabel("Wafer Radius $r$ [mm]")
        ax.set_ylabel("Reaction Damköhler Numbers $Da_{I,\\mathrm{rxn}}, Da_{II,\\mathrm{disp,rxn}}$")
        ax.set_title("(f) Radial Reaction & Dispersion Damköhler Regimes")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.0)

        fig4.suptitle("Unified Axisymmetric 1D+1D (1D1D) Linking-Scale Model Across $\\mathrm{H_2SO_4}$, HF, $\\mathrm{H_2O_2}$ & Reactive Caro's Acid (SPM)", fontsize=12.0, fontweight="bold")
        fig4.tight_layout(rect=[0, 0, 1, 0.962])
        fig4_path = os.path.join(MEDIA_DIR, "wafer_1d1d_all_acids_caro_comparison.png")
        fig4.savefig(fig4_path, dpi=200)
        plt.close(fig4)

        for fp in (fig1_path, fig2_path, fig3_path, fig4_path):
            self.assertTrue(os.path.exists(fp) and os.path.getsize(fp) > 25000, msg=f"Missing plot: {fp}")

    def test_06_ipatova_2021_four_regimes_and_wang_2020_validation(self):
        """
        Validates the exact shallow-water Coriolis-centrifugal ODE system and
        wafer hydrodynamics against Ipatova, Smirnov & Mogilevskiy (2021, J. Fluid
        Mech. 927, A24):
          1. Fixed-point classification (Focus -> Node -> Saddle -> No fixed point
             for omega > 1.49, Section 3.3 & Figure 6).
          2. All 4 Flow Regimes (Table 3 & Figure 9): Regime I (omega=0, 0.5),
             Regime II (omega=1.2 with jump r_j + saddle sonic transition r_t),
             Regime III (omega=1.32 continuous subcritical hump, Delta h = 0), and
             Regime IV (omega=1.5, 2.0 globally supercritical).
          3. Bounded ~30-37% outward jump displacement & gradual jump smoothing
             Delta h -> 0 at omega_* ~ 1.30 (Figure 10 & Figure 11), plus inward
             capillary jump shift r_j(Bo^-1) on static & rotating disks (Figures 12, 13, 16).
          4. Regime IV free-surface profiles h(r) and (r_j^IV, r_sync) ~ omega^(-1/4)
             against Wang et al. (2020) spinning-disk experiments (Table 4 & Figures 17-18).
        """
        # 1. Fixed-point classification checks (Section 3.3 & Fig. 6)
        fp_static = classify_ipatova_fixed_point(0.0, 1.0)
        self.assertTrue(fp_static["exists"] and fp_static["type"] == "focus")
        fp_focus = classify_ipatova_fixed_point(0.5, 1.06)
        self.assertTrue(fp_focus["exists"] and fp_focus["type"] == "focus")
        fp_saddle = classify_ipatova_fixed_point(1.2, 2.13)
        self.assertTrue(fp_saddle["exists"] and fp_saddle["type"] == "saddle")
        # No fixed points satisfy v_m <= v_* <= 0 beyond omega_max = K(v_m)^(-1/2) = 2.114
        for r_chk in np.linspace(1.01, 5.0, 40):
            fp_hi = classify_ipatova_fixed_point(2.15, r_chk)
            self.assertFalse(fp_hi["exists"])

        # 2. Exact 4-Regime sweep matching Figure 9 (r_s = 0.3, u_s = 7, v_s = v_m, Bo^-1 = 0)
        r0 = solve_ipatova_2021_ode(0.0, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)
        r05 = solve_ipatova_2021_ode(0.5, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)
        r12 = solve_ipatova_2021_ode(1.2, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)
        r132 = solve_ipatova_2021_ode(1.32, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)
        r15 = solve_ipatova_2021_ode(1.5, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)
        r20 = solve_ipatova_2021_ode(2.0, r_s=0.3, u_s=7.0, v_s=IPATOVA_VM, r_f=15.0, inv_Bo=0.0)

        self.assertEqual(r0["regime"], "I")
        self.assertAlmostEqual(r0["r_j"], 1.047, delta=0.03)
        self.assertAlmostEqual(r0["delta_h"], 1.169, delta=0.05)

        self.assertEqual(r05["regime"], "I")
        self.assertGreater(r05["r_j"], r0["r_j"])
        self.assertLess(r05["delta_h"], r0["delta_h"])

        self.assertEqual(r12["regime"], "II")
        self.assertIsNotNone(r12["r_j"])
        self.assertIsNotNone(r12["r_t"])
        self.assertGreater(r12["r_t"], 2.20)
        # Outer azimuthal slip at r=3 approaches synchronous rotation per Fig. 9b
        self.assertGreater(float(np.interp(3.0, r12["r"], r12["v"])), -0.10)
        # Outward jump shift from static disk remains bounded (~30-38%, NOT washed to infinity!)
        self.assertLess((r12["r_j"] - r0["r_j"]) / r0["r_j"], 0.40)
        self.assertLess(r12["delta_h"], 0.25)

        self.assertEqual(r132["regime"], "III")
        self.assertEqual(r132["delta_h"], 0.0)
        self.assertIsNotNone(r132["r_t"])
        self.assertGreater(float(np.interp(3.0, r132["r"], r132["v"])), -0.09)

        self.assertEqual(r15["regime"], "IV")
        self.assertTrue(np.all(r15["Fr_r"] > 1.0))
        self.assertEqual(r20["regime"], "IV")
        self.assertTrue(np.all(r20["Fr_r"] > 1.0))

        # 3. Surface-tension contraction of r_j on static & rotating disks (Figs. 10, 12, 13, 16)
        r0_bo05 = solve_ipatova_2021_ode(0.0, r_s=0.3, u_s=7.0, inv_Bo=0.5, eps=0.01, b_rim=0.0)
        self.assertAlmostEqual(r0_bo05["r_j"], 0.945, delta=0.025)
        r05_bo0 = solve_ipatova_2021_ode(0.5, r_s=0.3, u_s=7.0, inv_Bo=0.0)
        r05_bo05 = solve_ipatova_2021_ode(0.5, r_s=0.3, u_s=7.0, inv_Bo=0.5, eps=0.01, b_rim=0.0)
        # Note: in Fig. 10 dotted line (u_s=7, Bo^-1=0.5, u_f=15^-1/3), capillarity in jump pushes r_j inward!
        self.assertLess(r05_bo05["r_j"], r05_bo0["r_j"])

        # Simplified high-Kapitza static theory Eq. (4.9) vs Fig. 12a (water Gamma=3360, b=0.75 & b=1.05)
        rj_re40_b075 = ipatova_2021_simplified_static_jump(40.0, 3360.0, b_param=0.75)
        rj_re100_b075 = ipatova_2021_simplified_static_jump(100.0, 3360.0, b_param=0.75)
        rj_re40_b105 = ipatova_2021_simplified_static_jump(40.0, 3360.0, b_param=1.05)
        self.assertAlmostEqual(rj_re40_b075, 0.730, delta=0.03)
        self.assertAlmostEqual(rj_re100_b075, 1.071, delta=0.04)
        self.assertAlmostEqual(rj_re40_b105, 0.625, delta=0.03)

        # 4. Wang et al. (2020) Regime IV experiments (Table 4 & Fig. 18)
        wang_table4 = [
            # (label, color, marker, omega, u_s, exp_pts)
            (
                "1: Q=40 mL/s, $\\nu$=89.3 cSt ($\\omega$=1.695)",
                "#1f77b4",
                "s",
                1.695,
                9.27,
                [(1.10, 0.43), (1.30, 0.49), (1.55, 0.52), (1.75, 0.57), (1.95, 0.54), (2.15, 0.51),
                 (2.35, 0.46), (2.65, 0.39), (2.95, 0.37), (3.25, 0.34), (3.55, 0.32), (3.95, 0.30)],
            ),
            (
                "2: Q=40 mL/s, $\\nu$=49.8 cSt ($\\omega$=2.27)",
                "#d62728",
                "o",
                2.27,
                9.91,
                [(0.92, 0.35), (1.15, 0.41), (1.35, 0.47), (1.55, 0.50), (1.75, 0.52), (2.00, 0.45),
                 (2.25, 0.39), (2.65, 0.33), (2.95, 0.30), (3.25, 0.28), (3.55, 0.26), (3.95, 0.24)],
            ),
            (
                "3: Q=10 mL/s, $\\nu$=9.37 cSt ($\\omega$=2.61)",
                "#2ca02c",
                "^",
                2.61,
                3.84,
                [(1.25, 0.51), (1.42, 0.53), (1.60, 0.50), (1.78, 0.47), (1.98, 0.42), (2.18, 0.39),
                 (2.52, 0.33), (2.75, 0.30), (3.00, 0.28), (3.30, 0.26), (3.58, 0.25), (3.80, 0.23)],
            ),
            (
                "4: Q=25 mL/s, $\\nu$=9.37 cSt ($\\omega$=4.13)",
                "#9467bd",
                "D",
                4.13,
                8.22,
                [(0.65, 0.26), (0.85, 0.30), (1.02, 0.35), (1.20, 0.37), (1.40, 0.39), (1.60, 0.37),
                 (1.80, 0.34), (2.00, 0.31), (2.22, 0.26), (2.42, 0.25), (2.62, 0.24), (2.82, 0.22)],
            ),
        ]
        wang_sols = []
        for lbl, col, mk, om_w, us_w, exp_pts in wang_table4:
            sw = solve_ipatova_2021_ode(om_w, r_s=0.3, u_s=us_w, v_s=IPATOVA_VM, r_f=4.5, n_out=350)
            self.assertEqual(sw["regime"], "IV")
            self.assertIsNotNone(sw["r_j_IV"])
            # Check outer asymptotic agreement (r >= 2.2) with Wang et al. (2020) within 10%
            outer_pts = [(rx, hx) for (rx, hx) in exp_pts if rx >= 2.2]
            rel_errs = [abs(float(np.interp(rx, sw["r"], sw["h"])) - hx) / hx for (rx, hx) in outer_pts]
            self.assertLess(float(np.mean(rel_errs)), 0.10, msg=f"Wang outer mismatch on {lbl}")
            wang_sols.append((lbl, col, mk, sw, exp_pts))

        # Verify Ipatova diagnostics are populated on coupled 1D1D wafer solver
        res_1d1d_ip = solve_wafer_1d1d_linking_scale(
            Q_in_m3_s=150.0e-6 / 60.0, rpm=10.0, wt_inlet=75.0, T_inlet_K=353.15, model="H2SO4", n_radial=N_RADIAL
        )
        self.assertIn("ipatova_regime", res_1d1d_ip)
        self.assertGreater(res_1d1d_ip["Gamma_kapitza"], 10.0)
        self.assertTrue(np.all(res_1d1d_ip["v1_slip_ratio"] <= 0.0))

        # =====================================================================
        # Generate 6-Panel Publication Benchmark Figure: wafer_ipatova_2021_validation.png
        # =====================================================================
        fig_ip, axes_ip = plt.subplots(2, 3, figsize=(16.2, 9.8))

        # (a) Free-Surface Profiles h(r) Across All 4 Regimes (Ipatova 2021 Fig. 9c)
        ax = axes_ip[0, 0]
        fig9_cases = [
            (r0, "#111111", "-", "$\\omega = 0.0$ (Regime I: Static Jump)"),
            (r05, "#d62728", "-", "$\\omega = 0.5$ (Regime I: Rotating Jump)"),
            (r12, "#1f77b4", "-", "$\\omega = 1.2$ (Regime II: Jump + Sonic $r_t$)"),
            (r132, "#ff7f0e", "--", "$\\omega = 1.32$ (Regime III: Smooth Subcrit.)"),
            (r15, "#2ca02c", "-.", "$\\omega = 1.50$ (Regime IV: Supercrit.)"),
            (r20, "#9467bd", ":", "$\\omega = 2.00$ (Regime IV: Fast Spin)"),
        ]
        for sol_c, col_c, ls_c, lbl_c in fig9_cases:
            mask_r3 = sol_c["r"] <= 3.05
            ax.plot(sol_c["r"][mask_r3], sol_c["h"][mask_r3], color=col_c, ls=ls_c, lw=2.1, label=lbl_c)
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(0.0, 2.0)
        ax.set_xlabel("Dimensionless Radius $r$ (Ipatova 2021 Scale)")
        ax.set_ylabel("Dimensionless Film Thickness $h(r)$")
        ax.set_title("(a) 4-Regime Free-Surface Shapes (Ipatova 2021, Fig. 9c)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.1, loc="upper right")

        # (b) Non-Synchronous Azimuthal Coriolis Slip v(r) (Ipatova 2021 Fig. 9b)
        ax = axes_ip[0, 1]
        for sol_c, col_c, ls_c, lbl_c in fig9_cases:
            mask_r3 = sol_c["r"] <= 3.05
            ax.plot(sol_c["r"][mask_r3], sol_c["v"][mask_r3], color=col_c, ls=ls_c, lw=2.0, label=lbl_c.split(" (")[0])
        ax.axhline(IPATOVA_VM, color="gray", ls=":", lw=1.1, label=f"Counter-rotation limit $v_m = -68/175$")
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(-0.50, 0.0)
        ax.set_xlabel("Dimensionless Radius $r$")
        ax.set_ylabel("Rescaled Azimuthal Slip $v(r) = (V_\\phi/\\Omega R - 1)/\\delta$")
        ax.set_title("(b) Coriolis Non-Synchronous Slip $v(r)$ (Ipatova 2021, Fig. 9b)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2, loc="lower right")

        # (c) Jump Radius r_j(omega) & Gradual Smoothing Intensity Delta h(omega) -> 0 (Fig. 10a,b)
        ax = axes_ip[0, 2]
        om_sweep = np.linspace(0.0, 1.29, 26)
        rj_u7, dh_u7 = [], []
        rj_u20, dh_u20 = [], []
        om_bo_sweep = np.linspace(0.0, 1.12, 18)
        rj_bo, dh_bo = [], []
        for om_v in om_sweep:
            s7 = solve_ipatova_2021_ode(om_v, r_s=0.3, u_s=7.0, inv_Bo=0.0, n_out=120)
            s20 = solve_ipatova_2021_ode(om_v, r_s=0.3, u_s=20.0, inv_Bo=0.0, n_out=120)
            rj_u7.append(s7["r_j"] if s7["r_j"] is not None else np.nan)
            dh_u7.append(s7["delta_h"] if s7["delta_h"] is not None else 0.0)
            rj_u20.append(s20["r_j"] if s20["r_j"] is not None else np.nan)
            dh_u20.append(s20["delta_h"] if s20["delta_h"] is not None else 0.0)
        for om_v in om_bo_sweep:
            # Fig. 10 dotted curve uses uf = 15^(-1/3) at rf=15 and Bo^-1=0.5 in jump condition (b_rim=0)
            sb = solve_ipatova_2021_ode(om_v, r_s=0.3, u_s=7.0, inv_Bo=0.5, b_rim=0.0, n_out=120)
            rj_bo.append(sb["r_j"] if sb["r_j"] is not None else np.nan)
            dh_bo.append(sb["delta_h"] if sb["delta_h"] is not None else 0.0)

        ax.plot(om_sweep, rj_u7, "#111111", lw=2.2, label="$r_j$: $u_s=7, \\mathrm{Bo}^{-1}=0$")
        ax.plot(om_sweep, rj_u20, "#d62728", lw=2.0, ls="--", label="$r_j$: $u_s=20, \\mathrm{Bo}^{-1}=0$")
        ax.plot(om_bo_sweep, rj_bo, "#1f77b4", lw=2.0, ls=":", label="$r_j$: $u_s=7, \\mathrm{Bo}^{-1}=0.5$")
        ax_dh = ax.twinx()
        ax_dh.plot(om_sweep, dh_u7, "#2ca02c", lw=1.9, alpha=0.85, label="$\\Delta h$: $u_s=7, \\mathrm{Bo}^{-1}=0$")
        ax_dh.plot(om_sweep, dh_u20, "#ff7f0e", lw=1.7, ls="--", alpha=0.85, label="$\\Delta h$: $u_s=20, \\mathrm{Bo}^{-1}=0$")
        ax.set_xlabel("Dimensionless Angular Velocity $\\omega = \\Omega\\sqrt{Q/(5\\pi\\nu g)}$")
        ax.set_ylabel("Jump Radius $r_j(\\omega)$")
        ax_dh.set_ylabel("Jump Intensity $\\Delta h = h^{(2)} - h^{(1)} \\to 0$", color="#2ca02c")
        ax.set_title("(c) Bounded Jump Shift & Smoothing $\\Delta h \\to 0$ (Fig. 10)")
        ax.grid(True, alpha=0.3)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax_dh.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=6.9, loc="center left")

        # (d) Subcritical Pocket Boundaries (r_j, r_t) in (r, omega) Plane (Ipatova 2021 Fig. 11)
        ax = axes_ip[1, 0]
        om_p = np.concatenate([np.linspace(0.0, 1.25, 22), np.linspace(1.26, 1.352, 24)])
        rj_p, rt_p, om_valid_j, om_valid_t = [], [], [], []
        for om_v in om_p:
            sp = solve_ipatova_2021_ode(om_v, r_s=0.3, u_s=7.0, inv_Bo=0.0, n_out=100)
            r_left = sp["r_j"] if sp["r_j"] is not None else sp.get("r_node")
            if r_left is not None:
                om_valid_j.append(om_v)
                rj_p.append(r_left)
            if sp.get("r_t") is not None and om_v >= 1.02 and sp["r_t"] < 14.9:
                om_valid_t.append(om_v)
                rt_p.append(sp["r_t"])
        ax.plot(rj_p, om_valid_j, "#111111", lw=2.3, label="Left Boundary $r_j(\\omega)$ (Jump / Node)")
        ax.plot(rt_p, om_valid_t, "#d62728", lw=2.3, label="Right Boundary $r_t(\\omega)$ (Sonic Saddle)")
        ax.axhline(1.0, color="gray", ls="--", lw=1.1, label="$\\omega = 1$ (Regime I $\\leftrightarrow$ II)")
        ax.axhline(1.308, color="#1f77b4", ls=":", lw=1.2, label="$\\omega_* \\approx 1.31$ (Jump vanishes $\\to$ III)")
        ax.axhline(1.351, color="#2ca02c", ls="-.", lw=1.2, label="$\\omega_{**} \\approx 1.35$ (Globally Supercrit. IV)")
        ax.set_xlim(0.9, 3.0)
        ax.set_ylim(0.0, 1.50)
        ax.set_xlabel("Dimensionless Radius $r$")
        ax.set_ylabel("Dimensionless Angular Velocity $\\omega$")
        ax.set_title("(d) Subcritical/Supercritical Regime Map (Ipatova 2021, Fig. 11)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, loc="lower right")

        # (e) Surface Tension Contraction r_j(Bo^-1) on Static & Rotating Disks (Figs. 13 & 16)
        ax = axes_ip[1, 1]
        bo_grid = np.linspace(0.0, 2.8, 45)
        # Simplified analytical capillary-gravity theory Eq. (4.9a,b) with b=1, eps=0.01
        rj_simp = []
        for bo_v in bo_grid:
            if bo_v <= 1e-6:
                rj_simp.append(np.nan)
            else:
                hf_v = 1.0 * np.sqrt(bo_v / 0.01)
                rg_s = np.linspace(0.15, 1.5, 2000)
                idx_s = int(np.argmin(np.abs(3.0 / (rg_s ** 4) - (0.5 * hf_v * hf_v + bo_v * hf_v / rg_s))))
                rj_simp.append(float(rg_s[idx_s]))
        ax.plot(bo_grid, rj_simp, "k--", lw=2.0, label="Simplified Capillary Theory Eq. (4.9), $\\omega=0$")

        for om_cap, us_cap, col_cap, ls_cap, lbl_cap in [
            (0.0, 3.0 / (0.3 ** 3), "#9467bd", ":", "Full ODE: Static $\\omega = 0$ ($u_s = 3/r_s^3$, Fig. 13 #3)"),
            (0.0, 20.0, "#111111", "-", "Full ODE: Static $\\omega = 0.0$ ($u_s=20$, Fig. 13 #2)"),
            (0.2, 20.0, "#1f77b4", "-", "Full ODE: Rotating $\\omega = 0.2$ ($u_s=20$, Fig. 16 #1)"),
            (0.4, 20.0, "#d62728", "-", "Full ODE: Rotating $\\omega = 0.4$ ($u_s=20$, Fig. 16 #2)"),
            (0.8, 20.0, "#2ca02c", "-", "Full ODE: Rotating $\\omega = 0.8$ ($u_s=20$, Fig. 16 #3)"),
        ]:
            bo_pts, rj_pts = [], []
            for bo_v in np.linspace(0.0, 2.75, 36):
                sc = solve_ipatova_2021_ode(om_cap, r_s=0.3, u_s=us_cap, inv_Bo=bo_v, eps=0.01, b_rim=1.0, n_out=100)
                if sc["converged"] and sc["r_j"] is not None:
                    bo_pts.append(bo_v)
                    rj_pts.append(sc["r_j"])
            ax.plot(bo_pts, rj_pts, color=col_cap, ls=ls_cap, lw=2.0, label=lbl_cap)
        ax.set_xlim(0.0, 2.8)
        ax.set_ylim(0.3, 1.45)
        ax.set_xlabel("Inverse Bond Number $\\mathrm{Bo}^{-1}$ (Surface Tension Strength)")
        ax.set_ylabel("Hydraulic Jump Radius $r_j$")
        ax.set_title("(e) Capillary Jump Contraction $r_j(\\mathrm{Bo}^{-1})$ (Figs. 13 & 16)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, loc="upper right")

        # (f) Regime IV Free-Surface Validation vs. Wang et al. (2020) Experiments (Fig. 18 & Table 4)
        ax = axes_ip[1, 2]
        for lbl, col, mk, sw, exp_pts in wang_sols:
            m4 = sw["r"] <= 4.05
            ax.plot(sw["r"][m4], sw["h"][m4], color=col, lw=2.1, label=f"Model {lbl}")
            rx_e = [p[0] for p in exp_pts]
            hx_e = [p[1] for p in exp_pts]
            ax.errorbar(rx_e, hx_e, yerr=0.022, fmt=mk, color=col, markersize=4.8, capsize=2.2, alpha=0.88)
        ax.set_xlim(0.0, 4.1)
        ax.set_ylim(0.12, 0.68)
        ax.set_xlabel("Dimensionless Radius $r$ ($300\\,\\mathrm{RPM}$, $d_{\\mathrm{jet}}=4\\,\\mathrm{mm}$)")
        ax.set_ylabel("Dimensionless Film Thickness $h(r)$")
        ax.set_title("(f) Regime IV vs. Wang et al. (2020) Data (Fig. 18 & Table 4)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.8, loc="upper right")

        fig_ip.suptitle(
            "Validation Against Ipatova, Smirnov & Mogilevskiy (2021, J. Fluid Mech. 927, A24): 4 Flow Regimes, Coriolis Slip, Capillarity & Wang (2020) Data",
            fontsize=11.6,
            fontweight="bold",
        )
        fig_ip.tight_layout(rect=[0, 0, 1, 0.960])
        fig_ip_path = os.path.join(MEDIA_DIR, "wafer_ipatova_2021_validation.png")
        fig_ip.savefig(fig_ip_path, dpi=200)
        plt.close(fig_ip)
        self.assertTrue(os.path.exists(fig_ip_path) and os.path.getsize(fig_ip_path) > 30000)


if __name__ == "__main__":
    unittest.main()
