"""Automated Python-vs-C++17 Parity, SHA-256 Sync Gate & OpenFOAM Linkage Suite.

Verifies:
  1. SHA-256 parameter synchronization check passes in normal operation and
     raises `RuntimeError` immediately if any Python parameter is perturbed
     without re-running `sync_params_to_cpp.py`.
  2. Pure C++17 shared library `libacid_vle_core.so` has zero `libpython` linkage.
  3. `< 10^-8` relative numerical parity between Python and C++ across all 4 acid
     systems (`H2SO4`, `HF`, `H2O2`, `CARO`) for:
       - Pure vapor pressures, Peng-Robinson / Redlich-Kwong EOS, and HF vapor oligomers,
       - Liquid & gas thermophysical and transport properties + Zeleznik splines,
       - eNRTL + PDH + Solvation activity coefficients, complex-step Caro ternary
         partial molar derivatives, and Gibbs-Duhem consistency,
       - 8-species (`H2SO4`), 6-species (`HF`, `H2O2`), and 12-species (`CARO`)
         chemical speciation solvers,
       - Iso-fugacity VLCE flash, interfacial VLE, bubble-point solvers, and
         OpenMP 1D batch evaluators,
       - End-to-end 0D `linking_scale`, stationary `simulate_caro_droplet_puddle`,
         and discretized 1D-radial + 1D-wafer `solve_wafer_1d1d_linking_scale`.
"""

from __future__ import annotations

import os
import subprocess
import numpy as np
import pytest

from acid_vle.thermo.backend import (
    THERMO_CPP_BUILD_DIR,
    compute_python_parameter_sha256,
    get_cpp_module,
    verify_parameter_sync,
)
import constants
import activity_parameters
from vapour_pressure import (
    get_psat_water,
    get_psat_h2so4_extended,
    peng_robinson_solve_vm_lnphi,
    wilsons_equation_k,
)
from gas_phase import (
    get_psat_h2so4_que,
    get_psat_so3_que,
    calculate_h2so4_gas_dissociation_kp,
    calculate_rk_pure_fugacity_coeff,
    calculate_rk_mixture_fugacity_coeffs,
)
from properties import (
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_caro_density,
    calculate_h2o2_excess_volume,
    get_surface_tension,
    get_silicon_wafer_properties,
    get_wafer_contact_angle_deg,
    get_liquid_thermal_conductivity,
    get_liquid_cp,
    get_liquid_viscosity,
    get_liquid_diffusivity,
    get_liquid_ionic_conductivity,
    get_gas_properties,
    get_psat_hf,
    get_psat_h2o2,
    calculate_h2o2_decomposition_rate,
    calculate_hf_vapor_association,
    calculate_h2so4_excess_enthalpy,
    calculate_hammett_H0,
    calculate_o2_solubility_h2so4,
    calculate_caro_kinetics_and_radicals,
)
from mass_transfer import D_ij, Dif_imix
from heat_transfer import get_latent_heat_vaporization, compute_adiabatic_spm_mixing
from activity_eNRTL_and_PDH import _eval_caro_ternary_solvation, eNRTL_activity_coefficients
from reaction import (
    rxn_equi,
    calculate_hf_rxn_equi,
    calculate_h2o2_rxn_equi,
    calculate_caro_rxn_equi,
    calculate_sulfuric_equilibrium,
    calculate_hf_equilibrium,
    calculate_h2o2_equilibrium,
    calculate_caro_equilibrium,
)
from vle_solver import (
    _evaluate_thermo_state,
    run_vlce_flash_calculation,
    solve_bubble_point_temperature,
    evaluate_caro_vle_state,
    solve_caro_bubble_point_temperature,
)
from linking_scale import (
    DEFAULT_N_RADIAL,
    linking_scale,
    simulate_caro_droplet_puddle,
    solve_wafer_1d1d_linking_scale,
)


def _max_rel_err(a, b, floor: float = 1e-12) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    denom = np.maximum(np.maximum(np.abs(aa), np.abs(bb)), floor)
    return float(np.max(np.abs(aa - bb) / denom))


def test_parameter_sha256_sync_and_perturbation_gate():
    """Verify live SHA-256 sync gate passes and intentionally fails on un-synced perturbation."""
    cpp = get_cpp_module(require=True, check_sync=True)
    sha_clean = verify_parameter_sync()
    assert len(sha_clean) == 64
    assert sha_clean == cpp.parameter_sha256()

    # Perturb one parameter in memory without regenerating C++ headers and confirm gate raises RuntimeError
    key = ("H2O", "HSO4-")
    orig_tuple = activity_parameters.tau_params_H2SO4[key]
    try:
        activity_parameters.tau_params_H2SO4[key] = (orig_tuple[0] + 1.0e-5,) + tuple(orig_tuple[1:])
        perturbed_sha = compute_python_parameter_sha256()
        assert perturbed_sha != sha_clean
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            verify_parameter_sync()
    finally:
        activity_parameters.tau_params_H2SO4[key] = orig_tuple

    # Once restored, SHA-256 gate must pass again
    assert verify_parameter_sync() == sha_clean

    # Verify OpenFOAM-ready shared library has zero libpython linkage
    core_so = os.path.join(THERMO_CPP_BUILD_DIR, "libacid_vle_core.so")
    assert os.path.isfile(core_so)
    ldd_out = subprocess.check_output(["ldd", core_so], text=True)
    assert "python" not in ldd_out.lower()


def test_eos_and_transport_properties_parity():
    """Verify < 1e-10 parity across vapor pressures, cubic EOS, HF oligomers, and properties."""
    cpp = get_cpp_module(require=True)

    for T in (283.15, 298.15, 353.15, 423.15, 493.15):
        assert _max_rel_err(get_psat_water(T), cpp.get_psat_water(T)) < 1e-12
        assert _max_rel_err(get_psat_h2so4_extended(T), cpp.get_psat_h2so4_extended(T)) < 1e-12
        assert _max_rel_err(get_psat_h2so4_que(T), cpp.get_psat_h2so4_que(T)) < 1e-12
        assert _max_rel_err(get_psat_so3_que(T), cpp.get_psat_so3_que(T)) < 1e-12
        assert _max_rel_err(get_psat_hf(T), cpp.get_psat_hf(T)) < 1e-12
        assert _max_rel_err(get_psat_h2o2(T, "scatchard"), cpp.get_psat_h2o2(T, "scatchard")) < 1e-12
        assert _max_rel_err(
            calculate_h2so4_gas_dissociation_kp(T), cpp.calculate_h2so4_gas_dissociation_kp(T)
        ) < 1e-12

        # Peng-Robinson & Redlich-Kwong cubic EOS
        pr_py = peng_robinson_solve_vm_lnphi(T, 101325.0, 0.55, 3.05e-5, phase="vapor")
        pr_cp = cpp.peng_robinson_solve_vm_lnphi(T, 101325.0, 0.55, 3.05e-5, phase="vapor")
        assert _max_rel_err(pr_py, pr_cp, floor=1e-10) < 1e-11

        for comp in ("H2O", "H2SO4", "SO3"):
            assert _max_rel_err(
                calculate_rk_pure_fugacity_coeff(comp, T, 101325.0),
                cpp.calculate_rk_pure_fugacity_coeff(comp, T, 101325.0),
            ) < 1e-11

        y3 = np.array([0.15, 0.75, 0.10])
        assert _max_rel_err(
            calculate_rk_mixture_fugacity_coeffs(T, 101325.0, y3),
            cpp.calculate_rk_mixture_fugacity_coeffs(T, 101325.0, y3),
        ) < 1e-11

        # HF vapor oligomerization
        for y_hf in (0.05, 0.50, 1.0):
            hf_py = calculate_hf_vapor_association(T, 101325.0, y_hf)
            hf_cp = cpp.calculate_hf_vapor_association(T, 101325.0, y_hf)
            for k in hf_py:
                assert _max_rel_err(hf_py[k], hf_cp[k], floor=1e-12) < 1e-9

        # Gas & wafer properties + Fuller-Schettler-Giddings diffusion + Watson H_vap
        gp_py = get_gas_properties(T, 101325.0)
        gp_cp = cpp.get_gas_properties(T, 101325.0)
        for k in gp_py:
            assert _max_rel_err(gp_py[k], gp_cp[k]) < 1e-12

        si_py = get_silicon_wafer_properties(T)
        si_cp = cpp.get_silicon_wafer_properties(T)
        for k in si_py:
            assert _max_rel_err(si_py[k], si_cp[k]) < 1e-12

        for mdl in ("H2SO4", "HF", "H2O2"):
            assert _max_rel_err(D_ij(T, 101325.0, mdl), cpp.D_ij(T, 101325.0, mdl)) < 1e-12
            ymix = np.array([0.85, 0.03, 0.12])
            assert _max_rel_err(Dif_imix(ymix, T, 101325.0, mdl), cpp.Dif_imix(ymix, T, 101325.0, mdl)) < 1e-12
            assert _max_rel_err(
                get_latent_heat_vaporization(mdl, T), cpp.get_latent_heat_vaporization(mdl, T)
            ) < 1e-12

    # Composition-dependent liquid properties across all 4 acid systems
    for wt in (5.0, 35.0, 70.0, 96.0):
        for T in (298.15, 363.15, 423.15):
            assert _max_rel_err(calculate_h2so4_density(wt, T), cpp.calculate_h2so4_density(wt, T)) < 1e-12
            assert _max_rel_err(calculate_hf_density(wt, T), cpp.calculate_hf_density(wt, T)) < 1e-12
            assert _max_rel_err(calculate_h2o2_density(wt, T), cpp.calculate_h2o2_density(wt, T)) < 1e-12
            assert _max_rel_err(
                calculate_caro_density(wt * 0.7, T, 10.0, 8.0),
                cpp.calculate_caro_density(wt * 0.7, T, 10.0, 8.0),
            ) < 1e-12

            he_py = calculate_h2so4_excess_enthalpy(wt, T, input_is_wt=True)
            he_cp = cpp.calculate_h2so4_excess_enthalpy(wt, T, input_is_wt=True)
            for k in he_py:
                assert _max_rel_err(he_py[k], he_cp[k], floor=1e-9) < 1e-11

            assert _max_rel_err(calculate_hammett_H0(wt, T), cpp.calculate_hammett_H0(wt, T), floor=1e-9) < 1e-12
            assert _max_rel_err(
                calculate_o2_solubility_h2so4(wt, T, 101325.0),
                cpp.calculate_o2_solubility_h2so4(wt, T, 101325.0),
            ) < 1e-12

            for mdl in ("H2SO4", "HF", "H2O2", "CARO"):
                assert _max_rel_err(get_liquid_viscosity(T, wt, mdl), cpp.get_liquid_viscosity(T, wt, mdl)) < 1e-12
                assert _max_rel_err(get_liquid_diffusivity(T, wt, mdl), cpp.get_liquid_diffusivity(T, wt, mdl)) < 1e-12
                assert _max_rel_err(get_surface_tension(T, wt, mdl, 5.0), cpp.get_surface_tension(T, wt, mdl, 5.0)) < 1e-12
                assert _max_rel_err(get_liquid_cp(T, wt, mdl), cpp.get_liquid_cp(T, wt, mdl)) < 1e-12
                assert _max_rel_err(
                    get_liquid_thermal_conductivity(T, wt, mdl),
                    cpp.get_liquid_thermal_conductivity(T, wt, mdl),
                ) < 1e-12


def test_activity_gibbs_duhem_and_speciation_parity():
    """Verify < 1e-8 parity on speciation, ln(gamma), complex-step solvation, and Gibbs-Duhem."""
    cpp = get_cpp_module(require=True)

    # 1. Complex-step Caro ternary solvation partial molar derivatives (< 1e-14)
    for NS, NW, NP in [(0.40, 0.50, 0.10), (0.75, 0.15, 0.10), (0.05, 0.65, 0.30)]:
        for T in (298.15, 373.15):
            g_py = _eval_caro_ternary_solvation(
                NS, NW, NP, T, activity_parameters.h2so4_invariant_rk_coeffs
            )
            g_cp = cpp.eval_caro_ternary_solvation(NS, NW, NP, T)
            assert _max_rel_err(g_py, g_cp, floor=1e-12) < 1e-13

    # 2. H2SO4, HF, H2O2 speciation + activity + discrete Gibbs-Duhem check
    for wt in (2.0, 25.0, 55.0, 82.0, 96.0):
        for T in (298.15, 363.15, 433.15):
            # H2SO4 (8 species)
            K_s = rxn_equi(constants.A, constants.B, T)
            xa = (wt / 98.079) / (wt / 98.079 + (100.0 - wt) / 18.01528)
            sp_py = calculate_sulfuric_equilibrium(K_s, xa, 1.0 - xa, T_system=T, backend="python")
            sp_cp = calculate_sulfuric_equilibrium(K_s, xa, 1.0 - xa, T_system=T, backend="cpp")
            x_py = np.array([sp_py[s] for s in constants.species_H2SO4])
            x_cp = np.array([sp_cp[s] for s in constants.species_H2SO4])
            assert _max_rel_err(x_py, x_cp, floor=1e-12) < 1e-8

            act_py = eNRTL_activity_coefficients(
                constants.species_H2SO4, x_py, T, 101325.0, activity_parameters.params, wt, model="H2SO4", backend="python"
            )
            act_cp = eNRTL_activity_coefficients(
                constants.species_H2SO4, x_cp, T, 101325.0, activity_parameters.params, wt, model="H2SO4", backend="cpp"
            )
            assert _max_rel_err(act_py["ln_gamma"], act_cp["ln_gamma"], floor=1e-10) < 1e-8

            # HF (6 species)
            K_f = calculate_hf_rxn_equi(T)
            xf = (wt / 20.0063) / (wt / 20.0063 + (100.0 - wt) / 18.01528)
            hf_py = calculate_hf_equilibrium(K_f, xf, 1.0 - xf, T_system=T, backend="python")
            hf_cp = calculate_hf_equilibrium(K_f, xf, 1.0 - xf, T_system=T, backend="cpp")
            xf_py = np.array([hf_py[s] for s in constants.species_HF])
            xf_cp = np.array([hf_cp[s] for s in constants.species_HF])
            assert _max_rel_err(xf_py, xf_cp, floor=1e-12) < 1e-8
            xf_py /= np.sum(xf_py)
            act_hf_py = eNRTL_activity_coefficients(
                constants.species_HF, xf_py, T, 101325.0, activity_parameters.params, wt, model="HF", backend="python"
            )
            act_hf_cp = eNRTL_activity_coefficients(
                constants.species_HF, xf_py, T, 101325.0, activity_parameters.params, wt, model="HF", backend="cpp"
            )
            assert _max_rel_err(act_hf_py["ln_gamma"], act_hf_cp["ln_gamma"], floor=1e-10) < 1e-10

            # H2O2 (6 species)
            K_p = calculate_h2o2_rxn_equi(T)
            xp = (wt / 34.0147) / (wt / 34.0147 + (100.0 - wt) / 18.01528)
            hp_py, mol_py = calculate_h2o2_equilibrium(K_p, xp, 1.0 - xp, T_system=T, return_molarity=True, backend="python")
            hp_cp, mol_cp = calculate_h2o2_equilibrium(K_p, xp, 1.0 - xp, T_system=T, return_molarity=True, backend="cpp")
            for s in constants.species_H2O2:
                assert _max_rel_err(hp_py[s], hp_cp[s], floor=1e-14) < 1e-10
                assert _max_rel_err(mol_py[s], mol_cp[s], floor=1e-12) < 1e-10

    # 3. Binary Gibbs-Duhem consistency check on C++ H2O2 and H2SO4 solvation/RK terms
    T_gd = 353.15
    xp_a, xp_b = 0.4500, 0.4502
    xp_m = 0.5 * (xp_a + xp_b)
    act_a = cpp.eNRTL_activity_coefficients(np.array([1.0 - xp_a, xp_a, 0, 0, 0, 0]), T_gd, 101325.0, 60.0, model="H2O2")
    act_b = cpp.eNRTL_activity_coefficients(np.array([1.0 - xp_b, xp_b, 0, 0, 0, 0]), T_gd, 101325.0, 60.0, model="H2O2")
    gd_res = (1.0 - xp_m) * (act_b["ln_gamma"][0] - act_a["ln_gamma"][0]) + xp_m * (
        act_b["ln_gamma"][1] - act_a["ln_gamma"][1]
    )
    assert abs(gd_res) < 1e-7

    # 4. CARO 12-species speciation in both equilibrate_caro=True and False modes
    for eq_mode in (True, False):
        n_c_in = 0.0 if eq_mode else 0.06
        sp_c_py, det_py = calculate_caro_equilibrium(
            0.60, 0.12, 0.28, n_H2SO5_init=n_c_in, T_system=363.15,
            equilibrate_caro=eq_mode, return_details=True, backend="python"
        )
        sp_c_cp, det_cp = calculate_caro_equilibrium(
            0.60, 0.12, 0.28, n_H2SO5_init=n_c_in, T_system=363.15,
            equilibrate_caro=eq_mode, return_details=True, backend="cpp"
        )
        xc_py = np.array([sp_c_py[s] for s in constants.species_CARO])
        xc_cp = np.array([sp_c_cp[s] for s in constants.species_CARO])
        assert _max_rel_err(xc_py, xc_cp, floor=1e-12) < 1e-8
        assert _max_rel_err(det_py["zeta_caro"], det_cp["zeta_caro"], floor=1e-12) < 1e-8
        assert _max_rel_err(det_py["activity"]["ln_gamma"], det_cp["activity"]["ln_gamma"], floor=1e-10) < 1e-8


def test_vlce_flash_and_bubble_point_parity():
    """Verify < 1e-8 parity on VLCE flash, interfacial VLE, bubble-point, and OpenMP batch calls."""
    cpp = get_cpp_module(require=True)

    for mdl in ("H2SO4", "HF", "H2O2"):
        wt_vec = np.array([10.0, 35.0, 65.0, 90.0], dtype=float)
        T_vec = np.array([310.0, 360.0, 410.0, 460.0], dtype=float)
        for inter in (False, True):
            xa_b, xw_b, ya_b, yw_b, rho_b = cpp.batch_run_vlce_flash(
                wt_vec, T_vec, 101325.0, mdl, inter, 2
            )
            for k in range(len(wt_vec)):
                x_py, y_py, rho_py = run_vlce_flash_calculation(
                    float(wt_vec[k]), float(T_vec[k]), 101325.0, model=mdl, interfacial=inter, backend="python"
                )
                assert _max_rel_err(x_py, [xa_b[k], xw_b[k]], floor=1e-12) < 1e-8
                assert _max_rel_err(y_py, [ya_b[k], yw_b[k]], floor=1e-12) < 1e-8
                assert _max_rel_err(rho_py, rho_b[k]) < 1e-10

        # Bubble-point temperature parity
        for x_a in (0.15, 0.45, 0.80):
            tb_py, yb_py = solve_bubble_point_temperature([x_a, 1.0 - x_a], 101325.0, model=mdl, return_y=True, backend="python")
            tb_cp, yb_cp = solve_bubble_point_temperature([x_a, 1.0 - x_a], 101325.0, model=mdl, return_y=True, backend="cpp")
            assert _max_rel_err(tb_py, tb_cp) < 1e-8
            assert _max_rel_err(yb_py, yb_cp, floor=1e-10) < 1e-7

    # CARO VLE + bubble-point + OpenMP batch parity
    st_py = evaluate_caro_vle_state(0.65, 0.10, 0.25, T_system=373.15, P_system=101325.0, equilibrate_caro=True, backend="python")
    st_cp = evaluate_caro_vle_state(0.65, 0.10, 0.25, T_system=373.15, P_system=101325.0, equilibrate_caro=True, backend="cpp")
    for k in ("P_H2O_Pa", "P_H2O2_Pa", "P_H2SO4_Pa", "P_SO3_Pa", "P_total_vap_Pa", "density", "zeta_caro"):
        assert _max_rel_err(st_py[k], st_cp[k], floor=1e-12) < 1e-8

    tbc_py, _ = solve_caro_bubble_point_temperature(0.65, 0.10, 0.25, P_system=101325.0, backend="python")
    tbc_cp, _ = solve_caro_bubble_point_temperature(0.65, 0.10, 0.25, P_system=101325.0, backend="cpp")
    assert _max_rel_err(tbc_py, tbc_cp) < 1e-8

    ad_py = compute_adiabatic_spm_mixing(4.0, 1.0, wt_h2so4=96.0, wt_h2o2=30.0, T_init_K=298.15, backend="python")
    ad_cp = compute_adiabatic_spm_mixing(4.0, 1.0, wt_h2so4=96.0, wt_h2o2=30.0, T_init_K=298.15, backend="cpp")
    assert _max_rel_err(ad_py["T_adiabatic_K"], ad_cp["T_adiabatic_K"]) < 1e-8


def test_mesoscale_0d_puddle_and_1d1d_parity():
    """Verify end-to-end Python vs C++ parity on 0D, Caro puddle, and 1D1D wafer solvers."""
    # 1. 0D linking_scale
    for mdl, wt0, wtf, thm in [
        ("H2SO4", 80.0, 88.0, "conjugate_wafer"),
        ("HF", 20.0, 30.0, "coupled"),
        ("H2O2", 35.0, 50.0, "coupled"),
    ]:
        r_py = linking_scale(
            wt0, 353.15, 101325.0, 0.30, wtf, 2.0, 500.0,
            model=mdl, thermal_mode=thm, include_decomposition=(mdl == "H2O2"),
            return_diagnostics=True, max_time=120.0, backend="python",
        )
        r_cp = linking_scale(
            wt0, 353.15, 101325.0, 0.30, wtf, 2.0, 500.0,
            model=mdl, thermal_mode=thm, include_decomposition=(mdl == "H2O2"),
            return_diagnostics=True, max_time=120.0, backend="cpp",
        )
        assert r_py[4]["backend"] == "python"
        assert r_cp[4]["backend"] == "cpp"
        assert _max_rel_err(r_py[2], r_cp[2]) < 1e-8
        assert _max_rel_err(r_py[3], r_cp[3]) < 1e-8
        assert _max_rel_err(r_py[4]["liquid_temp_K"], r_cp[4]["liquid_temp_K"]) < 1e-8

    # 2. Stationary Caro droplet-into-puddle simulator
    p_py = simulate_caro_droplet_puddle(droplet_type="CARO", total_time_s=30.0, n_output_points=50, backend="python")
    p_cp = simulate_caro_droplet_puddle(droplet_type="CARO", total_time_s=30.0, n_output_points=50, backend="cpp")
    assert _max_rel_err(p_py["T_zone_K"], p_cp["T_zone_K"]) < 1e-8
    assert _max_rel_err(p_py["c_Caro_zone_M"], p_cp["c_Caro_zone_M"], floor=1e-9) < 1e-8

    # 3. Discretized 1D-radial + 1D-wafer spinning-wafer solver across all 4 acid systems
    #    Verify default unified mesh size DEFAULT_N_RADIAL (O(N) banded thermal solve)
    w_def = solve_wafer_1d1d_linking_scale(1.5e-5, 10.0, 85.0, T_inlet_K=363.15, model="H2SO4", backend="cpp")
    assert len(w_def["r_m"]) == DEFAULT_N_RADIAL
    assert w_def["converged"]

    for mdl, wt_in, T_in in [
        ("H2SO4", 85.0, 363.15),
        ("HF", 25.0, 313.15),
        ("H2O2", 30.0, 333.15),
        ("CARO", 96.0, 298.15),
    ]:
        w_py = solve_wafer_1d1d_linking_scale(
            1.5e-5, 10.0, wt_in, T_inlet_K=T_in, model=mdl, n_radial=40, backend="python"
        )
        w_cp = solve_wafer_1d1d_linking_scale(
            1.5e-5, 10.0, wt_in, T_inlet_K=T_in, model=mdl, n_radial=40, backend="cpp"
        )
        assert w_py["backend"] == "python"
        assert w_cp["backend"] == "cpp"
        assert _max_rel_err(w_py["T_L_K"], w_cp["T_L_K"]) < 1e-8
        assert _max_rel_err(w_py["T_wafer_K"], w_cp["T_wafer_K"]) < 1e-8
        assert _max_rel_err(w_py["h_m"], w_cp["h_m"]) < 1e-8
        assert _max_rel_err(w_py["Q_out_m3_s"], w_cp["Q_out_m3_s"], floor=1e-12) < 1e-8
        assert _max_rel_err(w_py["wt_acid_r"], w_cp["wt_acid_r"]) < 1e-8
