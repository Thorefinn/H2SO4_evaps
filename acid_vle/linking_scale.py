import os
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

_ACID_VLE_DIR = os.path.dirname(os.path.abspath(__file__))
_THERMO_PY_SRC = os.path.join(_ACID_VLE_DIR, "thermo", "python", "src")
for _p in (_THERMO_PY_SRC, _ACID_VLE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from acid_vle.thermo.backend import MODEL_ID_MAP, resolve_backend
except ImportError:
    from thermo.backend import MODEL_ID_MAP, resolve_backend

from properties import (
    R,
    get_gas_properties,
    get_liquid_cp,
    get_liquid_viscosity,
    get_surface_tension,
    get_silicon_wafer_properties,
    get_wafer_contact_angle_deg,
    get_liquid_ionic_conductivity,
    get_liquid_diffusivity,
    get_liquid_thermal_conductivity,
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_caro_density,
    calculate_h2o2_decomposition_rate,
    calculate_h2so4_excess_enthalpy,
    calculate_o2_solubility_h2so4,
    calculate_caro_kinetics_and_radicals,
)
from vle_solver import run_vlce_flash_calculation, _evaluate_thermo_state, evaluate_caro_vle_state
from mass_transfer import (
    mass_transfer_coefficient,
    liquid_mass_transfer_coefficient,
    vogt_bubble_mass_transfer_coefficient,
    local_wafer_mass_transfer_coefficient,
    compute_radial_dispersion_and_damkohler,
)
from heat_transfer import (
    STEFAN_BOLTZMANN,
    compute_film_temperature_rhs,
    compute_wafer_0d_temperature_rhs,
    gas_heat_transfer_coefficient,
    local_gas_heat_transfer_coefficient,
    liquid_wafer_heat_transfer_coefficient,
    wafer_backside_heat_transfer_coefficient,
    solve_conjugate_wafer_temperature_1d,
    get_latent_heat_vaporization,
    compute_caro_thermal_sources,
)
from reaction import calculate_caro_equilibrium, calculate_caro_rxn_equi
from utils import water_mole_fraction, h2so4_mole_fraction
from constants import (
    comp_data,
    T_air,
    RH,
    P,
    mol_weight_h2o,
    mol_weight_h2so4,
    mol_weight_hf,
    mol_weight_h2o2,
    mol_weight_h2so5,
    mol_weight_o2,
)

# Unified radial discretization for all 1D steady-state wafer hydrodynamics,
# conjugate silicon wafer conduction, and 1D1D linking-scale simulations.
# On a 300 mm wafer (R = 150 mm), N = 200 yields dr ~= 0.74 mm (matching the
# thin-film shallow-water depth scale h ~ 0.3-1.0 mm while resolving hydraulic
# jumps and Caro reaction zones to < 0.02 C / < 0.1% grid independence).
# Because the coupled 2N x 2N thermal solver uses an O(N) banded matrix, this
# constant can be raised directly (e.g. 500 or 1000+) from this single location.
DEFAULT_N_RADIAL = 200


def linking_scale(
    mass_percentage_H2SO4,
    T_system,
    P_system,
    diameter,
    mass_frac_required,
    dt,
      rpm,
    model="H2SO4",
    solver_method="BDF",
    thickness=0.00025,
    include_acid_evaporation=None,
    mtc_mode="spinning_wafer",
    include_liquid_resistance=True,
    use_stefan_flow=False,
    return_diagnostics=False,
    max_time=1e5,
    include_decomposition=False,
    decomposition_mode="unstabilized_hydrothermal",
    T_air_K=None,
    RH_air=None,
    purge_flow_slpm=50.0,
    thermal_mode="isothermal",
    h_chuck=500.0,
    wafer_backside_mode="free_spinning_air",
    wafer_thickness_m=775e-6,
    n2_gap_m=1.0e-3,
    backend="auto",
):
    """
    0D Rotating-Wafer Thin-Film Evaporation Model (Isothermal, Coupled, Adiabatic,
    or Non-Fixed Conjugate Silicon Wafer).
    Implicitly couples the iso-fugacity VLE thermodynamic model with two-film
    (gas + liquid ion) convective mass transfer and optional latent-heat energy balance
    using an implicit stiff ODE solver (BDF or Radau IIA).

    State vector:
        Isothermal: n(t) = [n_acid(t), n_H2O(t)]  [mol]
        Coupled/Adiabatic: y(t) = [n_acid(t), n_H2O(t), T_L(t)]  [mol, mol, K]
        Conjugate wafer (no fixed wafer T): y(t) = [n_acid(t), n_H2O(t), T_L(t), T_wafer(t)]
    Governing ODEs:
        dn_i / dt = - A * N_i(n(t), T_L(t), P_system)   where A = (pi / 4) * diameter^2
    """
    if solver_method not in ("BDF", "Radau"):
        raise ValueError("solver_method must be 'BDF' or 'Radau' for implicit integration.")
    if thermal_mode not in ("isothermal", "coupled", "adiabatic", "conjugate_wafer"):
        raise ValueError(
            "thermal_mode must be 'isothermal', 'coupled', 'adiabatic', or 'conjugate_wafer'."
        )

    b_mode, cpp_mod = resolve_backend(backend)
    mdl_id = MODEL_ID_MAP.get(str(model).strip().upper(), 0)

    if include_acid_evaporation is None:
        include_acid_evaporation = (model in ("HF", "H2O2"))

    acid_info = comp_data.get(model, comp_data["H2SO4"])
    M_acid = acid_info.get("mol_weight", mol_weight_h2so4)  # kg/mol
    M_H2O = comp_data["H2O"].get("mol_weight", mol_weight_h2o)  # kg/mol
    M_air = comp_data["Air"].get("mol_weight", 0.02896)  # kg/mol

    T_air_eff = float(T_air_K) if T_air_K is not None else float(T_air)
    RH_eff = float(RH_air) if RH_air is not None else float(RH)

    # Exact circular wafer area A = (pi / 4) * d^2 [m^2]
    area = 0.25 * np.pi * (float(diameter) ** 2)

    # 1. Initialize extensive molar inventory [mol] at t = 0 for the actual wafer diameter
    init_state = h2so4_mole_fraction(
        mass_percentage_H2SO4, T_system, thickness=thickness, model=model, diameter=diameter
    )
    n0_moles = np.array([init_state["moles_H2SO4"], init_state["moles_H2O"]], dtype=float)
    init_volume = init_state["volume_m3"]
    effective_wafer_area = max(area, init_volume / max(thickness, 1e-6))

    gas_bulk_mole_frac_H2O = water_mole_fraction(T_air_eff, RH=RH_eff, P_total=P_system)[0]
    gas_bulk_mole_frac_acid = 0.0

    # Chamber purge molar flow rate [mol/s] from SLPM at standard 273.15 K, 101325 Pa
    n_dot_purge_mol_s = max(float(purge_flow_slpm), 1e-3) * (101325.0 * 1e-3 / 60.0) / (R * 273.15)
    m_dot_purge_kg_s = n_dot_purge_mol_s * M_air

    def compute_wt_percent(n_vec):
        n_acid = max(float(n_vec[0]), 0.0)
        n_h2o = max(float(n_vec[1]), 1e-30)
        m_acid = n_acid * M_acid
        m_h2o = n_h2o * M_H2O
        return (m_acid / (m_acid + m_h2o)) * 100.0

    # Check if initial state has positive driving force
    _, y_init, _ = run_vlce_flash_calculation(
        mass_percentage_H2SO4, T_system, P_system, model=model, interfacial=True, backend=b_mode
    )
    has_water_driving = gas_bulk_mole_frac_H2O < y_init[1]
    has_acid_driving = include_acid_evaporation and (gas_bulk_mole_frac_acid < y_init[0])
    if not (has_water_driving or has_acid_driving):
        print("Chemical potential driving force not favorable for mass transfer from liquid to gas.")
        if return_diagnostics:
            return [], [], 0.0, [], {}
        return [], [], 0.0, []

    def evaluate_step_physics(n_vec, T_liq=None):
        T_L = float(np.clip(T_liq if T_liq is not None else T_system, 260.0, 750.0))
        n_acid = max(float(n_vec[0]), 0.0)
        n_h2o = max(float(n_vec[1]), 1e-30)
        n_tot = n_acid + n_h2o
        x_acid = n_acid / n_tot
        x_h2o = n_h2o / n_tot

        wt_curr = compute_wt_percent([n_acid, n_h2o])
        wt_clamped = float(np.clip(wt_curr, 1e-4, 99.99))

        # Solve implicit iso-fugacity VLE at current liquid composition and liquid temperature T_L
        if b_mode == "cpp":
            _, _, gas_mole_frac_acid, gas_mole_frac_H2O, density = cpp_mod.flash_scalar_fast(
                wt_clamped, T_L, P_system, mdl_id, True
            )
            gas_mole_frac_acid = float(gas_mole_frac_acid)
            gas_mole_frac_H2O = float(gas_mole_frac_H2O)
            density = float(density)
        else:
            _, y_interface, density = run_vlce_flash_calculation(
                wt_clamped, T_L, P_system, model=model, interfacial=True, backend="python"
            )
            gas_mole_frac_acid = float(y_interface[0])
            gas_mole_frac_H2O = float(y_interface[1])

        # Instantaneous liquid mass, volume, and film thickness delta(t)
        curr_mass = n_acid * M_acid + n_h2o * M_H2O
        curr_vol = curr_mass / max(density, 100.0)
        curr_thickness = max(curr_vol / effective_wafer_area, 1e-6)

        # Gas-film temperature and molar concentration c_G = P / (R * T_film_gas)
        T_film_gas = 0.5 * (T_L + T_air_eff)
        c_G = P_system / (R * T_film_gas)
        c_L = n_tot / max(curr_vol, 1e-12)
        partition_H2O = (
            (gas_mole_frac_H2O / max(x_h2o, 1e-12)) * (c_G / max(c_L, 1.0))
            if include_liquid_resistance
            else 0.0
        )
        partition_acid = (
            (gas_mole_frac_acid / max(x_acid, 1e-12)) * (c_G / max(c_L, 1.0))
            if include_liquid_resistance
            else 0.0
        )

        mtc_H2O = mass_transfer_coefficient(
            density,
            rpm,
            diameter,
            1.0,
            T_film_gas,
            P_system,
            mode=mtc_mode,
            component="H2O",
            model=model,
            RH=RH_eff,
            wt_percent=wt_clamped,
            film_thickness=curr_thickness if include_liquid_resistance else None,
            partition_m=partition_H2O,
            T_liquid=T_L,
        )
        mtc_acid = mass_transfer_coefficient(
            density,
            rpm,
            diameter,
            1.0,
            T_film_gas,
            P_system,
            mode=mtc_mode,
            component="Acid",
            model=model,
            RH=RH_eff,
            wt_percent=wt_clamped,
            film_thickness=curr_thickness if include_liquid_resistance else None,
            partition_m=partition_acid,
            T_liquid=T_L,
        )

        if use_stefan_flow:
            # Multicomponent stagnant-inert film theory (N_air = 0):
            # Total vapor mole fraction at interface vs. bulk cleanroom air
            y_h2o_eff = min(max(gas_mole_frac_H2O, gas_bulk_mole_frac_H2O), 0.995)
            y_acid_eff = min(max(gas_mole_frac_acid, gas_bulk_mole_frac_acid), 0.995) if include_acid_evaporation else 0.0
            y_vap_int = min(y_h2o_eff + y_acid_eff, 0.995)
            y_vap_bulk = min(gas_bulk_mole_frac_H2O + (gas_bulk_mole_frac_acid if include_acid_evaporation else 0.0), 0.990)
            dy_tot = y_vap_int - y_vap_bulk
            if dy_tot > 1e-12:
                stefan_factor = np.log((1.0 - y_vap_bulk) / (1.0 - y_vap_int)) / dy_tot
            else:
                stefan_factor = 1.0
            driving_H2O = stefan_factor * max(0.0, gas_mole_frac_H2O - gas_bulk_mole_frac_H2O)
            driving_acid = stefan_factor * max(0.0, gas_mole_frac_acid - gas_bulk_mole_frac_acid)
        else:
            driving_H2O = max(0.0, gas_mole_frac_H2O - gas_bulk_mole_frac_H2O)
            driving_acid = max(0.0, gas_mole_frac_acid - gas_bulk_mole_frac_acid)

        mole_flux_H2O = mtc_H2O * c_G * driving_H2O
        mole_flux_acid_raw = mtc_acid * c_G * driving_acid
        mole_flux_acid = mole_flux_acid_raw if include_acid_evaporation else 0.0

        return {
            "T_L": T_L,
            "mass_kg": curr_mass,
            "x_acid": x_acid,
            "x_h2o": x_h2o,
            "wt_curr": wt_curr,
            "wt_clamped": wt_clamped,
            "y_acid": gas_mole_frac_acid,
            "y_h2o": gas_mole_frac_H2O,
            "density": density,
            "thickness_m": curr_thickness,
            "mtc_H2O": mtc_H2O,
            "mtc_acid": mtc_acid,
            "mole_flux_H2O": mole_flux_H2O,
            "mole_flux_acid": mole_flux_acid,
            "mole_flux_acid_diag": mole_flux_acid_raw,
        }

    is_conjugate_0d = (thermal_mode == "conjugate_wafer")
    is_non_isothermal = thermal_mode in ("coupled", "adiabatic", "conjugate_wafer")
    h_chuck_eff = 0.0 if thermal_mode == "adiabatic" else float(h_chuck)
    if is_conjugate_0d:
        y0_state = np.array([n0_moles[0], n0_moles[1], float(T_system), float(T_system)], dtype=float)
    elif is_non_isothermal:
        y0_state = np.array([n0_moles[0], n0_moles[1], float(T_system)], dtype=float)
    else:
        y0_state = n0_moles.copy()

    def ode_rhs(t, state_vec):
        if state_vec[0] + state_vec[1] <= 1e-9:
            return np.zeros_like(state_vec, dtype=float)
        T_curr = state_vec[2] if is_non_isothermal else T_system
        phys = evaluate_step_physics(state_vec[:2], T_liq=T_curr)
        dn_acid_dt = -area * phys["mole_flux_acid"]
        dn_H2O_dt = -area * phys["mole_flux_H2O"]
        r_dec_mol_s = 0.0
        if include_decomposition and model == "H2O2":
            k_dec = (
                cpp_mod.calculate_h2o2_decomposition_rate(
                    phys["T_L"], phys["wt_clamped"], decomposition_mode
                )
                if b_mode == "cpp"
                else calculate_h2o2_decomposition_rate(
                    phys["T_L"], wt_percent=phys["wt_clamped"], mode=decomposition_mode
                )
            )
            r_dec_mol_s = k_dec * max(float(state_vec[0]), 0.0)
            dn_acid_dt -= r_dec_mol_s
            dn_H2O_dt += r_dec_mol_s

        if not is_non_isothermal:
            return np.array([dn_acid_dt, dn_H2O_dt], dtype=float)

        if is_conjugate_0d:
            T_w_curr = float(np.clip(state_vec[3], 240.0, 750.0))
            h_Lw_0d = liquid_wafer_heat_transfer_coefficient(
                phys["T_L"],
                phys["wt_clamped"],
                phys["thickness_m"],
                u_r_m_s=0.0,
                r_m=0.25 * float(diameter),
                model=model,
                rho_L=phys["density"],
            )
            dT_dt = compute_film_temperature_rhs(
                T_L=phys["T_L"],
                T_air_K=T_air_eff,
                T_chuck_K=T_w_curr,
                area_m2=area,
                liquid_mass_kg=phys["mass_kg"],
                wt_percent=phys["wt_clamped"],
                mole_flux_acid=phys["mole_flux_acid"],
                mole_flux_H2O=phys["mole_flux_H2O"],
                rpm=rpm,
                diameter=diameter,
                P_Pa=P_system,
                model=model,
                h_chuck=h_Lw_0d,
                r_decomp_mol_s=r_dec_mol_s,
            )
            dTw_dt = compute_wafer_0d_temperature_rhs(
                T_w=T_w_curr,
                T_L=phys["T_L"],
                T_amb_bot_K=T_air_eff,
                area_m2=area,
                h_Lw=h_Lw_0d,
                rpm=rpm,
                diameter=diameter,
                thickness_Si_m=wafer_thickness_m,
                P_Pa=P_system,
                backside_mode=wafer_backside_mode,
                n2_gap_m=n2_gap_m,
            )
            return np.array([dn_acid_dt, dn_H2O_dt, dT_dt, dTw_dt], dtype=float)

        dT_dt = compute_film_temperature_rhs(
            T_L=phys["T_L"],
            T_air_K=T_air_eff,
            T_chuck_K=T_system,
            area_m2=area,
            liquid_mass_kg=phys["mass_kg"],
            wt_percent=phys["wt_clamped"],
            mole_flux_acid=phys["mole_flux_acid"],
            mole_flux_H2O=phys["mole_flux_H2O"],
            rpm=rpm,
            diameter=diameter,
            P_Pa=P_system,
            model=model,
            h_chuck=h_chuck_eff,
            r_decomp_mol_s=r_dec_mol_s,
        )
        return np.array([dn_acid_dt, dn_H2O_dt, dT_dt], dtype=float)

    # Terminal event 1: Target acid weight percentage reached (upward or downward)
    def target_wt_event(t, state_vec):
        return compute_wt_percent(state_vec[:2]) - mass_frac_required

    target_wt_event.terminal = True
    target_wt_event.direction = 1.0 if mass_frac_required >= mass_percentage_H2SO4 else -1.0

    # Terminal event 2: Gas-liquid equilibrium or complete film dryout reached
    def zero_flux_event(t, state_vec):
        if state_vec[0] + state_vec[1] <= 1e-7 * (n0_moles[0] + n0_moles[1]):
            return -1.0
        rhs = ode_rhs(t, state_vec)
        return (abs(rhs[0]) + abs(rhs[1])) - 1e-12

    zero_flux_event.terminal = True
    zero_flux_event.direction = -1.0

    # 2. Integrate implicitly using BDF or Radau IIA
    sol = solve_ivp(
        ode_rhs,
        t_span=(0.0, max_time),
        y0=y0_state,
        method=solver_method,
        events=[target_wt_event, zero_flux_event],
        dense_output=True,
        rtol=1e-5,
        atol=1e-8,
    )

    t_final = float(sol.t[-1])

    # 3. Sample trajectory at intervals of dt up to t_final
    if dt > 0 and t_final > 0:
        t_eval = np.arange(0.0, t_final, dt)
        if len(t_eval) == 0 or not np.isclose(t_eval[-1], t_final):
            t_eval = np.append(t_eval, t_final)
        n_traj = sol.sol(t_eval)
    else:
        t_eval = sol.t
        n_traj = sol.y

    x_liquid_H2O_plot = []
    x_liquid_H2SO4_plot = []
    mass_percentage_plot = []

    diag_time = []
    diag_exhaust_wt_pct = []
    diag_interfacial_wt_pct = []
    diag_vapor_solute_wt_pct = []
    diag_conductivity = []
    diag_thickness_mm = []
    diag_mtc_H2O = []
    diag_k_L = []
    diag_temp_K = []
    diag_wafer_temp_K = []

    start_idx = 1 if len(t_eval) > 1 else 0
    for idx in range(start_idx, len(t_eval)):
        n_acid_i = max(float(n_traj[0, idx]), 0.0)
        n_h2o_i = max(float(n_traj[1, idx]), 1e-30)
        T_L_i = float(n_traj[2, idx]) if is_non_isothermal else float(T_system)
        T_w_i = float(n_traj[3, idx]) if is_conjugate_0d else float(T_system)
        n_tot_i = n_acid_i + n_h2o_i

        x_acid_i = n_acid_i / n_tot_i
        x_h2o_i = n_h2o_i / n_tot_i
        wt_i = compute_wt_percent([n_acid_i, n_h2o_i])

        x_liquid_H2O_plot.append(x_h2o_i)
        x_liquid_H2SO4_plot.append(x_acid_i)
        mass_percentage_plot.append(wt_i)

        if return_diagnostics:
            phys_i = evaluate_step_physics([n_acid_i, n_h2o_i], T_liq=T_L_i)
            thermo_i = _evaluate_thermo_state(
                x_acid_i, x_h2o_i, phys_i["y_acid"], phys_i["y_h2o"], T_L_i, P_system, model=model, backend=b_mode
            )

            # 1. Actual chamber exhaust wt% (evaporated acid mass rate diluted in chamber purge gas + water vapor)
            m_dot_acid = area * phys_i["mole_flux_acid_diag"] * M_acid
            m_dot_h2o = area * phys_i["mole_flux_H2O"] * M_H2O
            m_dot_total_exhaust = m_dot_purge_kg_s + m_dot_acid + m_dot_h2o
            exhaust_wt_chamber = (
                (m_dot_acid / m_dot_total_exhaust) * 100.0 if m_dot_total_exhaust > 0.0 else 0.0
            )

            # 2. Interfacial gas-film wt% and dry-air-free evaporated vapor wt%
            y_acid_i = phys_i["y_acid"]
            y_h2o_i = phys_i["y_h2o"]
            y_air_i = max(0.0, 1.0 - y_acid_i - y_h2o_i)
            m_vap_acid = y_acid_i * M_acid
            m_vap_h2o = y_h2o_i * M_H2O
            m_vap_air = y_air_i * M_air

            interfacial_wt = (
                (m_vap_acid / (m_vap_acid + m_vap_h2o + m_vap_air)) * 100.0
                if (m_vap_acid + m_vap_h2o + m_vap_air) > 0
                else 0.0
            )
            vapor_wt_solute = (
                (m_vap_acid / (m_vap_acid + m_vap_h2o)) * 100.0
                if (m_vap_acid + m_vap_h2o) > 0
                else 0.0
            )

            kappa_i = (
                cpp_mod.get_liquid_ionic_conductivity(
                    T_L_i,
                    wt_i,
                    x_speciation=thermo_i["x_speciation"],
                    density_kg_m3=phys_i["density"],
                    model=model,
                )
                if b_mode == "cpp"
                else get_liquid_ionic_conductivity(
                    T_L_i,
                    wt_i,
                    x_speciation=thermo_i["x_speciation"],
                    density_kg_m3=phys_i["density"],
                    model=model,
                )
            )
            k_L_i = liquid_mass_transfer_coefficient(
                T_L_i, wt_i, rpm, diameter, film_thickness=phys_i["thickness_m"], model=model
            )

            diag_time.append(float(t_eval[idx]))
            diag_exhaust_wt_pct.append(exhaust_wt_chamber)
            diag_interfacial_wt_pct.append(interfacial_wt)
            diag_vapor_solute_wt_pct.append(vapor_wt_solute)
            diag_conductivity.append(kappa_i)
            diag_thickness_mm.append(phys_i["thickness_m"] * 1000.0)
            diag_mtc_H2O.append(phys_i["mtc_H2O"])
            diag_k_L.append(k_L_i)
            diag_temp_K.append(T_L_i)
            diag_wafer_temp_K.append(T_w_i)

    if return_diagnostics:
        diagnostics = {
            "time_s": np.array(diag_time),
            "liquid_wt_pct": np.array(mass_percentage_plot),
            "exhaust_air_wt_pct": np.array(diag_exhaust_wt_pct),
            "interfacial_gas_wt_pct": np.array(diag_interfacial_wt_pct),
            "vapor_acid_wt_pct": np.array(diag_vapor_solute_wt_pct),
            "ionic_conductivity_S_m": np.array(diag_conductivity),
            "film_thickness_mm": np.array(diag_thickness_mm),
            "mtc_H2O_m_s": np.array(diag_mtc_H2O),
            "k_L_m_s": np.array(diag_k_L),
            "liquid_temp_K": np.array(diag_temp_K),
            "wafer_temp_K": np.array(diag_wafer_temp_K),
            "backend": b_mode,
        }
        return x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot, diagnostics

    return x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot


def simulate_caro_droplet_puddle(
    droplet_type="CARO",
    puddle_volume_mL=1.5,
    puddle_wt_h2so4=96.0,
    T_puddle_init_K=393.15,
    droplet_volume_uL=35.0,
    T_droplet_init_K=298.15,
    droplet_wt_h2o2=30.0,
    droplet_spm_ratio=(2.0, 1.0),
    puddle_diameter_m=0.030,
    P_system=101325.0,
    T_air_K=298.15,
    RH_air=0.01,
    h_substrate=45.0,
    T_substrate_K=None,
    total_time_s=180.0,
    n_output_points=250,
    include_evaporation=True,
    trace_metal_ppm=0.0,
    solver_method="BDF",
    backend="auto",
):
    """
    Stationary (`RPM = 0`) Two-Zone Mesoscale Simulator for Dropping 1 Droplet
    into a Concentrated H2SO4 Puddle (`model='CARO'`).

    Supports TWO physical droplet-into-puddle configurations (strictly `rpm = 0`):
      1. `droplet_type="CARO"` (Default per user specification):
         Drops 1 pre-equilibrated Caro's acid / SPM droplet (`droplet_volume_uL`, prepared at
         `droplet_spm_ratio` H2SO4:H2O2, containing `H2SO5/HSO5-`, residual `H2O2`, `H2SO4`, `H2O`)
         onto a stationary concentrated `H2SO4` puddle (`puddle_volume_mL`, `puddle_wt_h2so4` wt%
         at `T_puddle_init_K`). Tracks hydration + thermal shock, radical generation
         (`OH•`, `SO4•-/HSO4•`, `HO2•`, `1O2`), `H2O2` + `H2SO5` decomposition/re-equilibration,
         dissolved `O2` supersaturation, and vigorous `O2` bubble evolution vs. time.
      2. `droplet_type="H2O2"`:
         Drops 1 aqueous `H2O2` droplet (`droplet_wt_h2o2` wt% H2O2, balance H2O) onto a
         stationary concentrated `H2SO4` puddle (`rpm = 0`). Captures the violent exothermic
         dilution + Caro formation temperature spike (`Zeleznik 1991` partial molar enthalpies),
         rapid `H2SO5` synthesis, free-radical burst, and `O2` micro-bubble eruption (`Vogt 1987`).

    State Vector (11 coupled stiff ODE variables):
      y = [n_S_z, n_P_z, n_C_z, n_W_z, n_O2_aq_z, n_O2_gas_cum, n_rad_cum,
           n_S_b, n_W_b, T_z, T_b]
    """
    rpm_fixed = 0.0  # Stationary puddle (no wafer rotation)
    dtype = str(droplet_type).strip().upper()
    if dtype not in ("CARO", "SPM", "H2O2"):
        raise ValueError("droplet_type must be 'CARO' (or 'SPM') or 'H2O2'.")

    b_mode, cpp_mod = resolve_backend(backend)
    _rho_s = cpp_mod.calculate_h2so4_density if b_mode == "cpp" else calculate_h2so4_density
    _rho_p = cpp_mod.calculate_h2o2_density if b_mode == "cpp" else calculate_h2o2_density
    _rho_c = cpp_mod.calculate_caro_density if b_mode == "cpp" else calculate_caro_density
    _caro_eq = cpp_mod.calculate_caro_equilibrium if b_mode == "cpp" else calculate_caro_equilibrium
    _he_s = cpp_mod.calculate_h2so4_excess_enthalpy if b_mode == "cpp" else calculate_h2so4_excess_enthalpy
    _o2_sol = cpp_mod.calculate_o2_solubility_h2so4 if b_mode == "cpp" else calculate_o2_solubility_h2so4
    _caro_rxn = cpp_mod.calculate_caro_rxn_equi if b_mode == "cpp" else calculate_caro_rxn_equi
    _caro_kin = cpp_mod.calculate_caro_kinetics_and_radicals if b_mode == "cpp" else calculate_caro_kinetics_and_radicals
    _liq_diff = cpp_mod.get_liquid_diffusivity if b_mode == "cpp" else get_liquid_diffusivity
    _liq_k = cpp_mod.get_liquid_thermal_conductivity if b_mode == "cpp" else get_liquid_thermal_conductivity
    _hvap = cpp_mod.get_latent_heat_vaporization if b_mode == "cpp" else get_latent_heat_vaporization
    if b_mode == "cpp":
        _psat_w = cpp_mod.get_psat_water
    else:
        from vapour_pressure import get_psat_water as _psat_w

    T_sub = float(T_substrate_K) if T_substrate_K is not None else float(T_puddle_init_K)
    P_tot = float(P_system)
    area_puddle = 0.25 * np.pi * (max(float(puddle_diameter_m), 2e-3) ** 2)

    # 1. Initialize stationary concentrated H2SO4 puddle inventory [mol]
    V_puddle_m3 = max(float(puddle_volume_mL), 0.05) * 1e-6
    rho_puddle_0 = _rho_s(puddle_wt_h2so4, T_puddle_init_K)
    m_puddle_g = V_puddle_m3 * rho_puddle_0 * 1e3
    ws_pud = float(np.clip(puddle_wt_h2so4, 1.0, 99.9)) / 100.0
    n_S_pud_tot = (m_puddle_g * ws_pud) / 98.079
    n_W_pud_tot = (m_puddle_g * (1.0 - ws_pud)) / 18.01528
    h_puddle_m = max(V_puddle_m3 / area_puddle, 2e-4)

    # Initial prompt impact splash mixes the droplet with ~1.5x droplet volume of adjacent H2SO4 puddle
    V_drop_m3 = max(float(droplet_volume_uL), 0.5) * 1e-9
    f_splash = float(np.clip((1.5 * V_drop_m3) / V_puddle_m3, 0.01, 0.35))
    n_S_splash = f_splash * n_S_pud_tot
    n_W_splash = f_splash * n_W_pud_tot
    n_S_b0 = (1.0 - f_splash) * n_S_pud_tot
    n_W_b0 = (1.0 - f_splash) * n_W_pud_tot

    # 2. Initialize single droplet composition [mol]
    if dtype in ("CARO", "SPM"):
        r_s, r_p = float(droplet_spm_ratio[0]), float(droplet_spm_ratio[1])
        rho_s_d = _rho_s(96.0, T_droplet_init_K)
        rho_p_d = _rho_p(droplet_wt_h2o2, T_droplet_init_K)
        v_frac_s = r_s / max(r_s + r_p, 1e-9)
        v_frac_p = r_p / max(r_s + r_p, 1e-9)
        m_s_d_g = (V_drop_m3 * v_frac_s) * rho_s_d * 1e3
        m_p_d_g = (V_drop_m3 * v_frac_p) * rho_p_d * 1e3
        wp_d = float(np.clip(droplet_wt_h2o2, 1.0, 98.0)) / 100.0
        ns_d_raw = (m_s_d_g * 0.96) / 98.079
        nw_d_raw = (m_s_d_g * 0.04 + m_p_d_g * (1.0 - wp_d)) / 18.01528
        np_d_raw = (m_p_d_g * wp_d) / 34.0147

        # Equilibrate Caro's acid droplet at T_droplet_init_K prior to impact
        _, det_drop = _caro_eq(
            ns_d_raw, np_d_raw, nw_d_raw, T_system=T_droplet_init_K, equilibrate_caro=True, return_details=True
        )
        zeta_d0 = det_drop["zeta_caro"]
        n_C_drop = zeta_d0 * np_d_raw
        n_P_drop = max(np_d_raw - n_C_drop, 0.0)
        n_S_drop = max(ns_d_raw - n_C_drop, 0.0)
        n_W_drop = nw_d_raw + n_C_drop
        x1_drop = ns_d_raw / max(ns_d_raw + nw_d_raw + np_d_raw, 1e-30)
        H_E_drop = (ns_d_raw + nw_d_raw + np_d_raw) * _he_s(
            x1_drop, T_K=T_droplet_init_K, input_is_wt=False
        )["H_E_J_mol"]
    else:
        rho_p_d = _rho_p(droplet_wt_h2o2, T_droplet_init_K)
        m_p_d_g = V_drop_m3 * rho_p_d * 1e3
        wp_d = float(np.clip(droplet_wt_h2o2, 1.0, 98.0)) / 100.0
        n_S_drop = 0.0
        n_C_drop = 0.0
        n_P_drop = (m_p_d_g * wp_d) / 34.0147
        n_W_drop = (m_p_d_g * (1.0 - wp_d)) / 18.01528
        xp_d = n_P_drop / max(n_P_drop + n_W_drop, 1e-30)
        xw_d = 1.0 - xp_d
        u_d = xp_d - xw_d
        H_E_drop = (n_P_drop + n_W_drop) * xw_d * xp_d * (-1017.0 + 85.0 * u_d + 13.0 * (u_d ** 2)) * 4.184

    # Combine droplet + initial splash layer and compute exact post-impact initial zone temperature T_z0
    n_S_z0 = n_S_drop + n_S_splash
    n_P_z0 = n_P_drop
    n_C_z0 = n_C_drop
    n_W_z0 = n_W_drop + n_W_splash

    zel_pud = _he_s(puddle_wt_h2so4, T_K=T_puddle_init_K, input_is_wt=True)
    H_E_splash = (n_S_splash + n_W_splash) * zel_pud["H_E_J_mol"]

    n_S_tot_z0 = n_S_z0 + n_C_z0
    n_solv_z0 = n_W_z0 + 0.62 * n_P_z0
    x1_z0 = n_S_tot_z0 / max(n_S_tot_z0 + n_solv_z0, 1e-30)
    zel_z0 = _he_s(x1_z0, T_K=T_puddle_init_K, input_is_wt=False)
    H_E_z0_after = (n_S_tot_z0 + n_solv_z0) * zel_z0["H_E_J_mol"]
    Q_impact_dil_J = max((H_E_drop + H_E_splash) - H_E_z0_after, 0.0)

    m_drop_kg = (n_S_drop * 98.079 + n_P_drop * 34.0147 + n_C_drop * 114.0784 + n_W_drop * 18.01528) * 1e-3
    m_splash_kg = (n_S_splash * 98.079 + n_W_splash * 18.01528) * 1e-3
    cp_drop = 2650.0 if dtype == "H2O2" else 2050.0
    cp_splash = zel_pud["Cp_J_kg_K"]
    T_mix_sens = (
        m_drop_kg * cp_drop * float(T_droplet_init_K) + m_splash_kg * cp_splash * float(T_puddle_init_K)
    ) / max(m_drop_kg * cp_drop + m_splash_kg * cp_splash, 1e-9)
    cp_z0 = zel_z0["Cp_J_kg_K"]
    T_z0 = float(np.clip(T_mix_sens + Q_impact_dil_J / max((m_drop_kg + m_splash_kg) * cp_z0, 1e-6), 273.15, 510.0))

    V_z0_L = ((m_drop_kg + m_splash_kg) / max(_rho_c(puddle_wt_h2so4, T_z0), 1000.0)) * 1e3
    c_O2_init = _o2_sol(puddle_wt_h2so4, T_K=T_z0, P_O2_Pa=0.2095 * P_tot)
    n_O2_aq_0 = c_O2_init * V_z0_L

    y_bulk_H2O = water_mole_fraction(T_air_K, RH=RH_air, P_total=P_tot)[0]

    def _zone_state(state_vec):
        n_Sz = max(float(state_vec[0]), 0.0)
        n_Pz = max(float(state_vec[1]), 0.0)
        n_Cz = max(float(state_vec[2]), 0.0)
        n_Wz = max(float(state_vec[3]), 1e-18)
        n_O2_aq = max(float(state_vec[4]), 0.0)
        n_O2_gas = max(float(state_vec[5]), 0.0)
        n_rad_cum = max(float(state_vec[6]), 0.0)
        n_Sb = max(float(state_vec[7]), 0.0)
        n_Wb = max(float(state_vec[8]), 0.0)
        Tz = float(np.clip(state_vec[9], 265.0, 560.0))
        Tb = float(np.clip(state_vec[10], 265.0, 560.0))

        m_z_g = max(n_Sz * 98.079 + n_Pz * 34.0147 + n_Cz * 114.0784 + n_Wz * 18.01528, 1e-12)
        m_z_kg = m_z_g * 1e-3
        wt_s_z = (n_Sz * 98.079 / m_z_g) * 100.0
        wt_p_z = (n_Pz * 34.0147 / m_z_g) * 100.0
        wt_c_z = (n_Cz * 114.0784 / m_z_g) * 100.0
        rho_z = _rho_c(wt_s_z, Tz, wt_peroxide=wt_p_z, wt_caro=wt_c_z)
        V_z_m3 = m_z_kg / max(rho_z, 800.0)
        V_z_L = max(V_z_m3 * 1e3, 1e-12)

        n_S_equiv = n_Sz + n_Cz
        n_W_equiv = max(n_Wz - n_Cz + n_Pz, 1e-18)
        wt_backbone = (n_S_equiv * 98.079 / max(n_S_equiv * 98.079 + n_W_equiv * 18.01528, 1e-30)) * 100.0

        c_S = n_Sz / V_z_L
        c_P = n_Pz / V_z_L
        c_C = n_Cz / V_z_L
        c_W = n_Wz / V_z_L
        c_O2 = n_O2_aq / V_z_L

        k_rxn = _caro_rxn(Tz)
        xs_eq = n_S_equiv / max(n_S_equiv + n_W_equiv, 1e-30)
        K_eq_app = k_rxn["K2_ermakov"] * np.exp(14.8 * xs_eq + 4.5 * (xs_eq ** 2))

        kin = _caro_kin(
            Tz,
            c_H2SO4_M=c_S,
            c_H2O2_M=c_P,
            c_Caro_M=c_C,
            c_H2O_M=c_W,
            wt_h2so4_eq=wt_backbone,
            K_eq_app=K_eq_app,
            pH_eff=-1.0,
            trace_metal_ppm=trace_metal_ppm,
        )

        R_caro_net = kin["r_caro_net_M_s"] * V_z_L
        R_hom_C = kin["r_hom_Caro_M_s"] * V_z_L
        R_dec_P = kin["r_dec_H2O2_M_s"] * V_z_L
        R_cross = kin["r_cross_M_s"] * V_z_L
        R_BE = kin["r_BallEdwards_M_s"] * V_z_L
        R_O2_gen = kin["r_O2_gen_M_s"] * V_z_L
        R_rad_init = kin["r_radical_init_M_s"] * V_z_L

        r_zone = max((0.75 * V_z_m3 / np.pi) ** (1.0 / 3.0), 5e-4)
        A_zone_top = min(np.pi * (r_zone ** 2) * 1.35, area_puddle)
        A_zone_lat = 2.0 * np.pi * r_zone * min(h_puddle_m, 2.0 * r_zone)

        c_O2_sat = _o2_sol(wt_backbone, T_K=Tz, P_O2_Pa=P_tot)
        supersat_O2 = c_O2 / max(c_O2_sat, 1e-9)
        if c_O2 > c_O2_sat:
            k_nuc = 3.5 * max(supersat_O2 - 1.15, 0.0) ** 1.5 + 0.08
            R_O2_bubble = k_nuc * (c_O2 - c_O2_sat) * V_z_L
        else:
            R_O2_bubble = 0.0

        v_gas_O2 = (R_O2_bubble * R * Tz / P_tot) / max(A_zone_top, 1e-8)
        vogt = vogt_bubble_mass_transfer_coefficient(
            Tz, wt_backbone, v_gas_O2, film_thickness=h_puddle_m, rho_L=rho_z, model="CARO"
        )

        D_L_z = _liq_diff(Tz, wt_backbone, model="H2SO4")
        k_entrain = (1.8 * D_L_z / max(r_zone, 5e-4)) * vogt["enhancement_factor"]
        v_entrain_m3_s = k_entrain * A_zone_lat
        m_b_g = n_Sb * 98.079 + n_Wb * 18.01528
        if m_b_g > 1e-9:
            wt_b = (n_Sb * 98.079 / m_b_g) * 100.0
            rho_b = _rho_s(wt_b, Tb)
            V_b_m3 = (m_b_g * 1e-3) / max(rho_b, 800.0)
            frac_rate_b = min(v_entrain_m3_s / max(V_b_m3, 1e-12), 2.5)
            dn_S_ent = frac_rate_b * n_Sb
            dn_W_ent = frac_rate_b * n_Wb
        else:
            wt_b = puddle_wt_h2so4
            rho_b = rho_puddle_0
            V_b_m3 = 0.0
            dn_S_ent = 0.0
            dn_W_ent = 0.0

        N_evap_W = 0.0
        N_evap_P = 0.0
        if include_evaporation and A_zone_top > 1e-10:
            T_fg = 0.5 * (Tz + T_air_K)
            c_G = P_tot / (R * T_fg)
            k_G_w = mass_transfer_coefficient(
                rho_z, rpm_fixed, puddle_diameter_m, 1.0, T_fg, P_tot,
                mode="spinning_wafer", component="H2O", model="H2SO4", RH=RH_air, wt_percent=wt_backbone
            )
            k_G_p = mass_transfer_coefficient(
                rho_z, rpm_fixed, puddle_diameter_m, 1.0, T_fg, P_tot,
                mode="spinning_wafer", component="Acid", model="H2O2", RH=RH_air, wt_percent=wt_backbone
            )
            a_w_est = float(np.clip((1.0 - xs_eq) * np.exp(-14.5 * (xs_eq ** 1.35)), 1e-7, 1.0))
            P_w_int = a_w_est * _psat_w(Tz)
            KH_p_T = 6.5e3 * np.exp((62000.0 / R) * ((1.0 / Tz) - (1.0 / 298.15)))
            P_p_int = (c_P / max(KH_p_T, 1e-3)) * 101325.0
            P_vap_sum = P_w_int + P_p_int
            y_w_int = min(P_w_int / P_tot, 0.98)
            y_p_int = min(P_p_int / P_tot, 0.95)

            # Convective diffusion + O2 bubble stripping + superheat boiling flash when P_vap_sum > P_tot:
            N_flash_tot = 0.0
            if P_vap_sum > P_tot:
                N_flash_tot = A_zone_top * 0.18 * ((P_vap_sum - P_tot) / P_tot) * (V_z_m3 / max(A_zone_top, 1e-8)) * 4.5e4
            f_w_vap = P_w_int / max(P_vap_sum, 1e-12)
            f_p_vap = P_p_int / max(P_vap_sum, 1e-12)
            N_evap_W = A_zone_top * k_G_w * c_G * max(y_w_int - y_bulk_H2O, 0.0) + R_O2_bubble * (y_w_int / max(1.0 - y_w_int, 0.05)) + N_flash_tot * f_w_vap
            N_evap_P = A_zone_top * k_G_p * c_G * max(y_p_int, 0.0) + R_O2_bubble * y_p_int + N_flash_tot * f_p_vap

        therm = compute_caro_thermal_sources(
            Tz,
            wt_h2so4_backbone=wt_backbone,
            r_caro_net_mol_s=R_caro_net,
            r_dec_H2O2_mol_s=R_dec_P,
            r_hom_Caro_mol_s=R_hom_C,
            r_cross_mol_s=R_cross,
            r_BE_mol_s=R_BE,
            dn_water_entrained_mol_s=dn_W_ent,
            dn_h2so4_entrained_mol_s=dn_S_ent,
            wt_entrained_source=wt_b,
            backend=b_mode,
        )

        k_cond_L = _liq_k(Tz, wt_backbone, model="H2SO4")
        h_zone_bulk = (2.0 * k_cond_L / max(r_zone, 5e-4)) * (1.0 + 0.55 * (vogt["enhancement_factor"] - 1.0))
        cp_b = _he_s(wt_b, T_K=Tb, input_is_wt=True)["Cp_J_kg_K"]
        q_entrain_sens = ((dn_S_ent * 98.079 + dn_W_ent * 18.01528) * 1e-3) * cp_b * (Tb - Tz)
        q_cond_zb = h_zone_bulk * A_zone_lat * (Tb - Tz)

        h_G_top = gas_heat_transfer_coefficient(rpm_fixed, puddle_diameter_m, 0.5 * (Tz + T_air_K), P_Pa=P_tot)
        q_gas_z = h_G_top * A_zone_top * (T_air_K - Tz)
        q_sub_z = float(h_substrate) * A_zone_top * (T_sub - Tz)
        q_evap_z = N_evap_W * _hvap("H2O", Tz) + N_evap_P * _hvap("H2O2", Tz)

        dTz_dt = (therm["Q_total_W"] + q_entrain_sens + q_cond_zb + q_gas_z + q_sub_z - q_evap_z) / max(
            m_z_kg * therm["Cp_J_kg_K"], 1e-6
        )

        m_b_kg = m_b_g * 1e-3
        if m_b_kg > 1e-8:
            A_b_top = max(area_puddle - A_zone_top, 0.0)
            q_gas_b = h_G_top * A_b_top * (T_air_K - Tb)
            q_sub_b = float(h_substrate) * A_b_top * (T_sub - Tb)
            dTb_dt = (-q_cond_zb + q_gas_b + q_sub_b) / max(m_b_kg * cp_b, 1e-6)
        else:
            dTb_dt = 0.0

        dn_Sz_dt = -R_caro_net + R_hom_C + R_cross + R_BE + dn_S_ent
        dn_Pz_dt = -R_caro_net - R_dec_P - R_cross - N_evap_P
        dn_Cz_dt = +R_caro_net - R_hom_C - R_cross - R_BE
        dn_Wz_dt = +R_caro_net + R_dec_P + R_cross + dn_W_ent - N_evap_W
        dn_O2_aq_dt = R_O2_gen - R_O2_bubble
        dn_O2_gas_dt = R_O2_bubble
        dn_rad_cum_dt = R_rad_init
        dn_Sb_dt = -dn_S_ent
        dn_Wb_dt = -dn_W_ent

        rhs = np.array([
            dn_Sz_dt, dn_Pz_dt, dn_Cz_dt, dn_Wz_dt,
            dn_O2_aq_dt, dn_O2_gas_dt, dn_rad_cum_dt,
            dn_Sb_dt, dn_Wb_dt, dTz_dt, dTb_dt,
        ], dtype=float)

        return rhs, {
            "V_zone_uL": V_z_L * 1e6,
            "wt_backbone_zone": wt_backbone,
            "c_H2SO4_M": c_S,
            "c_H2O2_M": c_P,
            "c_Caro_M": c_C,
            "c_H2O_M": c_W,
            "c_O2_aq_M": c_O2,
            "c_O2_sat_M": c_O2_sat,
            "O2_supersaturation": supersat_O2,
            "R_O2_bubble_mol_s": R_O2_bubble,
            "v_gas_O2_m_s": v_gas_O2,
            "vogt_enhancement": vogt["enhancement_factor"],
            "k_L_eff_m_s": vogt["k_L_eff_m_s"],
            "Q_chem_dil_W": therm["Q_total_W"],
            "kinetics": kin,
        }

    y0 = np.array([
        n_S_z0, n_P_z0, n_C_z0, n_W_z0,
        n_O2_aq_0, 0.0, 0.0,
        n_S_b0, n_W_b0, T_z0, float(T_puddle_init_K),
    ], dtype=float)

    sol = solve_ivp(
        lambda t, y: _zone_state(y)[0],
        t_span=(0.0, float(total_time_s)),
        y0=y0,
        method=solver_method,
        dense_output=True,
        rtol=1e-6,
        atol=1e-10,
    )

    t_early = np.geomspace(1e-3, min(2.0, 0.2 * total_time_s), max(n_output_points // 3, 25))
    t_late = np.linspace(t_early[-1], float(total_time_s), max(n_output_points - len(t_early), 30))
    t_grid = np.unique(np.concatenate(([0.0], t_early, t_late)))
    y_traj = sol.sol(t_grid)

    n_pts = len(t_grid)
    c_Caro_arr = np.zeros(n_pts)
    c_H2O2_arr = np.zeros(n_pts)
    c_H2SO4_arr = np.zeros(n_pts)
    c_OH_arr = np.zeros(n_pts)
    c_SO4_rad_arr = np.zeros(n_pts)
    c_HO2_rad_arr = np.zeros(n_pts)
    c_1O2_arr = np.zeros(n_pts)
    O2_supersat_arr = np.zeros(n_pts)
    O2_bubble_rate_uL_s = np.zeros(n_pts)
    vogt_E_arr = np.zeros(n_pts)
    V_zone_uL_arr = np.zeros(n_pts)
    Q_chem_W_arr = np.zeros(n_pts)
    HSO5_frac_arr = np.zeros(n_pts)

    for i in range(n_pts):
        yi = y_traj[:, i]
        _, diag = _zone_state(yi)
        kin_i = diag["kinetics"]
        c_Caro_arr[i] = diag["c_Caro_M"]
        c_H2O2_arr[i] = diag["c_H2O2_M"]
        c_H2SO4_arr[i] = diag["c_H2SO4_M"]
        c_OH_arr[i] = kin_i["c_OH_rad_M"]
        c_SO4_rad_arr[i] = kin_i["c_SO4_rad_M"]
        c_HO2_rad_arr[i] = kin_i["c_HO2_rad_M"]
        c_1O2_arr[i] = kin_i["c_1O2_M"]
        O2_supersat_arr[i] = diag["O2_supersaturation"]
        O2_bubble_rate_uL_s[i] = (diag["R_O2_bubble_mol_s"] * R * max(yi[9], 273.15) / P_tot) * 1e9
        vogt_E_arr[i] = diag["vogt_enhancement"]
        V_zone_uL_arr[i] = diag["V_zone_uL"]
        Q_chem_W_arr[i] = diag["Q_chem_dil_W"]
        HSO5_frac_arr[i] = 1.0 - kin_i["f_molecular_H2SO5"]

    n_O2_gas_mol = np.maximum(y_traj[5, :], 0.0)
    V_O2_gas_uL = (n_O2_gas_mol * R * np.maximum(y_traj[9, :], 273.15) / P_tot) * 1e9

    return {
        "rpm": 0.0,
        "droplet_type": dtype,
        "time_s": t_grid,
        "T_zone_K": y_traj[9, :],
        "T_zone_C": y_traj[9, :] - 273.15,
        "T_puddle_K": y_traj[10, :],
        "T_puddle_C": y_traj[10, :] - 273.15,
        "n_H2SO4_zone_mol": np.maximum(y_traj[0, :], 0.0),
        "n_H2O2_zone_mol": np.maximum(y_traj[1, :], 0.0),
        "n_Caro_zone_mol": np.maximum(y_traj[2, :], 0.0),
        "n_H2O_zone_mol": np.maximum(y_traj[3, :], 0.0),
        "n_O2_aq_mol": np.maximum(y_traj[4, :], 0.0),
        "n_O2_gas_cum_mol": n_O2_gas_mol,
        "V_O2_gas_cum_uL": V_O2_gas_uL,
        "n_radicals_cum_mol": np.maximum(y_traj[6, :], 0.0),
        "c_H2SO4_zone_M": c_H2SO4_arr,
        "c_H2O2_zone_M": c_H2O2_arr,
        "c_Caro_zone_M": c_Caro_arr,
        "c_OH_rad_M": c_OH_arr,
        "c_SO4_rad_M": c_SO4_rad_arr,
        "c_HO2_rad_M": c_HO2_rad_arr,
        "c_1O2_M": c_1O2_arr,
        "O2_supersaturation": O2_supersat_arr,
        "O2_bubble_rate_uL_s": O2_bubble_rate_uL_s,
        "vogt_k_L_enhancement": vogt_E_arr,
        "V_zone_uL": V_zone_uL_arr,
        "Q_chem_dil_W": Q_chem_W_arr,
        "HSO5_ionic_fraction": HSO5_frac_arr,
        "backend": b_mode,
    }


# ==============================================================================
# Exact Kármán-Pohlhausen Shallow-Water Solver of Ipatova, Smirnov & Mogilevskiy
# (2021, J. Fluid Mech. 927, A24) Across Flow Regimes I, II, III, and IV
# ==============================================================================

IPATOVA_C1 = 6.0 / 5.0
IPATOVA_C2 = 3.0
IPATOVA_C3 = 17.0 / 14.0
IPATOVA_C4 = 5.0 / 2.0
IPATOVA_C5 = 155.0 / 126.0
IPATOVA_W2 = IPATOVA_C1 / IPATOVA_C2          # 2/5 = 0.4
IPATOVA_A = 14.0 / 17.0                       # 4 * C4 * C1 / (C3 * C2)
IPATOVA_B1 = 56.0 / 17.0                      # 4 / C3
IPATOVA_B2 = 8680.0 / 2601.0                  # 4 * C5 / C3^2
IPATOVA_VM = -68.0 / 175.0                    # Physical non-counter-rotation lower bound v_m


def classify_ipatova_fixed_point(omega, r_star):
    """
    Classifies a sonic fixed point (r_*, u_* = r_*^(-1/3), v_*) of Ipatova et al.
    (2021) Eqs. (3.14)-(3.18) on the (r_*, omega) plane into 'focus', 'node',
    'saddle', or 'none'.
    """
    omega = float(omega)
    r_star = float(r_star)
    if r_star <= 0.0:
        return {"exists": False, "type": "none", "v_star": None}
    if omega <= 1.0e-12:
        if abs(r_star - 1.0) < 1.0e-6:
            return {"exists": True, "type": "focus", "v_star": 0.0}
        return {"exists": False, "type": "none", "v_star": None}

    rhs_term = 1.0 - (1.0 - (r_star ** (-8.0 / 3.0))) / (omega ** 2)
    disc_v = (IPATOVA_B1 ** 2) - 4.0 * IPATOVA_B2 * rhs_term
    if disc_v < 0.0:
        return {"exists": False, "type": "none", "v_star": None}

    v_plus = (-IPATOVA_B1 + np.sqrt(disc_v)) / (2.0 * IPATOVA_B2)
    if not (IPATOVA_VM <= v_plus <= 1.0e-9):
        return {"exists": False, "type": "none", "v_star": float(v_plus)}

    L_val = IPATOVA_B1 + 2.0 * IPATOVA_B2 * v_plus
    # Exact Jacobian of Eq. (2.61c) at u_* = r_*^(-1/3): u_* * r_*^3 = r_*^(8/3)
    M_val = 1.0 + 2.0 * v_plus + IPATOVA_A * v_plus * (r_star ** (8.0 / 3.0))
    a1 = 3.0 * (r_star ** (8.0 / 3.0))
    a0 = 8.0 + 3.0 * (omega ** 2) * M_val * L_val * (r_star ** (8.0 / 3.0))
    disc_lam = (a1 ** 2) - 4.0 * a0
    if disc_lam < 0.0:
        fp_type = "focus"
    elif a0 >= 0.0:
        fp_type = "node"
    else:
        fp_type = "saddle"
    return {
        "exists": True,
        "type": fp_type,
        "v_star": float(v_plus),
        "a1": float(a1),
        "a0": float(a0),
    }


def ipatova_2021_simplified_static_jump(Re_ip, Gamma_kap, b_param=0.75, bohr_scale=False):
    """
    Solves Ipatova, Smirnov & Mogilevskiy (2021) Eqs. (2.46) & (4.9a,b) for the
    dimensionless hydraulic-jump radius r_j on a static disk for high-Kapitza liquids
    (Figure 12):
        3 / r_j^4 = 0.5 * h_f^2 + Bo^-1 * h_f / r_j,   h_f = b * sqrt(Bo^-1 / eps).
    """
    Re_v = max(float(Re_ip), 1.0e-3)
    Gam_v = max(float(Gamma_kap), 0.0)
    eps = Re_v ** (-1.0)
    Bo1_inv = Gam_v * (Re_v ** (-7.0 / 3.0))
    inv_Bo = Bo1_inv * ((IPATOVA_C2 ** 0.125) / (IPATOVA_C1 ** 0.5))
    beta_scale = (IPATOVA_C1 ** 0.5) * (IPATOVA_C2 ** (-3.0 / 8.0))
    if inv_Bo <= 1.0e-12:
        rj_rescaled = float(6.0 ** 0.25)
        return float(beta_scale * rj_rescaled) if bohr_scale else rj_rescaled
    hf = float(b_param) * np.sqrt(inv_Bo / eps)

    def _f(rj):
        return (3.0 / (rj ** 4)) - (0.5 * (hf ** 2) + inv_Bo * hf / rj)

    rj_rescaled = float(brentq(_f, 1.0e-3, 10.0))
    return float(beta_scale * rj_rescaled) if bohr_scale else rj_rescaled


def solve_ipatova_2021_ode(
    omega,
    r_s=0.3,
    u_s=7.0,
    v_s=IPATOVA_VM,
    r_f=15.0,
    inv_Bo=0.0,
    eps=0.01,
    b_rim=1.0,
    n_out=400,
):
    """
    Exact numerical solver of the steady axisymmetric viscous shallow-water ODE
    system of Ipatova, Smirnov & Mogilevskiy (2021, J. Fluid Mech. 927, A24,
    Eqs. 2.56-2.62, 2.57, and 4.1) across all four flow regimes:

      - Regime I   (0 <= omega < 1): Supercritical -> Hydraulic Jump at r_j -> Subcritical
      - Regime II  (1 <= omega < omega_*): Supercritical -> Hydraulic Jump at r_j ->
                   Subcritical [r_j, r_t] -> Continuous Saddle Sonic Transition at r_t -> Supercritical
      - Regime III (omega_* <= omega < omega_**): Continuous Supercritical -> Subcritical -> Supercritical (Delta h = 0)
      - Regime IV  (omega >= omega_**): Globally Supercritical Continuous Flow (Fr_r > 1 everywhere)

    Parameters use the rescaled dimensionless variables (r, u, v, h, omega, Bo^-1)
    of Section 2.6.2 (Eqs. 2.52-2.57).
    """
    om = max(float(omega), 0.0)
    rs = float(r_s)
    us = float(u_s)
    vs = float(np.clip(v_s, -1.0, 0.0))
    rf = float(r_f)
    inv_bo = max(float(inv_Bo), 0.0)
    eps_v = max(float(eps), 1.0e-6)

    def _rhs_s(s, y):
        r, u, v = y
        Kv = 1.0 + IPATOVA_B1 * v + IPATOVA_B2 * v * v
        return [
            (u ** 3) * (r ** 2) - r,
            u - (u ** 5) * (r ** 4) + (om ** 2) * (u ** 2) * (r ** 3) * Kv,
            -((u ** 3) * r - 1.0) * (1.0 + 2.0 * v + IPATOVA_A * v * u * (r ** 3)),
        ]

    def _ev_sonic_in(s, y):
        return (y[1] ** 3) * y[0] - (1.0 + 1.0e-7)

    _ev_sonic_in.terminal = True
    _ev_sonic_in.direction = -1

    def _ev_rf(s, y):
        return y[0] - rf

    _ev_rf.terminal = True
    _ev_rf.direction = 1

    sol_in = solve_ivp(
        _rhs_s,
        [0.0, 35.0],
        [rs, us, vs],
        method="LSODA",
        events=[_ev_sonic_in, _ev_rf],
        rtol=1.0e-7,
        atol=1.0e-9,
    )
    r_in, u_in, v_in = sol_in.y[0], sol_in.y[1], sol_in.y[2]

    # Regime IV: globally supercritical all the way to r_f
    if len(sol_in.t_events[1]) > 0:
        r_grid = np.linspace(rs, rf, int(max(n_out, 100)))
        u_grid = np.interp(r_grid, r_in, u_in)
        v_grid = np.interp(r_grid, r_in, v_in)
        h_grid = 1.0 / np.maximum(r_grid * u_grid, 1.0e-15)
        Fr_grid = (u_grid ** 3) * r_grid

        # Locate local supercritical maxima r_j^IV (h peak) and r_sync (u peak after trough) per Section 4.4
        dh_sign = np.diff(h_grid)
        rj_iv = None
        for idx in range(2, len(dh_sign) - 1):
            if dh_sign[idx - 1] > 0.0 and dh_sign[idx] <= 0.0:
                rj_iv = float(r_grid[idx])
                break
        du_sign = np.diff(u_grid)
        r_sync = None
        found_trough = False
        for idx in range(2, len(du_sign) - 1):
            if du_sign[idx - 1] < 0.0 and du_sign[idx] >= 0.0:
                found_trough = True
            elif found_trough and du_sign[idx - 1] > 0.0 and du_sign[idx] <= 0.0:
                r_sync = float(r_grid[idx])
                break

        return {
            "regime": "IV",
            "converged": True,
            "omega": om,
            "inv_Bo": inv_bo,
            "r": r_grid,
            "u": u_grid,
            "v": v_grid,
            "h": h_grid,
            "Fr_r": Fr_grid,
            "r_j": None,
            "delta_h": 0.0,
            "r_t": None,
            "r_j_IV": rj_iv,
            "r_sync": r_sync,
        }

    r_end, u_end, v_end = float(r_in[-1]), float(u_in[-1]), float(v_in[-1])
    K_end = 1.0 + IPATOVA_B1 * v_end + IPATOVA_B2 * v_end * v_end
    du_ds_end = u_end - (u_end ** 5) * (r_end ** 4) + (om ** 2) * (u_end ** 2) * (r_end ** 3) * K_end
    is_node_III = (om > 1.0) and (len(sol_in.t_events[0]) == 0 or abs(du_ds_end) < 2.5e-3)

    def _integrate_v_full(r0_v, v0_v, r_rt_v, r_u_arr, u_arr):
        res_v = np.empty_like(r_v_grid)
        m_pre = r_v_grid <= r0_v
        res_v[m_pre] = np.interp(r_v_grid[m_pre], r_in, v_in)
        if np.all(m_pre):
            return res_v

        def _rhs_v(rv, yv):
            vc = float(np.clip(yv[0], -1.0, 0.0))
            uu = float(np.interp(rv, r_u_arr, u_arr)) if rv <= r_rt_v else (rv ** (-1.0 / 3.0))
            return [-(2.0 * vc + 1.0) / rv - IPATOVA_A * vc * uu * (rv ** 2)]

        sv = solve_ivp(
            _rhs_v,
            [r0_v, rf],
            [v0_v],
            method="LSODA",
            dense_output=True,
            rtol=1.0e-6,
            atol=1.0e-8,
        )
        res_v[~m_pre] = np.clip(sv.sol(r_v_grid[~m_pre])[0], -1.0, 0.0)
        return res_v

    r_v_grid = np.linspace(rs, rf, 600)
    v_o_grid = _integrate_v_full(r_end, v_end, r_end, r_in, u_in)

    r_j = None
    r_right = rf
    r_sub = np.array([rs, rf])
    u_sub = np.array([1.0, rf ** (-1.0 / 3.0)])
    r_sup2 = np.array([], dtype=float)
    u_sup2 = np.array([], dtype=float)
    v_sup2 = np.array([], dtype=float)
    converged = False

    def _integrate_sup2_from_saddle(rt_s, vv_s):
        L_s = IPATOVA_B1 + 2.0 * IPATOVA_B2 * vv_s
        M_s = 1.0 + 2.0 * vv_s + IPATOVA_A * vv_s * (rt_s ** (8.0 / 3.0))
        a1_s = 3.0 * (rt_s ** (8.0 / 3.0))
        a0_s = 8.0 + 3.0 * (om ** 2) * M_s * L_s * (rt_s ** (8.0 / 3.0))
        disc_s = max(a1_s * a1_s - 4.0 * a0_s, 0.0)
        lam_p = 0.5 * (-a1_s + np.sqrt(disc_s))
        dr_f = min(1.0e-3, 0.25 * max(rf - rt_s, 1.0e-5))
        du_f = ((lam_p - 1.0) / (3.0 * (rt_s ** (4.0 / 3.0)))) * dr_f
        r_f0 = rt_s + dr_f
        u_f0 = max((rt_s ** (-1.0 / 3.0)) + du_f, 1.0005 * (r_f0 ** (-1.0 / 3.0)))

        def _rhs_r_sup2(rv, y):
            uv, vv = y
            vv_c = float(np.clip(vv, -1.0, 0.0))
            Kv = 1.0 + IPATOVA_B1 * vv_c + IPATOVA_B2 * vv_c * vv_c
            denom_r = max(rv * ((uv ** 3) * rv - 1.0), 1.0e-9)
            du_dr = (uv - (uv ** 5) * (rv ** 4) + (om ** 2) * (uv ** 2) * (rv ** 3) * Kv) / denom_r
            dv_dr = -(2.0 * vv_c + 1.0) / rv - IPATOVA_A * vv_c * uv * (rv ** 2)
            return [du_dr, dv_dr]

        r_eval_s2 = np.linspace(r_f0, rf, 250)
        sol_s2 = solve_ivp(
            _rhs_r_sup2,
            [r_f0, rf],
            [u_f0, vv_s],
            method="LSODA",
            t_eval=r_eval_s2,
            rtol=1.0e-7,
            atol=1.0e-9,
        )
        return (
            np.insert(sol_s2.t, 0, rt_s),
            np.insert(sol_s2.y[0], 0, rt_s ** (-1.0 / 3.0)),
            np.insert(np.clip(sol_s2.y[1], -1.0, 0.0), 0, vv_s),
        )

    for _it in range(35):
        if om < 1.0:
            r_right = rf
            if inv_bo > 0.0 and float(b_rim) > 0.0:
                h_f = max(float(b_rim) * np.sqrt(inv_bo / eps_v), (rf ** (-2.0 / 3.0)) / 0.999)
                u_right = 1.0 / (rf * h_f)
            else:
                u_right = 0.999 * (rf ** (-1.0 / 3.0))
            r_init_sub = r_right
        else:
            Kv_arr = 1.0 + IPATOVA_B1 * v_o_grid + IPATOVA_B2 * (v_o_grid ** 2)
            f_vals = (r_v_grid ** (-8.0 / 3.0)) - (1.0 - (om ** 2) * Kv_arr)
            idx0 = int(np.searchsorted(r_v_grid, max(1.0, rs + 0.05)))
            rt_found = None
            # Select the outer saddle crossing (< 0 to > 0, where a0 < 0 and lambda_+ > 0)
            for k in range(len(r_v_grid) - 2, idx0 - 1, -1):
                if f_vals[k] <= 0.0 and f_vals[k + 1] >= 0.0:
                    def _f_rt(rt_val):
                        vv = float(np.interp(rt_val, r_v_grid, v_o_grid))
                        Kv = 1.0 + IPATOVA_B1 * vv + IPATOVA_B2 * vv * vv
                        return (rt_val ** (-8.0 / 3.0)) - (1.0 - (om ** 2) * Kv)

                    rt_found = float(brentq(_f_rt, r_v_grid[k], r_v_grid[k + 1]))
                    break

            if rt_found is None or rt_found >= rf:
                r_right = rf
                r_init_sub = rf
                u_right = 0.999 * (rf ** (-1.0 / 3.0))
            else:
                r_right = rt_found
                vv_t = float(np.interp(r_right, r_v_grid, v_o_grid))
                L_t = IPATOVA_B1 + 2.0 * IPATOVA_B2 * vv_t
                M_t = 1.0 + 2.0 * vv_t + IPATOVA_A * vv_t * (r_right ** (8.0 / 3.0))
                a1 = 3.0 * (r_right ** (8.0 / 3.0))
                a0 = 8.0 + 3.0 * (om ** 2) * M_t * L_t * (r_right ** (8.0 / 3.0))
                disc = max(a1 * a1 - 4.0 * a0, 0.0)
                lam_pos = 0.5 * (-a1 + np.sqrt(disc))
                dr_step = -2.0e-3
                du_step = ((lam_pos - 1.0) / (3.0 * (r_right ** (4.0 / 3.0)))) * dr_step
                r_init_sub = r_right + dr_step
                u_right = min(
                    (r_right ** (-1.0 / 3.0)) + du_step,
                    0.99999 * (r_init_sub ** (-1.0 / 3.0)),
                )

        def _rhs_sub(s, y):
            r, u = y
            r_c = min(max(float(r), 0.05), rf * 1.5)
            u_c = min(max(float(u), 0.0), 500.0)
            vv = float(np.interp(r_c, r_v_grid, v_o_grid))
            Kv = 1.0 + IPATOVA_B1 * vv + IPATOVA_B2 * vv * vv
            return [
                (u_c ** 3) * (r_c ** 2) - r_c,
                u_c - (u_c ** 5) * (r_c ** 4) + (om ** 2) * (u_c ** 2) * (r_c ** 3) * Kv,
            ]

        def _ev_sub_sonic(s, y):
            if r_init_sub < r_right and y[0] > r_right - 0.03:
                return -0.01
            return (y[1] ** 3) * y[0] - 0.99995

        _ev_sub_sonic.terminal = True
        _ev_sub_sonic.direction = 1

        def _ev_rs(s, y):
            return y[0] - rs

        _ev_rs.terminal = True
        _ev_rs.direction = -1

        sol_sub = solve_ivp(
            _rhs_sub,
            [0.0, 400.0],
            [r_init_sub, u_right],
            method="LSODA",
            events=[_ev_sub_sonic, _ev_rs],
            rtol=1.0e-6,
            atol=1.0e-8,
        )
        r_sub = sol_sub.y[0][::-1]
        u_sub = sol_sub.y[1][::-1]
        if r_init_sub < r_right:
            r_sub = np.append(r_sub, r_right)
            u_sub = np.append(u_sub, r_right ** (-1.0 / 3.0))

        if is_node_III:
            r_j = r_end
            v_next = _integrate_v_full(r_j, v_end, r_right, r_sub, u_sub)
            mask_in = (r_v_grid >= r_j + 1.0e-3) & (r_v_grid <= r_right)
            if om == 0.0 or (np.any(mask_in) and np.max(np.abs(v_next[mask_in] - v_o_grid[mask_in])) < 2.5e-5):
                v_o_grid = v_next
                converged = True
                break
            v_o_grid = v_next if _it == 0 else (0.75 * v_next + 0.25 * v_o_grid)
            continue

        r_lo = max(float(r_in[0]), float(r_sub[0]))
        r_hi = min(float(r_in[-1]), float(r_sub[-1]))
        if r_hi <= r_lo + 1.0e-6:
            return {
                "regime": "no_steady_solution",
                "converged": False,
                "omega": om,
                "inv_Bo": inv_bo,
                "r": r_in,
                "u": u_in,
                "v": v_in,
                "h": 1.0 / np.maximum(r_in * u_in, 1.0e-15),
                "Fr_r": (u_in ** 3) * r_in,
                "r_j": None,
                "delta_h": None,
                "r_t": r_right if om >= 1.0 else None,
            }

        def _jump_res(rj):
            u1 = float(np.interp(rj, r_in, u_in))
            u2 = float(np.interp(rj, r_sub, u_sub))
            h1 = 1.0 / (rj * u1)
            h2 = 1.0 / (rj * u2)
            return (u1 * u1 * h1 + 0.5 * h1 * h1) - (
                u2 * u2 * h2 + 0.5 * h2 * h2 + inv_bo * (h2 - h1) / rj
            )

        rg = np.linspace(r_lo + 1.0e-5, r_hi - 1.0e-5, 250)
        u1_g = np.interp(rg, r_in, u_in)
        u2_g = np.interp(rg, r_sub, u_sub)
        h1_g = 1.0 / (rg * u1_g)
        h2_g = 1.0 / (rg * u2_g)
        jvals = (u1_g * u1_g * h1_g + 0.5 * h1_g * h1_g) - (
            u2_g * u2_g * h2_g + 0.5 * h2_g * h2_g + inv_bo * (h2_g - h1_g) / rg
        )
        rj_sol = None
        # Physically stable Rayleigh-capillary jump crosses from M1 > M2+cap (>0) to <0
        for k in range(len(rg) - 2, -1, -1):
            if jvals[k] >= 0.0 and jvals[k + 1] <= 0.0:
                rj_sol = float(brentq(_jump_res, rg[k], rg[k + 1]))
                break
        if rj_sol is None:
            for k in range(len(rg) - 1):
                if jvals[k] * jvals[k + 1] <= 0.0:
                    rj_sol = float(brentq(_jump_res, rg[k], rg[k + 1]))
                    break

        if rj_sol is None:
            if om > 1.0 and abs(jvals[-1]) < 0.02:
                is_node_III = True
                r_j = r_end
                continue
            return {
                "regime": "no_steady_solution",
                "converged": False,
                "omega": om,
                "inv_Bo": inv_bo,
                "r": r_in,
                "u": u_in,
                "v": v_in,
                "h": 1.0 / np.maximum(r_in * u_in, 1.0e-15),
                "Fr_r": (u_in ** 3) * r_in,
                "r_j": None,
                "delta_h": None,
                "r_t": r_right if om >= 1.0 else None,
            }

        r_j = rj_sol
        v_rj = float(np.interp(r_j, r_in, v_in))
        v_next = _integrate_v_full(r_j, v_rj, r_right, r_sub, u_sub)
        mask_in = (r_v_grid >= r_j + 1.0e-3) & (r_v_grid <= r_right)
        if om == 0.0 or (np.any(mask_in) and np.max(np.abs(v_next[mask_in] - v_o_grid[mask_in])) < 2.5e-5):
            v_o_grid = v_next
            converged = True
            break
        v_o_grid = v_next if _it == 0 else (0.75 * v_next + 0.25 * v_o_grid)

    if om >= 1.0 and r_right < rf - 1.0e-4:
        vv_t = float(np.interp(r_right, r_v_grid, v_o_grid))
        r_sup2, u_sup2, v_sup2 = _integrate_sup2_from_saddle(r_right, vv_t)

    r_grid = np.linspace(rs, rf, int(max(n_out, 100)))
    u_grid = np.empty_like(r_grid)
    v_grid = np.empty_like(r_grid)

    m_s1 = r_grid <= r_j
    m_sub = (~m_s1) & ((r_grid <= r_right) | (len(r_sup2) == 0))
    m_s2 = (~m_s1) & (~m_sub)
    if np.any(m_s1):
        u_grid[m_s1] = np.interp(r_grid[m_s1], r_in, u_in)
        v_grid[m_s1] = np.interp(r_grid[m_s1], r_in, v_in)
    if np.any(m_sub):
        u_grid[m_sub] = np.interp(r_grid[m_sub], r_sub, u_sub)
        v_grid[m_sub] = np.interp(r_grid[m_sub], r_v_grid, v_o_grid)
    if np.any(m_s2):
        u_grid[m_s2] = np.interp(r_grid[m_s2], r_sup2, u_sup2)
        v_grid[m_s2] = np.interp(r_grid[m_s2], r_sup2, v_sup2)

    h_grid = 1.0 / np.maximum(r_grid * u_grid, 1.0e-15)
    Fr_grid = (u_grid ** 3) * r_grid

    if is_node_III:
        reg_label = "III"
        dh_val = 0.0
        rj_out = None
    else:
        reg_label = "I" if om < 1.0 else "II"
        h1_j = 1.0 / (r_j * float(np.interp(r_j, r_in, u_in)))
        h2_j = 1.0 / (r_j * float(np.interp(r_j, r_sub, u_sub)))
        dh_val = float(max(h2_j - h1_j, 0.0))
        rj_out = float(r_j)

    return {
        "regime": reg_label,
        "converged": converged,
        "omega": om,
        "inv_Bo": inv_bo,
        "r": r_grid,
        "u": u_grid,
        "v": v_grid,
        "h": h_grid,
        "Fr_r": Fr_grid,
        "r_j": rj_out,
        "r_node": float(r_end) if is_node_III else None,
        "delta_h": dh_val,
        "r_t": float(r_right) if om >= 1.0 else None,
        "r_j_IV": None,
        "r_sync": None,
    }


def solve_wafer_1d_hydrodynamics(
    Q_in_m3_s,
    rpm,
    diameter=0.300,
    inlet_type="top_jet",
    nozzle_diameter_m=0.004,
    r_inlet_m=None,
    h_inlet_m=None,
    r_grid_m=None,
    n_radial=DEFAULT_N_RADIAL,
    rho_L=997.0,
    mu_L=8.9e-4,
    sigma_L=0.07199,
    m_dot_r_kg_s=None,
    evap_mass_flux_kg_m2_s=0.0,
    dsigma_dr_N_m2=0.0,
    surface_state="hydrophilic",
    contact_angle_deg=None,
    prewetted=False,
    model="H2SO4",
    wt_percent=50.0,
    T_L_K=298.15,
    P_Pa=101325.0,
    include_air_shear=True,
    include_capillary_jump=True,
    rim_height_m=None,
    nozzle_height_m=0.015,
):
    """
    Unified 1D Axisymmetric Steady-State Liquid Film Hydrodynamics Solver for
    Top-Center Jet Impingement or Annular Collar Dispense on a Stationary or
    Spinning Silicon Wafer.

    Unifies:
      - Watson (1964) / Wang & Khayat (2018, JFM 839, 525) developing stagnation &
        Kármán-Pohlhausen inertia-lubrication supercritical profile,
      - Burns, Ramshaw & Jachuck (2003) & Ozar, Cetegen & Faghri (2003) azimuthal
        Coriolis spin-up ODE and non-monotonic supercritical peak h_max,
      - Bhagat et al. (2018, JFM 851, R5) + Bush & Aristoff (2003, JFM 489, 229)
        surface-tension + gravity Rankine-Hugoniot circular hydraulic jump & washout,
      - Middleman (1987) rotating-air shear & Dandapat & Ray (1994) Marangoni traction,
      - Young/Zisman hydrophilic vs. hydrophobic rim capillary meniscus, captive puddle
        pinning, and azimuthal film tearing into radial rivulets (Yan 2023a; Hartley &
        Murgatroyd 1964).
    """
    g_acc = 9.80665
    R_disk = 0.5 * float(diameter)
    omega = 2.0 * np.pi * max(float(rpm), 0.0) / 60.0

    itype = str(inlet_type).strip().lower()
    if itype == "collar":
        r_start = float(r_inlet_m) if r_inlet_m is not None else 0.0254
    else:
        r_noz = 0.5 * max(float(nozzle_diameter_m), 2.0e-4)
        r_start = float(r_inlet_m) if r_inlet_m is not None else r_noz

    if r_grid_m is None:
        r_min_grid = min(0.5 * r_start, 1.0e-3) if itype != "collar" else r_start
        r_grid = np.linspace(r_min_grid, R_disk, int(max(n_radial, 25)))
    else:
        r_grid = np.asarray(r_grid_m, dtype=float).copy()
    N = len(r_grid)

    rho_arr = np.broadcast_to(np.asarray(rho_L, dtype=float), (N,)).copy()
    mu_arr = np.broadcast_to(np.asarray(mu_L, dtype=float), (N,)).copy()
    nu_arr = mu_arr / np.maximum(rho_arr, 100.0)
    sig_arr = np.broadcast_to(np.asarray(sigma_L, dtype=float), (N,)).copy()
    dsig_arr = np.broadcast_to(np.asarray(dsigma_dr_N_m2, dtype=float), (N,)).copy()
    evap_arr = np.broadcast_to(np.asarray(evap_mass_flux_kg_m2_s, dtype=float), (N,)).copy()

    theta_deg = get_wafer_contact_angle_deg(
        surface_state=surface_state,
        model=model,
        wt_percent=float(np.mean(wt_percent)),
        T_K=float(np.mean(T_L_K)),
        contact_angle_deg=contact_angle_deg,
    )
    theta_rad = np.deg2rad(theta_deg)

    # Radial liquid mass flow m_dot(r) [kg/s] and volumetric flow Q(r) [m^3/s]
    m_dot_in = max(float(Q_in_m3_s), 0.0) * float(rho_arr[0])
    if m_dot_r_kg_s is not None:
        m_dot_r = np.maximum(np.asarray(m_dot_r_kg_s, dtype=float), 0.0)
    else:
        m_dot_r = np.empty(N, dtype=float)
        m_dot_r[0] = m_dot_in
        for k in range(1, N):
            dr_k = r_grid[k] - r_grid[k - 1]
            r_mid = 0.5 * (r_grid[k] + r_grid[k - 1])
            ev_mid = 0.5 * (evap_arr[k] + evap_arr[k - 1])
            m_dot_r[k] = max(m_dot_r[k - 1] - 2.0 * np.pi * r_mid * dr_k * ev_mid, 0.0)

    Q_r = m_dot_r / np.maximum(rho_arr, 100.0)

    if m_dot_in <= 1.0e-15 or Q_in_m3_s <= 1.0e-15:
        zeros = np.zeros(N, dtype=float)
        return {
            "r_m": r_grid,
            "h_m": zeros,
            "h_sup_m": zeros,
            "h_sub_m": zeros,
            "h_nusselt_m": zeros,
            "u_r_m_s": zeros,
            "v_theta_m_s": zeros,
            "Q_r_m3_s": zeros,
            "Q_out_m3_s": 0.0,
            "m_dot_r_kg_s": zeros,
            "m_dot_out_kg_s": 0.0,
            "f_wet": zeros,
            "r_jump_m": None,
            "r_tear_m": 0.0,
            "r_dryout_m": 0.0,
            "r_spinup_burns_m": 0.0,
            "holdup_volume_m3": 0.0,
            "residence_time_s": 0.0,
            "contact_angle_deg": theta_deg,
            "omega_ipatova": 0.0,
            "Gamma_kapitza": 0.0,
            "Re_ipatova": 0.0,
            "Bo_inv_ipatova": 0.0,
            "ipatova_regime": "dry",
            "v1_slip_ratio": zeros,
            "flow_regime": "dry",
        }

    gas = get_gas_properties(float(np.mean(T_L_K)), P_Pa)
    rho_g = gas["rho_g"]
    nu_g = gas["nu_g"]

    # Helper linear interpolators on r_grid
    def _interp_prop(r_val):
        rho_v = float(np.interp(r_val, r_grid, rho_arr))
        nu_v = float(np.interp(r_val, r_grid, nu_arr))
        sig_v = float(np.interp(r_val, r_grid, sig_arr))
        dsig_v = float(np.interp(r_val, r_grid, dsig_arr))
        Q_v = float(np.interp(r_val, r_grid, Q_r))
        return rho_v, nu_v, sig_v, dsig_v, Q_v

    # Exact Ipatova, Smirnov & Mogilevskiy (2021) Eqs. (2.16)-(2.17), (2.45)-(2.46) dimensionless numbers
    rho0, nu0, sig0, _, Q0 = _interp_prop(r_start)
    q_rad0 = float(Q_in_m3_s) / (2.0 * np.pi)
    omega_ipatova = float(omega * np.sqrt((2.0 * q_rad0) / max(5.0 * nu0 * g_acc, 1.0e-18)))
    Gamma_kapitza = float(sig0 / max(rho0 * (g_acc ** (1.0 / 3.0)) * (nu0 ** (4.0 / 3.0)), 1.0e-18))
    Re_ipatova = float((((q_rad0 ** 3) * g_acc) / max(nu0 ** 5, 1.0e-35)) ** 0.125)
    Bo1_inv_ip = Gamma_kapitza * (max(Re_ipatova, 1.0e-6) ** (-7.0 / 3.0))
    Bo_inv_ipatova = float(Bo1_inv_ip * ((IPATOVA_C2 ** 0.125) / (IPATOVA_C1 ** 0.5)))

    # Initial condition at r_eff_start
    if itype == "collar":
        h0 = float(h_inlet_m) if h_inlet_m is not None else 2.54e-4
        v1_0 = -0.50 if omega > 0.0 else 0.0
        vth0 = omega * r_start * (1.0 + v1_0)
        r_bl = 0.0
    else:
        d_noz = max(float(nozzle_diameter_m), 2.0e-4)
        V_noz = (4.0 * float(Q_in_m3_s)) / (np.pi * (d_noz ** 2))
        V_imp = float(np.sqrt(V_noz ** 2 + 2.0 * g_acc * max(float(nozzle_height_m), 0.0)))
        V_jet_eff = max(V_imp, 0.15)
        h0 = max(Q0 / max(2.0 * np.pi * r_start * V_jet_eff, 1.0e-12), 2.0e-6)
        # Non-swirling falling jet inlet condition v_1s = delta * v_m = -16/25 = -0.64 (Ipatova 2021 Eq. 3.6)
        v1_0 = -0.64 if omega > 0.0 else 0.0
        vth0 = omega * r_start * (1.0 + v1_0)
        Re_jet = (4.0 * float(Q_in_m3_s)) / max(np.pi * nu0 * d_noz, 1.0e-12)
        r_bl = 0.1833 * d_noz * (max(Re_jet, 1.0) ** (1.0 / 3.0))

    # Fine internal integration grid from r_start to R_disk for accurate shock resolution
    n_ode = max(350, 2 * N)
    r_ode = np.linspace(r_start, R_disk, n_ode)
    rho_ode = np.interp(r_ode, r_grid, rho_arr)
    nu_ode = np.interp(r_ode, r_grid, nu_arr)
    sig_ode = np.interp(r_ode, r_grid, sig_arr)
    dsig_ode = np.interp(r_ode, r_grid, dsig_arr)
    Q_ode = np.interp(r_ode, r_grid, Q_r)

    h_sup_ode = np.zeros(n_ode, dtype=float)
    v1_sup_ode = np.zeros(n_ode, dtype=float)
    vth_ode = np.zeros(n_ode, dtype=float)
    We_eff_ode = np.zeros(n_ode, dtype=float)
    Fr2_ode = np.zeros(n_ode, dtype=float)
    M_sup_ode = np.zeros(n_ode, dtype=float)

    h_sup_ode[0] = h0
    v1_sup_ode[0] = v1_0
    vth_ode[0] = vth0
    r_crit_arrest = None
    r_dryout = None

    for i in range(n_ode):
        ri = float(r_ode[i])
        rho_i = float(rho_ode[i])
        nu_i = float(nu_ode[i])
        sig_i = float(sig_ode[i])
        dsig_i = float(dsig_ode[i])
        Qi = float(Q_ode[i])
        if Qi <= 1.0e-15:
            r_dryout = ri
            h_sup_ode[i:] = 0.0
            v1_sup_ode[i:] = 0.0
            vth_ode[i:] = omega * r_ode[i:]
            break

        hi = max(h_sup_ode[i], 1.0e-6)
        v1i = float(np.clip(v1_sup_ode[i], -1.0, 0.0)) if omega > 0.0 else 0.0
        vthi = omega * ri * (1.0 + v1i)
        vth_ode[i] = vthi
        ui = Qi / max(2.0 * np.pi * ri * hi, 1.0e-15)

        # Exact Ipatova et al. (2021) Eq. (2.50a) centrifugal-Coriolis factor (1 + 2*v1 + C5*v1^2)
        K_cor_i = max(1.0 + 2.0 * v1i + IPATOVA_C5 * (v1i ** 2), 0.0) if omega > 0.0 else 0.0
        a_cent_i = (omega ** 2) * ri * K_cor_i

        chi_i = min((a_cent_i * (hi ** 2)) / max(3.0 * nu_i * ui, 1.0e-15), 1.0)
        beta_u = 1.2434 - 0.0434 * chi_i
        # Exact Watson (1964) similarity slope (c_tau=1.90 -> 2*c_tau/(3*beta_u)=1.019 vs Watson's 1.013)
        # blending smoothly via chi to exact Nusselt/Ipatova C2=3.00 wall-shear factor at chi=1
        c_tau = 1.90 + 1.10 * chi_i

        Fr2_i = (beta_u * (ui ** 2)) / max(g_acc * hi, 1.0e-15)
        We_i = (rho_i * (beta_u * (ui ** 2) + 0.55 * a_cent_i * ri) * hi) / max(sig_i, 1.0e-6)
        Fr2_ode[i] = Fr2_i
        We_eff_ode[i] = We_i
        M_sup_ode[i] = rho_i * beta_u * (ui ** 2) * hi + 0.5 * rho_i * g_acc * (hi ** 2)

        if i == n_ode - 1:
            break

        dr = float(r_ode[i + 1]) - ri
        Q_next = float(Q_ode[i + 1])
        dQ_dr = (Q_next - Qi) / max(dr, 1.0e-12)

        tau_air = (0.510 * rho_g * np.sqrt(nu_g) * (omega ** 1.5) * ri) if (include_air_shear and omega > 0.0) else 0.0
        tau_s = tau_air + dsig_i

        # Wall shear per unit density [m^2/s^2] across the thin film
        tau_w_eff = (c_tau * nu_i * ui) / max(hi, 1.0e-7)

        # Exact Ipatova et al. (2021) Eq. (2.50b) azimuthal Coriolis-viscous slip ODE:
        #   dv_1/dr + (2/r + (C4/C3)*nu/(u*h^2)) * v_1 = -2 / (C3 * r)
        # solved via unconditionally stable analytical exponential step over dr:
        if omega > 0.0:
            lam_v = (2.0 / max(ri, 1.0e-5)) + (IPATOVA_C4 / IPATOVA_C3) * nu_i / max(ui * (hi ** 2), 1.0e-16)
            v1_inf = -(2.0 / (IPATOVA_C3 * max(ri, 1.0e-5))) / max(lam_v, 1.0e-12)
            v1_next = v1_inf + (v1i - v1_inf) * np.exp(-min(lam_v * dr, 80.0))
            v1_sup_ode[i + 1] = float(np.clip(v1_next, -1.0, 0.0))
            vth_ode[i + 1] = omega * r_ode[i + 1] * (1.0 + v1_sup_ode[i + 1])
        else:
            v1_sup_ode[i + 1] = 0.0
            vth_ode[i + 1] = 0.0

        # Check supercritical characteristic denominator
        Bo_rot_loc = (rho_i * a_cent_i * ri * hi) / max(sig_i, 1.0e-6)
        fast_spin_supercrit = (omega > 1.0) and (Bo_rot_loc > 0.25 or omega_ipatova >= 1.28)
        # Per Ipatova et al. (2021, Section 4.3), capillarity enters the jump/rim conditions and is
        # O(eps*Bo^-1) negligible in smooth supercritical Regime IV spinning flows:
        cap_inv = (1.0 / max(We_i, 1.0e-6)) if (include_capillary_jump and not fast_spin_supercrit) else 0.0
        denom_sup = 1.0 - (1.0 / max(Fr2_i, 1.0e-6)) - cap_inv

        # Centrifugal Nusselt equilibrium thickness at r_{i+1} (with local Coriolis slip factor)
        if omega > 1.0e-3 and Q_next > 0.0:
            K_cor_next = max(1.0 + 2.0 * v1_sup_ode[i + 1] + IPATOVA_C5 * (v1_sup_ode[i + 1] ** 2), 0.15)
            h_nuss_next = (
                (3.0 * nu_i * Q_next) / max(2.0 * np.pi * (omega ** 2) * K_cor_next * (r_ode[i + 1] ** 2), 1.0e-18)
            ) ** (1.0 / 3.0)
        else:
            h_nuss_next = hi

        if fast_spin_supercrit:
            visc_term = tau_w_eff - (1.5 * tau_s) / max(rho_i, 100.0)
            cent_term = a_cent_i * hi
            rhs_num = ((visc_term - cent_term) / max(beta_u * (ui ** 2), 1.0e-12)) - (hi / ri) + (2.0 * hi * dQ_dr / max(Qi, 1.0e-15))
            denom_reg = float(np.hypot(max(denom_sup, 0.0), 0.12))
            dh_dr_ode = float(np.clip(rhs_num / denom_reg, -8.0 * hi / ri, 12.0 * hi / ri))
            h_ode_step = hi + dr * dh_dr_ode
            alpha_relax = min(dr / max(0.08 * ri, dr), 1.0)
            h_rel_step = (1.0 - alpha_relax) * hi + alpha_relax * h_nuss_next
            w_rel = float(np.clip((0.20 - denom_sup) / 0.20, 0.0, 1.0))
            h_cand = (1.0 - w_rel) * h_ode_step + w_rel * h_rel_step
            if omega > 5.0 and v1i > -0.18:
                h_cand = max(h_cand, 0.25 * h_nuss_next)
            h_sup_ode[i + 1] = max(h_cand, 1.5e-6)
        elif denom_sup <= 0.06:
            if r_crit_arrest is None:
                r_crit_arrest = ri
            h_sup_ode[i + 1] = hi
        else:
            visc_term = tau_w_eff - (1.5 * tau_s) / max(rho_i, 100.0)
            cent_term = a_cent_i * hi
            rhs_num = ((visc_term - cent_term) / max(beta_u * (ui ** 2), 1.0e-12)) - (hi / ri) + (2.0 * hi * dQ_dr / max(Qi, 1.0e-15))
            dh_dr = float(np.clip(rhs_num / max(denom_sup, 0.06), -8.0 * hi / ri, 12.0 * hi / ri))
            h_cand = hi + dr * dh_dr
            if omega > 5.0 and v1i > -0.18:
                h_cand = max(h_cand, 0.25 * h_nuss_next)
            h_sup_ode[i + 1] = max(h_cand, 1.5e-6)

    # Subcritical outer branch H_sub(r) integrated inward from rim r = R_disk
    rho_R, nu_R, sig_R, _, Q_R = _interp_prop(R_disk)
    l_cap = np.sqrt(sig_R / max(rho_R * g_acc, 1.0))
    h_cap_static = float(rim_height_m) if rim_height_m is not None else (2.0 * l_cap * np.sin(0.5 * theta_rad))
    cap_pin = max(sig_R * (1.0 - np.cos(theta_rad)), 4.0e-4 * sig_R)
    Bo_rot_rim = (rho_R * (omega ** 2) * R_disk * max(h_cap_static, 3.0e-4) ** 2) / cap_pin
    h_cap_rim = h_cap_static / (1.0 + 0.45 * (Bo_rot_rim ** 1.25))
    # Critical Rouse/weir overfall height at stationary/slow-spinning disk edge (Wang & Khayat 2018 Eq. 5.3)
    h_weir = 1.35 * (((Q_R ** 2) / max(4.0 * (np.pi ** 2) * g_acc * (R_disk ** 2), 1.0e-18)) ** (1.0 / 3.0))
    h_weir_eff = h_weir / (1.0 + 0.35 * (Bo_rot_rim ** 1.1))
    h_nuss_rim = (
        ((3.0 * nu_R * max(Q_R, 0.0)) / max(2.0 * np.pi * (omega ** 2) * (R_disk ** 2), 1.0e-18)) ** (1.0 / 3.0)
        if (omega > 1.0e-3 and Q_R > 0.0)
        else h_sup_ode[-1]
    )
    if r_crit_arrest is None:
        H_edge = max(h_cap_rim + h_weir_eff, h_sup_ode[-1])
    else:
        H_edge = max(h_cap_rim + h_weir_eff, min(h_sup_ode[-1], h_nuss_rim))

    H_sub_ode = np.zeros(n_ode, dtype=float)
    M_sub_ode = np.zeros(n_ode, dtype=float)
    v1_sub_ode = v1_sup_ode.copy()

    # Iterative coupling of subcritical H_sub(r) and non-synchronous azimuthal slip v_1(r)
    # across the hydraulic jump v_1^(2)(r_j) = v_1^(1)(r_j) (Ipatova et al. 2021 Section 4.1)
    r_jump = None
    jump_idx = None
    n_sub_passes = 2 if (omega > 0.0 and r_dryout is None) else 1

    for _sub_pass in range(n_sub_passes):
        H_sub_ode[-1] = H_edge
        for i in range(n_ode - 1, 0, -1):
            ri = float(r_ode[i])
            dr = ri - float(r_ode[i - 1])
            rho_i = float(rho_ode[i])
            nu_i = float(nu_ode[i])
            sig_i = float(sig_ode[i])
            dsig_i = float(dsig_ode[i])
            Qi = float(Q_ode[i])
            Hi = max(H_sub_ode[i], 1.0e-5)
            if Qi <= 1.0e-15:
                H_sub_ode[i - 1] = Hi
                continue
            Ui = Qi / max(2.0 * np.pi * ri * Hi, 1.0e-15)
            Fr2_sub = (IPATOVA_C1 * (Ui ** 2)) / max(g_acc * Hi, 1.0e-12)
            M_sub_ode[i] = rho_i * IPATOVA_C1 * (Ui ** 2) * Hi + 0.5 * rho_i * g_acc * (Hi ** 2)

            v1_s_i = float(np.clip(v1_sub_ode[i], -1.0, 0.0)) if omega > 0.0 else 0.0
            K_cor_sub = max(1.0 + 2.0 * v1_s_i + IPATOVA_C5 * (v1_s_i ** 2), 0.0) if omega > 0.0 else 0.0
            tau_air = (0.510 * rho_g * np.sqrt(nu_g) * (omega ** 1.5) * ri) if (include_air_shear and omega > 0.0) else 0.0
            tau_s = tau_air + dsig_i
            # Subcritical Ipatova shallow-water slope with non-synchronous Coriolis factor K_cor_sub:
            rhs_sub = (
                (omega ** 2) * ri * Hi * K_cor_sub
                - (IPATOVA_C2 * nu_i * Ui) / Hi
                + (1.5 * tau_s) / max(rho_i, 100.0)
                + (IPATOVA_C1 * (Ui ** 2) * Hi) / ri
            )
            denom_sub = max(g_acc * Hi * (1.0 - min(Fr2_sub, 0.85)), 0.12 * g_acc * Hi)
            dH_dr = float(np.clip(rhs_sub / denom_sub, -6.0 * Hi / ri, 6.0 * Hi / ri))
            H_sub_ode[i - 1] = max(Hi - dr * dH_dr, 2.0e-5)

        rho_0s = float(rho_ode[0])
        Q_0s = float(Q_ode[0])
        U_0s = Q_0s / max(2.0 * np.pi * float(r_ode[0]) * H_sub_ode[0], 1.0e-15)
        M_sub_ode[0] = rho_0s * IPATOVA_C1 * (U_0s ** 2) * H_sub_ode[0] + 0.5 * rho_0s * g_acc * (H_sub_ode[0] ** 2)

        r_jump = None
        jump_idx = None
        if r_dryout is None:
            for i in range(2, n_ode - 1):
                ri = float(r_ode[i])
                hi_s = h_sup_ode[i]
                Hi_b = H_sub_ode[i]
                if Hi_b <= 1.12 * hi_s:
                    continue
                is_upstream_sup = (Fr2_ode[i] > 1.0) or (
                    r_crit_arrest is not None and ri >= r_crit_arrest and Bo_rot_rim < 8.0
                )
                if not is_upstream_sup:
                    continue
                sig_i = float(sig_ode[i])
                # Bush & Aristoff (2003) / Ipatova et al. (2021) Eq. (2.40) azimuthal hoop surface tension
                cap_shock = sig_i * (Hi_b - hi_s) / max(ri, 2.0e-3)
                if include_capillary_jump and omega < 6.0:
                    rot_fade = np.exp(-0.25 * (omega ** 2) * R_disk / g_acc)
                    cap_shock += 0.65 * rot_fade * sig_i

                shock_res = M_sup_ode[i] - (M_sub_ode[i] + cap_shock)
                if shock_res <= 0.0 or (r_crit_arrest is not None and ri >= r_crit_arrest):
                    r_jump = float(ri)
                    jump_idx = i
                    break

        if jump_idx is not None and omega > 0.0:
            # Integrate v_1(r) rightward from jump_idx using H_sub_ode (Ipatova Eq. 2.57c: v_1^(2) = v_1^(1))
            v1_sub_ode[: jump_idx + 1] = v1_sup_ode[: jump_idx + 1]
            for j in range(jump_idx, n_ode - 1):
                rj_loc = float(r_ode[j])
                dr_j = float(r_ode[j + 1]) - rj_loc
                nu_j = float(nu_ode[j])
                Q_j = float(Q_ode[j])
                Hj = max(H_sub_ode[j], 1.0e-5)
                Uj = max(Q_j / max(2.0 * np.pi * rj_loc * Hj, 1.0e-15), 1.0e-8)
                lam_vj = (2.0 / max(rj_loc, 1.0e-5)) + (IPATOVA_C4 / IPATOVA_C3) * nu_j / max(Uj * (Hj ** 2), 1.0e-16)
                v1_inf_j = -(2.0 / (IPATOVA_C3 * max(rj_loc, 1.0e-5))) / max(lam_vj, 1.0e-12)
                v1_sub_ode[j + 1] = float(
                    np.clip(v1_inf_j + (v1_sub_ode[j] - v1_inf_j) * np.exp(-min(lam_vj * dr_j, 80.0)), -1.0, 0.0)
                )
        else:
            break

    # Composite azimuthal slip and velocity across jump
    v1_comp_ode = v1_sup_ode.copy()
    if jump_idx is not None and omega > 0.0:
        v1_comp_ode[jump_idx:] = v1_sub_ode[jump_idx:]
        vth_ode = omega * r_ode * (1.0 + v1_comp_ode)

    # Construct continuous-sheet composite profile h_cont(r) on r_ode
    h_comp_ode = h_sup_ode.copy()
    if jump_idx is not None:
        # Smooth shock transition across ~2*H_sub length scale (Watson / Bush & Aristoff shock width)
        w_shock = max(2.2 * H_sub_ode[jump_idx], 1.5e-3)
        blend = 0.5 * (1.0 + np.tanh((r_ode - r_jump) / w_shock))
        h_comp_ode = (1.0 - blend) * h_sup_ode + blend * H_sub_ode
    elif r_dryout is None and omega_ipatova < 1.28 and Bo_rot_rim < 1.5:
        # When slow/stationary flow spins down below Fr = 1 without a shock, blend smoothly into passive rim meniscus
        w_men = 0.5 * (1.0 + np.tanh((1.0 - Fr2_ode) / 0.25))
        h_men = np.maximum(h_sup_ode, H_sub_ode)
        h_comp_ode = (1.0 - w_men) * h_sup_ode + w_men * h_men

    # Interpolate onto user r_grid (handling core r < r_start for top_jet)
    h_cont = np.interp(r_grid, r_ode, h_comp_ode)
    h_sup_grid = np.interp(r_grid, r_ode, h_sup_ode)
    h_sub_grid = np.interp(r_grid, r_ode, H_sub_ode)
    vth_grid = np.interp(r_grid, r_ode, vth_ode)
    v1_grid = np.interp(r_grid, r_ode, v1_comp_ode)

    if itype != "collar":
        core_mask = r_grid < r_start
        if np.any(core_mask):
            # Potential-flow stagnation deflection dome over nozzle footprint r < r_noz
            h_stag = min(1.25 * h_comp_ode[0], 0.52 * max(float(nozzle_diameter_m), 2.0e-4))
            s_core = np.clip(r_grid[core_mask] / max(r_start, 1.0e-5), 0.0, 1.0)
            h_cont[core_mask] = h_stag * (1.0 - (s_core ** 2)) + h_comp_ode[0] * (s_core ** 2)
            h_sup_grid[core_mask] = h_cont[core_mask]
            v1_grid[core_mask] = v1_0
            vth_grid[core_mask] = omega * r_grid[core_mask] * (1.0 + v1_0)

    # Classify Ipatova, Smirnov & Mogilevskiy (2021) Table 3 regime
    if r_jump is not None:
        ipatova_regime = "Regime I" if omega_ipatova < 1.0 else "Regime II"
    else:
        if np.any(Fr2_ode < 1.0):
            ipatova_regime = "Regime III" if omega_ipatova >= 1.0 else "Regime I (continuous)"
        else:
            ipatova_regime = "Regime IV"

    # Check hydrophobic dewetting / puddle pinning / rivulet tearing when NOT prewetted
    f_wet = np.ones(N, dtype=float)
    h_final = h_cont.copy()
    u_r_final = np.zeros(N, dtype=float)
    r_tear = None
    flow_regime = "hydraulic_jump_puddle" if r_jump is not None else "supercritical_centrifugal"

    if r_dryout is not None:
        dry_mask = r_grid >= r_dryout
        f_wet[dry_mask] = 0.0
        h_final[dry_mask] = 0.0
        flow_regime = "evaporative_dryout"

    is_hydrophobic = theta_deg >= 35.0
    if is_hydrophobic and (not prewetted):
        # On an initially dry hydrophobic wafer, no pre-existing rim-dammed puddle exists ahead of
        # the advancing sheet: the thin supercritical sheet h_sup(r) spreads only until its radial
        # momentum + hydrostatic + centrifugal thrust drops below contact-line retraction
        # F_ret = sigma * (1 - cos(theta_e)) (Hartley & Murgatroyd 1964; Yan 2023a).
        for k in range(N):
            if f_wet[k] <= 0.0 or Q_r[k] <= 1.0e-15:
                continue
            rk = max(r_grid[k], 5.0e-4)
            hk_adv = max(h_sup_grid[k], 1.0e-6)
            uk_adv = Q_r[k] / max(2.0 * np.pi * rk * hk_adv, 1.0e-15)
            F_spread = (
                1.20 * rho_arr[k] * (uk_adv ** 2) * hk_adv
                + 0.5 * rho_arr[k] * g_acc * (hk_adv ** 2)
                + (1.0 / 3.0) * rho_arr[k] * (omega ** 2) * rk * (hk_adv ** 2)
            )
            F_ret = sig_arr[k] * (1.0 - np.cos(theta_rad))
            if rk > 1.5 * r_start and F_spread < F_ret:
                if r_tear is None:
                    r_tear = float(rk)
                    if r_jump is not None and r_jump > r_tear:
                        r_jump = r_tear
                # Beyond r_tear, the continuous axisymmetric film retracts into capillary-pinned
                # radial rivulets of Young-Laplace height h_riv(theta_e) (Towell & Rothfeld 1966; Yan 2023a)
                l_ck = np.sqrt(sig_arr[k] / max(rho_arr[k] * g_acc, 1.0))
                h_riv_0 = 2.0 * l_ck * np.sin(0.5 * theta_rad)
                Bo_k = (rho_arr[k] * (omega ** 2) * rk * (h_riv_0 ** 2)) / max(F_ret, 1.0e-5)
                h_riv = max(h_riv_0 / (1.0 + 0.35 * Bo_k), hk_adv)
                # Horizontal sessile rivulet speed driven by centrifugal acceleration + residual inertia
                u_cent_riv = ((omega ** 2) * rk * (h_riv ** 2)) / max(3.0 * nu_arr[k], 1.0e-12)
                u_inertia_riv = 0.28 * np.sqrt(F_ret / max(rho_arr[k] * h_riv, 1.0e-6))
                u_riv = np.sqrt(u_cent_riv ** 2 + u_inertia_riv ** 2)
                fw_k = Q_r[k] / max(2.0 * np.pi * rk * h_riv * u_riv, 1.0e-15)
                if fw_k < 0.98:
                    f_wet[k] = float(np.clip(fw_k, 0.01, 1.0))
                    h_final[k] = h_riv
                    flow_regime = "hydrophobic_puddle_rivulets"

    for k in range(N):
        if f_wet[k] > 0.0 and h_final[k] > 1.0e-8 and Q_r[k] > 0.0:
            u_r_final[k] = Q_r[k] / max(2.0 * np.pi * max(r_grid[k], 2.0e-4) * f_wet[k] * h_final[k], 1.0e-15)
        else:
            u_r_final[k] = 0.0

    # Classical asymptotic Nusselt spinning-disk profile h_N(r) for reference
    if omega > 1.0e-4:
        h_nusselt = ((3.0 * nu_arr * np.maximum(Q_r, 0.0)) / np.maximum(2.0 * np.pi * (omega ** 2) * (r_grid ** 2), 1.0e-18)) ** (1.0 / 3.0)
    else:
        h_nusselt = np.zeros(N, dtype=float)

    # Burns, Ramshaw & Jachuck (2003) Eqs. (20) & (29) empirical spin-up radius r_S [m]:
    #   lambda = (Q^2 / (nu * omega))^(1/4)
    #   r_S = 0.88 * lambda * (d_noz / (2 * lambda))^(-0.025) * (lambda / 0.108)^(-0.37)
    if omega > 1.0e-3 and float(Q_in_m3_s) > 1.0e-15:
        nu_mean = float(np.mean(nu_arr))
        lam_burns = ((float(Q_in_m3_s) ** 2) / max(nu_mean * omega, 1.0e-18)) ** 0.25
        d_eff_burns = max(float(nozzle_diameter_m) if itype != "collar" else 2.0 * r_start, 2.0e-4)
        r_spinup_burns = float(
            0.88
            * lam_burns
            * ((d_eff_burns / max(2.0 * lam_burns, 1.0e-9)) ** (-0.025))
            * ((lam_burns / 0.108) ** (-0.37))
        )
    else:
        r_spinup_burns = float("inf")

    # Annular holdup volume V_holdup = integral 2*pi*r * f_wet(r) * h(r) dr
    r_faces = np.empty(N + 1, dtype=float)
    r_faces[0] = 0.0 if itype != "collar" else r_grid[0]
    r_faces[1:-1] = 0.5 * (r_grid[:-1] + r_grid[1:])
    r_faces[-1] = R_disk
    ring_areas = np.maximum(np.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2), 0.0)
    V_holdup = float(np.sum(ring_areas * f_wet * h_final))
    Q_out = float(Q_r[-1]) if f_wet[-1] > 0.0 else 0.0
    m_dot_out = float(m_dot_r[-1]) if f_wet[-1] > 0.0 else 0.0
    tau_res = V_holdup / max(float(Q_in_m3_s), 1.0e-15)

    return {
        "r_m": r_grid,
        "ring_areas_m2": ring_areas,
        "h_m": h_final,
        "h_continuous_m": h_cont,
        "h_sup_m": h_sup_grid,
        "h_sub_m": h_sub_grid,
        "h_nusselt_m": h_nusselt,
        "u_r_m_s": u_r_final,
        "v_theta_m_s": vth_grid,
        "Q_r_m3_s": Q_r,
        "Q_out_m3_s": Q_out,
        "m_dot_r_kg_s": m_dot_r,
        "m_dot_out_kg_s": m_dot_out,
        "f_wet": f_wet,
        "r_jump_m": r_jump,
        "r_tear_m": r_tear,
        "r_dryout_m": r_dryout,
        "r_spinup_burns_m": r_spinup_burns,
        "holdup_volume_m3": V_holdup,
        "residence_time_s": float(tau_res),
        "contact_angle_deg": float(theta_deg),
        "Bo_rot_rim": float(Bo_rot_rim),
        "omega_ipatova": omega_ipatova,
        "Gamma_kapitza": Gamma_kapitza,
        "Re_ipatova": Re_ipatova,
        "Bo_inv_ipatova": Bo_inv_ipatova,
        "ipatova_regime": ipatova_regime,
        "v1_slip_ratio": v1_grid,
        "flow_regime": flow_regime,
    }


def _solve_advection_dispersion_1d(
    m_dot_faces, G_disp_int, Y_inlet, source_minus_sink_mol_s, linear_sink_kg_s=None
):
    """
    Solves the conservative 1D radial steady-state advection + Taylor-Aris dispersion
    tridiagonal system for specific mole numbers Y_k [mol species / kg total liquid]:

      (m_dot_{k+1/2} + K_sink,k) * Y_k - m_dot_{k-1/2} * Y_{k-1}
      + G_{k+1/2} * (Y_k - Y_{k+1}) - G_{k-1/2} * (Y_{k-1} - Y_k) = S_k

    with Danckwerts inlet (k=0, m_dot_{-1/2} * Y_inlet) and zero-gradient rim outlet (G_{N-1/2}=0).
    """
    N = len(source_minus_sink_mol_s)
    lower = np.zeros(N - 1, dtype=float)
    diag = np.zeros(N, dtype=float)
    upper = np.zeros(N - 1, dtype=float)
    rhs = np.asarray(source_minus_sink_mol_s, dtype=float).copy()

    m_in_cells = m_dot_faces[:-1]
    m_out_cells = m_dot_faces[1:]

    # Ensure tiny positive floor on dry cells so matrix stays strictly non-singular
    diag[:] = np.maximum(m_out_cells, 1.0e-15)
    if linear_sink_kg_s is not None:
        diag += np.maximum(np.asarray(linear_sink_kg_s, dtype=float), 0.0)
    diag[:-1] += G_disp_int
    diag[1:] += G_disp_int

    lower[:] = -m_in_cells[1:] - G_disp_int
    upper[:] = -G_disp_int
    rhs[0] += m_in_cells[0] * float(Y_inlet)

    # Thomas tridiagonal solve
    c_p = np.zeros(N - 1, dtype=float)
    d_p = np.zeros(N, dtype=float)
    c_p[0] = upper[0] / diag[0]
    d_p[0] = rhs[0] / diag[0]
    for i in range(1, N):
        den = diag[i] - lower[i - 1] * c_p[i - 1]
        if i < N - 1:
            c_p[i] = upper[i] / den
        d_p[i] = (rhs[i] - lower[i - 1] * d_p[i - 1]) / den

    Y = np.empty(N, dtype=float)
    Y[-1] = d_p[-1]
    for i in range(N - 2, -1, -1):
        Y[i] = d_p[i] - c_p[i] * Y[i + 1]
    return Y


def _solve_coupled_1d1d_thermal_system(
    r_grid,
    ring_areas,
    f_wet,
    h_film,
    m_dot_faces,
    cp_L_arr,
    k_L_arr,
    rho_L_arr,
    D_r_eff_arr,
    T_inlet_K,
    h_G_wet_arr,
    h_G_dry_arr,
    h_Lw_arr,
    q_source_liq_W,
    T_air_top_K,
    T_amb_bot_K,
    rpm,
    diameter,
    wafer_thickness_m,
    P_system,
    wafer_backside_mode,
    n2_gap_m,
    h_backside_override,
    q_ext_bot_W_m2,
    include_radiation,
    T_w_guess,
    T_L_prev=None,
    T_w_prev=None,
    dt_s=None,
):
    """
    Simultaneously solves the coupled 2N x 2N axisymmetric 1D liquid-film advection-dispersion
    energy balance + 1D radial crystalline silicon wafer heat-conduction balance WITHOUT any
    fixed wafer temperature boundary condition!

    Direct simultaneous coupling of [T_L(r_0..R), T_w(r_0..R)] eliminates operator-splitting
    stiffness even for ultra-thin high-RPM films where h_Lw ~ 5e4 W/(m^2*K).
    """
    N = len(r_grid)
    R_disk = 0.5 * float(diameter)
    r_faces = np.empty(N + 1, dtype=float)
    r_faces[0] = 0.0
    r_faces[1:-1] = 0.5 * (r_grid[:-1] + r_grid[1:])
    r_faces[-1] = max(R_disk, float(r_grid[-1]))
    dr_c = np.maximum(r_grid[1:] - r_grid[:-1], 1.0e-9)

    is_trans = (dt_s is not None) and (float(dt_s) > 0.0) and (T_L_prev is not None) and (T_w_prev is not None)

    # Radial thermal dispersion + conduction conductance in the liquid film [W/K]
    k_eff_L = k_L_arr + rho_L_arr * cp_L_arr * D_r_eff_arr
    k_eff_face = 0.5 * (k_eff_L[:-1] + k_eff_L[1:])
    fw_face = 0.5 * (f_wet[:-1] + f_wet[1:])
    h_face = 0.5 * (h_film[:-1] + h_film[1:])
    G_L_int = 2.0 * np.pi * r_faces[1:-1] * fw_face * h_face * k_eff_face / dr_c

    T_w_iter = np.asarray(T_w_guess, dtype=float).copy()
    q_ext = np.broadcast_to(np.asarray(q_ext_bot_W_m2, dtype=float), (N,)).copy()

    T_L_sol = T_w_iter.copy()
    T_w_sol = T_w_iter.copy()
    h_bot_tot = np.zeros(N, dtype=float)
    k_si = np.zeros(N, dtype=float)

    for _ in range(4):
        k_si = np.array([get_silicon_wafer_properties(tk, wafer_thickness_m)["k_Si"] for tk in T_w_iter], dtype=float)
        cp_si = np.array([get_silicon_wafer_properties(tk, wafer_thickness_m)["Cp_Si"] for tk in T_w_iter], dtype=float)
        si_m = get_silicon_wafer_properties(float(np.mean(T_w_iter)), wafer_thickness_m)
        rho_si = si_m["rho_Si"]
        eps_si = si_m["emissivity_Si"]

        k_si_face = (2.0 * k_si[:-1] * k_si[1:]) / np.maximum(k_si[:-1] + k_si[1:], 1.0e-9)
        G_Si_int = 2.0 * np.pi * r_faces[1:-1] * float(wafer_thickness_m) * k_si_face / dr_c

        h_bot_val = wafer_backside_heat_transfer_coefficient(
            rpm,
            diameter,
            float(np.mean(T_w_iter)),
            T_amb_bot_K=T_amb_bot_K,
            P_Pa=P_system,
            backside_mode=wafer_backside_mode,
            n2_gap_m=n2_gap_m,
            h_backside_override=h_backside_override,
        )
        G_Si_rim = 2.0 * np.pi * r_faces[-1] * float(wafer_thickness_m) * max(h_bot_val, 5.0)
        h_rad = (
            eps_si * STEFAN_BOLTZMANN * ((T_w_iter ** 2 + float(T_amb_bot_K) ** 2) * (T_w_iter + float(T_amb_bot_K)))
            if include_radiation
            else np.zeros(N, dtype=float)
        )
        h_bot_tot = h_bot_val + h_rad

        # Interleaved banded 2N x 2N system with unknown ordering [T_L,0, T_w,0, T_L,1, T_w,1, ...].
        # Every radial neighbor (k-1, k+1) and local liquid-wafer coupling (T_L,k <-> T_w,k)
        # lies strictly within bandwidth l = u = 2, giving exact O(N) time and O(N) memory.
        ab = np.zeros((5, 2 * N), dtype=float)
        b_vec = np.zeros(2 * N, dtype=float)

        A_wet = ring_areas * f_wet
        A_dry = ring_areas * (1.0 - f_wet)

        for k in range(N):
            rl = 2 * k
            rw = 2 * k + 1
            m_in = m_dot_faces[k]
            m_out = m_dot_faces[k + 1]
            if f_wet[k] <= 1.0e-6 or (m_in <= 1.0e-14 and m_out <= 1.0e-14):
                # Dry cell: pin dummy liquid temperature to wafer temperature
                ab[2, rl] = 1.0
                ab[1, rw] = -1.0  # A[rl, rw] -> ab[2 + rl - rw, rw] = ab[1, rw]
                b_vec[rl] = 0.0
            else:
                cp_k = cp_L_arr[k]
                c_trans_L = (A_wet[k] * h_film[k] * rho_L_arr[k] * cp_k / float(dt_s)) if is_trans else 0.0
                # Conservatively written enthalpy difference m_in * cp_k * (T_L,k - T_L,k-1) + ...
                # Using m_in * cp_k on (T_L,k - T_L,k-1) guarantees exact constant-T preservation when evap=0!
                adv_k = max(m_in, 1.0e-14) * cp_k
                ab[2, rl] += adv_k + c_trans_L + A_wet[k] * (h_G_wet_arr[k] + h_Lw_arr[k])
                ab[1, rw] -= A_wet[k] * h_Lw_arr[k]  # A[rl, rw]
                b_vec[rl] += (
                    q_source_liq_W[k]
                    + A_wet[k] * h_G_wet_arr[k] * float(T_air_top_K)
                    + (c_trans_L * float(T_L_prev[k]) if is_trans else 0.0)
                )
                if k == 0:
                    b_vec[rl] += adv_k * float(T_inlet_K)
                else:
                    ab[4, rl - 2] -= adv_k  # A[rl, rl-2] -> ab[2 + 2, rl-2]

                if k > 0:
                    ab[2, rl] += G_L_int[k - 1]
                    ab[4, rl - 2] -= G_L_int[k - 1]
                if k < N - 1:
                    ab[2, rl] += G_L_int[k]
                    ab[0, rl + 2] -= G_L_int[k]  # A[rl, rl+2] -> ab[2 - 2, rl+2]

            # Wafer radial energy balance row (rw = 2*k + 1)
            c_trans_W = (ring_areas[k] * rho_si * cp_si[k] * float(wafer_thickness_m) / float(dt_s)) if is_trans else 0.0
            ab[2, rw] += (
                c_trans_W
                + A_wet[k] * h_Lw_arr[k]
                + A_dry[k] * h_G_dry_arr[k]
                + ring_areas[k] * h_bot_tot[k]
            )
            ab[3, rl] -= A_wet[k] * h_Lw_arr[k]  # A[rw, rl] -> ab[2 + 1, rl]
            b_vec[rw] += (
                A_dry[k] * h_G_dry_arr[k] * float(T_air_top_K)
                + ring_areas[k] * (h_bot_tot[k] * float(T_amb_bot_K) + q_ext[k])
                + (c_trans_W * float(T_w_prev[k]) if is_trans else 0.0)
            )
            if k > 0:
                ab[2, rw] += G_Si_int[k - 1]
                ab[4, rw - 2] -= G_Si_int[k - 1]  # A[rw, rw-2]
            if k < N - 1:
                ab[2, rw] += G_Si_int[k]
                ab[0, rw + 2] -= G_Si_int[k]  # A[rw, rw+2]
            else:
                ab[2, rw] += G_Si_rim
                b_vec[rw] += G_Si_rim * float(T_amb_bot_K)

        sol_2n = solve_banded((2, 2), ab, b_vec, overwrite_ab=True, overwrite_b=True)
        T_L_sol = np.clip(sol_2n[0::2], 245.0, 680.0)
        T_w_sol = np.clip(sol_2n[1::2], 245.0, 680.0)
        if float(np.max(np.abs(T_w_sol - T_w_iter))) < 1.0e-5:
            break
        T_w_iter = T_w_sol.copy()

    q_liq_to_w_flux = f_wet * h_Lw_arr * (T_L_sol - T_w_sol)
    q_bot_flux = h_bot_tot * (T_w_sol - float(T_amb_bot_K)) - q_ext
    return {
        "T_L_K": T_L_sol,
        "T_wafer_K": T_w_sol,
        "k_Si_W_m_K": k_si,
        "h_bot_W_m2_K": h_bot_tot,
        "q_liq_to_wafer_W_m2": q_liq_to_w_flux,
        "q_bot_loss_W_m2": q_bot_flux,
        "Q_liq_to_wafer_W": float(np.sum(ring_areas * q_liq_to_w_flux)),
        "Q_bot_loss_W": float(np.sum(ring_areas * q_bot_flux)),
    }


def solve_wafer_1d1d_linking_scale(
    Q_in_m3_s,
    rpm,
    wt_inlet,
    T_inlet_K=298.15,
    P_system=101325.0,
    diameter=0.300,
    model="H2SO4",
    surface_state="hydrophilic",
    contact_angle_deg=None,
    prewetted=False,
    inlet_type="top_jet",
    nozzle_diameter_m=0.004,
    r_inlet_m=None,
    h_inlet_m=None,
    n_radial=DEFAULT_N_RADIAL,
    T_air_K=298.15,
    RH_air=0.01,
    T_amb_bot_K=None,
    wafer_thickness_m=775e-6,
    wafer_backside_mode="free_spinning_air",
    n2_gap_m=1.0e-3,
    h_backside_override=None,
    q_ext_bot_W_m2=0.0,
    include_radiation=True,
    include_marangoni=True,
    include_air_shear=True,
    include_liquid_resistance=True,
    include_acid_evaporation=None,
    include_decomposition=True,
    decomposition_mode="unstabilized_hydrothermal",
    spm_vol_ratio=(4.0, 1.0),
    wt_h2o2_feed=30.0,
    caro_feed_mode="co_dispense",
    trace_metal_ppm=0.0,
    max_outer_iter=25,
    tol_rel=2.0e-4,
    relax=0.60,
    transient_end_s=None,
    transient_dt_s=1.0,
    backend="auto",
):
    """
    Axisymmetric 1D-Liquid + 1D-Wafer (`1D1D`) Linking-Scale Solver for Top-Jet
    Chemical Dispense on a Spinning Silicon Wafer Across All Acid Systems:
      - `model="H2SO4"`: Aqueous H2SO4 (0-99.9 wt%)
      - `model="HF"`:    Aqueous HF (0-99 wt%, volatile monomer/hexamer VLE)
      - `model="H2O2"`:  Aqueous H2O2 (0-98 wt%, coupled VLE + exothermic decomposition)
      - `model="CARO"`:  Reactive Piranha / Caro's Acid (H2SO4 + H2O2 <-> H2SO5 + H2O +
                         radicals OH•, SO4•-, HO2•, 1O2 + O2 generation + Zeleznik 1991
                         dilution & reaction calorimetry!)

    Key Physics:
      1. Perfect circumferential (theta) mixing with full 1D radial resolution r in [r_0, R].
      2. Coupled variable-viscosity / variable-surface-tension hydrodynamics (Reisfeld et al.
         1991; Dandapat & Ray 1994; Wang & Khayat 2018; Bhagat et al. 2018), tracking
         supercritical flow, hydraulic jump, hydrophilic full-wetting vs. hydrophobic
         puddle/rivulet tearing, and exact steady-state liquid outlet Q_out(R).
      3. Conservative radial advection + exact semi-parabolic Taylor-Aris radial dispersion
         D_r,eff(r) = D_L + (2/105) * u_r^2 * h^2 / D_L, outputting radial Péclet and
         First & Second Damköhler numbers (Da_I,evap, Da_II,disp,evap, Da_I,rxn, Da_II,disp,rxn).
      4. Simultaneous 2N x 2N conjugate energy balance between T_L(r) and crystalline silicon
         wafer T_w(r) WITHOUT any fixed temperature boundary on the wafer side.
    """
    mdl = str(model).strip().upper()
    if mdl not in ("H2SO4", "HF", "H2O2", "CARO"):
        raise ValueError(f"Unsupported model '{model}'. Choose from 'H2SO4', 'HF', 'H2O2', 'CARO'.")

    b_mode, cpp_mod = resolve_backend(backend)
    _hvap_fn = cpp_mod.get_latent_heat_vaporization if b_mode == "cpp" else get_latent_heat_vaporization
    _caro_rxn_fn = cpp_mod.calculate_caro_rxn_equi if b_mode == "cpp" else calculate_caro_rxn_equi
    _caro_kin_fn = cpp_mod.calculate_caro_kinetics_and_radicals if b_mode == "cpp" else calculate_caro_kinetics_and_radicals
    _h2o2_dec_fn = cpp_mod.calculate_h2o2_decomposition_rate if b_mode == "cpp" else calculate_h2o2_decomposition_rate

    if include_acid_evaporation is None:
        include_acid_evaporation = mdl in ("HF", "H2O2", "CARO")

    T_amb_bot = float(T_air_K) if T_amb_bot_K is None else float(T_amb_bot_K)
    R_disk = 0.5 * float(diameter)
    N = int(max(n_radial, 20))
    r_min = float(r_inlet_m) if (inlet_type == "collar" and r_inlet_m is not None) else max(0.5 * float(nozzle_diameter_m), 1.5e-3)
    r_grid = np.linspace(r_min, R_disk, N)

    y_bulk_H2O = water_mole_fraction(T_air_K, RH=RH_air, P_total=P_system)[0]

    # Determine inlet feed state & specific mole numbers Y_in [mol/kg]
    M_W = mol_weight_h2o
    if mdl == "CARO":
        M_S = mol_weight_h2so4
        M_P = mol_weight_h2o2
        M_C = mol_weight_h2so5
        v_s_rat, v_p_rat = float(spm_vol_ratio[0]), float(spm_vol_ratio[1])
        rho_s_in = (cpp_mod.calculate_h2so4_density if b_mode == "cpp" else calculate_h2so4_density)(wt_inlet, T_inlet_K)
        rho_p_in = (cpp_mod.calculate_h2o2_density if b_mode == "cpp" else calculate_h2o2_density)(wt_h2o2_feed, T_inlet_K)
        Q_s_in = float(Q_in_m3_s) * (v_s_rat / max(v_s_rat + v_p_rat, 1.0e-12))
        Q_p_in = float(Q_in_m3_s) * (v_p_rat / max(v_s_rat + v_p_rat, 1.0e-12))
        m_dot_s_stream = Q_s_in * rho_s_in
        m_dot_p_stream = Q_p_in * rho_p_in
        m_dot_in_tot = max(m_dot_s_stream + m_dot_p_stream, 1.0e-15)

        ws_f = float(np.clip(wt_inlet, 1.0, 99.9)) / 100.0
        wp_f = float(np.clip(wt_h2o2_feed, 0.5, 98.0)) / 100.0
        n_dot_S0 = (m_dot_s_stream * ws_f) / M_S
        n_dot_P0 = (m_dot_p_stream * wp_f) / M_P
        n_dot_W0 = (m_dot_s_stream * (1.0 - ws_f) + m_dot_p_stream * (1.0 - wp_f)) / M_W

        if str(caro_feed_mode).lower() == "premixed":
            # Pre-equilibrated Caro feed entering at T_inlet_K
            _caro_eq_in = cpp_mod.calculate_caro_equilibrium if b_mode == "cpp" else calculate_caro_equilibrium
            _, det_in = _caro_eq_in(
                n_dot_S0, n_dot_P0, n_dot_W0, T_system=T_inlet_K, equilibrate_caro=True, return_details=True
            )
            zeta_in = det_in["zeta_caro"]
            n_dot_C_in = zeta_in * n_dot_P0
            n_dot_S_in = max(n_dot_S0 - n_dot_C_in, 0.0)
            n_dot_P_in = max(n_dot_P0 - n_dot_C_in, 0.0)
            n_dot_W_in = n_dot_W0 + n_dot_C_in
            T_feed_eff_K = float(T_inlet_K)
            Q_codisp_mix_W = 0.0
        else:
            # Co-dispense at wafer center: two streams at T_inlet_K impinge & release Zeleznik dilution enthalpy!
            from heat_transfer import compute_adiabatic_spm_mixing

            mix_ad = compute_adiabatic_spm_mixing(
                v_s_rat,
                v_p_rat,
                wt_h2so4=wt_inlet,
                wt_h2o2=wt_h2o2_feed,
                T_init_K=T_inlet_K,
                include_caro_equilibrium=False,
                decomposition_fraction=0.0,
                backend=b_mode,
            )
            # Instantaneous protonation/hydration heat elevates feed impingement temperature while
            # finite-rate H2SO5 formation & radical kinetics evolve radially across r!
            T_feed_eff_K = float(mix_ad["T_adiabatic_K"])
            Q_codisp_mix_W = float(mix_ad["Q_dilution_kJ_kg"] * 1.0e3 * m_dot_in_tot)
            n_dot_C_in = 0.0
            n_dot_S_in = n_dot_S0
            n_dot_P_in = n_dot_P0
            n_dot_W_in = n_dot_W0

        Y_in = np.array([n_dot_S_in, n_dot_P_in, n_dot_C_in, n_dot_W_in], dtype=float) / m_dot_in_tot
        wt_backbone_init = (n_dot_S0 * M_S / max(n_dot_S0 * M_S + (n_dot_W0 + n_dot_P0) * M_W, 1.0e-30)) * 100.0
    else:
        M_A = comp_data[mdl]["mol_weight"]
        w_in = float(np.clip(wt_inlet, 1.0e-4, 99.95)) / 100.0
        if mdl == "HF":
            rho_in0 = (cpp_mod.calculate_hf_density if b_mode == "cpp" else calculate_hf_density)(wt_inlet, T_inlet_K)
        elif mdl == "H2O2":
            rho_in0 = (cpp_mod.calculate_h2o2_density if b_mode == "cpp" else calculate_h2o2_density)(wt_inlet, T_inlet_K)
        else:
            rho_in0 = (cpp_mod.calculate_h2so4_density if b_mode == "cpp" else calculate_h2so4_density)(wt_inlet, T_inlet_K)
        m_dot_in_tot = max(float(Q_in_m3_s) * rho_in0, 1.0e-15)
        Y_in = np.array([w_in / M_A, (1.0 - w_in) / M_W], dtype=float)
        T_feed_eff_K = float(T_inlet_K)
        Q_codisp_mix_W = 0.0
        wt_backbone_init = float(wt_inlet)

    # State arrays across r_grid
    Y_spec = np.tile(Y_in[:, None], (1, N))
    T_L_r = np.full(N, T_feed_eff_K, dtype=float)
    T_w_r = np.full(N, 0.5 * (T_feed_eff_K + T_amb_bot), dtype=float)
    m_dot_r = np.full(N, m_dot_in_tot, dtype=float)
    m_dot_faces = np.full(N + 1, m_dot_in_tot, dtype=float)

    def _eval_local_props(Y_mat, T_arr):
        if b_mode == "cpp":
            T_c = np.ascontiguousarray(T_arr, dtype=float)
            if mdl == "CARO":
                return cpp_mod.batch_evaluate_caro_wafer_props(
                    np.maximum(np.ascontiguousarray(Y_mat[0, :], dtype=float), 0.0),
                    np.maximum(np.ascontiguousarray(Y_mat[1, :], dtype=float), 0.0),
                    np.maximum(np.ascontiguousarray(Y_mat[2, :], dtype=float), 0.0),
                    np.maximum(np.ascontiguousarray(Y_mat[3, :], dtype=float), 0.0),
                    T_c,
                )
            return cpp_mod.batch_evaluate_binary_wafer_props(
                np.maximum(np.ascontiguousarray(Y_mat[0, :], dtype=float), 0.0),
                np.maximum(np.ascontiguousarray(Y_mat[1, :], dtype=float), 1.0e-15),
                T_c,
                mdl,
            )

        rho_a = np.empty(N, dtype=float)
        mu_a = np.empty(N, dtype=float)
        sig_a = np.empty(N, dtype=float)
        cp_a = np.empty(N, dtype=float)
        kL_a = np.empty(N, dtype=float)
        wt_a = np.empty(N, dtype=float)
        wt_p_a = np.zeros(N, dtype=float)
        wt_c_a = np.zeros(N, dtype=float)

        for k in range(N):
            Tk = float(T_arr[k])
            if mdl == "CARO":
                ys, yp, yc, yw = [max(float(Y_mat[j, k]), 0.0) for j in range(4)]
                ms = ys * mol_weight_h2so4
                mp = yp * mol_weight_h2o2
                mc = yc * mol_weight_h2so5
                mw = max(yw * M_W, 1.0e-12)
                mt = max(ms + mp + mc + mw, 1.0e-12)
                ws_pct = (ms / mt) * 100.0
                wp_pct = (mp / mt) * 100.0
                wc_pct = (mc / mt) * 100.0
                # Equivalent sulfate backbone wt% for transport & viscosity
                ns_eq = ys + yc
                nw_eq = max(yw - yc + yp, 1.0e-12)
                wb_pct = (ns_eq * mol_weight_h2so4 / max(ns_eq * mol_weight_h2so4 + nw_eq * M_W, 1.0e-15)) * 100.0
                wt_a[k] = wb_pct
                wt_p_a[k] = wp_pct
                wt_c_a[k] = wc_pct
                rho_a[k] = calculate_caro_density(ws_pct, Tk, wt_peroxide=wp_pct, wt_caro=wc_pct)
                mu_a[k] = get_liquid_viscosity(Tk, wb_pct, model="H2SO4")
                sig_a[k] = get_surface_tension(Tk, wb_pct, model="CARO", wt_peroxide=wp_pct + wc_pct)
                cp_a[k] = get_liquid_cp(Tk, wb_pct, model="H2SO4")
                kL_a[k] = get_liquid_thermal_conductivity(Tk, wb_pct, model="H2SO4")
            else:
                M_A = comp_data[mdl]["mol_weight"]
                ya = max(float(Y_mat[0, k]), 0.0)
                yw = max(float(Y_mat[1, k]), 1.0e-15)
                ma = ya * M_A
                mw = yw * M_W
                wk_pct = float(np.clip((ma / max(ma + mw, 1.0e-15)) * 100.0, 1.0e-4, 99.95))
                wt_a[k] = wk_pct
                if mdl == "HF":
                    rho_a[k] = calculate_hf_density(wk_pct, Tk)
                elif mdl == "H2O2":
                    rho_a[k] = calculate_h2o2_density(wk_pct, Tk)
                else:
                    rho_a[k] = calculate_h2so4_density(wk_pct, Tk)
                mu_a[k] = get_liquid_viscosity(Tk, wk_pct, model=mdl)
                sig_a[k] = get_surface_tension(Tk, wk_pct, model=mdl)
                cp_a[k] = get_liquid_cp(Tk, wk_pct, model=mdl)
                kL_a[k] = get_liquid_thermal_conductivity(Tk, wk_pct, model=mdl)

        return rho_a, mu_a, sig_a, cp_a, kL_a, wt_a, wt_p_a, wt_c_a

    def _single_coupled_sweep(Y_curr, T_L_curr, T_w_curr, m_faces_curr, T_L_prev=None, T_w_prev=None, dt_step=None):
        rho_a, mu_a, sig_a, cp_a, kL_a, wt_a, wt_p_a, wt_c_a = _eval_local_props(Y_curr, T_L_curr)
        dsig_dr = np.gradient(sig_a, r_grid) if include_marangoni else np.zeros(N, dtype=float)
        m_centers_in = 0.5 * (m_faces_curr[:-1] + m_faces_curr[1:])

        hydro = solve_wafer_1d_hydrodynamics(
            Q_in_m3_s=m_dot_in_tot / max(rho_a[0], 100.0),
            rpm=rpm,
            diameter=diameter,
            inlet_type=inlet_type,
            nozzle_diameter_m=nozzle_diameter_m,
            r_inlet_m=r_inlet_m,
            h_inlet_m=h_inlet_m,
            r_grid_m=r_grid,
            rho_L=rho_a,
            mu_L=mu_a,
            sigma_L=sig_a,
            m_dot_r_kg_s=m_centers_in,
            dsigma_dr_N_m2=dsig_dr,
            surface_state=surface_state,
            contact_angle_deg=contact_angle_deg,
            prewetted=prewetted,
            model=mdl,
            wt_percent=wt_a,
            T_L_K=T_L_curr,
            P_Pa=P_system,
            include_air_shear=include_air_shear,
        )

        ring_areas = hydro["ring_areas_m2"]
        f_wet = hydro["f_wet"]
        A_wet = ring_areas * f_wet
        h_film = hydro["h_m"]
        u_r = hydro["u_r_m_s"]

        # Wave enhancement factor on spinning wavy films (Prieling & Steiner 2013; Charwat 1972)
        Re_film = np.maximum(hydro["Q_r_m3_s"], 0.0) / np.maximum(2.0 * np.pi * r_grid * (mu_a / rho_a), 1.0e-12)
        wave_enh = 1.0 + 0.25 * np.tanh(np.maximum(Re_film - 15.0, 0.0) / 80.0)

        # Evaluate local VLE, evaporation rates, and chemical reaction sources at every radial ring
        evap_H2O_mol_s = np.zeros(N, dtype=float)
        evap_acid_mol_s = np.zeros(N, dtype=float)
        evap_H2O2_mol_s = np.zeros(N, dtype=float)
        evap_mass_flux = np.zeros(N, dtype=float)

        rxn_src = np.zeros_like(Y_curr)
        gas_loss_rxn_kg_s = np.zeros(N, dtype=float)
        q_source_liq_W = np.zeros(N, dtype=float)
        k_rxn_eff_s = np.zeros(N, dtype=float)

        y_int_H2O = np.zeros(N, dtype=float)
        y_int_acid = np.zeros(N, dtype=float)
        y_int_H2O2 = np.zeros(N, dtype=float)
        c_Caro_M = np.zeros(N, dtype=float)
        c_H2O2_M = np.zeros(N, dtype=float)
        c_OH_M = np.zeros(N, dtype=float)
        c_SO4_rad_M = np.zeros(N, dtype=float)
        c_1O2_M = np.zeros(N, dtype=float)

        wet_idx = np.flatnonzero((f_wet > 1.0e-6) & (h_film > 1.0e-8))
        if len(wet_idx) > 0:
            if b_mode == "cpp":
                T_wet = np.ascontiguousarray(T_L_curr[wet_idx], dtype=float)
                if mdl == "CARO":
                    yw_b, yp_b, ya_b, _, _, _ = cpp_mod.batch_evaluate_caro_interfacial_vle(
                        np.maximum(np.ascontiguousarray(Y_curr[0, wet_idx], dtype=float), 1.0e-14),
                        np.maximum(np.ascontiguousarray(Y_curr[1, wet_idx], dtype=float), 0.0),
                        np.maximum(np.ascontiguousarray(Y_curr[2, wet_idx], dtype=float), 0.0),
                        np.maximum(np.ascontiguousarray(Y_curr[3, wet_idx], dtype=float), 1.0e-12),
                        T_wet,
                        P_system,
                        False,
                    )
                    y_int_H2O[wet_idx] = yw_b
                    y_int_H2O2[wet_idx] = yp_b
                    y_int_acid[wet_idx] = ya_b
                else:
                    _, _, ya_b, yw_b, _ = cpp_mod.batch_run_vlce_flash(
                        np.ascontiguousarray(wt_a[wet_idx], dtype=float),
                        T_wet,
                        P_system,
                        mdl,
                        True,
                    )
                    y_int_acid[wet_idx] = ya_b
                    y_int_H2O[wet_idx] = yw_b
            else:
                for kw in wet_idx:
                    Tk_w = float(T_L_curr[kw])
                    if mdl == "CARO":
                        st_c = evaluate_caro_vle_state(
                            max(float(Y_curr[0, kw]), 1.0e-14),
                            max(float(Y_curr[1, kw]), 0.0),
                            max(float(Y_curr[3, kw]), 1.0e-12),
                            n_H2SO5=max(float(Y_curr[2, kw]), 0.0),
                            T_system=Tk_w,
                            P_system=P_system,
                            equilibrate_caro=False,
                            include_full_details=False,
                            backend="python",
                        )
                        y_int_H2O[kw] = st_c["y_H2O_interface"]
                        y_int_H2O2[kw] = st_c["y_H2O2_interface"]
                        y_int_acid[kw] = st_c["y_acid_interface"]
                    else:
                        _, y_int_w, _ = run_vlce_flash_calculation(
                            float(wt_a[kw]), Tk_w, P_system, model=mdl, interfacial=True, backend="python"
                        )
                        y_int_acid[kw] = float(y_int_w[0])
                        y_int_H2O[kw] = float(y_int_w[1])

        for k in wet_idx:
            Tk = float(T_L_curr[k])
            T_fg = 0.5 * (Tk + float(T_air_K))
            c_G = P_system / (R * T_fg)
            V_ring_L = max(A_wet[k] * h_film[k] * 1.0e3, 1.0e-15)

            if mdl == "CARO":
                ys, yp, yc, yw = [max(float(Y_curr[j, k]), 0.0) for j in range(4)]
                yw = max(yw, 1.0e-12)
                yh_i = float(y_int_H2O[k])
                yp_i = float(y_int_H2O2[k])
                ya_i = float(y_int_acid[k])

                n_tot_spec = max(ys + yp + yc + yw, 1.0e-12)
                c_L_tot = rho_a[k] * n_tot_spec
                part_w = (yh_i / max(yw / n_tot_spec, 1.0e-12)) * (c_G / max(c_L_tot, 1.0))
                part_p = (yp_i / max(max(yp, 1e-15) / n_tot_spec, 1.0e-12)) * (c_G / max(c_L_tot, 1.0))
                part_a = (ya_i / max(max(ys, 1e-15) / n_tot_spec, 1.0e-12)) * (c_G / max(c_L_tot, 1.0))

                mt_w = local_wafer_mass_transfer_coefficient(
                    r_grid[k], u_r[k], h_film[k], Tk, T_air_K, P_system, wt_a[k], rpm, diameter,
                    component="H2O", model="CARO", RH=RH_air, partition_m=part_w,
                    include_liquid_resistance=include_liquid_resistance, wave_enhancement=wave_enh[k], rho_L=rho_a[k],
                )["K_G_m_s"]
                mt_p = local_wafer_mass_transfer_coefficient(
                    r_grid[k], u_r[k], h_film[k], Tk, T_air_K, P_system, wt_a[k], rpm, diameter,
                    component="H2O2", model="CARO", RH=RH_air, partition_m=part_p,
                    include_liquid_resistance=include_liquid_resistance, wave_enhancement=wave_enh[k], rho_L=rho_a[k],
                )["K_G_m_s"]
                mt_a = local_wafer_mass_transfer_coefficient(
                    r_grid[k], u_r[k], h_film[k], Tk, T_air_K, P_system, wt_a[k], rpm, diameter,
                    component="Acid", model="CARO", RH=RH_air, partition_m=part_a,
                    include_liquid_resistance=include_liquid_resistance, wave_enhancement=wave_enh[k], rho_L=rho_a[k],
                )["K_G_m_s"]

                y_vap_int = min(yh_i + (yp_i + ya_i if include_acid_evaporation else 0.0), 0.992)
                dy_tot = max(y_vap_int - y_bulk_H2O, 0.0)
                stef_fac = (
                    np.log((1.0 - min(y_bulk_H2O, 0.98)) / (1.0 - y_vap_int)) / dy_tot
                    if dy_tot > 1.0e-6
                    else 1.0
                )
                Nw_flux = mt_w * c_G * stef_fac * max(0.0, yh_i - y_bulk_H2O)
                Np_flux = (mt_p * c_G * stef_fac * max(0.0, yp_i)) if include_acid_evaporation else 0.0
                Na_flux = (mt_a * c_G * stef_fac * max(0.0, ya_i)) if include_acid_evaporation else 0.0

                evap_H2O_mol_s[k] = A_wet[k] * Nw_flux
                evap_H2O2_mol_s[k] = A_wet[k] * Np_flux
                evap_acid_mol_s[k] = A_wet[k] * Na_flux
                evap_mass_flux[k] = Nw_flux * M_W + Np_flux * mol_weight_h2o2 + Na_flux * mol_weight_h2so4

                # Liquid-phase Caro kinetics, radicals, and pseudo-first-order rate coefficients
                rho_L_kg_L = rho_a[k] * 1.0e-3
                m_ring_kg = A_wet[k] * h_film[k] * rho_a[k]
                c_S_k = ys * rho_L_kg_L
                c_P_k = max(yp * rho_L_kg_L, 1.0e-14)
                c_C_k = max(yc * rho_L_kg_L, 1.0e-14)
                c_W_k = yw * rho_L_kg_L
                c_Caro_M[k] = yc * rho_L_kg_L
                c_H2O2_M[k] = yp * rho_L_kg_L

                ns_eq = ys + yc
                nw_eq = max(yw - yc + yp, 1.0e-12)
                xs_eq = ns_eq / max(ns_eq + nw_eq, 1.0e-15)
                K_eq_app = _caro_rxn_fn(Tk)["K2_ermakov"] * np.exp(14.8 * xs_eq + 4.5 * (xs_eq ** 2))
                kin = _caro_kin_fn(
                    Tk,
                    c_H2SO4_M=c_S_k,
                    c_H2O2_M=yp * rho_L_kg_L,
                    c_Caro_M=yc * rho_L_kg_L,
                    c_H2O_M=c_W_k,
                    wt_h2so4_eq=wt_a[k],
                    K_eq_app=K_eq_app,
                    pH_eff=-1.0,
                    trace_metal_ppm=trace_metal_ppm,
                )
                c_OH_M[k] = kin["c_OH_rad_M"]
                c_SO4_rad_M[k] = kin["c_SO4_rad_M"]
                c_1O2_M[k] = kin["c_1O2_M"]

                # Store rate constants per unit Y_P and Y_C [kg liquid / s] for implicit conservative solve!
                R_f_forward = max(kin["r_form_fwd_M_s"], 0.0) * V_ring_L
                R_f_reverse = max(kin["r_form_rev_M_s"], 0.0) * V_ring_L
                R_hom = kin["r_hom_Caro_M_s"] * V_ring_L
                R_decP = kin["r_dec_H2O2_M_s"] * V_ring_L
                R_cross = (kin["r_cross_M_s"] + kin["r_BallEdwards_M_s"]) * V_ring_L

                # Effective first-order conductances [kg/s] so R = K * Y
                rxn_src[0, k] = (R_f_forward + R_decP + 0.5 * R_cross) / max(yp, 1.0e-15)  # K_P_loss [kg/s]
                rxn_src[1, k] = (R_f_reverse + R_hom + 0.5 * R_cross) / max(yc, 1.0e-15)   # K_C_loss [kg/s]
                rxn_src[2, k] = R_f_forward / max(yp, 1.0e-15)                             # K_P_to_C [kg/s]
                rxn_src[3, k] = R_f_reverse / max(yc, 1.0e-15)                             # K_C_to_P [kg/s]

                k_rxn_eff_s[k] = (abs(kin["r_caro_net_M_s"]) + kin["r_dec_H2O2_M_s"] + kin["r_hom_Caro_M_s"]) / max(c_P_k + c_C_k, 1.0e-6)
                gas_loss_rxn_kg_s[k] = (0.5 * (R_hom + R_decP) + R_cross) * mol_weight_o2
            else:
                M_A = comp_data[mdl]["mol_weight"]
                ya = max(float(Y_curr[0, k]), 0.0)
                yw = max(float(Y_curr[1, k]), 1.0e-15)
                n_tot_spec = ya + yw
                xa = ya / n_tot_spec
                xw = yw / n_tot_spec

                ya_i = float(y_int_acid[k])
                yh_i = float(y_int_H2O[k])

                c_L_tot = rho_a[k] * n_tot_spec
                part_w = (yh_i / max(xw, 1.0e-12)) * (c_G / max(c_L_tot, 1.0))
                part_a = (ya_i / max(xa, 1.0e-12)) * (c_G / max(c_L_tot, 1.0))

                mt_w = local_wafer_mass_transfer_coefficient(
                    r_grid[k], u_r[k], h_film[k], Tk, T_air_K, P_system, wt_a[k], rpm, diameter,
                    component="H2O", model=mdl, RH=RH_air, partition_m=part_w,
                    include_liquid_resistance=include_liquid_resistance, wave_enhancement=wave_enh[k], rho_L=rho_a[k],
                )["K_G_m_s"]
                mt_a = local_wafer_mass_transfer_coefficient(
                    r_grid[k], u_r[k], h_film[k], Tk, T_air_K, P_system, wt_a[k], rpm, diameter,
                    component="Acid", model=mdl, RH=RH_air, partition_m=part_a,
                    include_liquid_resistance=include_liquid_resistance, wave_enhancement=wave_enh[k], rho_L=rho_a[k],
                )["K_G_m_s"]

                y_vap_int = min(yh_i + (ya_i if include_acid_evaporation else 0.0), 0.992)
                dy_tot = max(y_vap_int - y_bulk_H2O, 0.0)
                stef_fac = (
                    np.log((1.0 - min(y_bulk_H2O, 0.98)) / (1.0 - y_vap_int)) / dy_tot
                    if dy_tot > 1.0e-6
                    else 1.0
                )
                Nw_flux = mt_w * c_G * stef_fac * max(0.0, yh_i - y_bulk_H2O)
                Na_flux = (mt_a * c_G * stef_fac * max(0.0, ya_i)) if include_acid_evaporation else 0.0

                evap_H2O_mol_s[k] = A_wet[k] * Nw_flux
                evap_acid_mol_s[k] = A_wet[k] * Na_flux
                evap_mass_flux[k] = Nw_flux * M_W + Na_flux * M_A

                if include_decomposition and mdl == "H2O2":
                    k_dec = _h2o2_dec_fn(Tk, wt_percent=wt_a[k], mode=decomposition_mode)
                    k_rxn_eff_s[k] = k_dec
                    m_ring_kg = A_wet[k] * h_film[k] * rho_a[k]
                    rxn_src[0, k] = k_dec * m_ring_kg  # Implicit first-order sink conductance [kg/s]
                    gas_loss_rxn_kg_s[k] = 0.5 * k_dec * m_ring_kg * ya * mol_weight_o2

        # Update conservative radial liquid mass flow m_dot_faces[0..N]
        m_faces_new = np.empty(N + 1, dtype=float)
        m_faces_new[0] = m_dot_in_tot
        for k in range(N):
            dm_evap = A_wet[k] * evap_mass_flux[k] + gas_loss_rxn_kg_s[k]
            if m_faces_new[k] <= 1.0e-15 or m_faces_new[k] <= 1.0e-8 * m_dot_in_tot:
                evap_scale = 0.0
                m_faces_new[k] = 0.0
            elif dm_evap >= m_faces_new[k]:
                evap_scale = m_faces_new[k] / dm_evap
            else:
                evap_scale = 1.0
            if evap_scale < 1.0:
                evap_H2O_mol_s[k] *= evap_scale
                evap_acid_mol_s[k] *= evap_scale
                evap_H2O2_mol_s[k] *= evap_scale
                evap_mass_flux[k] *= evap_scale
                gas_loss_rxn_kg_s[k] *= evap_scale
            m_rem = m_faces_new[k] - (A_wet[k] * evap_mass_flux[k] + gas_loss_rxn_kg_s[k])
            m_faces_new[k + 1] = 0.0 if m_rem <= 1.0e-8 * m_dot_in_tot else m_rem

        # Compute radial Taylor-Aris dispersion & Damköhler profiles
        disp_da = compute_radial_dispersion_and_damkohler(
            r_grid,
            u_r,
            h_film,
            T_L_curr,
            wt_a,
            rho_L=rho_a,
            model=mdl,
            evap_mass_flux_kg_m2_s=evap_mass_flux,
            k_rxn_s_inv=k_rxn_eff_s,
        )
        D_r_eff = disp_da["D_r_eff_m2_s"]

        r_faces = np.empty(N + 1, dtype=float)
        r_faces[0] = 0.0
        r_faces[1:-1] = 0.5 * (r_grid[:-1] + r_grid[1:])
        r_faces[-1] = R_disk
        dr_c = np.maximum(r_grid[1:] - r_grid[:-1], 1.0e-9)
        G_disp_int = (
            2.0 * np.pi * r_faces[1:-1]
            * 0.5 * (f_wet[:-1] + f_wet[1:])
            * 0.5 * (h_film[:-1] + h_film[1:])
            * 0.5 * (rho_a[:-1] + rho_a[1:])
            * 0.5 * (D_r_eff[:-1] + D_r_eff[1:])
            / dr_c
        )

        # Solve 1D radial advection-dispersion IMPLICITLY for reactive species, then evaluate exact heat release!
        Y_new = np.empty_like(Y_curr)
        if mdl == "CARO":
            K_P_loss = rxn_src[0, :]
            K_C_loss = rxn_src[1, :]
            K_P_to_C = rxn_src[2, :]
            K_C_to_P = rxn_src[3, :]

            # Two coupled sub-sweeps of [Y_P, Y_C] ensure reversible H2O2 <-> H2SO5 coupling is implicit!
            yp_imp = Y_curr[1, :].copy()
            yc_imp = Y_curr[2, :].copy()
            for _ in range(3):
                yp_imp = np.maximum(
                    _solve_advection_dispersion_1d(
                        m_faces_new, G_disp_int, Y_in[1], K_C_to_P * yc_imp - evap_H2O2_mol_s, linear_sink_kg_s=K_P_loss
                    ),
                    0.0,
                )
                yc_imp = np.maximum(
                    _solve_advection_dispersion_1d(
                        m_faces_new, G_disp_int, Y_in[2], K_P_to_C * yp_imp, linear_sink_kg_s=K_C_loss
                    ),
                    0.0,
                )

            R_form_net = K_P_to_C * yp_imp - K_C_to_P * yc_imp
            R_P_irrev = np.maximum(K_P_loss - K_P_to_C, 0.0) * yp_imp
            R_C_irrev = np.maximum(K_C_loss - K_C_to_P, 0.0) * yc_imp

            Y_new[1, :] = yp_imp
            Y_new[2, :] = yc_imp
            Y_new[0, :] = np.maximum(
                _solve_advection_dispersion_1d(
                    m_faces_new, G_disp_int, Y_in[0], -R_form_net + R_C_irrev - evap_acid_mol_s
                ),
                0.0,
            )
            Y_new[3, :] = np.maximum(
                _solve_advection_dispersion_1d(
                    m_faces_new, G_disp_int, Y_in[3], R_form_net + R_P_irrev - evap_H2O_mol_s
                ),
                1.0e-12,
            )
            mws = [mol_weight_h2so4, mol_weight_h2o2, mol_weight_h2so5, M_W]
            mass_sum = sum(Y_new[j, :] * mws[j] for j in range(4))
            for j in range(4):
                Y_new[j, :] /= np.maximum(mass_sum, 1.0e-12)

            for k in range(N):
                if f_wet[k] <= 1.0e-6 or h_film[k] <= 1.0e-8:
                    continue
                Tk = float(T_L_curr[k])
                th_caro = compute_caro_thermal_sources(
                    Tk,
                    wt_a[k],
                    r_caro_net_mol_s=float(R_form_net[k]),
                    r_dec_H2O2_mol_s=float(R_P_irrev[k]),
                    r_hom_Caro_mol_s=float(R_C_irrev[k]),
                    r_cross_mol_s=0.0,
                    backend=b_mode,
                )
                q_evap_k = (
                    evap_H2O_mol_s[k] * _hvap_fn("H2O", Tk)
                    + evap_H2O2_mol_s[k] * _hvap_fn("H2O2", Tk)
                    + evap_acid_mol_s[k] * _hvap_fn("H2SO4", Tk)
                )
                q_source_liq_W[k] = th_caro["Q_total_W"] - q_evap_k
                c_H2O2_M[k] = Y_new[1, k] * rho_a[k] * 1.0e-3
                c_Caro_M[k] = Y_new[2, k] * rho_a[k] * 1.0e-3
        else:
            M_A = comp_data[mdl]["mol_weight"]
            K_dec_sink = rxn_src[0, :] if (include_decomposition and mdl == "H2O2") else None
            Y_new[0, :] = np.maximum(
                _solve_advection_dispersion_1d(
                    m_faces_new, G_disp_int, Y_in[0], -evap_acid_mol_s, linear_sink_kg_s=K_dec_sink
                ),
                0.0,
            )
            R_dec_vec = (rxn_src[0, :] * Y_new[0, :]) if (include_decomposition and mdl == "H2O2") else np.zeros(N)
            Y_new[1, :] = np.maximum(
                _solve_advection_dispersion_1d(
                    m_faces_new, G_disp_int, Y_in[1], R_dec_vec - evap_H2O_mol_s
                ),
                1.0e-12,
            )
            mass_sum = Y_new[0, :] * M_A + Y_new[1, :] * M_W
            Y_new[0, :] /= np.maximum(mass_sum, 1.0e-12)
            Y_new[1, :] /= np.maximum(mass_sum, 1.0e-12)

            for k in range(N):
                if f_wet[k] <= 1.0e-6 or h_film[k] <= 1.0e-8:
                    continue
                Tk = float(T_L_curr[k])
                q_evap_k = (
                    evap_H2O_mol_s[k] * _hvap_fn("H2O", Tk)
                    + evap_acid_mol_s[k] * _hvap_fn(mdl, Tk)
                )
                q_source_liq_W[k] = float(R_dec_vec[k]) * 98070.0 - q_evap_k

        # Coupled 1D liquid + 1D conjugate Si wafer energy solve (no fixed wafer T!)
        h_G_wet = local_gas_heat_transfer_coefficient(
            r_grid, 1.5 * u_r, rpm, diameter, 0.5 * (T_L_curr + float(T_air_K)), P_Pa=P_system
        )
        h_G_dry = local_gas_heat_transfer_coefficient(
            r_grid, np.zeros(N), rpm, diameter, 0.5 * (T_w_curr + float(T_air_K)), P_Pa=P_system
        )
        h_Lw = liquid_wafer_heat_transfer_coefficient(
            T_L_curr, wt_a, h_film, u_r_m_s=u_r, r_m=r_grid, model=mdl, rho_L=rho_a
        )

        th_sol = _solve_coupled_1d1d_thermal_system(
            r_grid=r_grid,
            ring_areas=ring_areas,
            f_wet=f_wet,
            h_film=h_film,
            m_dot_faces=m_faces_new,
            cp_L_arr=cp_a,
            k_L_arr=kL_a,
            rho_L_arr=rho_a,
            D_r_eff_arr=D_r_eff,
            T_inlet_K=T_feed_eff_K,
            h_G_wet_arr=h_G_wet,
            h_G_dry_arr=h_G_dry,
            h_Lw_arr=h_Lw,
            q_source_liq_W=q_source_liq_W,
            T_air_top_K=T_air_K,
            T_amb_bot_K=T_amb_bot,
            rpm=rpm,
            diameter=diameter,
            wafer_thickness_m=wafer_thickness_m,
            P_system=P_system,
            wafer_backside_mode=wafer_backside_mode,
            n2_gap_m=n2_gap_m,
            h_backside_override=h_backside_override,
            q_ext_bot_W_m2=q_ext_bot_W_m2,
            include_radiation=include_radiation,
            T_w_guess=T_w_curr,
            T_L_prev=T_L_prev,
            T_w_prev=T_w_prev,
            dt_s=dt_step,
        )

        return {
            "Y_new": Y_new,
            "T_L_new": th_sol["T_L_K"],
            "T_w_new": th_sol["T_wafer_K"],
            "m_faces_new": m_faces_new,
            "hydro": hydro,
            "thermal": th_sol,
            "disp_da": disp_da,
            "rho_L": rho_a,
            "mu_L": mu_a,
            "sigma_L": sig_a,
            "wt_acid": wt_a,
            "wt_peroxide": wt_p_a,
            "wt_caro": wt_c_a,
            "evap_H2O_mol_s": evap_H2O_mol_s,
            "evap_acid_mol_s": evap_acid_mol_s,
            "evap_H2O2_mol_s": evap_H2O2_mol_s,
            "evap_mass_flux_kg_m2_s": evap_mass_flux,
            "q_source_liq_W": q_source_liq_W,
            "h_G_W_m2_K": h_G_wet,
            "h_Lw_W_m2_K": h_Lw,
            "y_int_H2O": y_int_H2O,
            "y_int_acid": y_int_acid,
            "y_int_H2O2": y_int_H2O2,
            "c_Caro_M": c_Caro_M,
            "c_H2O2_M": c_H2O2_M,
            "c_OH_rad_M": c_OH_M,
            "c_SO4_rad_M": c_SO4_rad_M,
            "c_1O2_M": c_1O2_M,
        }

    transient_history = None
    if transient_end_s is not None and float(transient_end_s) > 0.0:
        dt_tr = max(float(transient_dt_s), 0.05)
        n_steps = int(np.ceil(float(transient_end_s) / dt_tr))
        T_L_r = np.full(N, float(T_inlet_K), dtype=float)
        T_w_r = np.full(N, float(T_amb_bot), dtype=float)
        t_hist = [0.0]
        Tw_center_hist = [float(T_w_r[0])]
        Tw_edge_hist = [float(T_w_r[-1])]
        TL_edge_hist = [float(T_L_r[-1])]
        Q_out_hist = [float(Q_in_m3_s)]

        sweep = None
        for step_idx in range(n_steps):
            T_L_old = T_L_r.copy()
            T_w_old = T_w_r.copy()
            for _ in range(4):
                sweep = _single_coupled_sweep(
                    Y_spec, T_L_r, T_w_r, m_dot_faces, T_L_prev=T_L_old, T_w_prev=T_w_old, dt_step=dt_tr
                )
                Y_spec = sweep["Y_new"]
                T_L_r = sweep["T_L_new"]
                T_w_r = sweep["T_w_new"]
                m_dot_faces = sweep["m_faces_new"]
            t_hist.append((step_idx + 1) * dt_tr)
            Tw_center_hist.append(float(T_w_r[0]))
            Tw_edge_hist.append(float(T_w_r[-1]))
            TL_edge_hist.append(float(T_L_r[-1]))
            Q_out_hist.append(float(sweep["hydro"]["Q_out_m3_s"]))

        transient_history = {
            "time_s": np.array(t_hist),
            "T_wafer_center_K": np.array(Tw_center_hist),
            "T_wafer_edge_K": np.array(Tw_edge_hist),
            "T_L_edge_K": np.array(TL_edge_hist),
            "Q_out_m3_s": np.array(Q_out_hist),
        }
        converged = True
        n_iter_done = n_steps
    else:
        converged = False
        n_iter_done = 0
        sweep = None
        for it in range(1, int(max_outer_iter) + 1):
            sweep = _single_coupled_sweep(Y_spec, T_L_r, T_w_r, m_dot_faces)
            err_T = float(np.max(np.abs(sweep["T_L_new"] - T_L_r))) / max(float(np.mean(T_L_r)), 1.0)
            err_Tw = float(np.max(np.abs(sweep["T_w_new"] - T_w_r))) / max(float(np.mean(T_w_r)), 1.0)
            err_Y = float(np.max(np.abs(sweep["Y_new"] - Y_spec))) / max(float(np.max(Y_spec)), 1.0e-6)
            err_m = float(np.max(np.abs(sweep["m_faces_new"] - m_dot_faces))) / max(m_dot_in_tot, 1.0e-15)

            Y_spec = (1.0 - relax) * Y_spec + relax * sweep["Y_new"]
            T_L_r = (1.0 - relax) * T_L_r + relax * sweep["T_L_new"]
            T_w_r = (1.0 - relax) * T_w_r + relax * sweep["T_w_new"]
            m_dot_faces = (1.0 - relax) * m_dot_faces + relax * sweep["m_faces_new"]
            n_iter_done = it
            if max(err_T, err_Tw, err_Y, err_m) < tol_rel and it >= 3:
                converged = True
                break
        # Final consistent evaluation at converged state
        sweep = _single_coupled_sweep(Y_spec, T_L_r, T_w_r, m_dot_faces)

    hydro = sweep["hydro"]
    th = sweep["thermal"]
    da = sweep["disp_da"]

    m_evap_tot_kg_s = float(np.sum(hydro["ring_areas_m2"] * hydro["f_wet"] * sweep["evap_mass_flux_kg_m2_s"]))
    m_out_kg_s = float(sweep["m_faces_new"][-1]) if hydro["f_wet"][-1] > 0.0 else 0.0
    Q_out_m3_s = m_out_kg_s / max(float(sweep["rho_L"][-1]), 100.0)
    evap_fraction = m_evap_tot_kg_s / max(m_dot_in_tot, 1.0e-15)

    return {
        "model": mdl,
        "backend": b_mode,
        "rpm": float(rpm),
        "surface_state": surface_state,
        "prewetted": bool(prewetted),
        "contact_angle_deg": hydro["contact_angle_deg"],
        "flow_regime": hydro["flow_regime"],
        "ipatova_regime": hydro["ipatova_regime"],
        "omega_ipatova": hydro["omega_ipatova"],
        "Gamma_kapitza": hydro["Gamma_kapitza"],
        "Re_ipatova": hydro["Re_ipatova"],
        "Bo_inv_ipatova": hydro["Bo_inv_ipatova"],
        "v1_slip_ratio": hydro["v1_slip_ratio"],
        "converged": converged,
        "iterations": n_iter_done,
        "r_m": r_grid,
        "r_mm": r_grid * 1.0e3,
        "h_m": hydro["h_m"],
        "h_um": hydro["h_m"] * 1.0e6,
        "h_mm": hydro["h_m"] * 1.0e3,
        "h_continuous_m": hydro["h_continuous_m"],
        "h_nusselt_m": hydro["h_nusselt_m"],
        "u_r_m_s": hydro["u_r_m_s"],
        "v_theta_m_s": hydro["v_theta_m_s"],
        "f_wet": hydro["f_wet"],
        "r_jump_m": hydro["r_jump_m"],
        "r_tear_m": hydro["r_tear_m"],
        "r_dryout_m": hydro["r_dryout_m"],
        "r_spinup_burns_m": hydro["r_spinup_burns_m"],
        "Q_in_m3_s": float(Q_in_m3_s),
        "Q_in_mL_min": float(Q_in_m3_s) * 6.0e7,
        "Q_r_m3_s": hydro["Q_r_m3_s"],
        "Q_r_mL_min": hydro["Q_r_m3_s"] * 6.0e7,
        "Q_out_m3_s": float(Q_out_m3_s),
        "Q_out_mL_min": float(Q_out_m3_s) * 6.0e7,
        "m_dot_in_kg_s": float(m_dot_in_tot),
        "m_dot_out_kg_s": float(m_out_kg_s),
        "m_dot_evap_total_kg_s": m_evap_tot_kg_s,
        "evaporated_mass_fraction": float(evap_fraction),
        "holdup_volume_m3": hydro["holdup_volume_m3"],
        "holdup_volume_mL": hydro["holdup_volume_m3"] * 1.0e6,
        "residence_time_s": hydro["residence_time_s"],
        "T_inlet_effective_K": float(T_feed_eff_K),
        "Q_codispense_mixing_W": float(Q_codisp_mix_W),
        "T_L_K": sweep["T_L_new"],
        "T_L_C": sweep["T_L_new"] - 273.15,
        "T_wafer_K": sweep["T_w_new"],
        "T_wafer_C": sweep["T_w_new"] - 273.15,
        "q_liq_to_wafer_W_m2": th["q_liq_to_wafer_W_m2"],
        "q_bot_loss_W_m2": th["q_bot_loss_W_m2"],
        "Q_liq_to_wafer_W": th["Q_liq_to_wafer_W"],
        "Q_bot_loss_W": th["Q_bot_loss_W"],
        "wt_acid_r": sweep["wt_acid"],
        "wt_peroxide_r": sweep["wt_peroxide"],
        "wt_caro_r": sweep["wt_caro"],
        "rho_L_r": sweep["rho_L"],
        "mu_L_r": sweep["mu_L"],
        "sigma_L_r": sweep["sigma_L"],
        "evap_mass_flux_kg_m2_s": sweep["evap_mass_flux_kg_m2_s"],
        "evap_H2O_mol_s": sweep["evap_H2O_mol_s"],
        "evap_acid_mol_s": sweep["evap_acid_mol_s"],
        "evap_H2O2_mol_s": sweep["evap_H2O2_mol_s"],
        "y_int_H2O": sweep["y_int_H2O"],
        "y_int_acid": sweep["y_int_acid"],
        "y_int_H2O2": sweep["y_int_H2O2"],
        "c_Caro_M": sweep["c_Caro_M"],
        "c_H2O2_M": sweep["c_H2O2_M"],
        "c_OH_rad_M": sweep["c_OH_rad_M"],
        "c_SO4_rad_M": sweep["c_SO4_rad_M"],
        "c_1O2_M": sweep["c_1O2_M"],
        "D_L_m2_s": da["D_L_m2_s"],
        "D_r_eff_m2_s": da["D_r_eff_m2_s"],
        "Pe_r": da["Pe_r"],
        "Pe_r_molecular": da["Pe_r_molecular"],
        "Pe_z_transverse": da["Pe_z_transverse"],
        "Da_I_evap": da["Da_I_evap"],
        "Da_I_evap_global": float(evap_fraction),
        "Da_II_disp_evap": da["Da_II_disp_evap"],
        "Da_I_rxn": da["Da_I_rxn"],
        "Da_II_disp_rxn": da["Da_II_disp_rxn"],
        "Da_z_rxn": da["Da_z_rxn"],
        "transient_history": transient_history,
    }

