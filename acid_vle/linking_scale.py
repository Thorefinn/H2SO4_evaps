import numpy as np
from scipy.integrate import solve_ivp
from properties import (
    R,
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
)
from heat_transfer import (
    compute_film_temperature_rhs,
    gas_heat_transfer_coefficient,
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
):
    """
    0D Rotating-Wafer Thin-Film Evaporation Model (Isothermal or Coupled Thermal).
    Implicitly couples the iso-fugacity VLE thermodynamic model with two-film
    (gas + liquid ion) convective mass transfer and optional latent-heat energy balance
    using an implicit stiff ODE solver (BDF or Radau IIA).

    State vector:
        Isothermal: n(t) = [n_acid(t), n_H2O(t)]  [mol]
        Coupled/Adiabatic: y(t) = [n_acid(t), n_H2O(t), T_L(t)]  [mol, mol, K]
    Governing ODEs:
        dn_i / dt = - A * N_i(n(t), T_L(t), P_system)   where A = (pi / 4) * diameter^2
    """
    if solver_method not in ("BDF", "Radau"):
        raise ValueError("solver_method must be 'BDF' or 'Radau' for implicit integration.")
    if thermal_mode not in ("isothermal", "coupled", "adiabatic"):
        raise ValueError("thermal_mode must be 'isothermal', 'coupled', or 'adiabatic'.")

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
        mass_percentage_H2SO4, T_system, P_system, model=model, interfacial=True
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
        _, y_interface, density = run_vlce_flash_calculation(
            wt_clamped, T_L, P_system, model=model, interfacial=True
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

    is_non_isothermal = thermal_mode in ("coupled", "adiabatic")
    h_chuck_eff = 0.0 if thermal_mode == "adiabatic" else float(h_chuck)
    y0_state = (
        np.array([n0_moles[0], n0_moles[1], float(T_system)], dtype=float)
        if is_non_isothermal
        else n0_moles.copy()
    )

    def ode_rhs(t, state_vec):
        if state_vec[0] + state_vec[1] <= 1e-9:
            return np.zeros_like(state_vec, dtype=float)
        T_curr = state_vec[2] if is_non_isothermal else T_system
        phys = evaluate_step_physics(state_vec[:2], T_liq=T_curr)
        dn_acid_dt = -area * phys["mole_flux_acid"]
        dn_H2O_dt = -area * phys["mole_flux_H2O"]
        r_dec_mol_s = 0.0
        if include_decomposition and model == "H2O2":
            k_dec = calculate_h2o2_decomposition_rate(
                phys["T_L"], wt_percent=phys["wt_clamped"], mode=decomposition_mode
            )
            r_dec_mol_s = k_dec * max(float(state_vec[0]), 0.0)
            dn_acid_dt -= r_dec_mol_s
            dn_H2O_dt += r_dec_mol_s

        if not is_non_isothermal:
            return np.array([dn_acid_dt, dn_H2O_dt], dtype=float)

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

    start_idx = 1 if len(t_eval) > 1 else 0
    for idx in range(start_idx, len(t_eval)):
        n_acid_i = max(float(n_traj[0, idx]), 0.0)
        n_h2o_i = max(float(n_traj[1, idx]), 1e-30)
        T_L_i = float(n_traj[2, idx]) if is_non_isothermal else float(T_system)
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
                x_acid_i, x_h2o_i, phys_i["y_acid"], phys_i["y_h2o"], T_L_i, P_system, model=model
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

            kappa_i = get_liquid_ionic_conductivity(
                T_L_i,
                wt_i,
                x_speciation=thermo_i["x_speciation"],
                density_kg_m3=phys_i["density"],
                model=model,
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

    T_sub = float(T_substrate_K) if T_substrate_K is not None else float(T_puddle_init_K)
    P_tot = float(P_system)
    area_puddle = 0.25 * np.pi * (max(float(puddle_diameter_m), 2e-3) ** 2)

    # 1. Initialize stationary concentrated H2SO4 puddle inventory [mol]
    V_puddle_m3 = max(float(puddle_volume_mL), 0.05) * 1e-6
    rho_puddle_0 = calculate_h2so4_density(puddle_wt_h2so4, T_puddle_init_K)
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
        rho_s_d = calculate_h2so4_density(96.0, T_droplet_init_K)
        rho_p_d = calculate_h2o2_density(droplet_wt_h2o2, T_droplet_init_K)
        v_frac_s = r_s / max(r_s + r_p, 1e-9)
        v_frac_p = r_p / max(r_s + r_p, 1e-9)
        m_s_d_g = (V_drop_m3 * v_frac_s) * rho_s_d * 1e3
        m_p_d_g = (V_drop_m3 * v_frac_p) * rho_p_d * 1e3
        wp_d = float(np.clip(droplet_wt_h2o2, 1.0, 98.0)) / 100.0
        ns_d_raw = (m_s_d_g * 0.96) / 98.079
        nw_d_raw = (m_s_d_g * 0.04 + m_p_d_g * (1.0 - wp_d)) / 18.01528
        np_d_raw = (m_p_d_g * wp_d) / 34.0147

        # Equilibrate Caro's acid droplet at T_droplet_init_K prior to impact
        _, det_drop = calculate_caro_equilibrium(
            ns_d_raw, np_d_raw, nw_d_raw, T_system=T_droplet_init_K, equilibrate_caro=True, return_details=True
        )
        zeta_d0 = det_drop["zeta_caro"]
        n_C_drop = zeta_d0 * np_d_raw
        n_P_drop = max(np_d_raw - n_C_drop, 0.0)
        n_S_drop = max(ns_d_raw - n_C_drop, 0.0)
        n_W_drop = nw_d_raw + n_C_drop
        x1_drop = ns_d_raw / max(ns_d_raw + nw_d_raw + np_d_raw, 1e-30)
        H_E_drop = (ns_d_raw + nw_d_raw + np_d_raw) * calculate_h2so4_excess_enthalpy(
            x1_drop, T_K=T_droplet_init_K, input_is_wt=False
        )["H_E_J_mol"]
    else:
        rho_p_d = calculate_h2o2_density(droplet_wt_h2o2, T_droplet_init_K)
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

    zel_pud = calculate_h2so4_excess_enthalpy(puddle_wt_h2so4, T_K=T_puddle_init_K, input_is_wt=True)
    H_E_splash = (n_S_splash + n_W_splash) * zel_pud["H_E_J_mol"]

    n_S_tot_z0 = n_S_z0 + n_C_z0
    n_solv_z0 = n_W_z0 + 0.62 * n_P_z0
    x1_z0 = n_S_tot_z0 / max(n_S_tot_z0 + n_solv_z0, 1e-30)
    zel_z0 = calculate_h2so4_excess_enthalpy(x1_z0, T_K=T_puddle_init_K, input_is_wt=False)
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

    V_z0_L = ((m_drop_kg + m_splash_kg) / max(calculate_caro_density(puddle_wt_h2so4, T_z0), 1000.0)) * 1e3
    c_O2_init = calculate_o2_solubility_h2so4(puddle_wt_h2so4, T_K=T_z0, P_O2_Pa=0.2095 * P_tot)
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
        rho_z = calculate_caro_density(wt_s_z, Tz, wt_peroxide=wt_p_z, wt_caro=wt_c_z)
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

        k_rxn = calculate_caro_rxn_equi(Tz)
        xs_eq = n_S_equiv / max(n_S_equiv + n_W_equiv, 1e-30)
        K_eq_app = k_rxn["K2_ermakov"] * np.exp(14.8 * xs_eq + 4.5 * (xs_eq ** 2))

        kin = calculate_caro_kinetics_and_radicals(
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

        c_O2_sat = calculate_o2_solubility_h2so4(wt_backbone, T_K=Tz, P_O2_Pa=P_tot)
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

        D_L_z = get_liquid_diffusivity(Tz, wt_backbone, model="H2SO4")
        k_entrain = (1.8 * D_L_z / max(r_zone, 5e-4)) * vogt["enhancement_factor"]
        v_entrain_m3_s = k_entrain * A_zone_lat
        m_b_g = n_Sb * 98.079 + n_Wb * 18.01528
        if m_b_g > 1e-9:
            wt_b = (n_Sb * 98.079 / m_b_g) * 100.0
            rho_b = calculate_h2so4_density(wt_b, Tb)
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
            from vapour_pressure import get_psat_water
            a_w_est = float(np.clip((1.0 - xs_eq) * np.exp(-14.5 * (xs_eq ** 1.35)), 1e-7, 1.0))
            P_w_int = a_w_est * get_psat_water(Tz)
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
        )

        k_cond_L = get_liquid_thermal_conductivity(Tz, wt_backbone, model="H2SO4")
        h_zone_bulk = (2.0 * k_cond_L / max(r_zone, 5e-4)) * (1.0 + 0.55 * (vogt["enhancement_factor"] - 1.0))
        cp_b = calculate_h2so4_excess_enthalpy(wt_b, T_K=Tb, input_is_wt=True)["Cp_J_kg_K"]
        q_entrain_sens = ((dn_S_ent * 98.079 + dn_W_ent * 18.01528) * 1e-3) * cp_b * (Tb - Tz)
        q_cond_zb = h_zone_bulk * A_zone_lat * (Tb - Tz)

        h_G_top = gas_heat_transfer_coefficient(rpm_fixed, puddle_diameter_m, 0.5 * (Tz + T_air_K), P_Pa=P_tot)
        q_gas_z = h_G_top * A_zone_top * (T_air_K - Tz)
        q_sub_z = float(h_substrate) * A_zone_top * (T_sub - Tz)
        q_evap_z = N_evap_W * get_latent_heat_vaporization("H2O", Tz) + N_evap_P * get_latent_heat_vaporization("H2O2", Tz)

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
    }
