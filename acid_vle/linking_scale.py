import numpy as np
from scipy.integrate import solve_ivp
from properties import (
    R,
    get_liquid_ionic_conductivity,
    calculate_h2so4_density,
    calculate_hf_density,
    calculate_h2o2_density,
    calculate_h2o2_decomposition_rate,
)
from vle_solver import run_vlce_flash_calculation, _evaluate_thermo_state
from mass_transfer import mass_transfer_coefficient, liquid_mass_transfer_coefficient
from utils import water_mole_fraction, h2so4_mole_fraction
from constants import comp_data, T_air, P, mol_weight_h2o, mol_weight_h2so4, mol_weight_hf, mol_weight_h2o2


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
):
    """
    0D Isothermal Rotating-Wafer Film Evaporation Model.
    Implicitly couples the iso-fugacity VLE thermodynamic model with two-film
    (gas + liquid ion) convective mass transfer using an implicit stiff ODE solver (BDF or Radau IIA).

    State vector:
        n(t) = [n_acid(t), n_H2O(t)]  [mol]
    Governing ODEs (Isothermal):
        dn_i / dt = - A * N_i(n(t), T_system, P_system)

    Args:
        mass_percentage_H2SO4 (float): Initial mass percentage of acid (0-100).
        T_system (float): Isothermal liquid film temperature in K.
        P_system (float): System pressure in Pa.
        diameter (float): Equivalent wafer/disk diameter in m.
        mass_frac_required (float): Target acid weight percentage to reach (0-100).
        dt (float): Output reporting time step in s.
        rpm (float): Rotational speed of wafer in RPM.
        model (str): Acid model name ('H2SO4', 'HF', or any acid in comp_data).
        solver_method (str): Implicit ODE solver ('BDF' or 'Radau').
        thickness (float): Initial liquid film thickness in m.
        include_acid_evaporation (bool | None): Whether to include acid evaporation flux alongside water.
            Defaults to True for volatile acids ('HF') and False for 'H2SO4' unless specified.
        mtc_mode (str): Mass transfer mode ('spinning_wafer', 'lam disk', or 'Turb spin').
        include_liquid_resistance (bool): Whether to couple liquid-side ionic/molecular
            diffusion resistance (k_L) with gas-side resistance (k_G) via Two-Film Theory.
        use_stefan_flow (bool): If True, applies the logarithmic Stefan-flow high-flux correction
            N_i = K_{G,i} * c_G * ln((1 - y_{i,bulk}) / (1 - y_i*)).
        return_diagnostics (bool): If True, returns a 5th element (dict of diagnostic trajectories:
            time, liquid_wt_pct, exhaust_wt_pct, ionic_conductivity_S_m, film_thickness_mm, mtc_H2O, k_L).
        max_time (float): Maximum integration horizon in s.

    Returns:
        tuple: (x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot)
               (plus diagnostics dict if return_diagnostics=True)
    """
    if solver_method not in ("BDF", "Radau"):
        raise ValueError("solver_method must be 'BDF' or 'Radau' for implicit integration.")

    if include_acid_evaporation is None:
        include_acid_evaporation = (model in ("HF", "H2O2"))

    acid_info = comp_data.get(model, comp_data["H2SO4"])
    M_acid = acid_info.get("mol_weight", mol_weight_h2so4)  # kg/mol
    M_H2O = comp_data["H2O"].get("mol_weight", mol_weight_h2o)  # kg/mol
    M_air = comp_data["Air"].get("mol_weight", 0.02896)  # kg/mol

    area = np.pi * (diameter ** 2)

    # 1. Initialize extensive molar inventory [mol] at t = 0
    init_state = h2so4_mole_fraction(
        mass_percentage_H2SO4, T_system, thickness=thickness, model=model
    )
    n0 = np.array([init_state["moles_H2SO4"], init_state["moles_H2O"]], dtype=float)
    init_total_mass = n0[0] * M_acid + n0[1] * M_H2O
    init_volume = init_state["volume_m3"]
    effective_wafer_area = init_volume / max(thickness, 1e-6)

    gas_bulk_mole_frac_H2O = water_mole_fraction(T_air, P_total=P_system)[0]
    gas_bulk_mole_frac_acid = 0.0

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

    def evaluate_step_physics(n_vec):
        n_acid = max(float(n_vec[0]), 0.0)
        n_h2o = max(float(n_vec[1]), 1e-30)
        n_tot = n_acid + n_h2o
        x_acid = n_acid / n_tot
        x_h2o = n_h2o / n_tot

        wt_curr = compute_wt_percent([n_acid, n_h2o])
        wt_clamped = float(np.clip(wt_curr, 1e-4, 99.99))

        # Solve implicit iso-fugacity VLE at current liquid composition
        _, y_interface, density = run_vlce_flash_calculation(
            wt_clamped, T_system, P_system, model=model, interfacial=True
        )
        gas_mole_frac_acid = float(y_interface[0])
        gas_mole_frac_H2O = float(y_interface[1])

        # Instantaneous liquid volume and film thickness delta(t)
        curr_mass = n_acid * M_acid + n_h2o * M_H2O
        curr_vol = curr_mass / max(density, 100.0)
        curr_thickness = max(curr_vol / effective_wafer_area, 1e-6)

        # Phase partition slope m_i = (y_i* / x_i) * (c_G / c_L) for two-film resistance
        c_G = P_system / (R * T_air)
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

        T_film_gas = 0.5 * (T_system + T_air)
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
            wt_percent=wt_clamped,
            film_thickness=curr_thickness if include_liquid_resistance else None,
            partition_m=partition_H2O,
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
            wt_percent=wt_clamped,
            film_thickness=curr_thickness if include_liquid_resistance else None,
            partition_m=partition_acid,
        )

        if use_stefan_flow:
            y_h2o_eff = min(max(gas_mole_frac_H2O, gas_bulk_mole_frac_H2O), 0.995)
            y_acid_eff = min(max(gas_mole_frac_acid, gas_bulk_mole_frac_acid), 0.995)
            driving_H2O = max(0.0, np.log((1.0 - gas_bulk_mole_frac_H2O) / (1.0 - y_h2o_eff)))
            driving_acid = max(0.0, np.log((1.0 - gas_bulk_mole_frac_acid) / (1.0 - y_acid_eff)))
        else:
            driving_H2O = max(0.0, gas_mole_frac_H2O - gas_bulk_mole_frac_H2O)
            driving_acid = max(0.0, gas_mole_frac_acid - gas_bulk_mole_frac_acid)

        mole_flux_H2O = mtc_H2O * c_G * driving_H2O
        mole_flux_acid = (
            mtc_acid * c_G * driving_acid if include_acid_evaporation else 0.0
        )

        return {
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
        }

    def ode_rhs(t, n_vec):
        if n_vec[0] + n_vec[1] <= 1e-9:
            return np.array([0.0, 0.0], dtype=float)
        phys = evaluate_step_physics(n_vec)
        dn_acid_dt = -area * phys["mole_flux_acid"]
        dn_H2O_dt = -area * phys["mole_flux_H2O"]
        if include_decomposition and model == "H2O2":
            # First-order liquid-phase thermal decomposition: H2O2(l) -> H2O(l) + 0.5 O2(g)
            k_dec = calculate_h2o2_decomposition_rate(
                T_system, wt_percent=phys["wt_clamped"], mode=decomposition_mode
            )
            r_dec_mol_s = k_dec * max(float(n_vec[0]), 0.0)
            dn_acid_dt -= r_dec_mol_s
            dn_H2O_dt += r_dec_mol_s
        return np.array([dn_acid_dt, dn_H2O_dt], dtype=float)

    # Terminal event 1: Target acid weight percentage reached (upward or downward)
    def target_wt_event(t, n_vec):
        return compute_wt_percent(n_vec) - mass_frac_required

    target_wt_event.terminal = True
    target_wt_event.direction = 1.0 if mass_frac_required >= mass_percentage_H2SO4 else -1.0

    # Terminal event 2: Gas-liquid equilibrium or complete film dryout reached
    def zero_flux_event(t, n_vec):
        if n_vec[0] + n_vec[1] <= 1e-7 * (n0[0] + n0[1]):
            return -1.0
        rhs = ode_rhs(t, n_vec)
        return (abs(rhs[0]) + abs(rhs[1])) - 1e-12

    zero_flux_event.terminal = True
    zero_flux_event.direction = -1.0

    # 2. Integrate implicitly using BDF or Radau IIA
    sol = solve_ivp(
        ode_rhs,
        t_span=(0.0, max_time),
        y0=n0,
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
    diag_vapor_solute_wt_pct = []
    diag_conductivity = []
    diag_thickness_mm = []
    diag_mtc_H2O = []
    diag_k_L = []

    start_idx = 1 if len(t_eval) > 1 else 0
    for idx in range(start_idx, len(t_eval)):
        n_acid_i = max(float(n_traj[0, idx]), 0.0)
        n_h2o_i = max(float(n_traj[1, idx]), 1e-30)
        n_tot_i = n_acid_i + n_h2o_i

        x_acid_i = n_acid_i / n_tot_i
        x_h2o_i = n_h2o_i / n_tot_i
        wt_i = compute_wt_percent([n_acid_i, n_h2o_i])

        x_liquid_H2O_plot.append(x_h2o_i)
        x_liquid_H2SO4_plot.append(x_acid_i)
        mass_percentage_plot.append(wt_i)

        if return_diagnostics:
            phys_i = evaluate_step_physics([n_acid_i, n_h2o_i])
            thermo_i = _evaluate_thermo_state(
                x_acid_i, x_h2o_i, phys_i["y_acid"], phys_i["y_h2o"], T_system, P_system, model=model
            )
            # Exhaust gas wt% of acid (in total exhaust air+vapor, and on dry-air-free vapor basis)
            y_acid_i = phys_i["y_acid"]
            y_h2o_i = phys_i["y_h2o"]
            y_air_i = max(0.0, 1.0 - y_acid_i - y_h2o_i)
            m_vap_acid = y_acid_i * M_acid
            m_vap_h2o = y_h2o_i * M_H2O
            m_vap_air = y_air_i * M_air

            exhaust_wt_total = (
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
                T_system,
                wt_i,
                x_speciation=thermo_i["x_speciation"],
                density_kg_m3=phys_i["density"],
                model=model,
            )
            k_L_i = liquid_mass_transfer_coefficient(
                T_system, wt_i, rpm, diameter, film_thickness=phys_i["thickness_m"], model=model
            )

            diag_time.append(float(t_eval[idx]))
            diag_exhaust_wt_pct.append(exhaust_wt_total)
            diag_vapor_solute_wt_pct.append(vapor_wt_solute)
            diag_conductivity.append(kappa_i)
            diag_thickness_mm.append(phys_i["thickness_m"] * 1000.0)
            diag_mtc_H2O.append(phys_i["mtc_H2O"])
            diag_k_L.append(k_L_i)

    if return_diagnostics:
        diagnostics = {
            "time_s": np.array(diag_time),
            "liquid_wt_pct": np.array(mass_percentage_plot),
            "exhaust_air_wt_pct": np.array(diag_exhaust_wt_pct),
            "vapor_acid_wt_pct": np.array(diag_vapor_solute_wt_pct),
            "ionic_conductivity_S_m": np.array(diag_conductivity),
            "film_thickness_mm": np.array(diag_thickness_mm),
            "mtc_H2O_m_s": np.array(diag_mtc_H2O),
            "k_L_m_s": np.array(diag_k_L),
        }
        return x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot, diagnostics

    return x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot
