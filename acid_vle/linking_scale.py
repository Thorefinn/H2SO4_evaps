import numpy as np
from scipy.integrate import solve_ivp
from properties import R
from vle_solver import run_vlce_flash_calculation
from mass_transfer import mass_transfer_coefficient
from utils import water_mole_fraction, h2so4_mole_fraction
from constants import T_air, P, mol_weight_h2o, mol_weight_h2so4, mol_weight_hf


def linking_scale(
    mass_percentage_H2SO4,
    T_system,
    P_system,
    diameter,
    mass_frac_required,
    dt,
    rpm,
    model='H2SO4',
    solver_method='BDF',
    thickness=0.00025,
    include_acid_evaporation=False,
    max_time=1e5,
):
    """
    Implicitly couples the iso-fugacity VLE thermodynamic model with convective gas-phase
    film mass transfer using an implicit stiff ODE solver (BDF or Radau IIA).

    State vector:
        n(t) = [n_acid(t), n_H2O(t)]  [mol]
    Governing ODEs:
        dn_i / dt = - A * N_i(n(t), T_system, P_system)

    Args:
        mass_percentage_H2SO4 (float): Initial mass percentage of acid (0-100).
        T_system (float): System temperature in K.
        P_system (float): System pressure in Pa.
        diameter (float): Equivalent disk diameter in m.
        mass_frac_required (float): Target acid weight percentage to reach (0-100).
        dt (float): Output reporting time step in s.
        rpm (float): Rotational speed of disk in RPM.
        model (str): 'H2SO4' or 'HF'.
        solver_method (str): Implicit ODE solver method ('BDF' or 'Radau').
        thickness (float): Initial liquid film thickness in m.
        include_acid_evaporation (bool): Whether to include acid evaporation flux alongside water.
        max_time (float): Maximum integration horizon in s.

    Returns:
        tuple: (x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot)
    """
    if solver_method not in ('BDF', 'Radau'):
        raise ValueError("solver_method must be 'BDF' or 'Radau' for implicit integration.")

    M_acid = mol_weight_hf if model == 'HF' else mol_weight_h2so4
    M_H2O = mol_weight_h2o

    area = np.pi * (diameter ** 2)

    # 1. Initialize extensive molar inventory [mol] ONLY ONCE at t = 0
    init_state = h2so4_mole_fraction(
        mass_percentage_H2SO4, T_system, thickness=thickness, model=model
    )
    n0 = np.array([init_state["moles_H2SO4"], init_state["moles_H2O"]], dtype=float)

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
    if gas_bulk_mole_frac_H2O >= y_init[1]:
        print("Chemical potential driving force not favorable for mass transfer from liquid to gas.")
        return [], [], 0.0, []

    def ode_rhs(t, n_vec):
        n_acid = max(float(n_vec[0]), 0.0)
        n_h2o = max(float(n_vec[1]), 1e-30)

        wt_curr = compute_wt_percent([n_acid, n_h2o])
        wt_clamped = float(np.clip(wt_curr, 1e-4, 99.99))

        # Solve implicit iso-fugacity VLE at current liquid composition
        _, y_interface, density = run_vlce_flash_calculation(
            wt_clamped, T_system, P_system, model=model, interfacial=True
        )
        gas_mole_frac_acid = float(y_interface[0])
        gas_mole_frac_H2O = float(y_interface[1])

        # Gas-phase mass transfer coefficients [m/s]
        mtc_H2O = mass_transfer_coefficient(
            density, rpm, diameter, 1.0, T_system, P_system, component="H2O"
        )
        mtc_acid = mass_transfer_coefficient(
            density, rpm, diameter, 1.0, T_system, P_system, component="H2SO4"
        )

        # Molar evaporation fluxes [mol / (m^2 * s)]
        driving_H2O = max(0.0, gas_mole_frac_H2O - gas_bulk_mole_frac_H2O)
        driving_acid = max(0.0, gas_mole_frac_acid - gas_bulk_mole_frac_acid)

        mole_flux_H2O = mtc_H2O * (P_system / (R * T_air)) * driving_H2O
        mole_flux_acid = (
            mtc_acid * (P_system / (R * T_air)) * driving_acid
            if include_acid_evaporation
            else 0.0
        )

        dn_acid_dt = -area * mole_flux_acid
        dn_H2O_dt = -area * mole_flux_H2O
        return np.array([dn_acid_dt, dn_H2O_dt], dtype=float)

    # Terminal event 1: Target acid weight percentage reached
    def target_wt_event(t, n_vec):
        return compute_wt_percent(n_vec) - mass_frac_required

    target_wt_event.terminal = True
    target_wt_event.direction = 1.0

    # Terminal event 2: Gas-liquid equilibrium reached (zero water flux)
    def zero_flux_event(t, n_vec):
        rhs = ode_rhs(t, n_vec)
        return abs(rhs[1]) - 1e-12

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

    # Skip index 0 if callers expect post-step values, or include full trajectory
    start_idx = 1 if len(t_eval) > 1 else 0
    for idx in range(start_idx, len(t_eval)):
        n_acid_i = max(float(n_traj[0, idx]), 0.0)
        n_h2o_i = max(float(n_traj[1, idx]), 0.0)
        n_tot_i = n_acid_i + n_h2o_i

        x_acid_i = n_acid_i / n_tot_i if n_tot_i > 0 else 0.0
        x_h2o_i = n_h2o_i / n_tot_i if n_tot_i > 0 else 0.0
        wt_i = compute_wt_percent([n_acid_i, n_h2o_i])

        x_liquid_H2O_plot.append(x_h2o_i)
        x_liquid_H2SO4_plot.append(x_acid_i)
        mass_percentage_plot.append(wt_i)

    return x_liquid_H2O_plot, x_liquid_H2SO4_plot, t_final, mass_percentage_plot
