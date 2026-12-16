#include "acid_vle/vle_solver.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include "acid_vle/gas_phase.hpp"
#include "acid_vle/math_solvers.hpp"
#include "acid_vle/vapour_pressure.hpp"

namespace acid_vle {

ThermoStateResult evaluate_thermo_state(
    double x_acid,
    double x_water,
    double y_acid,
    double y_water,
    double T_system,
    double P_system,
    AcidModel model,
    bool interfacial
) {
    double MW_acid = MW_G_H2SO4;
    if (model == AcidModel::HF) {
        MW_acid = MW_G_HF;
    } else if (model == AcidModel::H2O2) {
        MW_acid = MW_G_H2O2;
    } else if (model != AcidModel::H2SO4) {
        throw std::invalid_argument("Unsupported binary model in evaluate_thermo_state.");
    }

    x_acid = clamp_val(x_acid, 0.0, 1.0);
    x_water = clamp_val(x_water, 0.0, 1.0);
    const double sum_x = x_acid + x_water;
    if (sum_x > 0.0) {
        x_acid /= sum_x;
        x_water /= sum_x;
    }

    const double mass_acid = x_acid * MW_acid;
    const double mass_water = x_water * MW_G_H2O;
    const double total_mass = mass_acid + mass_water;
    const double wt_percent = (total_mass > 0.0) ? ((mass_acid / total_mass) * 100.0) : 0.0;

    ThermoStateResult out;
    out.wt_percent = wt_percent;
    out.P_sat_H2O = get_psat_water(T_system);

    std::array<double, 8> ln_gamma{};

    if (model == AcidModel::H2SO4) {
        const auto K_eq = rxn_equi_default(T_system);
        const auto spec = calculate_sulfuric_equilibrium(K_eq, x_acid, x_water, nullptr, T_system, true);
        out.P_sat_acid = get_psat_h2so4_extended(T_system);
        out.n_spec = 8;
        double tot = 0.0;
        for (double v : spec) tot += v;
        for (int i = 0; i < 8; ++i) out.x_speciation[i] = spec[i] / tot;
        evaluate_ln_gamma_H2SO4_fast(out.x_speciation, T_system, wt_percent, ln_gamma, out.density, 0.0, 1.0);
    } else if (model == AcidModel::HF) {
        const auto K_eq = calculate_hf_rxn_equi(T_system);
        const auto spec = calculate_hf_equilibrium(K_eq, x_acid, x_water, nullptr, T_system, true);
        out.P_sat_acid = get_psat_hf(T_system);
        out.n_spec = 6;
        double tot = 0.0;
        for (double v : spec) tot += v;
        for (int i = 0; i < 6; ++i) out.x_speciation[i] = spec[i] / tot;
        const auto act = eNRTL_activity_coefficients(
            out.x_speciation.data(), 6, T_system, P_system, wt_percent, 0.0, 1.0, AcidModel::HF
        );
        for (int i = 0; i < 6; ++i) ln_gamma[i] = act.ln_gamma[i];
        out.density = act.density;
    } else {
        const auto K_eq = calculate_h2o2_rxn_equi(T_system);
        const auto spec = calculate_h2o2_equilibrium(K_eq, x_acid, x_water, T_system, false);
        out.P_sat_acid = get_psat_h2o2(T_system);
        out.n_spec = 6;
        double tot = 0.0;
        for (double v : spec.spec_moles) tot += v;
        for (int i = 0; i < 6; ++i) out.x_speciation[i] = spec.spec_moles[i] / tot;
        const auto act = eNRTL_activity_coefficients(
            out.x_speciation.data(), 6, T_system, P_system, wt_percent, 0.0, 1.0, AcidModel::H2O2
        );
        for (int i = 0; i < 6; ++i) ln_gamma[i] = act.ln_gamma[i];
        out.density = act.density;
    }

    out.gamma_H2O = std::exp(ln_gamma[0]);
    out.gamma_acid = std::exp(ln_gamma[1]);
    out.x_free_H2O = out.x_speciation[0];
    out.x_free_acid = out.x_speciation[1];

    const double y_sum = y_acid + y_water;
    const std::array<double, 2> y_norm = (y_sum > 0.0)
        ? std::array<double, 2>{y_acid / y_sum, y_water / y_sum}
        : std::array<double, 2>{0.0, 1.0};

    if (model == AcidModel::HF) {
        const double phi_sat_hf = calculate_hf_vapor_association(T_system, out.P_sat_acid, 1.0).phi_hf_ch;
        out.f_L_acid = out.x_free_acid * out.gamma_acid * phi_sat_hf * out.P_sat_acid;
        out.f_L_H2O = out.x_free_H2O * out.gamma_H2O * out.P_sat_H2O;
        out.f_L_H2SO4_molecular = out.f_L_acid;
        const double y_hf_gas = clamp_val(interfacial ? y_acid : y_norm[0], 0.0, 1.0);
        out.hf_assoc = calculate_hf_vapor_association(T_system, P_system, y_hf_gas);
        out.has_hf_assoc = true;
        out.phi_gas = {out.hf_assoc.phi_hf_ch, out.hf_assoc.phi_h2o_ch};
    } else if (model == AcidModel::H2O2) {
        out.f_L_acid = out.x_free_acid * out.gamma_acid * out.P_sat_acid;
        out.f_L_H2O = out.x_free_H2O * out.gamma_H2O * out.P_sat_H2O;
        out.f_L_H2SO4_molecular = out.f_L_acid;
        out.phi_gas = {1.0, 1.0};
    } else {
        const double P_sat_SO3 = get_psat_so3_que(T_system);
        const double phi_sat_H2O = calculate_rk_pure_fugacity_coeff(RKComponent::H2O, T_system, out.P_sat_H2O);
        const double phi_sat_acid = calculate_rk_pure_fugacity_coeff(RKComponent::H2SO4, T_system, out.P_sat_acid);
        const double phi_sat_SO3 = calculate_rk_pure_fugacity_coeff(RKComponent::SO3, T_system, P_sat_SO3);

        out.f_L_H2O = out.x_free_H2O * out.gamma_H2O * phi_sat_H2O * out.P_sat_H2O;
        out.f_L_H2SO4_molecular = out.x_free_acid * out.gamma_acid * phi_sat_acid * out.P_sat_acid;
        out.f_L_SO3 = out.x_speciation[6] * std::exp(ln_gamma[6]) * phi_sat_SO3 * P_sat_SO3;

        const double f_tot_est = std::max(out.f_L_H2SO4_molecular + out.f_L_H2O + out.f_L_SO3, 1e-30);
        const std::array<double, 3> y3_est = {
            out.f_L_H2SO4_molecular / f_tot_est,
            out.f_L_H2O / f_tot_est,
            out.f_L_SO3 / f_tot_est
        };
        const auto phi_rk3 = calculate_rk_mixture_fugacity_coeffs_3(T_system, P_system, y3_est);

        out.f_L_acid = out.f_L_H2SO4_molecular + out.f_L_SO3 * (phi_rk3[0] / std::max(phi_rk3[2], 1e-12));
        out.phi_gas = {phi_rk3[0], phi_rk3[1]};
        out.has_h2so4_dissoc = true;
        out.phi_SO3 = phi_rk3[2];
        out.Kp_dissociation_Pa = calculate_h2so4_gas_dissociation_kp(T_system);
    }

    return out;
}

InitialConditionResult initial_condition(
    double mass_percentage_acid,
    double V_liq_guess,
    double P_system,
    double T_system,
    AcidModel model
) {
    CompIndex comp_acid = CompIndex::H2SO4;
    if (model == AcidModel::HF) comp_acid = CompIndex::HF;
    else if (model == AcidModel::H2O2) comp_acid = CompIndex::H2O2;

    InitialConditionResult res;
    res.mole_frac = h2so4_mole_fraction(mass_percentage_acid, T_system, 0.00025, model, 0.30);

    const auto& cd_acid = COMP_DATA[static_cast<int>(comp_acid)];
    const auto& cd_h2o = COMP_DATA[static_cast<int>(CompIndex::H2O)];

    res.k_acid = wilsons_equation_k(cd_acid.Pc, cd_acid.Tc, cd_acid.omega, P_system, T_system);
    res.k_H2O = wilsons_equation_k(cd_h2o.Pc, cd_h2o.Tc, cd_h2o.omega, P_system, T_system);

    const std::array<double, 2> z_feed = {res.mole_frac.mole_fraction_acid, res.mole_frac.mole_fraction_H2O};
    res.vap_liq_frac = rachford_rice_psi_2comp(z_feed, {res.k_acid, res.k_H2O});

    double x_a = z_feed[0] / (1.0 + res.vap_liq_frac * (res.k_acid - 1.0));
    double x_w = z_feed[1] / (1.0 + res.vap_liq_frac * (res.k_H2O - 1.0));
    const double sum_x = x_a + x_w;
    x_a /= sum_x;
    x_w /= sum_x;

    res.x_acid_guess = x_a;
    res.x_H2O_guess = x_w;
    res.y_acid_guess = res.k_acid * x_a;
    res.y_H2O_guess = res.k_H2O * x_w;
    res.H2SO4_conc_liq = x_a * MOL_H2SO4_REF / V_liq_guess;
    res.H2O_conc_liq = x_w * MOL_H2O_REF / V_liq_guess;
    return res;
}

FlashResult run_vlce_flash_calculation(
    double mass_percentage_acid,
    double T_system,
    double P_system,
    AcidModel model,
    int max_iter,
    double /*alpha_h*/,
    double thickness,
    bool interfacial
) {
    const double volume_liq = thickness_to_volof_liquid(thickness);
    const auto ic = initial_condition(mass_percentage_acid, volume_liq, P_system, T_system, model);

    std::array<double, 2> z_feed = {ic.mole_frac.mole_fraction_acid, ic.mole_frac.mole_fraction_H2O};
    const double z_sum = z_feed[0] + z_feed[1];
    z_feed[0] /= z_sum;
    z_feed[1] /= z_sum;

    const auto init_thermo = evaluate_thermo_state(
        z_feed[0], z_feed[1], ic.y_acid_guess, ic.y_H2O_guess, T_system, P_system, model, interfacial
    );
    const double K_acid_0 = std::max(
        init_thermo.f_L_acid / (std::max(z_feed[0], 1e-30) * init_thermo.phi_gas[0] * P_system),
        1e-35
    );
    const double K_H2O_0 = std::max(
        init_thermo.f_L_H2O / (std::max(z_feed[1], 1e-30) * init_thermo.phi_gas[1] * P_system),
        1e-35
    );

    // Fast exact resolution when feed is subcooled liquid (psi == 0, x == z_feed)
    if ((z_feed[0] * K_acid_0 + z_feed[1] * K_H2O_0) <= 1.0 - 1e-9) {
        std::array<double, 2> y_raw_sub = {K_acid_0 * z_feed[0], K_H2O_0 * z_feed[1]};
        if (model == AcidModel::HF) {
            for (int it = 0; it < 6; ++it) {
                const double y_sum_sub = std::max(y_raw_sub[0] + y_raw_sub[1], 1e-30);
                const double y_for_hf = interfacial ? y_raw_sub[0] : (y_raw_sub[0] / y_sum_sub);
                const auto vap_sub = calculate_hf_vapor_association(
                    T_system, P_system, clamp_val(y_for_hf, 0.0, 1.0)
                );
                y_raw_sub[0] = init_thermo.f_L_acid / (vap_sub.phi_hf_ch * P_system);
                y_raw_sub[1] = init_thermo.f_L_H2O / (vap_sub.phi_h2o_ch * P_system);
            }
        }
        std::array<double, 2> y_out = y_raw_sub;
        if (!interfacial) {
            const double ys = std::max(y_raw_sub[0] + y_raw_sub[1], 1e-30);
            y_out[0] /= ys;
            y_out[1] /= ys;
        }
        return FlashResult{z_feed, y_out, init_thermo.density};
    }

    std::array<double, 2> state_x = z_feed;
    std::array<double, 2> state_y_raw = {ic.y_acid_guess, ic.y_H2O_guess};
    std::array<double, 2> state_y_norm = {0.0, 1.0};
    double state_dens = init_thermo.density;
    double state_psi = ic.vap_liq_frac;

    auto flash_res = [&](const Eigen::Matrix<double, 2, 1>& u) -> Eigen::Matrix<double, 2, 1> {
        const double u0c = clamp_val(u(0), -85.0, 40.0);
        const double u1c = clamp_val(u(1), -85.0, 40.0);
        const std::array<double, 2> K = {std::exp(u0c), std::exp(u1c)};

        double psi = state_psi;
        try {
            psi = rachford_rice_psi_2comp(z_feed, K);
        } catch (...) {
            psi = state_psi;
        }

        const double x0_raw = z_feed[0] / (1.0 + psi * (K[0] - 1.0));
        const double x1_raw = z_feed[1] / (1.0 + psi * (K[1] - 1.0));
        const double xs = x0_raw + x1_raw;
        const std::array<double, 2> x_norm = {x0_raw / xs, x1_raw / xs};

        const std::array<double, 2> y_raw = {K[0] * x_norm[0], K[1] * x_norm[1]};
        const double sum_y = y_raw[0] + y_raw[1];
        const std::array<double, 2> y_norm = (sum_y > 0.0)
            ? std::array<double, 2>{y_raw[0] / sum_y, y_raw[1] / sum_y}
            : std::array<double, 2>{0.0, 1.0};

        const bool intf_sub = interfacial && (psi == 0.0);
        const auto& y_for_eos = intf_sub ? y_raw : y_norm;
        const auto thermo = evaluate_thermo_state(
            x_norm[0], x_norm[1], y_for_eos[0], y_for_eos[1], T_system, P_system, model, intf_sub
        );

        const double K_target_acid = std::max(
            thermo.f_L_acid / (std::max(x_norm[0], 1e-30) * thermo.phi_gas[0] * P_system),
            1e-35
        );
        const double K_target_H2O = std::max(
            thermo.f_L_H2O / (std::max(x_norm[1], 1e-30) * thermo.phi_gas[1] * P_system),
            1e-35
        );

        state_x = x_norm;
        state_y_raw = y_raw;
        state_y_norm = y_norm;
        state_dens = thermo.density;
        state_psi = psi;

        Eigen::Matrix<double, 2, 1> r;
        r(0) = u0c - std::log(K_target_acid);
        r(1) = u1c - std::log(K_target_H2O);
        return r;
    };

    Eigen::Matrix<double, 2, 1> u_sol;
    u_sol << std::log(K_acid_0), std::log(K_H2O_0);
    solve_lm_fd_fixed<2>(flash_res, u_sol, 1e-10, 1e-10, std::min(max_iter, 150), 4.0);
    flash_res(u_sol);

    const std::array<double, 2> y_final = (interfacial && state_psi == 0.0) ? state_y_raw : state_y_norm;
    return FlashResult{state_x, y_final, state_dens};
}

BubblePointResult solve_bubble_point_temperature(
    const std::array<double, 2>& x_target,
    double P_system,
    AcidModel model,
    double xtol
) {
    if (model != AcidModel::H2SO4 && model != AcidModel::HF && model != AcidModel::H2O2) {
        throw std::invalid_argument("Unknown binary model for solve_bubble_point_temperature.");
    }

    const double x_acid = clamp_val(x_target[0], 0.0, 1.0);
    const double x_water = clamp_val(x_target[1], 0.0, 1.0);

    if (x_acid <= 1e-12) {
        auto pure_w_err = [&](double T) {
            const auto th = evaluate_thermo_state(0.0, 1.0, 0.0, 1.0, T, P_system, model, false);
            return (th.P_sat_H2O / (th.phi_gas[1] * P_system)) - 1.0;
        };
        double T_sol = 0.0;
        if (!brentq_solve(pure_w_err, 250.0, 645.0, T_sol, xtol)) {
            return BubblePointResult{false, 0.0, {0.0, 1.0}};
        }
        return BubblePointResult{true, T_sol, {0.0, 1.0}};
    }

    if ((model == AcidModel::HF || model == AcidModel::H2O2) && x_water <= 1e-12) {
        auto pure_a_err = [&](double T) {
            const auto th = evaluate_thermo_state(1.0, 0.0, 1.0, 0.0, T, P_system, model, false);
            return (th.f_L_acid / (th.phi_gas[0] * P_system)) - 1.0;
        };
        const double T_max_pure = (model == AcidModel::HF) ? 460.0 : 725.0;
        double T_sol = 0.0;
        if (!brentq_solve(pure_a_err, 220.0, T_max_pure, T_sol, xtol)) {
            return BubblePointResult{false, 0.0, {1.0, 0.0}};
        }
        return BubblePointResult{true, T_sol, {1.0, 0.0}};
    }

    std::array<double, 2> last_y = {x_acid, x_water};
    auto bubble_err = [&](double T) {
        std::array<double, 2> y_curr = last_y;
        double y_real_acid = 0.0;
        double y_real_H2O = 0.0;
        for (int it = 0; it < 5; ++it) {
            const auto th = evaluate_thermo_state(
                x_acid, x_water, y_curr[0], y_curr[1], T, P_system, model, false
            );
            y_real_acid = th.f_L_acid / (th.phi_gas[0] * P_system);
            y_real_H2O = th.f_L_H2O / (th.phi_gas[1] * P_system);
            if (model == AcidModel::H2SO4 && th.has_h2so4_dissoc) {
                const double y_h2so4_mol = th.f_L_H2SO4_molecular / (th.phi_gas[0] * P_system);
                const double y_so3_mol = th.f_L_SO3 / (th.phi_SO3 * P_system);
                const double n_s_vap = y_h2so4_mol + y_so3_mol;
                const double n_w_vap = std::max(y_real_H2O - y_so3_mol, 0.0);
                const double y_app_sum = n_s_vap + n_w_vap;
                if (y_app_sum > 0.0) {
                    y_curr = {n_s_vap / y_app_sum, n_w_vap / y_app_sum};
                }
            } else {
                const double y_sum = y_real_acid + y_real_H2O;
                if (y_sum > 0.0) {
                    y_curr = {y_real_acid / y_sum, y_real_H2O / y_sum};
                }
            }
        }
        last_y = y_curr;
        return (y_real_acid + y_real_H2O) - 1.0;
    };

    const double T_min = (model == AcidModel::HF) ? 240.0 : 260.0;
    const double T_max = (model == AcidModel::HF) ? 460.0 : 700.0;
    double T_sol = 0.0;
    if (!brentq_solve(bubble_err, T_min, T_max, T_sol, xtol)) {
        return BubblePointResult{false, 0.0, {0.0, 0.0}};
    }
    bubble_err(T_sol);
    return BubblePointResult{true, T_sol, last_y};
}

TxyDiagramData generate_Txy_diagram(
    double P_system, int num_x_len, AcidModel model, bool verbose
) {
    double MW_acid = MW_G_H2SO4;
    if (model == AcidModel::HF) MW_acid = MW_G_HF;
    else if (model == AcidModel::H2O2) MW_acid = MW_G_H2O2;

    TxyDiagramData out;
    if (num_x_len <= 0) return out;

    out.T.reserve(num_x_len);
    out.x.reserve(num_x_len);
    out.y.reserve(num_x_len);
    out.c_x.reserve(num_x_len);
    out.c_y.reserve(num_x_len);

    for (int k = 0; k < num_x_len; ++k) {
        const double x_acid = (num_x_len == 1) ? 0.0 : (static_cast<double>(k) / static_cast<double>(num_x_len - 1));
        const double x_water = 1.0 - x_acid;
        const auto bp = solve_bubble_point_temperature({x_acid, x_water}, P_system, model, 1e-3);
        if (bp.converged) {
            const double y_acid = bp.y_equil[0];
            const double y_water = bp.y_equil[1];
            out.T.push_back(bp.T_bub);
            out.x.push_back(x_acid);
            out.y.push_back(y_acid);
            out.c_x.push_back((x_acid * MW_acid) / (x_acid * MW_acid + x_water * MW_G_H2O));
            out.c_y.push_back((y_acid * MW_acid) / (y_acid * MW_acid + y_water * MW_G_H2O));
            if (verbose) {
                std::cout << "  Converged: x=" << x_acid << " -> T=" << bp.T_bub << " K\n";
            }
        }
    }
    return out;
}

CaroVLEStateResult evaluate_caro_vle_state(
    double n_H2SO4,
    double n_H2O2,
    double n_H2O,
    double n_H2SO5,
    double T_system,
    double P_system,
    bool equilibrate_caro,
    bool include_full_details
) {
    const double T = clamp_val(T_system, 250.0, 750.0);
    const double P = std::max(P_system, 100.0);

    CaroVLEStateResult out;
    out.details = calculate_caro_equilibrium(
        n_H2SO4, n_H2O2, n_H2O, n_H2SO5, T, equilibrate_caro, true, include_full_details
    );

    const auto& x12 = out.details.x_speciation;
    std::array<double, 12> ln_g{};
    if (include_full_details) {
        ln_g = out.details.activity.ln_gamma;
        out.density = out.details.activity.density;
        out.zeta_caro = out.details.zeta_caro;
    } else {
        evaluate_ln_gamma_CARO_fast(x12, T, ln_g, out.density, 0.0, 1.0);
        const double perox_sum_x = x12[2] + x12[3] + x12[10] + x12[11];
        out.zeta_caro = (perox_sum_x > 1e-30) ? ((x12[3] + x12[11]) / perox_sum_x) : 0.0;
    }

    const double P_sat_H2O = get_psat_water(T);
    const double P_sat_H2O2 = get_psat_h2o2(T);
    const double P_sat_H2SO4 = get_psat_h2so4_extended(T);
    const double P_sat_SO3 = get_psat_so3_que(T);

    const double phi_sat_H2O = calculate_rk_pure_fugacity_coeff(RKComponent::H2O, T, P_sat_H2O);
    const double phi_sat_H2SO4 = calculate_rk_pure_fugacity_coeff(RKComponent::H2SO4, T, P_sat_H2SO4);
    const double phi_sat_SO3 = calculate_rk_pure_fugacity_coeff(RKComponent::SO3, T, P_sat_SO3);

    out.a_H2O = x12[0] * std::exp(ln_g[0]);
    out.a_H2SO4 = x12[1] * std::exp(ln_g[1]);
    out.a_H2O2 = x12[2] * std::exp(ln_g[2]);
    const double a_SO3 = x12[8] * std::exp(ln_g[8]);

    const double f_H2O = out.a_H2O * phi_sat_H2O * P_sat_H2O;
    const double f_H2O2 = out.a_H2O2 * P_sat_H2O2;
    const double f_H2SO4 = out.a_H2SO4 * phi_sat_H2SO4 * P_sat_H2SO4;
    const double f_SO3 = a_SO3 * phi_sat_SO3 * P_sat_SO3;

    const double f_sulf_sum = std::max(f_H2SO4 + f_H2O + f_SO3, 1e-30);
    const std::array<double, 3> y3_rk = {
        f_H2SO4 / f_sulf_sum,
        f_H2O / f_sulf_sum,
        f_SO3 / f_sulf_sum
    };
    const auto phi_rk3 = calculate_rk_mixture_fugacity_coeffs_3(T, P, y3_rk);

    out.P_H2O_Pa = f_H2O / std::max(phi_rk3[1], 1e-12);
    out.P_H2O2_Pa = f_H2O2;
    out.P_H2SO4_Pa = f_H2SO4 / std::max(phi_rk3[0], 1e-12);
    out.P_SO3_Pa = f_SO3 / std::max(phi_rk3[2], 1e-12);
    out.P_total_vap_Pa = out.P_H2O_Pa + out.P_H2O2_Pa + out.P_H2SO4_Pa + out.P_SO3_Pa;

    out.y_H2O_interface = std::min(out.P_H2O_Pa / P, 0.999);
    out.y_H2O2_interface = std::min(out.P_H2O2_Pa / P, 0.999);
    out.y_acid_interface = std::min((out.P_H2SO4_Pa + out.P_SO3_Pa) / P, 0.999);
    return out;
}

std::pair<double, CaroVLEStateResult> solve_caro_bubble_point_temperature(
    double n_H2SO4,
    double n_H2O2,
    double n_H2O,
    double P_system,
    bool equilibrate_caro,
    double xtol
) {
    auto err_fn = [&](double T_cand) {
        const auto st = evaluate_caro_vle_state(
            n_H2SO4, n_H2O2, n_H2O, 0.0, T_cand, P_system, equilibrate_caro, false
        );
        return st.P_total_vap_Pa - P_system;
    };
    double T_bub = 0.0;
    if (!brentq_solve(err_fn, 270.0, 650.0, T_bub, xtol)) {
        throw std::runtime_error("solve_caro_bubble_point_temperature failed to bracket root.");
    }
    auto st_bub = evaluate_caro_vle_state(
        n_H2SO4, n_H2O2, n_H2O, 0.0, T_bub, P_system, equilibrate_caro, true
    );
    return {T_bub, st_bub};
}

// ==============================================================================
// OpenMP Batch Evaluators
// ==============================================================================
void batch_run_vlce_flash(
    const double* wt_arr,
    const double* T_arr,
    double P_system,
    AcidModel model,
    bool interfacial,
    std::size_t n_cells,
    double* x_acid_out,
    double* x_h2o_out,
    double* y_acid_out,
    double* y_h2o_out,
    double* density_out,
    int num_threads
) {
    const int n_thr = (num_threads > 0) ? num_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(n_thr) if(n_cells >= 16 && n_thr > 1)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(n_cells); ++k) {
        const auto fl = run_vlce_flash_calculation(
            wt_arr[k], T_arr[k], P_system, model, 2000, 0.25, 0.00025, interfacial
        );
        if (x_acid_out) x_acid_out[k] = fl.x_equil[0];
        if (x_h2o_out) x_h2o_out[k] = fl.x_equil[1];
        if (y_acid_out) y_acid_out[k] = fl.y_equil[0];
        if (y_h2o_out) y_h2o_out[k] = fl.y_equil[1];
        if (density_out) density_out[k] = fl.density;
    }
}

void batch_evaluate_caro_interfacial_vle(
    const double* nS_arr,
    const double* nP_arr,
    const double* nC_arr,
    const double* nW_arr,
    const double* T_arr,
    double P_system,
    bool equilibrate_caro,
    std::size_t n_cells,
    double* y_H2O_out,
    double* y_H2O2_out,
    double* y_acid_out,
    double* P_tot_vap_out,
    double* density_out,
    double* zeta_out,
    int num_threads
) {
    const int n_thr = (num_threads > 0) ? num_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(n_thr) if(n_cells >= 16 && n_thr > 1)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(n_cells); ++k) {
        const auto st = evaluate_caro_vle_state(
            std::max(nS_arr[k], 1.0e-14),
            std::max(nP_arr[k], 0.0),
            std::max(nW_arr[k], 1.0e-12),
            std::max(nC_arr[k], 0.0),
            T_arr[k],
            P_system,
            equilibrate_caro,
            false
        );
        if (y_H2O_out) y_H2O_out[k] = st.y_H2O_interface;
        if (y_H2O2_out) y_H2O2_out[k] = st.y_H2O2_interface;
        if (y_acid_out) y_acid_out[k] = st.y_acid_interface;
        if (P_tot_vap_out) P_tot_vap_out[k] = st.P_total_vap_Pa;
        if (density_out) density_out[k] = st.density;
        if (zeta_out) zeta_out[k] = st.zeta_caro;
    }
}

void batch_evaluate_binary_wafer_props(
    const double* Y_acid_arr,
    const double* Y_water_arr,
    const double* T_arr,
    AcidModel model,
    std::size_t n_cells,
    double* rho_out,
    double* mu_out,
    double* sig_out,
    double* cp_out,
    double* kL_out,
    double* wt_out,
    int num_threads
) {
    CompIndex acid_idx = CompIndex::H2SO4;
    if (model == AcidModel::HF) acid_idx = CompIndex::HF;
    else if (model == AcidModel::H2O2) acid_idx = CompIndex::H2O2;
    const double M_A = COMP_DATA[static_cast<int>(acid_idx)].mol_weight_kg_mol;
    const double M_W = MOL_WEIGHT_H2O;

    const int n_thr = (num_threads > 0) ? num_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(n_thr) if(n_cells >= 256 && n_thr > 1)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(n_cells); ++k) {
        const double Tk = T_arr[k];
        const double ya = std::max(Y_acid_arr[k], 0.0);
        const double yw = std::max(Y_water_arr[k], 1.0e-15);
        const double ma = ya * M_A;
        const double mw = yw * M_W;
        const double wk_pct = clamp_val((ma / std::max(ma + mw, 1.0e-15)) * 100.0, 1.0e-4, 99.95);
        wt_out[k] = wk_pct;

        if (model == AcidModel::HF) {
            rho_out[k] = calculate_hf_density(wk_pct, Tk);
        } else if (model == AcidModel::H2O2) {
            rho_out[k] = calculate_h2o2_density(wk_pct, Tk);
        } else {
            rho_out[k] = calculate_h2so4_density(wk_pct, Tk);
        }
        mu_out[k] = get_liquid_viscosity(Tk, wk_pct, model);
        sig_out[k] = get_surface_tension(Tk, wk_pct, model, 0.0);
        cp_out[k] = get_liquid_cp(Tk, wk_pct, model);
        kL_out[k] = get_liquid_thermal_conductivity(Tk, wk_pct, model);
    }
}

void batch_evaluate_caro_wafer_props(
    const double* Y_S_arr,
    const double* Y_P_arr,
    const double* Y_C_arr,
    const double* Y_W_arr,
    const double* T_arr,
    std::size_t n_cells,
    double* rho_out,
    double* mu_out,
    double* sig_out,
    double* cp_out,
    double* kL_out,
    double* wt_backbone_out,
    double* wt_p_out,
    double* wt_c_out,
    int num_threads
) {
    const double M_S = MOL_WEIGHT_H2SO4;
    const double M_P = MOL_WEIGHT_H2O2;
    const double M_C = MOL_WEIGHT_H2SO5;
    const double M_W = MOL_WEIGHT_H2O;

    const int n_thr = (num_threads > 0) ? num_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(n_thr) if(n_cells >= 256 && n_thr > 1)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(n_cells); ++k) {
        const double Tk = T_arr[k];
        const double ys = std::max(Y_S_arr[k], 0.0);
        const double yp = std::max(Y_P_arr[k], 0.0);
        const double yc = std::max(Y_C_arr[k], 0.0);
        const double yw = std::max(Y_W_arr[k], 0.0);

        const double ms = ys * M_S;
        const double mp = yp * M_P;
        const double mc = yc * M_C;
        const double mw = std::max(yw * M_W, 1.0e-12);
        const double mt = std::max(ms + mp + mc + mw, 1.0e-12);

        const double ws_pct = (ms / mt) * 100.0;
        const double wp_pct = (mp / mt) * 100.0;
        const double wc_pct = (mc / mt) * 100.0;

        const double ns_eq = ys + yc;
        const double nw_eq = std::max(yw - yc + yp, 1.0e-12);
        const double wb_pct = (ns_eq * M_S / std::max(ns_eq * M_S + nw_eq * M_W, 1.0e-15)) * 100.0;

        wt_backbone_out[k] = wb_pct;
        wt_p_out[k] = wp_pct;
        wt_c_out[k] = wc_pct;
        rho_out[k] = calculate_caro_density(ws_pct, Tk, wp_pct, wc_pct);
        mu_out[k] = get_liquid_viscosity(Tk, wb_pct, AcidModel::H2SO4);
        sig_out[k] = get_surface_tension(Tk, wb_pct, AcidModel::CARO, wp_pct + wc_pct);
        cp_out[k] = get_liquid_cp(Tk, wb_pct, AcidModel::H2SO4);
        kL_out[k] = get_liquid_thermal_conductivity(Tk, wb_pct, AcidModel::H2SO4);
    }
}

} // namespace acid_vle
