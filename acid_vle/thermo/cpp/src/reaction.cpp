#include "acid_vle/reaction.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "acid_vle/activity_enrtl.hpp"
#include "acid_vle/activity_parameters_gen.hpp"
#include "acid_vle/math_solvers.hpp"
#include "acid_vle/properties.hpp"

namespace acid_vle {

namespace {

double infer_temperature_from_h2so4_K(const std::array<double, 5>& K_vals) noexcept {
    const double k4 = std::max(K_vals[3], 1e-30);
    const double denom = std::log(k4) + 12.29;
    if (std::abs(denom) < 1e-12) return 298.15;
    return clamp_val(14245.7 / denom, 250.0, 900.0);
}

double infer_temperature_from_hf_K1(double K1) noexcept {
    double T_out = 298.15;
    auto fn = [&](double T) noexcept {
        return calculate_hf_rxn_equi(T)[0] - K1;
    };
    if (brentq_solve(fn, 240.0, 520.0, T_out)) {
        return T_out;
    }
    return 298.15;
}

Eigen::Matrix<double, 8, 1> solve_h2so4_inner_log_g(
    const std::array<double, 8>& lg_vec,
    const std::array<double, 5>& lnK,
    double target_S,
    double target_H,
    const Eigen::Matrix<double, 8, 1>& init_guess
) noexcept {
    using Vec8 = Eigen::Matrix<double, 8, 1>;
    using Mat8 = Eigen::Matrix<double, 8, 8>;

    const double inv_S = 1.0 / std::max(target_S, 1e-30);
    const double inv_H = 1.0 / std::max(target_H, 1e-30);

    auto res_fn = [&](const Vec8& log_n) noexcept -> Vec8 {
        std::array<double, 8> ln_c{};
        std::array<double, 8> n{};
        double n_total = 0.0;
        for (int i = 0; i < 8; ++i) {
            ln_c[i] = clamp_val(log_n(i), -220.0, 15.0);
            n[i] = std::exp(ln_c[i]);
            n_total += n[i];
        }
        const double ln_ntot = std::log(std::max(n_total, 1e-300));
        std::array<double, 8> la{};
        for (int i = 0; i < 8; ++i) {
            la[i] = (ln_c[i] - ln_ntot) + lg_vec[i];
        }

        Vec8 r;
        r(0) = la[3] + la[2] - la[1] - la[0] - lnK[0];
        r(1) = la[4] + la[2] - la[3] - la[0] - lnK[1];
        r(2) = la[5] - la[2] - la[0] - lnK[2];
        r(3) = la[1] - la[6] - la[0] - lnK[3];
        r(4) = la[7] - la[6] - la[1] - lnK[4];

        const double calc_S = n[1] + n[3] + n[4] + n[6] + 2.0 * n[7];
        r(5) = (calc_S - target_S) * inv_S;

        const double calc_H = 2.0 * n[0] + 2.0 * n[1] + 3.0 * n[2] + n[3] + 5.0 * n[5] + 2.0 * n[7];
        r(6) = (calc_H - target_H) * inv_H;

        const double calc_charge = (n[2] + n[5]) - (n[3] + 2.0 * n[4]);
        r(7) = calc_charge * inv_S;
        return r;
    };

    auto jac_fn = [&](const Vec8& log_n, const Vec8& /*rv*/) noexcept -> Mat8 {
        std::array<double, 8> n{};
        double n_total = 0.0;
        for (int i = 0; i < 8; ++i) {
            n[i] = std::exp(clamp_val(log_n(i), -220.0, 15.0));
            n_total += n[i];
        }
        const double inv_ntot = 1.0 / std::max(n_total, 1e-300);
        std::array<double, 8> x{};
        for (int i = 0; i < 8; ++i) x[i] = n[i] * inv_ntot;

        Mat8 J = Mat8::Zero();
        // R1: +3 +2 -1 -0 (dnu = 0)
        J(0, 3) += 1.0; J(0, 2) += 1.0; J(0, 1) -= 1.0; J(0, 0) -= 1.0;
        // R2: +4 +2 -3 -0 (dnu = 0)
        J(1, 4) += 1.0; J(1, 2) += 1.0; J(1, 3) -= 1.0; J(1, 0) -= 1.0;
        // R3: +5 -2 -0 (dnu = -1 => +x_j)
        // R4: +1 -6 -0 (dnu = -1 => +x_j)
        // R5: +7 -6 -1 (dnu = -1 => +x_j)
        for (int j = 0; j < 8; ++j) {
            J(2, j) = x[j];
            J(3, j) = x[j];
            J(4, j) = x[j];
        }
        J(2, 5) += 1.0; J(2, 2) -= 1.0; J(2, 0) -= 1.0;
        J(3, 1) += 1.0; J(3, 6) -= 1.0; J(3, 0) -= 1.0;
        J(4, 7) += 1.0; J(4, 6) -= 1.0; J(4, 1) -= 1.0;

        constexpr std::array<double, 8> cS = {0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0};
        constexpr std::array<double, 8> cH = {2.0, 2.0, 3.0, 1.0, 0.0, 5.0, 0.0, 2.0};
        constexpr std::array<double, 8> cC = {0.0, 0.0, 1.0, -1.0, -2.0, 1.0, 0.0, 0.0};
        for (int j = 0; j < 8; ++j) {
            J(5, j) = cS[j] * n[j] * inv_S;
            J(6, j) = cH[j] * n[j] * inv_H;
            J(7, j) = cC[j] * n[j] * inv_S;
        }
        return J;
    };

    Vec8 x_sol = init_guess;
    double err = solve_lm_fixed<8>(res_fn, jac_fn, x_sol, 1e-12, 1e-12, 120, 8.0);
    if (err > 1e-5) {
        Vec8 fb = Vec8::Constant(-5.0);
        const double err_fb = solve_lm_fixed<8>(res_fn, jac_fn, fb, 1e-12, 1e-12, 150, 8.0);
        if (err_fb < err) {
            x_sol = fb;
        }
    }
    return x_sol;
}

Eigen::Matrix<double, 12, 1> solve_caro_inner_log_g(
    const std::array<double, 12>& lg_vec,
    const std::array<double, 8>& lnK,
    bool equilibrate_caro,
    bool active_peroxide_family,
    bool active_caro_family,
    double S_tot,
    double O_peroxo_tot,
    double H_tot,
    double ns0,
    double np0,
    double nc0,
    const Eigen::Matrix<double, 12, 1>& guess_vec
) noexcept {
    using Vec12 = Eigen::Matrix<double, 12, 1>;
    using Mat12 = Eigen::Matrix<double, 12, 12>;

    const double inv_Stot = 1.0 / std::max(S_tot, 1e-30);
    const double inv_Op = 1.0 / std::max(O_peroxo_tot, 1e-30);
    const double inv_H = 1.0 / std::max(H_tot, 1e-30);
    const double inv_ns0 = 1.0 / std::max(ns0, 1e-30);
    const double inv_np0 = 1.0 / std::max(np0, 1e-30);
    const double inv_nc0 = 1.0 / std::max(nc0, 1e-30);

    auto res_fn = [&](const Vec12& log_n) noexcept -> Vec12 {
        std::array<double, 12> ln_c{};
        std::array<double, 12> n{};
        double n_sum = 0.0;
        for (int i = 0; i < 12; ++i) {
            ln_c[i] = clamp_val(log_n(i), -220.0, 15.0);
            n[i] = std::exp(ln_c[i]);
            n_sum += n[i];
        }
        const double ln_nsum = std::log(std::max(n_sum, 1e-300));
        std::array<double, 12> la{};
        for (int i = 0; i < 12; ++i) {
            la[i] = (ln_c[i] - ln_nsum) + lg_vec[i];
        }

        Vec12 r;
        r(0) = la[4] + la[5] - la[1] - la[0] - lnK[0];
        r(1) = la[4] + la[6] - la[5] - la[0] - lnK[1];
        r(2) = la[7] - la[4] - la[0] - lnK[2];
        r(3) = la[1] - la[8] - la[0] - lnK[3];
        r(4) = la[9] - la[8] - la[1] - lnK[4];

        r(5) = active_peroxide_family ? (la[10] + la[0] - la[4] - la[2] - lnK[5]) : (ln_c[10] - (-200.0));
        r(6) = active_caro_family ? (la[4] + la[11] - la[3] - la[0] - lnK[6]) : (ln_c[3] - (-200.0));

        if (equilibrate_caro) {
            r(7) = la[11] + la[0] - la[5] - la[2] - lnK[7];
            const double calc_S = n[1] + n[3] + n[5] + n[6] + n[8] + 2.0 * n[9] + n[11];
            r(8) = (calc_S - S_tot) * inv_Stot;
            const double calc_Op = n[2] + n[3] + n[10] + n[11];
            r(9) = (calc_Op - O_peroxo_tot) * inv_Op;
        } else {
            r(7) = active_caro_family ? (((n[3] + n[11]) - nc0) * inv_nc0) : (ln_c[11] - (-200.0));
            const double calc_S_nonp = n[1] + n[5] + n[6] + n[8] + 2.0 * n[9];
            r(8) = (calc_S_nonp - ns0) * inv_ns0;
            r(9) = active_peroxide_family ? (((n[2] + n[10]) - np0) * inv_np0) : (ln_c[2] - (-200.0));
        }

        const double calc_H =
            2.0 * n[0] + 2.0 * n[1] + 2.0 * n[2] + 2.0 * n[3]
            + 3.0 * n[4] + n[5] + 5.0 * n[7] + 2.0 * n[9]
            + 3.0 * n[10] + n[11];
        r(10) = (calc_H - H_tot) * inv_H;

        const double calc_chg = (n[4] + n[7] + n[10]) - (n[5] + 2.0 * n[6] + n[11]);
        r(11) = calc_chg * inv_Stot;
        return r;
    };

    auto jac_fn = [&](const Vec12& log_n, const Vec12& /*rv*/) noexcept -> Mat12 {
        std::array<double, 12> n{};
        double n_sum = 0.0;
        for (int i = 0; i < 12; ++i) {
            n[i] = std::exp(clamp_val(log_n(i), -220.0, 15.0));
            n_sum += n[i];
        }
        const double inv_nsum = 1.0 / std::max(n_sum, 1e-300);
        std::array<double, 12> x{};
        for (int i = 0; i < 12; ++i) x[i] = n[i] * inv_nsum;

        Mat12 J = Mat12::Zero();
        // R1: +4 +5 -1 -0 (dnu = 0)
        J(0, 4) += 1.0; J(0, 5) += 1.0; J(0, 1) -= 1.0; J(0, 0) -= 1.0;
        // R2: +4 +6 -5 -0 (dnu = 0)
        J(1, 4) += 1.0; J(1, 6) += 1.0; J(1, 5) -= 1.0; J(1, 0) -= 1.0;
        // R3, R4, R5 (dnu = -1 => +x_j)
        for (int j = 0; j < 12; ++j) {
            J(2, j) = x[j];
            J(3, j) = x[j];
            J(4, j) = x[j];
        }
        J(2, 7) += 1.0; J(2, 4) -= 1.0; J(2, 0) -= 1.0;
        J(3, 1) += 1.0; J(3, 8) -= 1.0; J(3, 0) -= 1.0;
        J(4, 9) += 1.0; J(4, 8) -= 1.0; J(4, 1) -= 1.0;

        if (active_peroxide_family) {
            // R6: +10 +0 -4 -2 (dnu = 0)
            J(5, 10) += 1.0; J(5, 0) += 1.0; J(5, 4) -= 1.0; J(5, 2) -= 1.0;
        } else {
            J(5, 10) = 1.0;
        }

        if (active_caro_family) {
            // R7: +4 +11 -3 -0 (dnu = 0)
            J(6, 4) += 1.0; J(6, 11) += 1.0; J(6, 3) -= 1.0; J(6, 0) -= 1.0;
        } else {
            J(6, 3) = 1.0;
        }

        if (equilibrate_caro) {
            // R8: +11 +0 -5 -2 (dnu = 0)
            J(7, 11) += 1.0; J(7, 0) += 1.0; J(7, 5) -= 1.0; J(7, 2) -= 1.0;

            constexpr std::array<double, 12> cS = {0, 1, 0, 1, 0, 1, 1, 0, 1, 2, 0, 1};
            constexpr std::array<double, 12> cOp = {0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1};
            for (int j = 0; j < 12; ++j) {
                J(8, j) = cS[j] * n[j] * inv_Stot;
                J(9, j) = cOp[j] * n[j] * inv_Op;
            }
        } else {
            if (active_caro_family) {
                J(7, 3) = n[3] * inv_nc0;
                J(7, 11) = n[11] * inv_nc0;
            } else {
                J(7, 11) = 1.0;
            }

            constexpr std::array<double, 12> cSnp = {0, 1, 0, 0, 0, 1, 1, 0, 1, 2, 0, 0};
            for (int j = 0; j < 12; ++j) {
                J(8, j) = cSnp[j] * n[j] * inv_ns0;
            }

            if (active_peroxide_family) {
                J(9, 2) = n[2] * inv_np0;
                J(9, 10) = n[10] * inv_np0;
            } else {
                J(9, 2) = 1.0;
            }
        }

        constexpr std::array<double, 12> cH = {2, 2, 2, 2, 3, 1, 0, 5, 0, 2, 3, 1};
        constexpr std::array<double, 12> cC = {0, 0, 0, 0, 1, -1, -2, 1, 0, 0, 1, -1};
        for (int j = 0; j < 12; ++j) {
            J(10, j) = cH[j] * n[j] * inv_H;
            J(11, j) = cC[j] * n[j] * inv_Stot;
        }
        return J;
    };

    Vec12 x_sol = guess_vec;
    solve_lm_fixed<12>(res_fn, jac_fn, x_sol, 1e-12, 1e-12, 140, 8.0);
    return x_sol;
}

} // namespace

std::array<double, 5> rxn_equi(
    const std::array<double, 5>& A,
    const std::array<double, 5>& B,
    double T,
    double suppression_factor
) noexcept {
    std::array<double, 5> K_vals{};
    for (int i = 0; i < 5; ++i) {
        K_vals[i] = std::exp(A[i] + (B[i] / T));
    }
    if (suppression_factor != 1.0) {
        K_vals[0] *= suppression_factor;
    }
    return K_vals;
}

std::array<double, 5> rxn_equi_default(double T, double suppression_factor) noexcept {
    return rxn_equi(A_QUE, B_QUE, T, suppression_factor);
}

std::array<double, 3> calculate_hf_rxn_equi(double T) noexcept {
    constexpr double T0 = 298.15;
    constexpr std::array<std::array<double, 3>, 3> p = {{
        {-7.2876, 1537.8, -24.015},
        { 1.6292, -540.34,  1.419},
        {-0.6932,  -95.18, -2.038}
    }};
    const double inv_term = (1.0 / T) - (1.0 / T0);
    const double cp_term = std::log(T / T0) + (T0 / T) - 1.0;

    std::array<double, 3> K_vals{};
    for (int i = 0; i < 3; ++i) {
        K_vals[i] = std::exp(p[i][0] + p[i][1] * inv_term + p[i][2] * cp_term);
    }
    return K_vals;
}

std::array<double, 4> calculate_h2o2_rxn_equi(double T) noexcept {
    constexpr double T0_20 = 293.15;
    constexpr double T0_25 = 298.15;
    constexpr double dH1 = 34308.8;
    constexpr double dHw = 55815.0;
    constexpr double dHp = 51881.6;

    const double K1 = 2.90e-14 * std::exp(-(dH1 / R_GAS) * ((1.0 / T) - (1.0 / T0_20)));
    const double Ka_molal = std::pow(10.0, -11.75) * std::exp(-(dH1 / R_GAS) * ((1.0 / T) - (1.0 / T0_20)));
    const double Kw_molal = 1.0e-14 * std::exp(-(dHw / R_GAS) * ((1.0 / T) - (1.0 / T0_25)));
    const double Kw_sym = Kw_molal / (55.5084 * 55.5084);
    const double Kp_sym = (3.0e-17 / (42.35 * 42.35)) * std::exp(-(dHp / R_GAS) * ((1.0 / T) - (1.0 / T0_20)));

    return {K1, Kw_sym, Kp_sym, Ka_molal};
}

CaroRxnEquiResult calculate_caro_rxn_equi(double T) noexcept {
    const double T_eval = clamp_val(T, 250.0, 750.0);
    const auto K_que = rxn_equi(A_QUE, B_QUE, T_eval);

    constexpr double R_cal = 1.9872042586;
    const double RT_cal = R_cal * T_eval;
    const double ln_gamma_P_inf_sym =
        ((-1015.4 + 0.9637 * T_eval) - 81.6 + 14.6 - (55.85 - 0.200 * T_eval)) / RT_cal;
    const double gamma_P_inf_sym = std::exp(ln_gamma_P_inf_sym);

    const double K1_erm = 8.0e-4 * std::exp((-17572.8 / R_GAS) * ((1.0 / T_eval) - (1.0 / 298.15)));
    const double K_P1_sym = K1_erm / std::max(gamma_P_inf_sym, 1e-30);
    const double K_C1_sym = 3.5 * K_que[0];

    constexpr double dH2_J_mol = -5720.0;
    const double K2_erm = 1.2e-2 * std::exp((-dH2_J_mol / R_GAS) * ((1.0 / T_eval) - (1.0 / 298.15)));
    const double K_C2_sym = K2_erm / std::max(gamma_P_inf_sym, 1e-30);
    const double Ka2_molal = std::pow(10.0, -9.40) * std::exp((-18000.0 / R_GAS) * ((1.0 / T_eval) - (1.0 / 298.15)));

    CaroRxnEquiResult out;
    out.K_array = {K_que[0], K_que[1], K_que[2], K_que[3], K_que[4], K_P1_sym, K_C1_sym, K_C2_sym};
    out.K1_ermakov = K1_erm;
    out.K2_ermakov = K2_erm;
    out.gamma_H2O2_inf_sym = gamma_P_inf_sym;
    out.Ka2_molal = Ka2_molal;
    out.dH_caro_rxn_J_mol = dH2_J_mol;
    return out;
}

std::array<double, 6> eval_elmaazouzi_molal_gammas(
    const std::array<double, 5>& m_vec, double T
) noexcept {
    constexpr double Ms = 18.01528;
    constexpr double m_H2O = 1000.0 / Ms;
    const std::array<double, 6> n = {m_H2O, m_vec[0], m_vec[1], m_vec[2], m_vec[3], m_vec[4]};
    double n_sum = 0.0;
    for (double v : n) n_sum += v;
    std::array<double, 6> x{};
    for (int i = 0; i < 6; ++i) x[i] = n[i] / n_sum;

    const double xa_sum = std::max(x[3] + x[4] + x[5], 1e-30);
    const double ya1 = x[3] / xa_sum;
    const double ya2 = (x[4] + x[5]) / xa_sum;

    auto tau_loc = TAU_HF;
    for (int k = 0; k < 3; ++k) {
        tau_loc[0][2][k] = ya1 * TAU_HF[0][3][k] + ya2 * TAU_HF[0][4][k];
        tau_loc[2][0][k] = ya1 * TAU_HF[3][0][k] + ya2 * TAU_HF[4][0][k];
    }

    const auto ln_g_raw = calculate_eNRTL_fixed<6>(x, T, TYPES_HF, CHARGES_HF, tau_loc, ALPHA_HF, false);
    const std::array<double, 6> x_inf = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const auto ln_g_inf = calculate_eNRTL_fixed<6>(x_inf, T, TYPES_HF, CHARGES_HF, tau_loc, ALPHA_HF, false);

    std::array<double, 6> ln_g_sr{};
    ln_g_sr[0] = ln_g_raw[0];
    for (int i = 1; i < 6; ++i) ln_g_sr[i] = ln_g_raw[i] - ln_g_inf[i];

    const double u = (T - 273.15) / 273.15;
    const double exp_u = std::exp(u);
    const double A_phi =
        -61.44534 * exp_u
        + 2.864468 * (exp_u * exp_u)
        + 183.5379 * std::log(T / 273.15)
        - 0.6820223 * (T - 273.15)
        + 0.0007875695 * (T * T - 273.15 * 273.15)
        + 58.95788 * (273.15 / T);

    constexpr double rho = 14.9;
    constexpr std::array<double, 6> z = {0.0, 0.0, 1.0, -1.0, -1.0, -1.0};
    const double scale_pdh = std::sqrt(1000.0 / Ms);
    const double Ix = 0.5 * (x[2] + x[3] + x[4] + x[5]);
    const double sIx = std::sqrt(std::max(Ix, 1e-30));
    const double Ix_15 = Ix * sIx;

    double sum_m = 0.0;
    for (double mv : m_vec) sum_m += mv;
    const double ln_conv = std::log(1.0 + (Ms / 1000.0) * sum_m);

    std::array<double, 6> out{};
    for (int i = 0; i < 6; ++i) {
        double ln_f_pdh = 0.0;
        if (z[i] == 0.0) {
            ln_f_pdh = scale_pdh * (2.0 * A_phi * Ix_15 / (1.0 + rho * sIx));
        } else {
            const double z2 = z[i] * z[i];
            ln_f_pdh = -scale_pdh * A_phi * (
                (z2 * sIx - 2.0 * Ix_15) / (1.0 + rho * sIx)
                + (2.0 * z2 / rho) * std::log(1.0 + rho * sIx)
            );
        }
        const double ln_f_star = ln_g_sr[i] + ln_f_pdh;
        const double ln_gm = (i == 0) ? ln_f_star : (ln_f_star - ln_conv);
        out[i] = std::exp(clamp_val(ln_gm, -50.0, 50.0));
    }
    return out;
}

std::array<double, 8> calculate_sulfuric_equilibrium(
    const std::array<double, 5>& K_vals,
    double n_H2SO4_init,
    double n_H2O_init,
    const double* gamma_array,
    std::optional<double> T_system,
    bool use_activity
) noexcept {
    const double n_tot_in = n_H2SO4_init + n_H2O_init;
    if (n_tot_in <= 1e-30) {
        return {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    const double n_acid = n_H2SO4_init / n_tot_in;
    const double n_water = n_H2O_init / n_tot_in;
    if (n_acid <= 1e-15) {
        return {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    const double target_S = n_acid;
    const double target_H = 2.0 * n_acid + 2.0 * n_water;
    const double T_eval = T_system.has_value() ? *T_system : infer_temperature_from_h2so4_K(K_vals);

    const double m_acid_g = n_acid * 98.079;
    const double m_water_g = n_water * 18.01528;
    const double wt_est = (m_acid_g / std::max(m_acid_g + m_water_g, 1e-30)) * 100.0;

    std::array<double, 8> log_g{};
    bool couple_loop = false;
    double dummy_dens = 0.0;

    if (gamma_array != nullptr) {
        for (int i = 0; i < 8; ++i) {
            log_g[i] = std::log(std::max(gamma_array[i], 1e-30));
        }
        couple_loop = false;
    } else if (use_activity) {
        if (n_acid < 0.05) {
            const std::array<double, 8> x_seed = {1.0 - 3e-12, 0.0, 2e-13, 0.0, 1e-12, 1.8e-12, 0.0, 0.0};
            evaluate_ln_gamma_H2SO4_fast(x_seed, T_eval, wt_est, log_g, dummy_dens, 0.0, 0.0);
        }
        couple_loop = true;
    }

    std::array<double, 5> lnK{};
    for (int i = 0; i < 5; ++i) {
        lnK[i] = std::log(std::max(K_vals[i], 1e-60));
    }

    const double n0_w = std::max(n_water - std::min(n_acid, n_water) * 0.95, 1e-6);
    const double n0_h3o = std::max(std::min(n_acid, n_water) * 0.8, 1e-15);
    const double n0_hso4 = n0_h3o * 0.8;
    const double n0_so4 = std::max(n0_h3o * 0.1, 1e-18);
    const double n0_h5o2 = std::max(n0_h3o * 0.2, 1e-18);
    const double n0_h2so4 = std::max(n_acid - n0_h3o, 1e-25);
    const double n0_so3 = std::max(n0_h2so4 / std::max(K_vals[3] * n0_w, 1e-30), 1e-40);
    const double n0_h2s2o7 = std::max(K_vals[4] * n0_so3 * n0_h2so4, 1e-48);

    Eigen::Matrix<double, 8, 1> curr_guess;
    curr_guess << std::log(n0_w), std::log(n0_h2so4), std::log(n0_h3o), std::log(n0_hso4),
                  std::log(n0_so4), std::log(n0_h5o2), std::log(n0_so3), std::log(n0_h2s2o7);

    const int max_outer = couple_loop ? 65 : 1;
    for (int outer = 0; outer < max_outer; ++outer) {
        curr_guess = solve_h2so4_inner_log_g(log_g, lnK, target_S, target_H, curr_guess);
        if (!couple_loop) {
            break;
        }
        std::array<double, 8> x_curr{};
        double n_sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            x_curr[i] = std::exp(clamp_val(curr_guess(i), -220.0, 15.0));
            n_sum += x_curr[i];
        }
        for (int i = 0; i < 8; ++i) x_curr[i] /= n_sum;

        std::array<double, 8> lg_new{};
        evaluate_ln_gamma_H2SO4_fast(x_curr, T_eval, wt_est, lg_new, dummy_dens, 0.0, 0.0);

        double max_diff = 0.0;
        for (int i = 0; i < 8; ++i) {
            max_diff = std::max(max_diff, std::abs(lg_new[i] - log_g[i]));
        }
        if (max_diff < 1e-8) {
            log_g = lg_new;
            break;
        }
        for (int i = 0; i < 8; ++i) {
            log_g[i] = 0.45 * log_g[i] + 0.55 * lg_new[i];
        }
    }

    std::array<double, 8> x_final{};
    double n_sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        x_final[i] = std::exp(clamp_val(curr_guess(i), -220.0, 15.0));
        n_sum += x_final[i];
    }
    for (int i = 0; i < 8; ++i) x_final[i] /= n_sum;
    return x_final;
}

std::array<double, 6> calculate_hf_equilibrium(
    const std::array<double, 3>& K_vals,
    double m_HF_init,
    double m_H2O_init,
    const double* gamma_array,
    std::optional<double> T_system,
    bool coupled_activity
) {
    constexpr double m_H2O_ref = 1000.0 / 18.01528;

    if (m_HF_init <= 1e-15) {
        return {std::max(m_H2O_init, 1.0), 0.0, 0.0, 0.0, 0.0, 0.0};
    }
    if (m_H2O_init <= 1e-15) {
        return {0.0, std::max(m_HF_init, 1.0), 0.0, 0.0, 0.0, 0.0};
    }

    const double K1 = K_vals[0];
    const double K2 = K_vals[1];
    const double K3 = K_vals[2];
    const double T_eval = T_system.has_value() ? *T_system : infer_temperature_from_hf_K1(K1);

    const double x_w_app = m_H2O_init / (m_HF_init + m_H2O_init);
    const double scale_to_molal = m_H2O_ref / m_H2O_init;
    const double m_HF_molal_raw = m_HF_init * scale_to_molal;

    double K1_eff = K1;
    if (x_w_app < 0.65) {
        const double r = x_w_app / 0.65;
        const double solv_factor = r * r * r;
        K1_eff = K1 * std::max(solv_factor, 1e-12);
    }

    const double ln_K1_eff = std::log(K1_eff);
    const double ln_K2 = std::log(K2);
    const double ln_K3 = std::log(K3);
    const double inv_m_scale = 1.0 / std::max(m_HF_molal_raw, 1e-12);

    std::array<double, 6> fixed_g{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    if (gamma_array != nullptr) {
        for (int i = 0; i < 6; ++i) fixed_g[i] = std::max(gamma_array[i], 1e-30);
    }

    auto res_fn = [&](const Eigen::Matrix<double, 5, 1>& log_m) noexcept -> Eigen::Matrix<double, 5, 1> {
        std::array<double, 5> lc{};
        std::array<double, 5> m{};
        double m_tot_curr = 0.0;
        for (int i = 0; i < 5; ++i) {
            lc[i] = clamp_val(log_m(i), -80.0, 25.0);
            m[i] = std::exp(lc[i]);
            m_tot_curr += m[i];
        }

        double gr1 = 1.0, gr2 = 1.0, gr3 = 1.0;
        if (gamma_array != nullptr) {
            gr1 = (fixed_g[2] * fixed_g[3]) / fixed_g[1];
            gr2 = fixed_g[4] / (fixed_g[1] * fixed_g[3]);
            gr3 = fixed_g[5] / (fixed_g[1] * fixed_g[4]);
        } else if (coupled_activity) {
            std::array<double, 5> m_eval = m;
            if (m_tot_curr > 25.0) {
                const double s = 25.0 / m_tot_curr;
                for (double& v : m_eval) v *= s;
            }
            const auto g = eval_elmaazouzi_molal_gammas(m_eval, T_eval);
            gr1 = (g[2] * g[3]) / g[1];
            gr2 = g[4] / (g[1] * g[3]);
            gr3 = g[5] / (g[1] * g[4]);
        }

        Eigen::Matrix<double, 5, 1> r;
        r(0) = lc[1] + lc[2] - lc[0] + std::log(gr1) - ln_K1_eff;
        r(1) = lc[3] - lc[0] - lc[2] + std::log(gr2) - ln_K2;
        r(2) = lc[4] - lc[0] - lc[3] + std::log(gr3) - ln_K3;
        r(3) = ((m[0] + m[2] + 2.0 * m[3] + 3.0 * m[4]) - m_HF_molal_raw) * inv_m_scale;
        r(4) = (m[1] - (m[2] + m[3] + m[4])) * inv_m_scale;
        return r;
    };

    Eigen::Matrix<double, 5, 1> sol_x;
    sol_x << std::log(m_HF_molal_raw * 0.80 + 1e-15),
             std::log(m_HF_molal_raw * 0.08 + 1e-15),
             std::log(m_HF_molal_raw * 0.015 + 1e-15),
             std::log(m_HF_molal_raw * 0.045 + 1e-15),
             std::log(m_HF_molal_raw * 0.020 + 1e-15);

    const double err = solve_lm_fd_fixed<5>(res_fn, sol_x, 1e-12, 1e-12, 120, 6.0);
    if (err > 1e-3) {
        throw std::runtime_error("HF speciation solver failed to converge.");
    }

    std::array<double, 6> out{};
    out[0] = m_H2O_init;
    for (int i = 0; i < 5; ++i) {
        out[i + 1] = std::exp(clamp_val(sol_x(i), -80.0, 25.0)) / scale_to_molal;
    }
    return out;
}

H2O2EquilibriumResult calculate_h2o2_equilibrium(
    const std::array<double, 4>& K_vals,
    double n_H2O2_init,
    double n_H2O_init,
    double T_system,
    bool compute_molarity
) noexcept {
    H2O2EquilibriumResult res;
    const double K1 = K_vals[0];
    const double Kw_sym = K_vals[1];
    const double Kp_sym = K_vals[2];
    const double n_tot_in = n_H2O2_init + n_H2O_init;

    if (n_tot_in <= 1e-30) {
        res.spec_moles = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        res.molarity = res.spec_moles;
        return res;
    }

    const double x_p0 = clamp_val(n_H2O2_init / n_tot_in, 0.0, 1.0);
    const double x_w0 = 1.0 - x_p0;
    std::array<double, 6> x_vec{};

    if (x_p0 <= 1e-18) {
        const double x_h3o = std::sqrt(Kw_sym) * x_w0;
        const double x_w = std::max(x_w0 - 2.0 * x_h3o, 0.0);
        x_vec = {x_w, 0.0, x_h3o, 0.0, x_h3o, 0.0};
    } else if (x_w0 <= 1e-18) {
        const double x_h3o2 = std::sqrt(Kp_sym) * x_p0;
        const double x_p = std::max(x_p0 - 2.0 * x_h3o2, 0.0);
        x_vec = {0.0, x_p, 0.0, x_h3o2, 0.0, x_h3o2};
    } else {
        const double K_trans = 600.0 * std::exp((17572.8 / 8.314462618) * ((1.0 / T_system) - (1.0 / 293.15)));
        const double ratio_h3o2_h3o = (1.0 / K_trans) * (x_p0 / std::max(x_w0, 1e-30));
        const double xp3 = x_p0 * x_p0 * x_p0;
        const double K1_eff = K1 * (x_w0 / (x_w0 + 0.008 * xp3));
        const double num =
            K1_eff * x_w0 * x_p0 + Kw_sym * (x_w0 * x_w0) + Kp_sym * (x_p0 * x_p0) * ratio_h3o2_h3o;
        const double den = 1.0 + ratio_h3o2_h3o;
        const double x_h3o = std::sqrt(std::max(num / den, 1e-60));
        const double x_h3o2 = x_h3o * ratio_h3o2_h3o;
        const double x_ho2 =
            (K1_eff * x_w0 * x_p0 + Kp_sym * (x_p0 * x_p0) * ratio_h3o2_h3o) / std::max(x_h3o, 1e-30);
        const double x_oh = (Kw_sym * (x_w0 * x_w0)) / std::max(x_h3o, 1e-30);
        const double x_w = std::max(x_w0 - x_h3o - x_oh, 0.0);
        const double x_p = std::max(x_p0 - x_ho2 - x_h3o2, 0.0);
        x_vec = {x_w, x_p, x_h3o, x_ho2, x_oh, x_h3o2};
        double s = 0.0;
        for (double v : x_vec) s += v;
        for (double& v : x_vec) v /= s;
    }

    for (int i = 0; i < 6; ++i) {
        res.spec_moles[i] = x_vec[i] * n_tot_in;
    }

    if (compute_molarity) {
        constexpr double MW_w = 18.01528;
        constexpr double MW_p = 34.0147;
        const double wt_pct = (x_p0 * MW_p / (x_p0 * MW_p + x_w0 * MW_w)) * 100.0;
        const double rho_g_L = calculate_h2o2_density(wt_pct, T_system);
        const double avg_MW = x_w0 * MW_w + x_p0 * MW_p;
        const double c_tot_M = rho_g_L / avg_MW;
        for (int i = 0; i < 6; ++i) {
            res.molarity[i] = x_vec[i] * c_tot_M;
        }
    }

    return res;
}

CaroEquilibriumDetails calculate_caro_equilibrium(
    double n_H2SO4_init,
    double n_H2O2_init,
    double n_H2O_init,
    double n_H2SO5_init,
    double T_system,
    bool equilibrate_caro,
    bool use_activity,
    bool compute_details
) noexcept {
    CaroEquilibriumDetails out;

    const double n_s_in = std::max(n_H2SO4_init, 0.0);
    const double n_p_in = std::max(n_H2O2_init, 0.0);
    const double n_w_in = std::max(n_H2O_init, 0.0);
    const double n_c_in = std::max(n_H2SO5_init, 0.0);

    const double n_tot_in = n_s_in + n_p_in + n_w_in + n_c_in;
    if (n_tot_in <= 1e-30) {
        out.x_speciation[0] = 1.0;
        out.molarity = out.x_speciation;
        return out;
    }

    const double ns0 = n_s_in / n_tot_in;
    const double np0 = n_p_in / n_tot_in;
    const double nw0 = n_w_in / n_tot_in;
    const double nc0 = n_c_in / n_tot_in;

    const double T_eval = clamp_val(T_system, 250.0, 750.0);
    out.K_info = calculate_caro_rxn_equi(T_eval);
    const auto& K_arr = out.K_info.K_array;
    std::array<double, 8> lnK{};
    for (int i = 0; i < 8; ++i) lnK[i] = std::log(std::max(K_arr[i], 1e-80));

    const double S_tot = ns0 + nc0;
    const double O_peroxo_tot = np0 + nc0;
    const double H_tot = 2.0 * nw0 + 2.0 * ns0 + 2.0 * np0 + 2.0 * nc0;

    // Pure binary H2O2-H2O limit
    if (S_tot <= 1e-18) {
        const auto K_p_bin = calculate_h2o2_rxn_equi(T_eval);
        const auto sp_p = calculate_h2o2_equilibrium(K_p_bin, np0, nw0, T_eval, false);
        double s_p_sum = 0.0;
        for (double v : sp_p.spec_moles) s_p_sum += v;
        s_p_sum = std::max(s_p_sum, 1e-30);
        out.x_speciation.fill(0.0);
        out.x_speciation[0] = sp_p.spec_moles[0] / s_p_sum;
        out.x_speciation[2] = sp_p.spec_moles[1] / s_p_sum;
        out.x_speciation[4] = sp_p.spec_moles[2] / s_p_sum;
        out.x_speciation[10] = sp_p.spec_moles[5] / s_p_sum;
        double x_sum = 0.0;
        for (double v : out.x_speciation) x_sum += v;
        x_sum = std::max(x_sum, 1e-30);
        for (double& v : out.x_speciation) v /= x_sum;

        if (compute_details) {
            const double wt_p_only = (np0 * 34.0147 / std::max(np0 * 34.0147 + nw0 * 18.01528, 1e-30)) * 100.0;
            out.activity = eNRTL_activity_coefficients(
                out.x_speciation.data(), 12, T_eval, 101325.0, wt_p_only, 0.0, 1.0, AcidModel::CARO
            );
            for (int i = 0; i < 12; ++i) out.molarity[i] = out.x_speciation[i] * out.activity.c_tot_M;
        }
        return out;
    }

    // Pure binary H2SO4-H2O limit
    if (O_peroxo_tot <= 1e-22) {
        const std::array<double, 5> K_s5 = {K_arr[0], K_arr[1], K_arr[2], K_arr[3], K_arr[4]};
        const auto sp_s = calculate_sulfuric_equilibrium(K_s5, ns0, nw0, nullptr, T_eval, use_activity);
        out.x_speciation = {
            sp_s[0], sp_s[1], 0.0, 0.0,
            sp_s[2], sp_s[3], sp_s[4], sp_s[5],
            sp_s[6], sp_s[7], 0.0, 0.0
        };
        double x_sum = 0.0;
        for (double v : out.x_speciation) x_sum += v;
        x_sum = std::max(x_sum, 1e-30);
        for (double& v : out.x_speciation) v /= x_sum;

        if (compute_details) {
            const double wt_s_only = (ns0 * 98.079 / std::max(ns0 * 98.079 + nw0 * 18.01528, 1e-30)) * 100.0;
            out.activity = eNRTL_activity_coefficients(
                out.x_speciation.data(), 12, T_eval, 101325.0, wt_s_only, 0.0, 1.0, AcidModel::CARO
            );
            const double s_per_x = std::max(
                out.x_speciation[1] + out.x_speciation[5] + out.x_speciation[6]
                + out.x_speciation[8] + 2.0 * out.x_speciation[9],
                1e-30
            );
            out.n_equil_per_input_mol = S_tot / s_per_x;
            for (int i = 0; i < 12; ++i) out.molarity[i] = out.x_speciation[i] * out.activity.c_tot_M;
        }
        return out;
    }

    // Build initial guess from H2SO4-H2O backbone + Ermakov partitioning
    const double n_w_backbone = std::max(nw0 + np0, 1e-8);
    const std::array<double, 5> K_s5 = {K_arr[0], K_arr[1], K_arr[2], K_arr[3], K_arr[4]};
    const auto sp_base = calculate_sulfuric_equilibrium(K_s5, S_tot, n_w_backbone, nullptr, T_eval, use_activity);
    const double s_per_x_b = std::max(
        sp_base[1] + sp_base[3] + sp_base[4] + sp_base[6] + 2.0 * sp_base[7], 1e-30
    );
    const double scale_b = S_tot / s_per_x_b;

    double n0_w = std::max(sp_base[0] * scale_b * (nw0 / std::max(nw0 + np0, 1e-12)), 1e-10);
    const double n0_h3o = std::max(sp_base[2] * scale_b, 1e-16);
    double n0_hso4 = std::max(sp_base[3] * scale_b, 1e-16);
    const double n0_so4 = std::max(sp_base[4] * scale_b, 1e-20);
    const double n0_h5o2 = std::max(sp_base[5] * scale_b, 1e-20);
    double n0_h2so4 = std::max(sp_base[1] * scale_b, 1e-25);
    const double n0_so3 = std::max(sp_base[6] * scale_b, 1e-40);
    const double n0_h2s2o7 = std::max(sp_base[7] * scale_b, 1e-48);

    double caro_tot_0 = nc0;
    double perox_free_0 = np0;
    if (equilibrate_caro) {
        const double r_c_est = std::min(K_arr[7] * (n0_hso4 / std::max(n0_w, 1e-12)), 50.0);
        const double f_caro_est = clamp_val(r_c_est / (1.0 + r_c_est), 1e-6, 0.92);
        caro_tot_0 = std::min(O_peroxo_tot * f_caro_est, 0.90 * S_tot);
        perox_free_0 = std::max(O_peroxo_tot - caro_tot_0, 1e-22);
    }

    const double r_h3o2_est = K_arr[5] * (n0_h3o / std::max(n0_w, 1e-12));
    const double n0_h2o2 = std::max(perox_free_0 / (1.0 + r_h3o2_est), 1e-35);
    const double n0_h3o2 = std::max(perox_free_0 - n0_h2o2, 1e-40);

    const double ratio_mol_c = n0_h2so4 / std::max(3.5 * n0_hso4, 1e-30);
    const double n0_hso5 = std::max(caro_tot_0 / (1.0 + ratio_mol_c), 1e-40);
    const double n0_h2so5 = std::max(caro_tot_0 - n0_hso5, 1e-45);
    if (equilibrate_caro) {
        n0_hso4 = std::max(n0_hso4 - n0_hso5, 1e-20);
        n0_h2so4 = std::max(n0_h2so4 - n0_h2so5, 1e-28);
        n0_w = std::max(n0_w + caro_tot_0 - nc0, 1e-10);
    }

    const std::array<double, 12> init_n = {
        n0_w, n0_h2so4, n0_h2o2, n0_h2so5,
        n0_h3o, n0_hso4, n0_so4, n0_h5o2,
        n0_so3, n0_h2s2o7, n0_h3o2, n0_hso5
    };
    Eigen::Matrix<double, 12, 1> curr_guess;
    for (int i = 0; i < 12; ++i) curr_guess(i) = std::log(std::max(init_n[i], 1e-80));

    const double wt_est = (
        (ns0 * 98.079 + nc0 * 114.0784)
        / std::max(ns0 * 98.079 + nc0 * 114.0784 + np0 * 34.0147 + nw0 * 18.01528, 1e-30)
    ) * 100.0;

    std::array<double, 12> log_g{};
    bool couple_loop = false;
    double dummy_dens = 0.0;
    if (use_activity) {
        evaluate_ln_gamma_CARO_fast(init_n, T_eval, log_g, dummy_dens, 0.0, 1.0);
        couple_loop = true;
    }

    const bool active_peroxide_family = equilibrate_caro || (np0 > 1e-28);
    const bool active_caro_family = equilibrate_caro || (nc0 > 1e-28);

    const int max_outer = couple_loop ? 65 : 1;
    for (int outer = 0; outer < max_outer; ++outer) {
        curr_guess = solve_caro_inner_log_g(
            log_g, lnK, equilibrate_caro, active_peroxide_family, active_caro_family,
            S_tot, O_peroxo_tot, H_tot, ns0, np0, nc0, curr_guess
        );
        if (!couple_loop) break;

        std::array<double, 12> n_curr{};
        for (int i = 0; i < 12; ++i) n_curr[i] = std::exp(clamp_val(curr_guess(i), -220.0, 15.0));
        if (!active_peroxide_family) { n_curr[2] = 0.0; n_curr[10] = 0.0; }
        if (!active_caro_family) { n_curr[3] = 0.0; n_curr[11] = 0.0; }

        std::array<double, 12> lg_new{};
        evaluate_ln_gamma_CARO_fast(n_curr, T_eval, lg_new, dummy_dens, 0.0, 1.0);

        double max_diff = 0.0;
        for (int i = 0; i < 12; ++i) max_diff = std::max(max_diff, std::abs(lg_new[i] - log_g[i]));
        if (max_diff < 1e-8) {
            log_g = lg_new;
            break;
        }
        for (int i = 0; i < 12; ++i) log_g[i] = 0.45 * log_g[i] + 0.55 * lg_new[i];
    }

    std::array<double, 12> n_final{};
    for (int i = 0; i < 12; ++i) n_final[i] = std::exp(clamp_val(curr_guess(i), -220.0, 15.0));
    if (!active_peroxide_family) { n_final[2] = 0.0; n_final[10] = 0.0; }
    if (!active_caro_family) { n_final[3] = 0.0; n_final[11] = 0.0; }

    double n_eq_sum = 0.0;
    for (double v : n_final) n_eq_sum += v;
    out.n_equil_per_input_mol = n_eq_sum;
    const double inv_sum = 1.0 / std::max(n_eq_sum, 1e-30);
    for (int i = 0; i < 12; ++i) out.x_speciation[i] = n_final[i] * inv_sum;

    if (!compute_details) {
        return out;
    }

    out.activity = eNRTL_activity_coefficients(
        out.x_speciation.data(), 12, T_eval, 101325.0, wt_est, 0.0, 1.0, AcidModel::CARO
    );
    for (int i = 0; i < 12; ++i) {
        out.molarity[i] = out.x_speciation[i] * out.activity.c_tot_M;
    }

    const double perox_sum_x =
        out.x_speciation[2] + out.x_speciation[3] + out.x_speciation[10] + out.x_speciation[11];
    out.zeta_caro = (perox_sum_x > 1e-30)
        ? ((out.x_speciation[3] + out.x_speciation[11]) / perox_sum_x)
        : 0.0;

    const double c_H_eff = std::max(
        out.molarity[4] + out.molarity[7],
        std::pow(10.0, -out.activity.H0_hammett)
    );
    out.SO5_dianion_M = out.molarity[11] * out.K_info.Ka2_molal / std::max(c_H_eff, 1e-20);
    return out;
}

} // namespace acid_vle
