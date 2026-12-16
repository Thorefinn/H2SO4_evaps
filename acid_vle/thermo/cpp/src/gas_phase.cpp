#include "acid_vle/gas_phase.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include "acid_vle/constants_gen.hpp"
#include "acid_vle/math_solvers.hpp"

namespace acid_vle {

namespace {

struct RKCrit {
    double Tc;
    double Pc;
};

// Que et al. (2011) Table 6 Redlich-Kwong critical parameters
constexpr std::array<RKCrit, 3> RK_CRIT_TABLE = {{
    RKCrit{925.0, 6.400e6},   // H2SO4
    RKCrit{647.096, 22.064e6},// H2O
    RKCrit{490.85, 8.210e6}   // SO3
}};

} // namespace

RKComponent parse_rk_component(std::string_view comp_str) {
    if (comp_str == "H2SO4") return RKComponent::H2SO4;
    if (comp_str == "H2O") return RKComponent::H2O;
    if (comp_str == "SO3") return RKComponent::SO3;
    throw std::invalid_argument("Unknown Redlich-Kwong component: " + std::string(comp_str));
}

double get_psat_h2so4_que(double T_K) noexcept {
    const double T = clamp_val(T_K, 250.0, 900.0);
    const double ln_p = 36.725 - (9544.7 / T) + 0.00022 * T - 1.8261 * std::log(T);
    return std::exp(ln_p);
}

double get_psat_so3_que(double T_K) noexcept {
    const double T = clamp_val(T_K, 250.0, 900.0);
    constexpr double Tc = 490.85;
    constexpr double T_match = 1.01 * Tc;

    auto ln_p_sub = [](double t) noexcept {
        const double t2 = t * t;
        const double t6 = t2 * t2 * t2;
        return 180.99 - (12060.0 / t) - 22.839 * std::log(t) + 7.235e-17 * t6;
    };

    if (T <= T_match) {
        return std::exp(ln_p_sub(T));
    }

    const double tm2 = T_match * T_match;
    const double tm5 = tm2 * tm2 * T_match;
    const double dlnp_dT = (12060.0 / tm2) - (22.839 / T_match) + 6.0 * 7.235e-17 * tm5;
    const double slope_inv_T = -tm2 * dlnp_dT;
    const double ln_p = ln_p_sub(T_match) + slope_inv_T * ((1.0 / T) - (1.0 / T_match));
    return std::exp(ln_p);
}

double calculate_h2so4_gas_dissociation_kp(double T_K) noexcept {
    const double T = clamp_val(T_K, 250.0, 1000.0);
    const double ln_kp_atm =
        -6.71464 * std::log(298.15 / T)
        - (8.10161e4 / (T * T))
        - (9643.04 / T)
        + 14.74965
        - 9.45779e-3 * T
        + 2.19062e-6 * (T * T);
    return std::exp(ln_kp_atm) * 101325.0;
}

double calculate_rk_pure_fugacity_coeff(RKComponent component, double T_K, double P_Pa) noexcept {
    const double T = std::max(T_K, 200.0);
    const double P = std::max(P_Pa, 1e-12);
    const RKCrit props = RK_CRIT_TABLE[static_cast<int>(component)];

    const double a = 0.42748023 * (R_GAS * R_GAS) * std::pow(props.Tc, 2.5) / props.Pc;
    const double b = 0.08664035 * R_GAS * props.Tc / props.Pc;
    const double A = a * P / ((R_GAS * R_GAS) * std::pow(T, 2.5));
    const double B = b * P / (R_GAS * T);

    const CubicRealRoots roots = solve_cubic_monic_real(-1.0, A - B - B * B, -A * B);
    double Z = (roots.count > 0) ? roots.roots[roots.count - 1] : 1.0;
    Z = std::max(Z, B + 1e-12);

    const double ln_phi = (Z - 1.0) - std::log(Z - B) - (A / std::max(B, 1e-30)) * std::log(1.0 + B / Z);
    return std::exp(clamp_val(ln_phi, -15.0, 15.0));
}

void calculate_rk_mixture_fugacity_coeffs_n(
    double T_K,
    double P_Pa,
    const double* y_vec,
    const RKComponent* comps,
    std::size_t n_c,
    double* phi_out
) noexcept {
    for (std::size_t i = 0; i < n_c; ++i) {
        phi_out[i] = 1.0;
    }
    if (n_c == 0 || n_c > 8) {
        return;
    }

    const double T = std::max(T_K, 200.0);
    const double P = std::max(P_Pa, 1e-12);

    double y_sum = 0.0;
    for (std::size_t i = 0; i < n_c; ++i) {
        y_sum += y_vec[i];
    }
    if (y_sum <= 0.0) {
        return;
    }

    std::array<double, 8> y{};
    std::array<double, 8> a_i{};
    std::array<double, 8> b_i{};
    for (std::size_t i = 0; i < n_c; ++i) {
        y[i] = y_vec[i] / y_sum;
        const RKCrit props = RK_CRIT_TABLE[static_cast<int>(comps[i])];
        a_i[i] = 0.42748023 * (R_GAS * R_GAS) * std::pow(props.Tc, 2.5) / props.Pc;
        b_i[i] = 0.08664035 * R_GAS * props.Tc / props.Pc;
    }

    double a_mix = 0.0;
    double b_mix = 0.0;
    std::array<std::array<double, 8>, 8> aij{};
    for (std::size_t i = 0; i < n_c; ++i) {
        b_mix += y[i] * b_i[i];
        for (std::size_t j = 0; j < n_c; ++j) {
            aij[i][j] = std::sqrt(a_i[i] * a_i[j]);
            a_mix += y[i] * y[j] * aij[i][j];
        }
    }
    if (a_mix <= 0.0 || b_mix <= 0.0) {
        return;
    }

    const double A = a_mix * P / ((R_GAS * R_GAS) * std::pow(T, 2.5));
    const double B = b_mix * P / (R_GAS * T);

    const CubicRealRoots roots = solve_cubic_monic_real(-1.0, A - B - B * B, -A * B);
    double Z = (roots.count > 0) ? roots.roots[roots.count - 1] : 1.0;
    Z = std::max(Z, B + 1e-12);

    const double log_term = std::log(1.0 + B / Z);
    const double log_ZB = std::log(Z - B);
    const double A_over_B = A / std::max(B, 1e-30);

    for (std::size_t i = 0; i < n_c; ++i) {
        double sum_y_aij = 0.0;
        for (std::size_t j = 0; j < n_c; ++j) {
            sum_y_aij += y[j] * aij[i][j];
        }
        const double bi_ratio = b_i[i] / b_mix;
        const double ln_phi_i =
            bi_ratio * (Z - 1.0)
            - log_ZB
            - A_over_B * ((2.0 * sum_y_aij / a_mix) - bi_ratio) * log_term;
        phi_out[i] = std::exp(clamp_val(ln_phi_i, -15.0, 15.0));
    }
}

std::array<double, 3> calculate_rk_mixture_fugacity_coeffs_3(
    double T_K,
    double P_Pa,
    const std::array<double, 3>& y_vec,
    const std::array<RKComponent, 3>& comps
) noexcept {
    std::array<double, 3> phi{1.0, 1.0, 1.0};
    calculate_rk_mixture_fugacity_coeffs_n(T_K, P_Pa, y_vec.data(), comps.data(), 3, phi.data());
    return phi;
}

} // namespace acid_vle
