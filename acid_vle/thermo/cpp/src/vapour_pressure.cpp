#include "acid_vle/vapour_pressure.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "acid_vle/constants_gen.hpp"
#include "acid_vle/math_solvers.hpp"

namespace acid_vle {

double antopine_pressure(
    double C1, double C2, double C3, double C4, double C5, double C6, double C7, double T
) noexcept {
    const double ln_p_i = C1 + C2 / (T + C3) + C4 * T + C5 * std::log(T) + C6 * std::pow(T, C7);
    return std::exp(ln_p_i);
}

double antoine_pressure_H2O(double temp) noexcept {
    const double temp_C = temp - 273.15;
    const double log10_P_mmHg = 8.14019 - (1810.94 / (temp_C + 244.485));
    return std::pow(10.0, log10_P_mmHg) * 133.322;
}

double get_psat_water(double T) noexcept {
    const double Tc = std::max(273.16, std::min(T, 647.0));
    constexpr double A = 73.649;
    constexpr double B = -7258.2;
    constexpr double C = -7.3037;
    constexpr double D = 4.1653e-6;
    const double ln_P = A + B / Tc + C * std::log(Tc) + D * (Tc * Tc);
    return std::exp(ln_P);
}

double get_psat_h2so4_extended(double T) noexcept {
    const double Tc = clamp_val(T, 260.0, 900.0);
    const double ln_p = 36.725 - (9544.7 / Tc) + 0.00022 * Tc - 1.8261 * std::log(Tc);
    return std::exp(ln_p);
}

double get_psat_h20_yaws(double T) noexcept {
    const double Tc = clamp_val(T, 273.15, 647.0);
    constexpr double A = 29.8605;
    constexpr double B = -3152.2;
    constexpr double C = -7.3037;
    constexpr double D = 2.4247e-9;
    constexpr double E = 1.809e-6;
    const double log_p = A + (B / Tc) + (C * std::log10(Tc)) + (D * Tc) + (E * Tc * Tc);
    return std::pow(10.0, log_p) * 133.322368;
}

PRPureSolveResult peng_robinson_solve_vm_lnphi(
    double T, double P, double amix, double bmix, std::string_view phase
) {
    const double A = amix * P / (R_GAS * R_GAS * T * T);
    const double B = bmix * P / (R_GAS * T);

    const double c2 = -(1.0 - B);
    const double c1 = A - 3.0 * B * B - 2.0 * B;
    const double c0 = -(A * B - B * B - B * B * B);

    const CubicRealRoots roots = solve_cubic_monic_real(c2, c1, c0);
    double Z = 1.0;
    if (roots.count == 1) {
        Z = roots.roots[0];
    } else if (phase == "vapor") {
        Z = roots.roots[roots.count - 1];
    } else if (phase == "liquid") {
        Z = roots.roots[0];
    } else {
        throw std::invalid_argument("phase must be 'vapor' or 'liquid'");
    }

    const double Vm = Z * R_GAS * T / P;
    const double sqrt2 = std::sqrt(2.0);
    const double lnphi = (Z - 1.0) - std::log(Z - B) - (A / (2.0 * sqrt2 * B)) * std::log(
        (Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B)
    );
    return PRPureSolveResult{Vm, Z, lnphi};
}

double wilsons_equation_k(double p_c, double t_c, double omega, double P, double T) noexcept {
    return (p_c / P) * std::exp(5.37 * (1.0 + omega) * (1.0 - (t_c / T)));
}

double rachford_rice_psi(const double* z, const double* K, std::size_t n) {
    double z_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        z_sum += z[i];
    }
    if (std::abs(z_sum - 1.0) > (1e-8 + 1e-5)) {
        throw std::invalid_argument("The sum of the overall mole fractions (z) must equal 1.");
    }

    auto func = [&](double psi) noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double km1 = K[i] - 1.0;
            s += (z[i] * km1) / (1.0 + psi * km1);
        }
        return s;
    };

    if (func(0.0) < 0.0) {
        return 0.0;
    }
    if (func(1.0) > 0.0) {
        return 1.0;
    }

    double psi_sol = 0.0;
    if (!brentq_solve(func, 1e-9, 1.0 - 1e-9, psi_sol)) {
        throw std::runtime_error("Rachford-Rice brentq failed to bracket root.");
    }
    return psi_sol;
}

double rachford_rice_psi_2comp(const std::array<double, 2>& z, const std::array<double, 2>& K) {
    return rachford_rice_psi(z.data(), K.data(), 2);
}

} // namespace acid_vle
