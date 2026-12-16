#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

inline double eval_tau_T(const std::array<double, 3>& c, double T, double Tref = 298.15) noexcept {
    if (c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0) {
        return 0.0;
    }
    return c[0] + c[1] / T + c[2] * (((Tref - T) / T) + std::log(T / Tref));
}

inline double G_ij(double alpha_ij, double tauij) noexcept {
    return std::exp(-alpha_ij * tauij);
}

template <std::size_t N>
inline double ionic_strength_fixed(
    const std::array<double, N>& x,
    const std::array<int, N>& charges,
    const std::array<SpeciesType, N>& types
) noexcept {
    double Ix = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        if (types[i] == SpeciesType::Cation || types[i] == SpeciesType::Anion) {
            const double zi = static_cast<double>(charges[i]);
            Ix += x[i] * (zi * zi);
        }
    }
    Ix *= 0.5;
    return Ix > 1e-14 ? Ix : 1e-14;
}

double calculate_fused_salt_I0x_H2SO4(const std::array<double, 8>& x) noexcept;

double dielectric_mix_H2SO4(double T_system, const std::array<double, 8>& x) noexcept;
double dielectric_mix_HF(double T_system, const std::array<double, 6>& x) noexcept;
double dielectric_mix_H2O2(double T_system, const std::array<double, 6>& x) noexcept;
double dielectric_mix_CARO(double T_system, const std::array<double, 12>& x) noexcept;

double compute_Aj(double T_system, double v_mix, double eps_mix) noexcept;

} // namespace acid_vle
