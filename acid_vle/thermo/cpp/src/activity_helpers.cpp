#include "acid_vle/activity_helpers.hpp"

#include <algorithm>
#include <cmath>
#include "acid_vle/activity_parameters_gen.hpp"
#include "acid_vle/math_solvers.hpp"

namespace acid_vle {

namespace {

inline double pure_eps(const DielectricCoeffs& p, double T) noexcept {
    return p.A + p.B * ((1.0 / T) - (1.0 / p.C));
}

} // namespace

double calculate_fused_salt_I0x_H2SO4(const std::array<double, 8>& x) noexcept {
    double total_ionic_moles = 0.0;
    double weighted_charge_sum = 0.0;
    for (std::size_t i = 0; i < 8; ++i) {
        const SpeciesType t = TYPES_H2SO4[i];
        const double xi = x[i];
        if (t == SpeciesType::Cation || t == SpeciesType::Anion) {
            const double zi = static_cast<double>(std::abs(CHARGES_H2SO4[i]));
            weighted_charge_sum += zi * zi * xi;
            total_ionic_moles += xi;
        } else if (i == 0) { // H2O
            weighted_charge_sum += 1.0 * xi;
            total_ionic_moles += xi;
        } else if (i == 1) { // H2SO4
            weighted_charge_sum += 6.0 * xi;
            total_ionic_moles += xi;
        }
    }
    return total_ionic_moles > 0.0 ? (0.5 * weighted_charge_sum / total_ionic_moles) : 0.0;
}

double dielectric_mix_H2SO4(double T_system, const std::array<double, 8>& x) noexcept {
    const double eps_H2O = pure_eps(DIELECTRIC_H2SO4[0], T_system);
    const double eps_H2SO4 = pure_eps(DIELECTRIC_H2SO4[1], T_system);
    const double eps_SO3 = pure_eps(DIELECTRIC_H2SO4[2], T_system);
    const double eps_H2S2O7 = pure_eps(DIELECTRIC_H2SO4[3], T_system);

    const double m0 = x[0] * M_ARRAY_H2SO4[0];
    const double m1 = x[1] * M_ARRAY_H2SO4[1];
    const double m6 = x[6] * M_ARRAY_H2SO4[6];
    const double m7 = x[7] * M_ARRAY_H2SO4[7];

    const double num = m0 * eps_H2O + m1 * eps_H2SO4 + m6 * eps_SO3 + m7 * eps_H2S2O7;
    const double den = m0 + m1 + m6 + m7;
    if (den < 1e-20) return 78.54;
    return num / den;
}

double dielectric_mix_HF(double T_system, const std::array<double, 6>& x) noexcept {
    const double eps_H2O = pure_eps(DIELECTRIC_HF[0], T_system);
    const double eps_HF = pure_eps(DIELECTRIC_HF[1], T_system);

    const double m0 = x[0] * M_ARRAY_HF[0];
    const double m1 = x[1] * M_ARRAY_HF[1];
    const double den = m0 + m1;
    if (den < 1e-20) return eps_H2O;
    return (m0 * eps_H2O + m1 * eps_HF) / den;
}

double dielectric_mix_H2O2(double T_system, const std::array<double, 6>& x) noexcept {
    const double eps_H2O = pure_eps(DIELECTRIC_H2O2[0], T_system);
    const double eps_H2O2 = pure_eps(DIELECTRIC_H2O2[1], T_system);

    const double m_w = x[0] * M_ARRAY_H2O2[0];
    const double m_p = x[1] * M_ARRAY_H2O2[1];
    const double den = m_w + m_p;
    if (den < 1e-20) return eps_H2O;

    const double w_p = m_p / den;
    const double w_w = 1.0 - w_p;
    const double eps_id = w_w * eps_H2O + w_p * eps_H2O2;
    const double eps_excess = 6.2 * w_w * w_p * (298.15 / std::max(T_system, 250.0));
    return std::max(eps_id + eps_excess, 5.0);
}

double dielectric_mix_CARO(double T_system, const std::array<double, 12>& x) noexcept {
    constexpr std::array<std::size_t, 6> mol_idx = {0, 1, 2, 3, 8, 9};
    std::array<double, 6> masses{};
    double den = 0.0;
    for (std::size_t k = 0; k < 6; ++k) {
        const std::size_t idx = mol_idx[k];
        masses[k] = x[idx] * M_ARRAY_CARO[idx];
        den += masses[k];
    }
    if (den < 1e-25) {
        return pure_eps(DIELECTRIC_CARO[0], T_system);
    }

    double num = 0.0;
    for (std::size_t k = 0; k < 6; ++k) {
        num += masses[k] * pure_eps(DIELECTRIC_CARO[k], T_system);
    }
    const double eps_id = num / den;
    const double w_w = masses[0] / den;
    const double w_p = masses[2] / den;
    const double eps_excess = 6.2 * w_w * w_p * (298.15 / std::max(T_system, 250.0));
    return std::max(eps_id + eps_excess, 5.0);
}

double compute_Aj(double T_system, double v_mix, double eps_mix) noexcept {
    const double eps = eps_mix * EPS0_CONST;
    const double prefac = std::sqrt(2.0 * PI_VAL * NA_CONST / v_mix);
    const double electrostatic_term = (E_CHARGE * E_CHARGE) / (4.0 * PI_VAL * eps * KB_CONST * T_system);
    const double inside = std::pow(electrostatic_term, 1.5);
    return (1.0 / 3.0) * prefac * inside;
}

} // namespace acid_vle
