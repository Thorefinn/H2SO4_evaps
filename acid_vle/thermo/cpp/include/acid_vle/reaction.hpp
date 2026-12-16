#pragma once

#include <array>
#include <optional>
#include "acid_vle/activity_model.hpp"
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

struct CaroRxnEquiResult {
    std::array<double, 8> K_array{};
    double K1_ermakov = 0.0;
    double K2_ermakov = 0.0;
    double gamma_H2O2_inf_sym = 0.0;
    double Ka2_molal = 0.0;
    double dH_caro_rxn_J_mol = -5720.0;
};

struct CaroEquilibriumDetails {
    std::array<double, 12> x_speciation{};
    std::array<double, 12> molarity{};
    ActivityResult activity{};
    double zeta_caro = 0.0;
    double SO5_dianion_M = 0.0;
    CaroRxnEquiResult K_info{};
    double n_equil_per_input_mol = 1.0;
};

std::array<double, 5> rxn_equi(
    const std::array<double, 5>& A,
    const std::array<double, 5>& B,
    double T,
    double suppression_factor = 1.0
) noexcept;

std::array<double, 5> rxn_equi_default(double T, double suppression_factor = 1.0) noexcept;

std::array<double, 3> calculate_hf_rxn_equi(double T) noexcept;
std::array<double, 4> calculate_h2o2_rxn_equi(double T) noexcept;
CaroRxnEquiResult calculate_caro_rxn_equi(double T) noexcept;

std::array<double, 6> eval_elmaazouzi_molal_gammas(
    const std::array<double, 5>& m_vec, double T
) noexcept;

std::array<double, 8> calculate_sulfuric_equilibrium(
    const std::array<double, 5>& K_vals,
    double n_H2SO4_init,
    double n_H2O_init,
    const double* gamma_array = nullptr,
    std::optional<double> T_system = std::nullopt,
    bool use_activity = true
) noexcept;

std::array<double, 6> calculate_hf_equilibrium(
    const std::array<double, 3>& K_vals,
    double m_HF_init,
    double m_H2O_init,
    const double* gamma_array = nullptr,
    std::optional<double> T_system = std::nullopt,
    bool coupled_activity = true
);

struct H2O2EquilibriumResult {
    std::array<double, 6> spec_moles{};
    std::array<double, 6> molarity{};
};

H2O2EquilibriumResult calculate_h2o2_equilibrium(
    const std::array<double, 4>& K_vals,
    double n_H2O2_init,
    double n_H2O_init,
    double T_system = 298.15,
    bool compute_molarity = false
) noexcept;

CaroEquilibriumDetails calculate_caro_equilibrium(
    double n_H2SO4_init,
    double n_H2O2_init,
    double n_H2O_init,
    double n_H2SO5_init = 0.0,
    double T_system = 298.15,
    bool equilibrate_caro = true,
    bool use_activity = true,
    bool compute_details = false
) noexcept;

} // namespace acid_vle
