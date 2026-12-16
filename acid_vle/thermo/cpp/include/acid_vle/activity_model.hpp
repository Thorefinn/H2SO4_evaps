#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

struct CaroTernarySolvationResult {
    double g0;
    double mu_S;
    double mu_W;
    double mu_P;
};

struct ActivityResult {
    std::size_t n_species = 0;
    std::array<double, 12> ln_gamma{};
    std::array<double, 12> ln_gamma_lc{};
    std::array<double, 12> ln_gamma_pdh{};
    std::array<double, 12> ln_gamma_born{};
    double Ix = 0.0;
    double Aj = 0.0;
    double density = 0.0;

    // HF extra diagnostics
    std::array<double, 6> gamma_molal{};
    double gamma_pm_stoich = 0.0;
    double gamma_pm_mean = 0.0;
    double phi_osmotic = 0.0;
    double pH = 0.0;

    // H2O2 extra diagnostics
    double gE_cal_mol = 0.0;
    double hE_cal_mol = 0.0;
    double tsE_cal_mol = 0.0;
    double gE_J_mol = 0.0;
    double hE_J_mol = 0.0;
    double tsE_J_mol = 0.0;
    double vE_cm3_mol = 0.0;
    double contraction_pct = 0.0;
    double gamma_H2O2_inf = 0.0;
    double K_Henry_M_atm = 0.0;
    double pH_true = 0.0;
    double pH_apparent = 0.0;
    double eps_mix = 0.0;

    // CARO extra diagnostics
    double c_tot_M = 0.0;
    double gamma_H2O2_inf_w = 0.0;
    double gamma_H2O2_ermakov = 0.0;
    double gamma_H2O_ermakov = 0.0;
    double gamma_ratio_HSO5_HSO4 = 0.0;
    double gamma_ratio_H3O2_H3O = 0.0;
    double K_Henry_phys_M_atm = 0.0;
    double K_Henry_eff_M_atm = 0.0;
    double H0_hammett = 0.0;
    double H_E_J_mol = 0.0;
    double H_H2SO4_E_J_mol = 0.0;
    double H_H2O_E_J_mol = 0.0;
    double Cp_J_kg_K = 0.0;
};

void eval_h2so4_invariant_basis(
    double xa,
    std::array<double, 11>& b_S,
    std::array<double, 11>& b_W
) noexcept;

CaroTernarySolvationResult eval_caro_ternary_solvation(
    double NS,
    double NW,
    double NP,
    double T_system,
    std::string_view rk_mode = "scatchard_manatt"
) noexcept;

// Fast core ln_gamma evaluators (zero extra diagnostic overhead when only ln_gamma & density are needed)
void evaluate_ln_gamma_H2SO4_fast(
    const std::array<double, 8>& x_in,
    double T_system,
    double wt,
    std::array<double, 8>& ln_gamma_out,
    double& density_out,
    double born_scale = 0.0,
    double mid_range_A = 1.0
) noexcept;

void evaluate_ln_gamma_CARO_fast(
    const std::array<double, 12>& x_in,
    double T_system,
    std::array<double, 12>& ln_gamma_out,
    double& density_out,
    double born_scale = 0.0,
    double mid_range_A = 1.0,
    std::string_view rk_mode = "scatchard_manatt"
) noexcept;

// Full diagnostic evaluator matching Python eNRTL_activity_coefficients()
ActivityResult eNRTL_activity_coefficients(
    const double* x_in,
    std::size_t n_in,
    double T_system,
    double P_system,
    double wt,
    double born_scale = 0.0,
    double mid_range_A = 1.0,
    AcidModel model = AcidModel::H2SO4,
    std::string_view h2o2_rk_mode = "scatchard_manatt"
);

} // namespace acid_vle
