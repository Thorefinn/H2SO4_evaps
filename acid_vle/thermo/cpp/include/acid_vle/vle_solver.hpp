#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>
#include "acid_vle/activity_model.hpp"
#include "acid_vle/constants_gen.hpp"
#include "acid_vle/properties.hpp"
#include "acid_vle/reaction.hpp"
#include "acid_vle/utils.hpp"

namespace acid_vle {

struct ThermoStateResult {
    double f_L_acid = 0.0;
    double f_L_H2O = 0.0;
    double f_L_H2SO4_molecular = 0.0;
    double f_L_SO3 = 0.0;
    double gamma_acid = 1.0;
    double gamma_H2O = 1.0;
    double x_free_acid = 0.0;
    double x_free_H2O = 1.0;
    double P_sat_acid = 0.0;
    double P_sat_H2O = 0.0;
    std::array<double, 2> phi_gas{1.0, 1.0};
    double density = 1000.0;
    std::size_t n_spec = 0;
    std::array<double, 8> x_speciation{};
    double wt_percent = 0.0;

    // Model-specific vapor association / dissociation metadata
    bool has_hf_assoc = false;
    HFVaporAssociationResult hf_assoc{};
    bool has_h2so4_dissoc = false;
    double phi_SO3 = 1.0;
    double Kp_dissociation_Pa = 0.0;
};

struct InitialConditionResult {
    FeedMoleFractionResult mole_frac{};
    double x_acid_guess = 0.0;
    double x_H2O_guess = 1.0;
    double y_acid_guess = 0.0;
    double y_H2O_guess = 1.0;
    double H2SO4_conc_liq = 0.0;
    double H2O_conc_liq = 0.0;
    double vap_liq_frac = 0.0;
    double k_acid = 1.0;
    double k_H2O = 1.0;
};

struct FlashResult {
    std::array<double, 2> x_equil{0.0, 1.0};
    std::array<double, 2> y_equil{0.0, 1.0};
    double density = 1000.0;
};

struct BubblePointResult {
    bool converged = false;
    double T_bub = 0.0;
    std::array<double, 2> y_equil{0.0, 1.0};
};

struct TxyDiagramData {
    std::vector<double> T;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> c_x;
    std::vector<double> c_y;
};

struct CaroVLEStateResult {
    double P_H2O_Pa = 0.0;
    double P_H2O2_Pa = 0.0;
    double P_H2SO4_Pa = 0.0;
    double P_SO3_Pa = 0.0;
    double P_total_vap_Pa = 0.0;
    double y_H2O_interface = 0.0;
    double y_H2O2_interface = 0.0;
    double y_acid_interface = 0.0;
    double a_H2O = 0.0;
    double a_H2O2 = 0.0;
    double a_H2SO4 = 0.0;
    double density = 1000.0;
    double zeta_caro = 0.0;
    CaroEquilibriumDetails details{};
};

ThermoStateResult evaluate_thermo_state(
    double x_acid,
    double x_water,
    double y_acid,
    double y_water,
    double T_system,
    double P_system,
    AcidModel model = AcidModel::H2SO4,
    bool interfacial = false
);

InitialConditionResult initial_condition(
    double mass_percentage_acid,
    double V_liq_guess,
    double P_system,
    double T_system,
    AcidModel model = AcidModel::H2SO4
);

FlashResult run_vlce_flash_calculation(
    double mass_percentage_acid,
    double T_system,
    double P_system,
    AcidModel model = AcidModel::H2SO4,
    int max_iter = 2000,
    double alpha_h = 0.25,
    double thickness = 0.00025,
    bool interfacial = false
);

BubblePointResult solve_bubble_point_temperature(
    const std::array<double, 2>& x_target,
    double P_system,
    AcidModel model = AcidModel::H2SO4,
    double xtol = 1e-3
);

TxyDiagramData generate_Txy_diagram(
    double P_system,
    int num_x_len,
    AcidModel model = AcidModel::H2SO4,
    bool verbose = false
);

CaroVLEStateResult evaluate_caro_vle_state(
    double n_H2SO4,
    double n_H2O2,
    double n_H2O,
    double n_H2SO5 = 0.0,
    double T_system = 298.15,
    double P_system = 101325.0,
    bool equilibrate_caro = true,
    bool include_full_details = true
);

std::pair<double, CaroVLEStateResult> solve_caro_bubble_point_temperature(
    double n_H2SO4,
    double n_H2O2,
    double n_H2O,
    double P_system = 101325.0,
    bool equilibrate_caro = true,
    double xtol = 1e-2
);

// ==============================================================================
// OpenMP-Parallelized Multi-Cell CFD & 1D Radial Wafer Batch Evaluators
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
    int num_threads = 0
);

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
    int num_threads = 0
);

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
    int num_threads = 0
);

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
    int num_threads = 0
);

} // namespace acid_vle
