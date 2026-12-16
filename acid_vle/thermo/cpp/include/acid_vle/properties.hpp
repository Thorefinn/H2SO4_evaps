#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

struct ExcessVolumeResult {
    double x_H2O2;
    double V_m_cm3_mol;
    double V_id_cm3_mol;
    double V_E_cm3_mol;
    double contraction_pct;
};

struct SiliconWaferProperties {
    double rho_Si;
    double k_Si;
    double Cp_Si;
    double alpha_Si;
    double thickness_m;
    double emissivity_Si;
};

struct GasProperties {
    double rho_g;
    double mu_g;
    double nu_g;
    double k_g;
    double Cp_g;
    double Pr_g;
};

struct HFVaporAssociationResult {
    double Z_ch;
    double inv_Z;
    double phi_hf_ch;
    double phi_h2o_ch;
    double z_monomer;
    double z_dimer;
    double z_hexamer;
    double z_octamer;
    double z_h2o;
    std::array<double, 4> oligomer_distribution;
    double MW_eff_hf;
};

struct ZeleznikEnthalpyResult {
    double x_H2SO4;
    double wt_H2SO4;
    double H_E_J_mol;
    double H_H2SO4_E_J_mol;
    double H_H2O_E_J_mol;
    double Cp_J_mol_K;
    double Cp_J_kg_K;
    double Cp_E_J_mol_K;
};

struct CaroKineticsResult {
    double k_f_M_s;
    double k_b_M_s;
    double r_form_fwd_M_s;
    double r_form_rev_M_s;
    double r_caro_net_M_s;
    double r_hom_Caro_M_s;
    double r_hom_H2O2_M_s;
    double r_dec_H2O2_M_s;
    double r_cross_M_s;
    double r_BallEdwards_M_s;
    double r_O2_gen_M_s;
    double r_radical_init_M_s;
    double c_OH_rad_M;
    double c_SO4_rad_M;
    double c_HO2_rad_M;
    double c_1O2_M;
    double H0_hammett;
    double f_molecular_H2SO5;
};

double calculate_h2so4_density(double wt_percent, double temperature_kelvin) noexcept;
double calculate_hf_density(double wt_percent, double temperature_kelvin) noexcept;
double calculate_h2o2_density(double wt_percent, double temperature_kelvin) noexcept;
double calculate_caro_density(
    double wt_acid,
    double T_K = 298.15,
    double wt_peroxide = 0.0,
    double wt_caro = 0.0
) noexcept;

ExcessVolumeResult calculate_h2o2_excess_volume(double wt_percent, double temperature_kelvin) noexcept;

double get_surface_tension(
    double T_K,
    double wt_percent,
    AcidModel model = AcidModel::H2SO4,
    double wt_peroxide = 0.0
) noexcept;

SiliconWaferProperties get_silicon_wafer_properties(double T_K, double thickness_m = 775e-6) noexcept;

double get_wafer_contact_angle_deg(
    std::string_view surface_state = "hydrophilic",
    AcidModel model = AcidModel::H2SO4,
    double wt_percent = 50.0,
    double T_K = 298.15,
    double wt_peroxide = 0.0,
    std::optional<double> contact_angle_deg = std::nullopt
) noexcept;

double get_liquid_thermal_conductivity(
    double T_K, double wt_percent, AcidModel model = AcidModel::H2SO4
) noexcept;

double get_liquid_cp(
    double T_K, double wt_percent, AcidModel model = AcidModel::H2SO4
) noexcept;

double get_thermal_properties(
    double T_K, double wt_percent, AcidModel model = AcidModel::H2SO4
) noexcept;

double get_liquid_viscosity(
    double T_K, double wt_percent, AcidModel model = AcidModel::H2SO4
) noexcept;

double get_liquid_diffusivity(
    double T_K, double wt_percent, AcidModel model = AcidModel::H2SO4
) noexcept;

double get_liquid_ionic_conductivity(
    double T_K,
    double wt_percent,
    const double* x_speciation = nullptr,
    std::size_t n_spec = 0,
    std::optional<double> density_kg_m3 = std::nullopt,
    AcidModel model = AcidModel::H2SO4
) noexcept;

GasProperties get_gas_properties(double T_K, double P_Pa = 101325.0) noexcept;

std::pair<double, double> calculate_pure_pr_parameters(
    double T, double Tc, double Pc, double omega
) noexcept;

void calculate_partial_fugacity_coeffs_n(
    double T,
    double P,
    const double* y,
    const double* Tc_list,
    const double* Pc_list,
    const double* omega_list,
    const double* kij_flat,
    std::size_t N,
    double* phi_out
) noexcept;

double get_psat_hf(double T_system) noexcept;
double get_psat_h2o2(double T_system, std::string_view correlation = "scatchard") noexcept;

double calculate_h2o2_decomposition_rate(
    double T_system,
    double wt_percent = 50.0,
    std::string_view mode = "unstabilized_hydrothermal"
) noexcept;

HFVaporAssociationResult calculate_hf_vapor_association(
    double T_K, double P_Pa = 101325.0, double y_hf = 1.0
) noexcept;

ZeleznikEnthalpyResult calculate_h2so4_excess_enthalpy(
    double wt_or_x, double T_K = 298.15, bool input_is_wt = true
) noexcept;

double calculate_hammett_H0(double wt_h2so4, double T_K = 298.15) noexcept;

double calculate_o2_solubility_h2so4(
    double wt_h2so4, double T_K = 298.15, double P_O2_Pa = 101325.0
) noexcept;

CaroKineticsResult calculate_caro_kinetics_and_radicals(
    double T_K,
    double c_H2SO4_M,
    double c_H2O2_M,
    double c_Caro_M,
    double c_H2O_M,
    double wt_h2so4_eq,
    std::optional<double> K_eq_app = std::nullopt,
    double pH_eff = -1.0,
    double trace_metal_ppm = 0.0
) noexcept;

// Transport & enthalpy helpers ported from mass_transfer.py and heat_transfer.py
std::array<double, 3> D_ij(double T, double P, AcidModel model = AcidModel::H2SO4) noexcept;
std::array<double, 3> Dif_imix(
    const std::array<double, 3>& y,
    double T,
    double P_tot,
    AcidModel model = AcidModel::H2SO4
) noexcept;

double get_latent_heat_vaporization(std::string_view component, double T_K) noexcept;

} // namespace acid_vle
