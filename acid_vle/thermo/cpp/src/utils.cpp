#include "acid_vle/utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include "acid_vle/math_solvers.hpp"
#include "acid_vle/properties.hpp"

namespace acid_vle {

namespace {

std::string to_upper_trimmed(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    std::string s(sv.substr(b, e - b));
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

} // namespace

AcidModel parse_acid_model(std::string_view model_str) {
    const std::string s = to_upper_trimmed(model_str);
    if (s == "H2SO4") return AcidModel::H2SO4;
    if (s == "HF") return AcidModel::HF;
    if (s == "H2O2") return AcidModel::H2O2;
    if (s == "CARO" || s == "H2SO5" || s == "SPM") return AcidModel::CARO;
    throw std::invalid_argument("Unknown acid model: " + std::string(model_str));
}

CompIndex parse_comp_index(std::string_view comp_str) {
    const std::string s = to_upper_trimmed(comp_str);
    if (s == "H2SO4") return CompIndex::H2SO4;
    if (s == "H2O") return CompIndex::H2O;
    if (s == "HF") return CompIndex::HF;
    if (s == "H2O2") return CompIndex::H2O2;
    if (s == "H2SO5") return CompIndex::H2SO5;
    if (s == "CARO") return CompIndex::CARO;
    if (s == "O2") return CompIndex::O2;
    if (s == "AIR") return CompIndex::Air;
    return CompIndex::H2SO4;
}

double thickness_to_volof_liquid(double thickness, double diameter) noexcept {
    const double area_wafer = 0.25 * PI_VAL * (diameter * diameter);
    return thickness * area_wafer;
}

FeedMoleFractionResult h2so4_mole_fraction(
    double mass_percent,
    double T_system,
    double thickness,
    AcidModel model,
    double diameter
) noexcept {
    double M_acid = MOL_WEIGHT_H2SO4;
    double density_sol = 0.0;

    if (model == AcidModel::HF) {
        M_acid = MOL_WEIGHT_HF;
        density_sol = calculate_hf_density(mass_percent, T_system);
    } else if (model == AcidModel::H2O2) {
        M_acid = MOL_WEIGHT_H2O2;
        density_sol = calculate_h2o2_density(mass_percent, T_system);
    } else {
        M_acid = MOL_WEIGHT_H2SO4;
        density_sol = calculate_h2so4_density(mass_percent, T_system);
    }

    const double M_H2O = MOL_WEIGHT_H2O;
    const double w_acid = clamp_val(mass_percent / 100.0, 0.0, 1.0);
    const double w_h2o = 1.0 - w_acid;

    const double volume_m3 = thickness_to_volof_liquid(thickness, diameter);
    const double mass_sol = density_sol * volume_m3;

    const double mass_acid = mass_sol * w_acid;
    const double mass_h2o = mass_sol * w_h2o;

    const double n_h2o = mass_h2o / M_H2O;
    const double n_acid = mass_acid / M_acid;

    const double total_moles = n_acid + n_h2o;
    const double x_acid = total_moles > 0.0 ? (n_acid / total_moles) : 0.0;
    const double x_h2o = 1.0 - x_acid;

    const double c_acid = volume_m3 > 0.0 ? (n_acid / volume_m3) : 0.0;
    const double c_h2o = volume_m3 > 0.0 ? (n_h2o / volume_m3) : 0.0;

    return FeedMoleFractionResult{
        n_acid, n_h2o, x_acid, x_h2o, c_acid, c_h2o, volume_m3, density_sol
    };
}

std::pair<double, double> water_mole_fraction(
    double T_K,
    double RH,
    double P_total
) noexcept {
    const double temp_C = (T_K >= 200.0) ? (T_K - 273.15) : T_K;
    constexpr double A = 8.14019;
    constexpr double B = 1810.94;
    constexpr double C = 244.485;

    const double P_sat_mmHg = std::pow(10.0, A - B / (C + temp_C));
    const double P_sat = P_sat_mmHg * 133.322368;

    const double P_H2O = clamp_val(RH, 0.0, 1.0) * P_sat;
    const double y_H2O = std::min(P_H2O / std::max(P_total, 1e-6), 0.999);
    const double y_air = 1.0 - y_H2O;
    return {y_H2O, y_air};
}

double reynolds_number_radial(
    double density,
    double rpm,
    double diameter,
    double viscosity
) noexcept {
    const double velocity_radian = rpm * 2.0 * PI_VAL / 60.0;
    const double velocity = velocity_radian * diameter / 2.0;
    return density * velocity * diameter / viscosity;
}

double scmidt_number(
    double viscosity,
    double density,
    double diffusivity
) noexcept {
    return viscosity / (density * diffusivity);
}

} // namespace acid_vle
