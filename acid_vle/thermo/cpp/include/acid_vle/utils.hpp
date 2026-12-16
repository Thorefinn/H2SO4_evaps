#pragma once

#include <string_view>
#include <utility>
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

AcidModel parse_acid_model(std::string_view model_str);
CompIndex parse_comp_index(std::string_view comp_str);

struct FeedMoleFractionResult {
    double moles_acid;
    double moles_H2O;
    double mole_fraction_acid;
    double mole_fraction_H2O;
    double concentration_acid_M;
    double concentration_H2O_M;
    double volume_m3;
    double density_kg_m3;
};

double thickness_to_volof_liquid(double thickness, double diameter = 0.30) noexcept;

FeedMoleFractionResult h2so4_mole_fraction(
    double mass_percent,
    double T_system,
    double thickness = 0.00025,
    AcidModel model = AcidModel::H2SO4,
    double diameter = 0.30
) noexcept;

std::pair<double, double> water_mole_fraction(
    double T_K,
    double RH = 0.01,
    double P_total = 101325.0
) noexcept;

double reynolds_number_radial(
    double density,
    double rpm,
    double diameter,
    double viscosity
) noexcept;

double scmidt_number(
    double viscosity,
    double density,
    double diffusivity
) noexcept;

} // namespace acid_vle
