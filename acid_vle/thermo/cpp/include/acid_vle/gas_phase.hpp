#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace acid_vle {

enum class RKComponent : int {
    H2SO4 = 0,
    H2O = 1,
    SO3 = 2
};

RKComponent parse_rk_component(std::string_view comp_str);

double get_psat_h2so4_que(double T_K) noexcept;
double get_psat_so3_que(double T_K) noexcept;
double calculate_h2so4_gas_dissociation_kp(double T_K) noexcept;

double calculate_rk_pure_fugacity_coeff(RKComponent component, double T_K, double P_Pa) noexcept;

std::array<double, 3> calculate_rk_mixture_fugacity_coeffs_3(
    double T_K,
    double P_Pa,
    const std::array<double, 3>& y_vec,
    const std::array<RKComponent, 3>& comps = {RKComponent::H2SO4, RKComponent::H2O, RKComponent::SO3}
) noexcept;

void calculate_rk_mixture_fugacity_coeffs_n(
    double T_K,
    double P_Pa,
    const double* y_vec,
    const RKComponent* comps,
    std::size_t n_c,
    double* phi_out
) noexcept;

} // namespace acid_vle
