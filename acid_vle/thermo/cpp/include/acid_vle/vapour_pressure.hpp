#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace acid_vle {

struct PRPureSolveResult {
    double Vm;
    double Z;
    double lnphi;
};

double antopine_pressure(
    double C1, double C2, double C3, double C4, double C5, double C6, double C7, double T
) noexcept;

double antoine_pressure_H2O(double temp) noexcept;
double get_psat_water(double T) noexcept;
double get_psat_h2so4_extended(double T) noexcept;
double get_psat_h20_yaws(double T) noexcept;

PRPureSolveResult peng_robinson_solve_vm_lnphi(
    double T, double P, double amix, double bmix, std::string_view phase = "liquid"
);

double wilsons_equation_k(double p_c, double t_c, double omega, double P, double T) noexcept;

double rachford_rice_psi_2comp(const std::array<double, 2>& z, const std::array<double, 2>& K);
double rachford_rice_psi(const double* z, const double* K, std::size_t n);

} // namespace acid_vle
