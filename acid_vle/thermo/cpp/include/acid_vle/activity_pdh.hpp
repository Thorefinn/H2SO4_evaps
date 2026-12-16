#pragma once

namespace acid_vle {

double ln_gamma_PDH_molecular(
    double Aj, double Ix, double F = 14.9, double T_system = 298.15
) noexcept;

double ln_gamma_PDH_ionic(
    double Aj,
    double zi,
    double Ix,
    double F = 14.9,
    double I0x = 0.0,
    double T_system = 298.15,
    bool symmetric = false,
    double sum_x_ion = 0.0
) noexcept;

} // namespace acid_vle
