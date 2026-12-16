#include "acid_vle/activity_pdh.hpp"

#include <algorithm>
#include <cmath>

namespace acid_vle {

double ln_gamma_PDH_molecular(
    double Aj, double Ix, double F, double /*T_system*/
) noexcept {
    if (Ix <= 1e-14) {
        return 0.0;
    }
    const double sqrt_Ix = std::sqrt(Ix);
    const double rho = (F > 2.0) ? F : 14.9;
    const double numerator = 2.0 * Aj * (Ix * sqrt_Ix);
    const double denominator = 1.0 + rho * sqrt_Ix;
    return numerator / denominator;
}

double ln_gamma_PDH_ionic(
    double Aj,
    double zi,
    double Ix,
    double F,
    double I0x,
    double /*T_system*/,
    bool symmetric,
    double sum_x_ion
) noexcept {
    const double rho = (F > 2.0) ? F : 14.9;
    const double zi2 = zi * zi;

    if (!symmetric) {
        if (Ix <= 1e-14) {
            return 0.0;
        }
        const double sqrt_Ix = std::sqrt(Ix);
        const double term_log = (2.0 * zi2 / rho) * std::log(1.0 + rho * sqrt_Ix);
        const double term_rat = (zi2 * sqrt_Ix - 2.0 * (Ix * sqrt_Ix)) / (1.0 + rho * sqrt_Ix);
        return -Aj * (term_log + term_rat);
    }

    const double Ix_eff = std::max(Ix, 0.0);
    const double sqrt_Ix = std::sqrt(Ix_eff);
    const double Ix0_eff = std::max(I0x, 0.5);
    const double sqrt_Ix0 = std::sqrt(Ix0_eff);

    const double term_log = (2.0 * zi2 / rho) * std::log((1.0 + rho * sqrt_Ix) / (1.0 + rho * sqrt_Ix0));
    const double term_rat = (zi2 * sqrt_Ix - 2.0 * (Ix_eff * sqrt_Ix)) / (1.0 + rho * sqrt_Ix);

    double dIx0_term = 0.0;
    if (sum_x_ion > 1e-20 && Ix_eff > 0.0) {
        dIx0_term =
            ((2.0 * Ix_eff / sqrt_Ix0) / (1.0 + rho * sqrt_Ix0))
            * ((0.5 * zi2 - Ix0_eff) / sum_x_ion);
    }

    return -Aj * (term_log + term_rat - dIx0_term);
}

} // namespace acid_vle
