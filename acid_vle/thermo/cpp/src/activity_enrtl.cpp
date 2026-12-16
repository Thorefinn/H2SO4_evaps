#include "acid_vle/activity_enrtl.hpp"

#include <algorithm>
#include "acid_vle/activity_parameters_gen.hpp"

namespace acid_vle {

std::array<double, 6> calculate_eNRTL_HF_with_weighted_proton(
    const std::array<double, 6>& n_array,
    double T,
    bool symmetric_ion_ref
) noexcept {
    double n_sum = 0.0;
    for (double v : n_array) n_sum += v;
    std::array<double, 6> x{};
    if (n_sum > 0.0) {
        for (int i = 0; i < 6; ++i) x[i] = n_array[i] / n_sum;
    }

    const double xa_sum = std::max(x[3] + x[4] + x[5], 1e-30);
    const double ya1 = x[3] / xa_sum;
    const double ya2 = (x[4] + x[5]) / xa_sum;

    auto tau_loc = TAU_HF;
    for (int k = 0; k < 3; ++k) {
        tau_loc[0][2][k] = ya1 * TAU_HF[0][3][k] + ya2 * TAU_HF[0][4][k];
        tau_loc[2][0][k] = ya1 * TAU_HF[3][0][k] + ya2 * TAU_HF[4][0][k];
    }

    return calculate_eNRTL_fixed<6>(n_array, T, TYPES_HF, CHARGES_HF, tau_loc, ALPHA_HF, symmetric_ion_ref);
}

} // namespace acid_vle
