#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include "acid_vle/activity_helpers.hpp"
#include "acid_vle/constants_gen.hpp"

namespace acid_vle {

template <std::size_t N>
std::array<double, N> calculate_eNRTL_fixed(
    const std::array<double, N>& n_array,
    double T,
    const std::array<SpeciesType, N>& types_list,
    const std::array<int, N>& charges_list,
    const std::array<std::array<std::array<double, 3>, N>, N>& tau_table,
    const std::array<std::array<double, N>, N>& alpha_table,
    bool symmetric_ion_ref = false
) noexcept {
    std::array<double, N> ln_gamma_lc{};

    double n_total = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        n_total += n_array[i];
    }
    if (n_total < 1e-50) {
        return ln_gamma_lc;
    }

    std::array<double, N> x{};
    std::array<double, N> Xraw{};
    double Xsum = 0.0;
    for (std::size_t k = 0; k < N; ++k) {
        x[k] = n_array[k] / n_total;
        const bool is_ion = (types_list[k] == SpeciesType::Cation || types_list[k] == SpeciesType::Anion);
        const double Ck = is_ion ? static_cast<double>(std::abs(charges_list[k])) : 1.0;
        Xraw[k] = Ck * x[k];
        Xsum += Xraw[k];
    }

    std::array<double, N> X{};
    const double Xdenom = (Xsum > 0.0) ? Xsum : 1.0;
    for (std::size_t k = 0; k < N; ++k) {
        X[k] = Xraw[k] / Xdenom;
    }

    std::array<std::array<double, N>, N> tau_mat{};
    std::array<std::array<double, N>, N> G{};
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (i == j) {
                tau_mat[i][j] = 0.0;
                G[i][j] = 1.0;
            } else {
                const double tval = eval_tau_T(tau_table[i][j], T);
                tau_mat[i][j] = tval;
                G[i][j] = std::exp(-alpha_table[i][j] * tval);
            }
        }
    }

    std::array<double, N> S_m{};
    std::array<double, N> ratio_m{};
    std::array<double, N> S_c{};
    std::array<double, N> ratio_c{};
    std::array<double, N> S_a{};
    std::array<double, N> ratio_a{};

    double s_ion = 0.0;
    std::size_t n_cat = 0;
    std::size_t n_ani = 0;

    for (std::size_t j = 0; j < N; ++j) {
        if (types_list[j] == SpeciesType::Molecule) {
            double sm = 0.0, nm = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                const double w = X[k] * G[k][j];
                sm += w;
                nm += w * tau_mat[k][j];
            }
            S_m[j] = sm;
            ratio_m[j] = (sm > 0.0) ? (nm / sm) : 0.0;
        } else if (types_list[j] == SpeciesType::Cation) {
            ++n_cat;
            s_ion += x[j];
            double sc = 0.0, nc = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                if (types_list[k] != SpeciesType::Cation) {
                    const double w = X[k] * G[k][j];
                    sc += w;
                    nc += w * tau_mat[k][j];
                }
            }
            S_c[j] = sc;
            ratio_c[j] = (sc > 0.0) ? (nc / sc) : 0.0;
        } else {
            ++n_ani;
            s_ion += x[j];
            double sa = 0.0, na = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                if (types_list[k] != SpeciesType::Anion) {
                    const double w = X[k] * G[k][j];
                    sa += w;
                    na += w * tau_mat[k][j];
                }
            }
            S_a[j] = sa;
            ratio_a[j] = (sa > 0.0) ? (na / sa) : 0.0;
        }
    }

    const bool use_sym_ref = symmetric_ion_ref && (s_ion > 1e-25) && (n_cat > 0) && (n_ani > 0);
    std::array<double, N> S_c0{};
    std::array<double, N> ratio_c0{};
    std::array<double, N> S_a0{};
    std::array<double, N> ratio_a0{};

    if (use_sym_ref) {
        for (std::size_t c = 0; c < N; ++c) {
            if (types_list[c] == SpeciesType::Cation) {
                double sc = 0.0, nc = 0.0;
                for (std::size_t a = 0; a < N; ++a) {
                    if (types_list[a] == SpeciesType::Anion) {
                        const double w = X[a] * G[a][c];
                        sc += w;
                        nc += w * tau_mat[a][c];
                    }
                }
                S_c0[c] = sc;
                ratio_c0[c] = (sc > 0.0) ? (nc / sc) : 0.0;
            }
        }
        for (std::size_t a = 0; a < N; ++a) {
            if (types_list[a] == SpeciesType::Anion) {
                double sa = 0.0, na = 0.0;
                for (std::size_t c = 0; c < N; ++c) {
                    if (types_list[c] == SpeciesType::Cation) {
                        const double w = X[c] * G[c][a];
                        sa += w;
                        na += w * tau_mat[c][a];
                    }
                }
                S_a0[a] = sa;
                ratio_a0[a] = (sa > 0.0) ? (na / sa) : 0.0;
            }
        }
    }

    for (std::size_t i = 0; i < N; ++i) {
        if (types_list[i] == SpeciesType::Molecule) {
            double term1 = ratio_m[i];
            double sum_rest = 0.0;
            for (std::size_t j = 0; j < N; ++j) {
                if (types_list[j] == SpeciesType::Molecule && S_m[j] > 0.0) {
                    sum_rest += (X[j] * G[i][j] / S_m[j]) * (tau_mat[i][j] - ratio_m[j]);
                } else if (types_list[j] == SpeciesType::Cation && S_c[j] > 0.0) {
                    sum_rest += (X[j] * G[i][j] / S_c[j]) * (tau_mat[i][j] - ratio_c[j]);
                } else if (types_list[j] == SpeciesType::Anion && S_a[j] > 0.0) {
                    sum_rest += (X[j] * G[i][j] / S_a[j]) * (tau_mat[i][j] - ratio_a[j]);
                }
            }
            ln_gamma_lc[i] = term1 + sum_rest;
        } else if (types_list[i] == SpeciesType::Cation) {
            const double zc = static_cast<double>(std::abs(charges_list[i]));
            if (zc <= 0.0) {
                ln_gamma_lc[i] = 0.0;
                continue;
            }
            double term1 = 0.0;
            double term2 = ratio_c[i];
            double term3 = 0.0;
            for (std::size_t j = 0; j < N; ++j) {
                if (types_list[j] == SpeciesType::Molecule && S_m[j] > 0.0) {
                    term1 += (X[j] * G[i][j] / S_m[j]) * (tau_mat[i][j] - ratio_m[j]);
                } else if (types_list[j] == SpeciesType::Anion && S_a[j] > 0.0) {
                    term3 += (X[j] * G[i][j] / S_a[j]) * (tau_mat[i][j] - ratio_a[j]);
                }
            }
            if (use_sym_ref) {
                term2 -= ratio_c0[i];
                for (std::size_t a = 0; a < N; ++a) {
                    if (types_list[a] == SpeciesType::Anion && S_a0[a] > 0.0) {
                        term3 -= (X[a] * G[i][a] / S_a0[a]) * (tau_mat[i][a] - ratio_a0[a]);
                    }
                }
            }
            ln_gamma_lc[i] = (term1 + term2 + term3) * zc;
        } else {
            const double za = static_cast<double>(std::abs(charges_list[i]));
            if (za <= 0.0) {
                ln_gamma_lc[i] = 0.0;
                continue;
            }
            double term1 = 0.0;
            double term2 = ratio_a[i];
            double term3 = 0.0;
            for (std::size_t j = 0; j < N; ++j) {
                if (types_list[j] == SpeciesType::Molecule && S_m[j] > 0.0) {
                    term1 += (X[j] * G[i][j] / S_m[j]) * (tau_mat[i][j] - ratio_m[j]);
                } else if (types_list[j] == SpeciesType::Cation && S_c[j] > 0.0) {
                    term3 += (X[j] * G[i][j] / S_c[j]) * (tau_mat[i][j] - ratio_c[j]);
                }
            }
            if (use_sym_ref) {
                term2 -= ratio_a0[i];
                for (std::size_t c = 0; c < N; ++c) {
                    if (types_list[c] == SpeciesType::Cation && S_c0[c] > 0.0) {
                        term3 -= (X[c] * G[i][c] / S_c0[c]) * (tau_mat[i][c] - ratio_c0[c]);
                    }
                }
            }
            ln_gamma_lc[i] = (term1 + term2 + term3) * za;
        }
    }

    return ln_gamma_lc;
}

std::array<double, 6> calculate_eNRTL_HF_with_weighted_proton(
    const std::array<double, 6>& n_array,
    double T,
    bool symmetric_ion_ref = false
) noexcept;

} // namespace acid_vle
