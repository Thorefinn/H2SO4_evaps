#include "acid_vle/activity_model.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include "acid_vle/activity_enrtl.hpp"
#include "acid_vle/activity_helpers.hpp"
#include "acid_vle/activity_parameters_gen.hpp"
#include "acid_vle/activity_pdh.hpp"
#include "acid_vle/math_solvers.hpp"
#include "acid_vle/properties.hpp"

namespace acid_vle {

namespace {

constexpr std::array<double, 4> VM_SOLV_H2SO4 = {18.068e-6, 53.6e-6, 42.1e-6, 93.8e-6};
constexpr std::array<double, 6> VM_SOLV_CARO = {18.068e-6, 53.6e-6, 23.58e-6, 65.56e-6, 42.1e-6, 93.8e-6};

constexpr std::array<double, 8> NU_S_H2SO4 = {0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0};
constexpr std::array<double, 8> NU_W_H2SO4 = {1.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, -1.0};

constexpr std::array<double, 12> NU_S_CARO = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0};
constexpr std::array<double, 12> NU_W_CARO = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, -1.0, 1.0, 0.0};
constexpr std::array<double, 12> NU_P_CARO = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

inline double real_part(double v) noexcept { return v; }
inline double real_part(const std::complex<double>& v) noexcept { return v.real(); }

template <typename Scalar>
inline std::array<Scalar, 11> eval_h2so4_invariant_basis_scalar_tmpl(Scalar xa) noexcept {
    const Scalar wv = Scalar(1.0) - xa;
    const Scalar uv = Scalar(2.0) * xa - Scalar(1.0);
    using std::exp;
    using std::pow;
    const Scalar d0 = pow(xa, 1.65) * wv * exp(Scalar(-35.0) * xa);
    const Scalar d1 = (xa * xa) * wv * exp(Scalar(-12.0) * xa);

    std::array<Scalar, 9> cheb{};
    cheb[0] = Scalar(1.0);
    cheb[1] = uv;
    for (int k = 2; k < 9; ++k) {
        cheb[k] = Scalar(2.0) * uv * cheb[k - 1] - cheb[k - 2];
    }

    std::array<Scalar, 11> out{};
    out[0] = d0;
    out[1] = d1;
    const Scalar xw = xa * wv;
    for (int k = 0; k < 9; ++k) {
        out[k + 2] = xw * cheb[k];
    }
    return out;
}

inline std::array<double, 11> compute_h2so4_Ak(double T_system) noexcept {
    const double dT1 = (1.0 / T_system - 1.0 / 298.15) * 1000.0;
    const double dT2 = ((298.15 - T_system) / T_system) + std::log(T_system / 298.15);
    std::array<double, 11> Ak{};
    for (int k = 0; k < 11; ++k) {
        Ak[k] = H2SO4_INVARIANT_RK_COEFFS[3 * k]
            + H2SO4_INVARIANT_RK_COEFFS[3 * k + 1] * dT1
            + H2SO4_INVARIANT_RK_COEFFS[3 * k + 2] * dT2;
    }
    return Ak;
}

template <typename Scalar>
inline Scalar eval_caro_G_total_tmpl(
    Scalar ns,
    Scalar nw,
    Scalar np_val,
    const std::array<double, 11>& Ak,
    double B0_rk,
    double B1_rk,
    double B2_rk,
    double B3_rk,
    double t_wp,
    double t_pw,
    double G_wp,
    double G_pw
) noexcept {
    const Scalar nw_eff = (real_part(nw) > 1e-24) ? nw : Scalar(1e-24);
    const Scalar ns_eff = (real_part(ns) > 0.0) ? ns : Scalar(0.0);
    const Scalar np_eff = (real_part(np_val) > 0.0) ? np_val : Scalar(0.0);

    const Scalar nsw = ns_eff + nw_eff;
    const Scalar n_tot = ns_eff + nw_eff + np_eff;
    Scalar g_tot = Scalar(0.0);

    if (real_part(nsw) > 1e-24 && real_part(ns_eff) > 0.0) {
        const Scalar xa_tot = ns_eff / n_tot;
        const auto f_vec_tot = eval_h2so4_invariant_basis_scalar_tmpl<Scalar>(xa_tot);
        Scalar dot_val = Scalar(0.0);
        for (int k = 0; k < 11; ++k) {
            dot_val += f_vec_tot[k] * Ak[k];
        }
        g_tot += n_tot * dot_val;
    }

    const Scalar npw = nw_eff + np_eff;
    if (real_part(npw) > 1e-24 && real_part(np_eff) > 0.0) {
        const Scalar xp = np_eff / npw;
        const Scalar xw = Scalar(1.0) - xp;
        const Scalar u_rk = xp - xw;
        const Scalar u2 = u_rk * u_rk;
        const Scalar u3 = u2 * u_rk;
        const Scalar g_rk = xw * xp * (B0_rk + B1_rk * u_rk + B2_rk * u2 + B3_rk * u3);
        const Scalar g_nrtl_bin = xw * xp * (
            (t_pw * G_pw) / (xw + xp * G_pw) + (t_wp * G_wp) / (xp + xw * G_wp)
        );
        const Scalar w_bin = nw_eff / n_tot;
        g_tot += npw * w_bin * (g_rk - g_nrtl_bin);
    }

    return g_tot;
}

} // namespace

void eval_h2so4_invariant_basis(
    double xa,
    std::array<double, 11>& b_S,
    std::array<double, 11>& b_W
) noexcept {
    const double xw = 1.0 - xa;
    const auto fx = eval_h2so4_invariant_basis_scalar_tmpl<double>(xa);
    std::array<double, 11> dfx{};
    if (xa > 1e-13 && xa < 1.0 - 1e-13) {
        const std::complex<double> xc(xa, 1e-20);
        const auto f_c = eval_h2so4_invariant_basis_scalar_tmpl<std::complex<double>>(xc);
        for (int k = 0; k < 11; ++k) {
            dfx[k] = f_c[k].imag() * 1e20;
        }
    }
    for (int k = 0; k < 11; ++k) {
        b_S[k] = fx[k] + xw * dfx[k];
        b_W[k] = fx[k] - xa * dfx[k];
    }
}

CaroTernarySolvationResult eval_caro_ternary_solvation(
    double NS,
    double NW,
    double NP,
    double T_system,
    std::string_view rk_mode
) noexcept {
    const auto Ak = compute_h2so4_Ak(T_system);
    constexpr double R_cal = 1.9872042586;
    const double RT_cal = R_cal * T_system;

    double B0_rk = 0.0, B1_rk = 0.0, B2_rk = 0.0, B3_rk = 0.0;
    if (rk_mode == "scatchard_1952") {
        B0_rk = (-1017.0 + 0.97 * T_system) / RT_cal;
        B1_rk = 85.0 / RT_cal;
        B2_rk = 13.0 / RT_cal;
        B3_rk = 0.0;
    } else {
        B0_rk = (-1015.4 + 0.9637 * T_system) / RT_cal;
        B1_rk = 81.6 / RT_cal;
        B2_rk = 14.6 / RT_cal;
        B3_rk = (55.85 - 0.200 * T_system) / RT_cal;
    }

    const double t_wp = 0.145 - 149.1 / T_system;
    const double t_pw = 0.349 - 350.0 / T_system;
    const double G_wp = std::exp(-0.30 * t_wp);
    const double G_pw = std::exp(-0.30 * t_pw);

    constexpr double h = 1e-20;
    const double g0 = eval_caro_G_total_tmpl<double>(
        NS, NW, NP, Ak, B0_rk, B1_rk, B2_rk, B3_rk, t_wp, t_pw, G_wp, G_pw
    );

    using Cplx = std::complex<double>;
    const double mu_S = (NS > 1e-16)
        ? (eval_caro_G_total_tmpl<Cplx>(
               Cplx(NS, h), Cplx(NW, 0.0), Cplx(NP, 0.0),
               Ak, B0_rk, B1_rk, B2_rk, B3_rk, t_wp, t_pw, G_wp, G_pw
           ).imag() / h)
        : 0.0;
    const double mu_W = (NW > 1e-16)
        ? (eval_caro_G_total_tmpl<Cplx>(
               Cplx(NS, 0.0), Cplx(NW, h), Cplx(NP, 0.0),
               Ak, B0_rk, B1_rk, B2_rk, B3_rk, t_wp, t_pw, G_wp, G_pw
           ).imag() / h)
        : 0.0;
    const double mu_P = (NP > 1e-16)
        ? (eval_caro_G_total_tmpl<Cplx>(
               Cplx(NS, 0.0), Cplx(NW, 0.0), Cplx(NP, h),
               Ak, B0_rk, B1_rk, B2_rk, B3_rk, t_wp, t_pw, G_wp, G_pw
           ).imag() / h)
        : 0.0;

    return CaroTernarySolvationResult{g0, mu_S, mu_W, mu_P};
}

void evaluate_ln_gamma_H2SO4_fast(
    const std::array<double, 8>& x_in,
    double T_system,
    double wt,
    std::array<double, 8>& ln_gamma_out,
    double& density_out,
    double born_scale,
    double mid_range_A
) noexcept {
    double x_sum = 0.0;
    for (double v : x_in) x_sum += v;
    std::array<double, 8> x = x_in;
    if (x_sum > 0.0) {
        for (double& v : x) v /= x_sum;
    }

    if (born_scale > 2.0) {
        born_scale /= 400.0;
    }

    const auto ln_gamma_lc = calculate_eNRTL_fixed<8>(
        x, T_system, TYPES_H2SO4, CHARGES_H2SO4, TAU_H2SO4, ALPHA_H2SO4, false
    );

    density_out = calculate_h2so4_density(wt, T_system);

    constexpr std::array<int, 4> mol_idx_s = {0, 1, 6, 7};
    double s_xm = 0.0;
    double v_num = 0.0;
    for (int k = 0; k < 4; ++k) {
        const int m = mol_idx_s[k];
        s_xm += x[m];
        v_num += x[m] * VM_SOLV_H2SO4[k];
    }
    const double v_mix = v_num / std::max(s_xm, 1e-30);

    const double e_h2o = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
    const std::array<double, 4> eps_solv_arr = {e_h2o, 101.0, 3.11, 101.0};
    double mass_solv = 0.0;
    double eps_num = 0.0;
    for (int k = 0; k < 4; ++k) {
        const int m = mol_idx_s[k];
        const double mw_xm = x[m] * M_ARRAY_H2SO4[m];
        mass_solv += mw_xm;
        eps_num += mw_xm * eps_solv_arr[k];
    }
    const double eps_mix = eps_num / std::max(mass_solv, 1e-30);
    const double Aj = compute_Aj(T_system, v_mix, eps_mix);

    std::array<double, 8> ln_gamma_born{};
    if (born_scale != 0.0 && s_xm > 1e-20) {
        const double B_pref =
            born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
        const double inv_eps_diff = (1.0 / eps_mix) - (1.0 / e_h2o);
        double sum_z2_r = 0.0;
        for (int i = 0; i < 8; ++i) {
            if (TYPES_H2SO4[i] == SpeciesType::Cation || TYPES_H2SO4[i] == SpeciesType::Anion) {
                const double z2_r = (static_cast<double>(CHARGES_H2SO4[i] * CHARGES_H2SO4[i])) / BORN_RADII_H2SO4[i];
                ln_gamma_born[i] = B_pref * z2_r * inv_eps_diff;
                sum_z2_r += z2_r * x[i];
            }
        }
        const double denom_b = (eps_mix * eps_mix) * std::max(mass_solv, 1e-30);
        for (int k = 0; k < 4; ++k) {
            const int m = mol_idx_s[k];
            ln_gamma_born[m] = -B_pref * sum_z2_r * (M_ARRAY_H2SO4[m] * (eps_solv_arr[k] - eps_mix)) / denom_b;
        }
    }

    const double s_ion = x[2] + x[3] + x[4] + x[5];
    const double Ix_raw = 0.5 * (x[2] + x[3] + 4.0 * x[4] + x[5]);
    const double Ix0_sym = (s_ion > 1e-25) ? (Ix_raw / s_ion) : 0.5;

    std::array<double, 8> ln_gamma_pdh{};
    for (int i = 0; i < 8; ++i) {
        if (TYPES_H2SO4[i] == SpeciesType::Molecule) {
            ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_raw, PDH_RHO, T_system);
        } else {
            ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                Aj, static_cast<double>(CHARGES_H2SO4[i]), Ix_raw, PDH_RHO, Ix0_sym, T_system, true, s_ion
            );
        }
    }

    std::array<double, 8> ln_gamma_mid{};
    if (mid_range_A != 0.0) {
        double NS = 0.0, NW = 0.0;
        for (int i = 0; i < 8; ++i) {
            NS += NU_S_H2SO4[i] * x[i];
            NW += NU_W_H2SO4[i] * x[i];
        }
        const double Ntot_inv = NS + NW;
        if (Ntot_inv > 1e-25 && NS >= 0.0) {
            const double xa_inv = clamp_val(NS / Ntot_inv, 0.0, 1.0);
            std::array<double, 11> bS{}, bW{};
            eval_h2so4_invariant_basis(xa_inv, bS, bW);
            const auto Ak = compute_h2so4_Ak(T_system);
            double dot_S = 0.0, dot_W = 0.0;
            for (int k = 0; k < 11; ++k) {
                dot_S += bS[k] * Ak[k];
                dot_W += bW[k] * Ak[k];
            }
            const double mu_S = dot_S * mid_range_A;
            const double mu_W = dot_W * mid_range_A;
            for (int i = 0; i < 8; ++i) {
                ln_gamma_mid[i] = NU_S_H2SO4[i] * mu_S + NU_W_H2SO4[i] * mu_W;
            }
        }
    }

    for (int i = 0; i < 8; ++i) {
        ln_gamma_out[i] = ln_gamma_lc[i] + ln_gamma_pdh[i] + ln_gamma_born[i] + ln_gamma_mid[i];
    }
}

void evaluate_ln_gamma_CARO_fast(
    const std::array<double, 12>& x_in,
    double T_system,
    std::array<double, 12>& ln_gamma_out,
    double& density_out,
    double born_scale,
    double mid_range_A,
    std::string_view rk_mode
) noexcept {
    double x_sum = 0.0;
    for (double v : x_in) x_sum += v;
    std::array<double, 12> x = x_in;
    if (x_sum > 0.0) {
        for (double& v : x) v /= x_sum;
    }

    const auto ln_gamma_lc = calculate_eNRTL_fixed<12>(
        x, T_system, TYPES_CARO, CHARGES_CARO, TAU_CARO, ALPHA_CARO, false
    );

    const double nS_tot_loc = std::max(x[1] + x[3] + x[5] + x[6] + x[8] + 2.0 * x[9] + x[11], 0.0);
    const double nCaro_loc = std::max(x[3] + x[11], 0.0);
    const double nP_free_loc = std::max(x[2] + x[10], 0.0);
    const double nS_free_loc = std::max(nS_tot_loc - nCaro_loc, 0.0);
    const double nW_tot_loc = std::max(x[0] + x[4] + 2.0 * x[7] - x[8] - x[9] + x[10], 0.0);
    const double m_tot_loc = std::max(
        nS_free_loc * 98.079 + nP_free_loc * 34.0147 + nCaro_loc * 114.0784 + nW_tot_loc * 18.01528,
        1e-30
    );
    const double wt_s_loc = (nS_free_loc * 98.079 / m_tot_loc) * 100.0;
    const double wt_p_loc = (nP_free_loc * 34.0147 / m_tot_loc) * 100.0;
    const double wt_c_loc = (nCaro_loc * 114.0784 / m_tot_loc) * 100.0;
    density_out = calculate_caro_density(wt_s_loc, T_system, wt_p_loc, wt_c_loc);

    constexpr std::array<int, 6> mol_idx_c = {0, 1, 2, 3, 8, 9};
    double s_xm = 0.0;
    double v_num = 0.0;
    for (int k = 0; k < 6; ++k) {
        const int m = mol_idx_c[k];
        s_xm += x[m];
        v_num += x[m] * VM_SOLV_CARO[k];
    }
    const double v_mix = v_num / std::max(s_xm, 1e-30);
    const double eps_mix = dielectric_mix_CARO(T_system, x);
    const double Aj = compute_Aj(T_system, v_mix, eps_mix);

    std::array<double, 12> ln_gamma_born{};
    if (born_scale != 0.0) {
        const double B_pref =
            born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
        const double eps_water = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
        const double inv_eps_diff = (1.0 / eps_mix) - (1.0 / eps_water);
        for (int i = 0; i < 12; ++i) {
            if (TYPES_CARO[i] == SpeciesType::Cation || TYPES_CARO[i] == SpeciesType::Anion) {
                const double z2 = static_cast<double>(CHARGES_CARO[i] * CHARGES_CARO[i]);
                ln_gamma_born[i] = B_pref * (z2 / BORN_RADII_CARO[i]) * inv_eps_diff;
            }
        }
    }

    constexpr std::array<int, 6> ion_idx_c = {4, 5, 6, 7, 10, 11};
    double s_ion = 0.0;
    double Ix_raw = 0.0;
    for (int idx : ion_idx_c) {
        s_ion += x[idx];
        const double z = static_cast<double>(CHARGES_CARO[idx]);
        Ix_raw += x[idx] * (z * z);
    }
    Ix_raw *= 0.5;
    const double Ix0_sym = (s_ion > 1e-25) ? (Ix_raw / s_ion) : 0.5;

    std::array<double, 12> ln_gamma_pdh{};
    for (int i = 0; i < 12; ++i) {
        if (TYPES_CARO[i] == SpeciesType::Molecule) {
            ln_gamma_pdh[i] = ln_gamma_PDH_molecular(Aj, Ix_raw, PDH_RHO, T_system);
        } else {
            ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                Aj, static_cast<double>(CHARGES_CARO[i]), Ix_raw, PDH_RHO, Ix0_sym, T_system, true, s_ion
            );
        }
    }

    std::array<double, 12> ln_gamma_mid{};
    if (mid_range_A != 0.0) {
        double NS = 0.0, NW = 0.0, NP = 0.0;
        for (int i = 0; i < 12; ++i) {
            NS += NU_S_CARO[i] * x[i];
            NW += NU_W_CARO[i] * x[i];
            NP += NU_P_CARO[i] * x[i];
        }
        if ((NS + NW + NP) > 1e-25) {
            const auto solv = eval_caro_ternary_solvation(
                std::max(NS, 0.0), std::max(NW, 0.0), std::max(NP, 0.0), T_system, rk_mode
            );
            for (int i = 0; i < 12; ++i) {
                ln_gamma_mid[i] = mid_range_A * (
                    NU_S_CARO[i] * solv.mu_S + NU_W_CARO[i] * solv.mu_W + NU_P_CARO[i] * solv.mu_P
                );
            }
        }
    }

    for (int i = 0; i < 12; ++i) {
        ln_gamma_out[i] = ln_gamma_lc[i] + ln_gamma_pdh[i] + ln_gamma_born[i] + ln_gamma_mid[i];
    }
}

ActivityResult eNRTL_activity_coefficients(
    const double* x_in,
    std::size_t n_in,
    double T_system,
    double /*P_system*/,
    double wt,
    double born_scale,
    double mid_range_A,
    AcidModel model,
    std::string_view h2o2_rk_mode
) {
    ActivityResult res;

    if (model == AcidModel::H2SO4) {
        if (n_in < 8) throw std::invalid_argument("H2SO4 activity requires 8 species.");
        res.n_species = 8;
        std::array<double, 8> x{};
        double x_sum = 0.0;
        for (int i = 0; i < 8; ++i) { x[i] = x_in[i]; x_sum += x[i]; }
        if (x_sum > 0.0) { for (double& v : x) v /= x_sum; }
        if (born_scale > 2.0) born_scale /= 400.0;

        const auto lc = calculate_eNRTL_fixed<8>(
            x, T_system, TYPES_H2SO4, CHARGES_H2SO4, TAU_H2SO4, ALPHA_H2SO4, false
        );
        res.Ix = ionic_strength_fixed<8>(x, CHARGES_H2SO4, TYPES_H2SO4);
        res.density = calculate_h2so4_density(wt, T_system);

        constexpr std::array<int, 4> mol_idx_s = {0, 1, 6, 7};
        double s_xm = 0.0, v_num = 0.0;
        for (int k = 0; k < 4; ++k) {
            s_xm += x[mol_idx_s[k]];
            v_num += x[mol_idx_s[k]] * VM_SOLV_H2SO4[k];
        }
        const double v_mix = v_num / std::max(s_xm, 1e-30);
        const double e_h2o = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
        const std::array<double, 4> eps_solv_arr = {e_h2o, 101.0, 3.11, 101.0};
        double mass_solv = 0.0, eps_num = 0.0;
        for (int k = 0; k < 4; ++k) {
            const int m = mol_idx_s[k];
            const double mw_xm = x[m] * M_ARRAY_H2SO4[m];
            mass_solv += mw_xm;
            eps_num += mw_xm * eps_solv_arr[k];
        }
        res.eps_mix = eps_num / std::max(mass_solv, 1e-30);
        res.Aj = compute_Aj(T_system, v_mix, res.eps_mix);

        if (born_scale != 0.0 && s_xm > 1e-20) {
            const double B_pref =
                born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
            const double inv_eps_diff = (1.0 / res.eps_mix) - (1.0 / e_h2o);
            double sum_z2_r = 0.0;
            for (int i = 0; i < 8; ++i) {
                if (TYPES_H2SO4[i] == SpeciesType::Cation || TYPES_H2SO4[i] == SpeciesType::Anion) {
                    const double z2_r =
                        static_cast<double>(CHARGES_H2SO4[i] * CHARGES_H2SO4[i]) / BORN_RADII_H2SO4[i];
                    res.ln_gamma_born[i] = B_pref * z2_r * inv_eps_diff;
                    sum_z2_r += z2_r * x[i];
                }
            }
            const double denom_b = (res.eps_mix * res.eps_mix) * std::max(mass_solv, 1e-30);
            for (int k = 0; k < 4; ++k) {
                const int m = mol_idx_s[k];
                res.ln_gamma_born[m] =
                    -B_pref * sum_z2_r * (M_ARRAY_H2SO4[m] * (eps_solv_arr[k] - res.eps_mix)) / denom_b;
            }
        }

        const double s_ion = x[2] + x[3] + x[4] + x[5];
        const double Ix_raw = 0.5 * (x[2] + x[3] + 4.0 * x[4] + x[5]);
        const double Ix0_sym = (s_ion > 1e-25) ? (Ix_raw / s_ion) : 0.5;
        for (int i = 0; i < 8; ++i) {
            res.ln_gamma_lc[i] = lc[i];
            if (TYPES_H2SO4[i] == SpeciesType::Molecule) {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_molecular(res.Aj, Ix_raw, PDH_RHO, T_system);
            } else {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    res.Aj, static_cast<double>(CHARGES_H2SO4[i]), Ix_raw, PDH_RHO, Ix0_sym, T_system, true, s_ion
                );
            }
        }

        std::array<double, 8> ln_gamma_mid{};
        if (mid_range_A != 0.0) {
            double NS = 0.0, NW = 0.0;
            for (int i = 0; i < 8; ++i) {
                NS += NU_S_H2SO4[i] * x[i];
                NW += NU_W_H2SO4[i] * x[i];
            }
            if ((NS + NW) > 1e-25 && NS >= 0.0) {
                const double xa_inv = clamp_val(NS / (NS + NW), 0.0, 1.0);
                std::array<double, 11> bS{}, bW{};
                eval_h2so4_invariant_basis(xa_inv, bS, bW);
                const auto Ak = compute_h2so4_Ak(T_system);
                double dot_S = 0.0, dot_W = 0.0;
                for (int k = 0; k < 11; ++k) {
                    dot_S += bS[k] * Ak[k];
                    dot_W += bW[k] * Ak[k];
                }
                const double mu_S = dot_S * mid_range_A;
                const double mu_W = dot_W * mid_range_A;
                for (int i = 0; i < 8; ++i) {
                    ln_gamma_mid[i] = NU_S_H2SO4[i] * mu_S + NU_W_H2SO4[i] * mu_W;
                }
            }
        }

        for (int i = 0; i < 8; ++i) {
            res.ln_gamma[i] = res.ln_gamma_lc[i] + res.ln_gamma_pdh[i] + res.ln_gamma_born[i] + ln_gamma_mid[i];
        }
        return res;
    }

    if (model == AcidModel::HF) {
        if (n_in < 6) throw std::invalid_argument("HF activity requires 6 species.");
        res.n_species = 6;
        std::array<double, 6> x{};
        double x_sum = 0.0;
        for (int i = 0; i < 6; ++i) { x[i] = x_in[i]; x_sum += x[i]; }
        if (x_sum > 0.0) { for (double& v : x) v /= x_sum; }

        const double xa_sum = std::max(x[3] + x[4] + x[5], 1e-30);
        const double ya1 = x[3] / xa_sum;
        const double ya2 = (x[4] + x[5]) / xa_sum;
        auto tau_loc = TAU_HF;
        for (int k = 0; k < 3; ++k) {
            tau_loc[0][2][k] = ya1 * TAU_HF[0][3][k] + ya2 * TAU_HF[0][4][k];
            tau_loc[2][0][k] = ya1 * TAU_HF[3][0][k] + ya2 * TAU_HF[4][0][k];
        }

        const auto lc_raw = calculate_eNRTL_fixed<6>(x, T_system, TYPES_HF, CHARGES_HF, tau_loc, ALPHA_HF, false);
        const std::array<double, 6> x_inf = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const auto lc_inf = calculate_eNRTL_fixed<6>(x_inf, T_system, TYPES_HF, CHARGES_HF, tau_loc, ALPHA_HF, false);

        for (int i = 0; i < 6; ++i) {
            if (TYPES_HF[i] != SpeciesType::Molecule || i == 1) {
                res.ln_gamma_lc[i] = lc_raw[i] - lc_inf[i];
            } else {
                res.ln_gamma_lc[i] = lc_raw[i];
            }
        }

        res.Ix = ionic_strength_fixed<6>(x, CHARGES_HF, TYPES_HF);
        res.density = calculate_hf_density(wt, T_system);
        res.eps_mix = dielectric_mix_HF(T_system, x);

        constexpr double Ms_g = 18.01528;
        const double u_T = (T_system - 273.15) / 273.15;
        const double exp_u = std::exp(u_T);
        const double A_phi_molal =
            -61.44534 * exp_u
            + 2.864468 * (exp_u * exp_u)
            + 183.5379 * std::log(T_system / 273.15)
            - 0.6820223 * (T_system - 273.15)
            + 0.0007875695 * (T_system * T_system - 273.15 * 273.15)
            + 58.95788 * (273.15 / T_system);
        res.Aj = A_phi_molal * std::sqrt(1000.0 / Ms_g);

        if (born_scale != 0.0) {
            const double B_pref =
                born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
            const double eps_water = 78.54 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
            const double inv_eps_diff = (1.0 / res.eps_mix) - (1.0 / eps_water);
            for (int i = 0; i < 6; ++i) {
                if (TYPES_HF[i] != SpeciesType::Molecule) {
                    const double z2 = static_cast<double>(CHARGES_HF[i] * CHARGES_HF[i]);
                    res.ln_gamma_born[i] = B_pref * (z2 / BORN_RADII_HF[i]) * inv_eps_diff;
                }
            }
        }

        for (int i = 0; i < 6; ++i) {
            if (TYPES_HF[i] == SpeciesType::Molecule) {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_molecular(res.Aj, res.Ix, PDH_RHO, T_system);
            } else {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    res.Aj, static_cast<double>(CHARGES_HF[i]), res.Ix, PDH_RHO, 0.0, T_system, false
                );
            }
        }

        const double x_w_spec = std::max(x[0], 1e-15);
        double sum_x_solutes = 0.0;
        for (int i = 1; i < 6; ++i) sum_x_solutes += x[i];
        sum_x_solutes = std::max(sum_x_solutes, 0.0);
        const double ln_conv_molal = std::log(1.0 + (sum_x_solutes / x_w_spec));
        for (int i = 0; i < 6; ++i) {
            const double ln_f_star = res.ln_gamma_lc[i] + res.ln_gamma_pdh[i];
            const double ln_gm = (i == 0) ? ln_f_star : (ln_f_star - ln_conv_molal);
            res.gamma_molal[i] = std::exp(clamp_val(ln_gm, -50.0, 50.0));
        }

        constexpr double m_H2O_ref = 1000.0 / 18.01528;
        std::array<double, 6> m_species{};
        for (int i = 0; i < 6; ++i) m_species[i] = m_H2O_ref * (x[i] / x_w_spec);
        const double m_hf_stoich = std::max(
            m_species[1] + m_species[3] + 2.0 * m_species[4] + 3.0 * m_species[5], 1e-30
        );
        const double a_H_molal = m_species[2] * res.gamma_molal[2];
        const double a_F_molal = m_species[3] * res.gamma_molal[3];
        res.gamma_pm_stoich = std::sqrt(std::max(a_H_molal * a_F_molal, 0.0)) / m_hf_stoich;
        res.gamma_pm_mean = std::sqrt(std::max(res.gamma_molal[2] * res.gamma_molal[3], 0.0));
        const double a_w_elma = x_w_spec * res.gamma_molal[0];
        res.phi_osmotic = -m_H2O_ref * std::log(std::max(a_w_elma, 1e-30)) / (2.0 * m_hf_stoich);
        res.pH = -std::log10(std::max(a_H_molal, 1e-30));

        const double n_hf_app = wt / 20.006;
        const double n_w_app = (100.0 - wt) / 18.01528;
        const double n_tot_app = std::max(n_hf_app + n_w_app, 1e-30);
        const double x1_app = clamp_val(n_hf_app / n_tot_app, 0.0, 1.0);
        const double x2_app = 1.0 - x1_app;
        const double dT_hf = (1.0 / T_system) - (1.0 / 298.15);
        const double A0_rk = HF_RK_A[0] + HF_RK_B[0] * dT_hf;
        const double A1_rk = HF_RK_A[1] + HF_RK_B[1] * dT_hf;
        const double A2_rk = HF_RK_A[2] + HF_RK_B[2] * dT_hf;
        const double A3_rk = HF_RK_A[3] + HF_RK_B[3] * dT_hf;
        const double u_rk = x1_app - x2_app;
        const double ln_g_hf_app = (x2_app * x2_app) * (
            A0_rk
            + A1_rk * (3.0 * x1_app - x2_app)
            + A2_rk * u_rk * (5.0 * x1_app - x2_app)
            + A3_rk * (u_rk * u_rk) * (7.0 * x1_app - x2_app)
        );
        const double ln_g_w_app = (x1_app * x1_app) * (
            A0_rk
            - A1_rk * (3.0 * x2_app - x1_app)
            + A2_rk * u_rk * (x1_app - 5.0 * x2_app)
            - A3_rk * (u_rk * u_rk) * (7.0 * x2_app - x1_app)
        );

        const double x_w_free = std::max(x[0], 1e-30);
        const double x_hf_free = std::max(x[1], 1e-30);
        const double ln_g_w_sym = ln_g_w_app + ((x2_app > 1e-15) ? std::log(std::max(x2_app, 1e-30) / x_w_free) : 0.0);
        const double ln_g_hf_sym = ln_g_hf_app + ((x1_app > 1e-15) ? std::log(std::max(x1_app, 1e-30) / x_hf_free) : 0.0);

        std::array<double, 6> ln_gamma_mid{};
        ln_gamma_mid[0] = ln_g_w_sym - (res.ln_gamma_lc[0] + res.ln_gamma_pdh[0] + res.ln_gamma_born[0]);
        ln_gamma_mid[1] = ln_g_hf_sym - (res.ln_gamma_lc[1] + res.ln_gamma_pdh[1] + res.ln_gamma_born[1]);

        for (int i = 0; i < 6; ++i) {
            res.ln_gamma[i] = res.ln_gamma_lc[i] + res.ln_gamma_pdh[i] + res.ln_gamma_born[i] + ln_gamma_mid[i];
        }
        return res;
    }

    if (model == AcidModel::H2O2) {
        if (n_in < 6) throw std::invalid_argument("H2O2 activity requires 6 species.");
        res.n_species = 6;
        std::array<double, 6> x{};
        double x_sum = 0.0;
        for (int i = 0; i < 6; ++i) { x[i] = x_in[i]; x_sum += x[i]; }
        if (x_sum > 0.0) { for (double& v : x) v /= x_sum; }

        const auto lc_raw = calculate_eNRTL_fixed<6>(x, T_system, TYPES_H2O2, CHARGES_H2O2, TAU_H2O2, ALPHA_H2O2, false);
        const std::array<double, 6> x_inf = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const auto lc_inf = calculate_eNRTL_fixed<6>(x_inf, T_system, TYPES_H2O2, CHARGES_H2O2, TAU_H2O2, ALPHA_H2O2, false);
        for (int i = 0; i < 6; ++i) {
            res.ln_gamma_lc[i] = (TYPES_H2O2[i] != SpeciesType::Molecule) ? (lc_raw[i] - lc_inf[i]) : lc_raw[i];
        }

        res.Ix = ionic_strength_fixed<6>(x, CHARGES_H2O2, TYPES_H2O2);
        res.density = calculate_h2o2_density(wt, T_system);
        res.eps_mix = dielectric_mix_H2O2(T_system, x);

        double avg_molar_mass = 0.0;
        for (int i = 0; i < 6; ++i) avg_molar_mass += x[i] * M_ARRAY_H2O2[i];
        const double v_mix = avg_molar_mass / res.density;
        res.Aj = compute_Aj(T_system, v_mix, res.eps_mix);

        if (born_scale != 0.0) {
            const double B_pref =
                born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
            const double eps_water = 78.54 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
            const double inv_eps_diff = (1.0 / res.eps_mix) - (1.0 / eps_water);
            for (int i = 0; i < 6; ++i) {
                if (TYPES_H2O2[i] != SpeciesType::Molecule) {
                    const double z2 = static_cast<double>(CHARGES_H2O2[i] * CHARGES_H2O2[i]);
                    res.ln_gamma_born[i] = B_pref * (z2 / BORN_RADII_H2O2[i]) * inv_eps_diff;
                }
            }
        }

        for (int i = 0; i < 6; ++i) {
            if (TYPES_H2O2[i] == SpeciesType::Molecule) {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_molecular(res.Aj, res.Ix, PDH_RHO, T_system);
            } else {
                res.ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                    res.Aj, static_cast<double>(CHARGES_H2O2[i]), res.Ix, PDH_RHO, 0.0, T_system, false
                );
            }
        }

        const double n_p_app = wt / 34.0147;
        const double n_w_app = (100.0 - wt) / 18.01528;
        const double n_tot_app = std::max(n_p_app + n_w_app, 1e-30);
        const double xp_app = clamp_val(n_p_app / n_tot_app, 0.0, 1.0);
        const double xw_app = 1.0 - xp_app;
        const double u_rk = xp_app - xw_app;

        double B0_cal = 0.0, B1_cal = 0.0, B2_cal = 0.0, B3_cal = 0.0;
        if (h2o2_rk_mode == "scatchard_1952") {
            B0_cal = -1017.0 + 0.97 * T_system;
            B1_cal = 85.0;
            B2_cal = 13.0;
            B3_cal = 0.0;
        } else {
            B0_cal = -1015.4 + 0.9637 * T_system;
            B1_cal = 81.6;
            B2_cal = 14.6;
            B3_cal = 55.85 - 0.200 * T_system;
        }

        constexpr double R_cal = 1.9872042586;
        const double RT_cal = R_cal * T_system;
        const double A0_rk = B0_cal / RT_cal;
        const double A1_rk = B1_cal / RT_cal;
        const double A2_rk = B2_cal / RT_cal;
        const double A3_rk = B3_cal / RT_cal;

        const double ln_g_h2o2_app = (xw_app * xw_app) * (
            A0_rk
            + A1_rk * (3.0 * xp_app - xw_app)
            + A2_rk * u_rk * (5.0 * xp_app - xw_app)
            + A3_rk * (u_rk * u_rk) * (7.0 * xp_app - xw_app)
        );
        const double ln_g_h2o_app = (xp_app * xp_app) * (
            A0_rk
            - A1_rk * (3.0 * xw_app - xp_app)
            + A2_rk * u_rk * (xp_app - 5.0 * xw_app)
            - A3_rk * (u_rk * u_rk) * (7.0 * xw_app - xp_app)
        );

        const double xw_free = std::max(x[0], 1e-30);
        const double xp_free = std::max(x[1], 1e-30);
        const double ln_g_w_sym = ln_g_h2o_app + ((xw_app > 1e-15) ? std::log(std::max(xw_app, 1e-30) / xw_free) : 0.0);
        const double ln_g_p_sym = ln_g_h2o2_app + ((xp_app > 1e-15) ? std::log(std::max(xp_app, 1e-30) / xp_free) : 0.0);

        std::array<double, 6> ln_gamma_mid{};
        ln_gamma_mid[0] = ln_g_w_sym - (res.ln_gamma_lc[0] + res.ln_gamma_pdh[0] + res.ln_gamma_born[0]);
        ln_gamma_mid[1] = ln_g_p_sym - (res.ln_gamma_lc[1] + res.ln_gamma_pdh[1] + res.ln_gamma_born[1]);

        for (int i = 0; i < 6; ++i) {
            res.ln_gamma[i] = res.ln_gamma_lc[i] + res.ln_gamma_pdh[i] + res.ln_gamma_born[i] + ln_gamma_mid[i];
        }

        res.gE_cal_mol = xw_app * xp_app * (
            B0_cal + B1_cal * u_rk + B2_cal * (u_rk * u_rk) + B3_cal * (u_rk * u_rk * u_rk)
        );
        const double H0_cal_T = -1017.0 + 42.0 * std::exp(-std::max(T_system - 273.15, 0.0) / 28.0);
        res.hE_cal_mol = xw_app * xp_app * (H0_cal_T + 85.0 * u_rk + 13.0 * (u_rk * u_rk));
        res.tsE_cal_mol = res.hE_cal_mol - res.gE_cal_mol;
        res.gE_J_mol = res.gE_cal_mol * 4.184;
        res.hE_J_mol = res.hE_cal_mol * 4.184;
        res.tsE_J_mol = res.tsE_cal_mol * 4.184;

        const auto vE_info = calculate_h2o2_excess_volume(wt, T_system);
        res.vE_cm3_mol = vE_info.V_E_cm3_mol;
        res.contraction_pct = vE_info.contraction_pct;

        const double ln_gamma_h2o2_inf = A0_rk - A1_rk + A2_rk - A3_rk;
        res.gamma_H2O2_inf = std::exp(ln_gamma_h2o2_inf);
        const double P_sat_h2o2_atm = get_psat_h2o2(T_system) / 101325.0;
        const double c_water_M = calculate_h2o2_density(0.0, T_system) / 18.01528;
        res.K_Henry_M_atm = c_water_M / std::max(res.gamma_H2O2_inf * P_sat_h2o2_atm, 1e-30);

        const double avg_MW_g = xw_app * 18.01528 + xp_app * 34.0147;
        const double c_tot_M = res.density / std::max(avg_MW_g, 1e-6);
        const double c_H_total_M = std::max((x[2] + x[5]) * c_tot_M, 1e-30);
        res.pH_true = -std::log10(c_H_total_M);
        const double pH_shift = 5.25 * std::pow(xp_app, 0.92) + 0.85 * xp_app * (1.0 - xp_app);
        res.pH_apparent = res.pH_true - pH_shift;
        return res;
    }

    // CARO (12-species)
    if (n_in < 12) throw std::invalid_argument("CARO activity requires 12 species.");
    res.n_species = 12;
    std::array<double, 12> x{};
    double x_sum = 0.0;
    for (int i = 0; i < 12; ++i) { x[i] = x_in[i]; x_sum += x[i]; }
    if (x_sum > 0.0) { for (double& v : x) v /= x_sum; }

    const auto lc = calculate_eNRTL_fixed<12>(
        x, T_system, TYPES_CARO, CHARGES_CARO, TAU_CARO, ALPHA_CARO, false
    );
    for (int i = 0; i < 12; ++i) res.ln_gamma_lc[i] = lc[i];

    res.Ix = ionic_strength_fixed<12>(x, CHARGES_CARO, TYPES_CARO);

    const double nS_tot_loc = std::max(x[1] + x[3] + x[5] + x[6] + x[8] + 2.0 * x[9] + x[11], 0.0);
    const double nCaro_loc = std::max(x[3] + x[11], 0.0);
    const double nP_free_loc = std::max(x[2] + x[10], 0.0);
    const double nS_free_loc = std::max(nS_tot_loc - nCaro_loc, 0.0);
    const double nW_tot_loc = std::max(x[0] + x[4] + 2.0 * x[7] - x[8] - x[9] + x[10], 0.0);
    const double m_tot_loc = std::max(
        nS_free_loc * 98.079 + nP_free_loc * 34.0147 + nCaro_loc * 114.0784 + nW_tot_loc * 18.01528,
        1e-30
    );
    const double wt_s_loc = (nS_free_loc * 98.079 / m_tot_loc) * 100.0;
    const double wt_p_loc = (nP_free_loc * 34.0147 / m_tot_loc) * 100.0;
    const double wt_c_loc = (nCaro_loc * 114.0784 / m_tot_loc) * 100.0;
    res.density = calculate_caro_density(wt_s_loc, T_system, wt_p_loc, wt_c_loc);

    constexpr std::array<int, 6> mol_idx_c = {0, 1, 2, 3, 8, 9};
    double s_xm = 0.0, v_num = 0.0;
    for (int k = 0; k < 6; ++k) {
        s_xm += x[mol_idx_c[k]];
        v_num += x[mol_idx_c[k]] * VM_SOLV_CARO[k];
    }
    const double v_mix = v_num / std::max(s_xm, 1e-30);
    res.eps_mix = dielectric_mix_CARO(T_system, x);
    res.Aj = compute_Aj(T_system, v_mix, res.eps_mix);

    if (born_scale != 0.0) {
        const double B_pref =
            born_scale * (NA_CONST * (E_CHARGE * E_CHARGE)) / (8.0 * PI_VAL * EPS0_CONST * R_GAS * T_system);
        const double eps_water = 78.51 + 31989.4 * ((1.0 / T_system) - (1.0 / 298.15));
        const double inv_eps_diff = (1.0 / res.eps_mix) - (1.0 / eps_water);
        for (int i = 0; i < 12; ++i) {
            if (TYPES_CARO[i] != SpeciesType::Molecule) {
                const double z2 = static_cast<double>(CHARGES_CARO[i] * CHARGES_CARO[i]);
                res.ln_gamma_born[i] = B_pref * (z2 / BORN_RADII_CARO[i]) * inv_eps_diff;
            }
        }
    }

    constexpr std::array<int, 6> ion_idx_c = {4, 5, 6, 7, 10, 11};
    double s_ion = 0.0, Ix_raw = 0.0;
    for (int idx : ion_idx_c) {
        s_ion += x[idx];
        const double z = static_cast<double>(CHARGES_CARO[idx]);
        Ix_raw += x[idx] * (z * z);
    }
    Ix_raw *= 0.5;
    const double Ix0_sym = (s_ion > 1e-25) ? (Ix_raw / s_ion) : 0.5;

    for (int i = 0; i < 12; ++i) {
        if (TYPES_CARO[i] == SpeciesType::Molecule) {
            res.ln_gamma_pdh[i] = ln_gamma_PDH_molecular(res.Aj, Ix_raw, PDH_RHO, T_system);
        } else {
            res.ln_gamma_pdh[i] = ln_gamma_PDH_ionic(
                res.Aj, static_cast<double>(CHARGES_CARO[i]), Ix_raw, PDH_RHO, Ix0_sym, T_system, true, s_ion
            );
        }
    }

    double NS = 0.0, NW = 0.0, NP = 0.0;
    for (int i = 0; i < 12; ++i) {
        NS += NU_S_CARO[i] * x[i];
        NW += NU_W_CARO[i] * x[i];
        NP += NU_P_CARO[i] * x[i];
    }

    std::array<double, 12> ln_gamma_mid{};
    if (mid_range_A != 0.0 && (NS + NW + NP) > 1e-25) {
        const auto solv = eval_caro_ternary_solvation(
            std::max(NS, 0.0), std::max(NW, 0.0), std::max(NP, 0.0), T_system, h2o2_rk_mode
        );
        for (int i = 0; i < 12; ++i) {
            ln_gamma_mid[i] = mid_range_A * (
                NU_S_CARO[i] * solv.mu_S + NU_W_CARO[i] * solv.mu_W + NU_P_CARO[i] * solv.mu_P
            );
        }
    }

    for (int i = 0; i < 12; ++i) {
        res.ln_gamma[i] = res.ln_gamma_lc[i] + res.ln_gamma_pdh[i] + res.ln_gamma_born[i] + ln_gamma_mid[i];
    }

    const double gamma_H2O_sym = std::exp(res.ln_gamma[0]);
    const double gamma_H2O2_sym = std::exp(res.ln_gamma[2]);
    constexpr double R_cal = 1.9872042586;
    const double RT_cal = R_cal * T_system;
    res.gamma_H2O2_inf_w = std::exp(
        (-1015.4 + 0.9637 * T_system - 81.6 + 14.6 - (55.85 - 0.200 * T_system)) / RT_cal
    );

    double avg_MW_kg = 0.0;
    for (int i = 0; i < 12; ++i) avg_MW_kg += x[i] * M_ARRAY_CARO[i];
    avg_MW_kg = std::max(avg_MW_kg, 1e-6);
    res.c_tot_M = (res.density / avg_MW_kg) * 1e-3;
    const double c_w0_M = calculate_h2so4_density(0.0, T_system) / 18.01528;
    const double P_sat_p_atm = get_psat_h2o2(T_system) / 101325.0;

    res.K_Henry_phys_M_atm = res.c_tot_M / std::max(gamma_H2O2_sym * P_sat_p_atm, 1e-30);
    const double x_p_free = std::max(x[2], 1e-30);
    const double x_peroxo_tot = x[2] + x[3] + x[10] + x[11];
    const double reactive_enh = (x[2] > 1e-22) ? std::max(x_peroxo_tot / x_p_free, 1.0) : 1.0;
    res.K_Henry_eff_M_atm = res.K_Henry_phys_M_atm * reactive_enh;

    res.gamma_H2O2_ermakov =
        (gamma_H2O2_sym / std::max(res.gamma_H2O2_inf_w, 1e-30)) * (c_w0_M / std::max(res.c_tot_M, 1e-12));
    res.gamma_H2O_ermakov = gamma_H2O_sym * (c_w0_M / std::max(res.c_tot_M, 1e-12));
    res.gamma_ratio_HSO5_HSO4 = std::exp(res.ln_gamma[11] - res.ln_gamma[5]);
    res.gamma_ratio_H3O2_H3O = std::exp(res.ln_gamma[10] - res.ln_gamma[4]);

    const double wt_h2so4_backbone = (
        (std::max(NS, 0.0) * 98.079)
        / std::max(std::max(NS, 0.0) * 98.079 + std::max(NW + NP, 0.0) * 18.01528, 1e-30)
    ) * 100.0;
    const auto zel_info = calculate_h2so4_excess_enthalpy(wt_h2so4_backbone, T_system, true);
    res.H0_hammett = calculate_hammett_H0(wt_h2so4_backbone, T_system);
    res.H_E_J_mol = zel_info.H_E_J_mol;
    res.H_H2SO4_E_J_mol = zel_info.H_H2SO4_E_J_mol;
    res.H_H2O_E_J_mol = zel_info.H_H2O_E_J_mol;
    res.Cp_J_kg_K = zel_info.Cp_J_kg_K;

    return res;
}

} // namespace acid_vle
