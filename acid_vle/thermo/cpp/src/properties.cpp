#include "acid_vle/properties.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include "acid_vle/math_solvers.hpp"

namespace acid_vle {

namespace {

inline void eval_zeleznik_spline(
    const std::array<std::array<double, 50>, 4>& C,
    double x1,
    double& val,
    double& dval
) noexcept {
    const int idx = std::min(std::max(static_cast<int>(std::floor(x1 / 0.02)), 0), 49);
    const double dx = x1 - 0.02 * static_cast<double>(idx);
    val = ((C[0][idx] * dx + C[1][idx]) * dx + C[2][idx]) * dx + C[3][idx];
    dval = (3.0 * C[0][idx] * dx + 2.0 * C[1][idx]) * dx + C[2][idx];
}

inline double interp_1d(const double* x, const double* y, std::size_t n, double xq) noexcept {
    if (xq <= x[0]) return y[0];
    if (xq >= x[n - 1]) return y[n - 1];
    const double* it = std::lower_bound(x, x + n, xq);
    std::size_t i2 = static_cast<std::size_t>(it - x);
    if (i2 == 0) return y[0];
    std::size_t i1 = i2 - 1;
    const double dx = x[i2] - x[i1];
    if (dx <= 0.0) return y[i1];
    return y[i1] + (y[i2] - y[i1]) * ((xq - x[i1]) / dx);
}

std::string lower_trim(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    std::string s(sv.substr(b, e - b));
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

} // namespace

double calculate_h2so4_density(double wt_percent, double temperature_kelvin) noexcept {
    const double temperature_celsius = temperature_kelvin - 273.15;
    double wt_c = wt_percent;
    if (wt_c < H2SO4_DENSITY_CONCS.front()) {
        wt_c = H2SO4_DENSITY_CONCS.front();
    } else if (wt_c > H2SO4_DENSITY_CONCS.back()) {
        wt_c = H2SO4_DENSITY_CONCS.back();
    }

    auto it_c = std::lower_bound(H2SO4_DENSITY_CONCS.begin(), H2SO4_DENSITY_CONCS.end(), wt_c);
    int c2_idx = static_cast<int>(it_c - H2SO4_DENSITY_CONCS.begin());
    if (c2_idx >= static_cast<int>(H2SO4_DENSITY_CONCS.size())) {
        c2_idx = static_cast<int>(H2SO4_DENSITY_CONCS.size()) - 1;
    }
    const int c1_idx = std::max(0, c2_idx - 1);
    const double c1 = H2SO4_DENSITY_CONCS[c1_idx];
    const double c2 = H2SO4_DENSITY_CONCS[c2_idx];

    int t1_idx = 0;
    int t2_idx = 1;
    if (temperature_celsius <= H2SO4_DENSITY_TEMPS_C.front()) {
        t1_idx = 0;
        t2_idx = 1;
    } else if (temperature_celsius >= H2SO4_DENSITY_TEMPS_C.back()) {
        t1_idx = static_cast<int>(H2SO4_DENSITY_TEMPS_C.size()) - 2;
        t2_idx = static_cast<int>(H2SO4_DENSITY_TEMPS_C.size()) - 1;
    } else {
        auto it_t = std::lower_bound(
            H2SO4_DENSITY_TEMPS_C.begin(), H2SO4_DENSITY_TEMPS_C.end(), temperature_celsius
        );
        t2_idx = static_cast<int>(it_t - H2SO4_DENSITY_TEMPS_C.begin());
        t1_idx = t2_idx - 1;
    }

    const double t1 = H2SO4_DENSITY_TEMPS_C[t1_idx];
    const double t2 = H2SO4_DENSITY_TEMPS_C[t2_idx];

    const double d_c1_t1 = H2SO4_DENSITY_TABLE[c1_idx][t1_idx];
    const double d_c1_t2 = H2SO4_DENSITY_TABLE[c1_idx][t2_idx];
    const double d_c2_t1 = H2SO4_DENSITY_TABLE[c2_idx][t1_idx];
    const double d_c2_t2 = H2SO4_DENSITY_TABLE[c2_idx][t2_idx];

    const double d_c1 = d_c1_t1 + (d_c1_t2 - d_c1_t1) * (temperature_celsius - t1) / (t2 - t1);
    const double d_c2 = d_c2_t1 + (d_c2_t2 - d_c2_t1) * (temperature_celsius - t1) / (t2 - t1);

    const double dens_interp = (c1 != c2)
        ? (d_c1 + (d_c2 - d_c1) * (wt_c - c1) / (c2 - c1))
        : d_c1;

    return std::nearbyint((dens_interp * 1000.0) * 10000.0) / 10000.0;
}

double calculate_hf_density(double wt_percent, double temperature_kelvin) noexcept {
    const double w = clamp_val(wt_percent, 0.0, 100.0) / 100.0;
    constexpr double rho_water_298 = 997.0;
    constexpr double rho_hf_298 = 958.0;
    const double excess_rho = 720.0 * w * (1.0 - 0.65 * w) * (1.0 - w);
    const double rho_298 = (1.0 - w) * rho_water_298 + w * rho_hf_298 + excess_rho;
    const double beta_T = (1.0 - w) * 0.35 + w * 1.45;
    const double rho = rho_298 - beta_T * (temperature_kelvin - 298.15);
    return std::max(rho, 500.0);
}

double calculate_h2o2_density(double wt_percent, double temperature_kelvin) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    const double t_C = temperature_kelvin - 273.15;

    constexpr std::array<double, 5> t_grid = {0.0, 10.0, 25.0, 50.0, 96.0};
    constexpr std::array<double, 5> A_grid = {0.9998, 0.9997, 0.9970, 0.9880, 0.9612};
    constexpr std::array<double, 5> B_grid = {0.39939, 0.36790, 0.34672, 0.31382, 0.27652};
    constexpr std::array<double, 5> C_grid = {0.01758, 0.06208, 0.06995, 0.09402, 0.11956};
    constexpr std::array<double, 5> D_grid = {0.05470, 0.02954, 0.02885, 0.01910, 0.00000};

    std::array<double, 5> rho_grid{};
    const double w2 = w * w;
    const double w3 = w2 * w;
    for (int i = 0; i < 5; ++i) {
        rho_grid[i] = A_grid[i] + B_grid[i] * w + C_grid[i] * w2 + D_grid[i] * w3;
    }

    double d_g_cm3 = 0.0;
    if (t_C <= t_grid.front()) {
        const double slope = (rho_grid[1] - rho_grid[0]) / (t_grid[1] - t_grid[0]);
        d_g_cm3 = rho_grid[0] + slope * (t_C - t_grid[0]);
    } else if (t_C >= t_grid.back()) {
        const double slope = (rho_grid[4] - rho_grid[3]) / (t_grid[4] - t_grid[3]);
        d_g_cm3 = rho_grid[4] + slope * (t_C - t_grid[4]);
    } else {
        d_g_cm3 = interp_1d(t_grid.data(), rho_grid.data(), 5, t_C);
    }

    return std::max(d_g_cm3 * 1000.0, 500.0);
}

double calculate_caro_density(
    double wt_acid, double T_K, double wt_peroxide, double wt_caro
) noexcept {
    double w_s = std::max(wt_acid, 0.0) / 100.0;
    double w_p = std::max(wt_peroxide, 0.0) / 100.0;
    double w_c = std::max(wt_caro, 0.0) / 100.0;
    const double w_sum = w_s + w_p + w_c;
    const double w_sol = std::min(w_sum, 0.9999);
    if (w_sol <= 1e-12) {
        return calculate_h2so4_density(0.0, T_K);
    }
    if (w_sum > 0.9999) {
        const double scale = 0.9999 / w_sum;
        w_s *= scale;
        w_p *= scale;
        w_c *= scale;
    }

    const double wt_backbone = std::min(((w_s + w_c) / std::max(1.0 - w_p, 1e-6)) * 100.0, 100.0);
    const double rho_sw = calculate_h2so4_density(wt_backbone, T_K);
    const double rho_pw = calculate_h2o2_density(100.0, T_K);
    const double rho_caro_pure = std::max(1740.0 - 0.95 * (T_K - 298.15), 1350.0);
    const double rho_s_pure = std::max(calculate_h2so4_density(100.0, T_K), 1400.0);

    const double v_spec =
        ((1.0 - w_p) / rho_sw)
        + (w_p / rho_pw)
        + w_c * ((1.0 / rho_caro_pure) - (1.0 / rho_s_pure));
    return 1.0 / std::max(v_spec, 1e-5);
}

ExcessVolumeResult calculate_h2o2_excess_volume(double wt_percent, double temperature_kelvin) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    const double n_p = w / MW_G_H2O2;
    const double n_w = (1.0 - w) / 18.01528;
    const double x_p = (n_p + n_w) > 0.0 ? (n_p / (n_p + n_w)) : 0.0;
    const double x_w = 1.0 - x_p;

    const double d_mix = calculate_h2o2_density(wt_percent, temperature_kelvin) / 1000.0;
    const double d_w0 = calculate_h2o2_density(0.0, temperature_kelvin) / 1000.0;
    const double d_p0 = calculate_h2o2_density(100.0, temperature_kelvin) / 1000.0;

    const double M_avg = x_w * 18.01528 + x_p * MW_G_H2O2;
    const double V_m = M_avg / d_mix;
    const double V_id = x_w * (18.01528 / d_w0) + x_p * (MW_G_H2O2 / d_p0);
    const double V_E = V_m - V_id;
    const double theta_pct = -100.0 * V_E / V_id;
    return ExcessVolumeResult{x_p, V_m, V_id, V_E, theta_pct};
}

double get_surface_tension(
    double T_K, double wt_percent, AcidModel model, double wt_peroxide
) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    const double dT = T_K - 298.15;

    if (model == AcidModel::H2O2) {
        const double sigma_298 = 0.07199 * (1.0 - w) + 0.07970 * w - 0.00320 * w * (1.0 - w);
        const double dsigma_dT = -(1.55e-4 * (1.0 - w) + 1.45e-4 * w);
        return std::max(sigma_298 + dsigma_dT * dT, 0.005);
    }

    if (model == AcidModel::HF) {
        const double sigma_298 = 0.07199 * std::pow(1.0 - w, 1.35) + 0.00840 * w;
        const double dsigma_dT = -(1.55e-4 * (1.0 - w) + 0.78e-4 * w);
        return std::max(sigma_298 + dsigma_dT * dT, 0.003);
    }

    if (model == AcidModel::CARO) {
        const double wp = clamp_val(wt_peroxide / 100.0, 0.0, 0.95);
        const double ws_rel = clamp_val(w / std::max(1.0 - wp, 1e-6), 0.0, 1.0);
        const double sig_s = get_surface_tension(T_K, ws_rel * 100.0, AcidModel::H2SO4, 0.0);
        const double sig_p = get_surface_tension(T_K, 100.0, AcidModel::H2O2, 0.0);
        return std::max((1.0 - wp) * sig_s + wp * sig_p, 0.008);
    }

    const double sigma_298 =
        0.07199 * (1.0 - w) + 0.05250 * w + 0.06400 * w * (1.0 - w) * (1.0 - 0.45 * w);
    const double dsigma_dT = -(1.55e-4 * (1.0 - w) + 0.72e-4 * w);
    return std::max(sigma_298 + dsigma_dT * dT, 0.008);
}

SiliconWaferProperties get_silicon_wafer_properties(double T_K, double thickness_m) noexcept {
    const double T_eff = clamp_val(T_K, 220.0, 1200.0);
    constexpr double rho_si = 2329.0;
    const double k_si = 148.0 * std::pow(300.0 / T_eff, 1.30);
    double cp_si =
        712.0 + 0.245 * (T_eff - 298.15) - (1.48e7 / (T_eff * T_eff)) + (1.48e7 / (298.15 * 298.15));
    cp_si = clamp_val(cp_si, 500.0, 1050.0);
    return SiliconWaferProperties{
        rho_si, k_si, cp_si, k_si / (rho_si * cp_si), thickness_m, 0.67
    };
}

double get_wafer_contact_angle_deg(
    std::string_view surface_state,
    AcidModel model,
    double wt_percent,
    double T_K,
    double wt_peroxide,
    std::optional<double> contact_angle_deg
) noexcept {
    if (contact_angle_deg.has_value()) {
        return clamp_val(*contact_angle_deg, 1.0, 150.0);
    }

    const double sigma = get_surface_tension(T_K, wt_percent, model, wt_peroxide);
    const std::string state = lower_trim(surface_state);
    if (state == "hydrophobic" || state == "sih" || state == "hf_last" || state == "bare_si") {
        constexpr double sigma_c = 0.0240;
        const double b_sih = (1.0 - std::cos(78.0 * PI_VAL / 180.0)) / (0.07199 - sigma_c);
        const double cos_th = clamp_val(1.0 - b_sih * std::max(sigma - sigma_c, 0.0), -0.60, 0.996);
        return std::acos(cos_th) * (180.0 / PI_VAL);
    }

    const double cos_th = clamp_val(1.0 - 0.42 * std::max(sigma - 0.020, 0.0), 0.960, 0.998);
    return std::acos(cos_th) * (180.0 / PI_VAL);
}

double get_liquid_thermal_conductivity(double T_K, double wt_percent, AcidModel model) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    const double dT = T_K - 298.15;
    double k_water = 0.606 + 0.0012 * dT - 5e-6 * (dT * dT);
    k_water = clamp_val(k_water, 0.45, 0.69);

    double k_acid = 0.0;
    if (model == AcidModel::HF) {
        k_acid = 0.25 - 0.0005 * dT;
    } else if (model == AcidModel::H2O2) {
        k_acid = 0.560 + 0.0007 * dT;
    } else {
        k_acid = 0.335 + 0.00025 * dT;
    }
    return (1.0 - w) * k_water + w * k_acid - 0.08 * w * (1.0 - w);
}

double get_liquid_cp(double T_K, double wt_percent, AcidModel model) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    constexpr double Cp_water = 4184.0;
    double Cp_acid = 0.0;
    double excess_cp = 0.0;

    if (model == AcidModel::HF) {
        Cp_acid = 2550.0 + 2.5 * (T_K - 298.15);
        excess_cp = -650.0 * w * (1.0 - w);
    } else if (model == AcidModel::H2O2) {
        Cp_acid = 2628.0 + 1.8 * (T_K - 298.15);
        excess_cp = -115.0 * w * (1.0 - w);
    } else if (model == AcidModel::CARO) {
        return calculate_h2so4_excess_enthalpy(wt_percent, T_K, true).Cp_J_kg_K;
    } else {
        Cp_acid = 1380.0 + 1.85 * (T_K - 298.15);
        excess_cp = -650.0 * w * (1.0 - w);
    }
    return std::max((1.0 - w) * Cp_water + w * Cp_acid + excess_cp, 1000.0);
}

double get_thermal_properties(double T_K, double wt_percent, AcidModel model) noexcept {
    const double k_mix = get_liquid_thermal_conductivity(T_K, wt_percent, model);
    const double Cp_mix = get_liquid_cp(T_K, wt_percent, model);
    double rho_mix = 0.0;
    if (model == AcidModel::HF) {
        rho_mix = calculate_hf_density(wt_percent, T_K);
    } else if (model == AcidModel::H2O2) {
        rho_mix = calculate_h2o2_density(wt_percent, T_K);
    } else if (model == AcidModel::CARO) {
        rho_mix = calculate_caro_density(wt_percent, T_K);
    } else {
        rho_mix = calculate_h2so4_density(wt_percent, T_K);
    }
    return k_mix / (rho_mix * Cp_mix);
}

double get_liquid_viscosity(double T_K, double wt_percent, AcidModel model) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    const double T_C = T_K - 273.15;
    const double mu_water = 2.414e-5 * std::pow(10.0, 247.8 / std::max(T_K - 140.0, 50.0));

    if (model == AcidModel::HF) {
        const double mu_acid = 2.4e-4 * std::exp(850.0 * ((1.0 / T_K) - (1.0 / 298.15)));
        return std::exp((1.0 - w) * std::log(mu_water) + w * std::log(mu_acid));
    }

    if (model == AcidModel::H2O2) {
        const double mu_h2o2 = 1.155e-3 * std::exp(1690.0 * ((1.0 / T_K) - (1.0 / 298.15)));
        const double ln_mu_excess =
            0.23 * w * (1.0 - w) * (1.0 + 0.45 * w) * (293.15 / std::max(T_K, 250.0));
        const double mu_mix = std::exp((1.0 - w) * std::log(mu_water) + w * std::log(mu_h2o2) + ln_mu_excess);
        return std::max(mu_mix, 1e-4);
    }

    // 96 wt% H2SO4 table on uniform 5 C grid from 25 C to 250 C (46 points)
    double mu_96_mPas = VISC_96_MPAS.front();
    if (T_C <= 25.0) {
        mu_96_mPas = VISC_96_MPAS.front();
    } else if (T_C >= 250.0) {
        mu_96_mPas = VISC_96_MPAS.back();
    } else {
        const double pos = (T_C - 25.0) / 5.0;
        const int idx = std::min(std::max(static_cast<int>(std::floor(pos)), 0), 44);
        const double frac = pos - static_cast<double>(idx);
        mu_96_mPas = VISC_96_MPAS[idx] + frac * (VISC_96_MPAS[idx + 1] - VISC_96_MPAS[idx]);
    }
    const double mu_96 = mu_96_mPas * 1e-3;
    const double w_norm = std::min(w / 0.96, 1.0);
    const double shape_w = std::pow(w_norm, 1.65);
    const double mu_mix = std::exp((1.0 - shape_w) * std::log(mu_water) + shape_w * std::log(mu_96));
    return std::max(mu_mix, 1e-4);
}

double get_liquid_diffusivity(double T_K, double wt_percent, AcidModel model) noexcept {
    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    double D_0_298 = 2.02e-9;

    if (model == AcidModel::HF) {
        constexpr double F_const = 96485.3321;
        constexpr double lam_H = 349.8e-4;
        constexpr double lam_F = 55.4e-4;
        constexpr double lam_HF2 = 75.0e-4;
        const double D_nh_F =
            (2.0 * R_GAS * 298.15 / (F_const * F_const)) * ((lam_H * lam_F) / (lam_H + lam_F));
        const double D_nh_HF2 =
            (2.0 * R_GAS * 298.15 / (F_const * F_const)) * ((lam_H * lam_HF2) / (lam_H + lam_HF2));
        constexpr double D_mol_HF = 1.68e-9;
        const double ion_frac = 0.25 * std::exp(-2.5 * w) + 0.15 * w * (1.0 - w);
        D_0_298 = ion_frac * (0.5 * D_nh_F + 0.5 * D_nh_HF2) + (1.0 - ion_frac) * D_mol_HF;
    } else if (model == AcidModel::H2O2) {
        D_0_298 = 1.54e-9 * (1.0 - 0.12 * w);
    }

    constexpr double mu_water_298 = 8.90e-4;
    const double mu_L = get_liquid_viscosity(T_K, wt_percent, model);
    const double D_L = D_0_298 * (T_K / 298.15) * std::pow(mu_water_298 / mu_L, 0.85);
    return clamp_val(D_L, 1e-11, 2e-8);
}

double get_liquid_ionic_conductivity(
    double T_K,
    double wt_percent,
    const double* x_speciation,
    std::size_t n_spec,
    std::optional<double> density_kg_m3,
    AcidModel model
) noexcept {
    double rho = 0.0;
    if (density_kg_m3.has_value()) {
        rho = *density_kg_m3;
    } else if (model == AcidModel::HF) {
        rho = calculate_hf_density(wt_percent, T_K);
    } else if (model == AcidModel::H2O2) {
        rho = calculate_h2o2_density(wt_percent, T_K);
    } else {
        rho = calculate_h2so4_density(wt_percent, T_K);
    }

    const double mu_L = get_liquid_viscosity(T_K, wt_percent, model);
    constexpr double mu_ref = 8.90e-4;

    if (x_speciation != nullptr && n_spec > 0) {
        double sum_x = 0.0;
        for (std::size_t i = 0; i < n_spec; ++i) sum_x += x_speciation[i];
        sum_x = std::max(sum_x, 1e-30);

        if (model == AcidModel::H2SO4 && n_spec >= 8) {
            constexpr std::array<double, 8> M_vec = {
                18.015e-3, 98.079e-3, 19.018e-3, 97.071e-3,
                96.063e-3, 37.038e-3, 80.066e-3, 178.142e-3
            };
            std::array<double, 8> xs{};
            double avg_M = 0.0;
            for (int i = 0; i < 8; ++i) {
                xs[i] = x_speciation[i] / sum_x;
                avg_M += xs[i] * M_vec[i];
            }
            const double c_tot = rho / std::max(avg_M, 1e-6);
            const double water_hop_factor = 0.06 + 0.94 * std::pow(xs[0] + 0.35 * xs[5], 0.65);
            const double arrhenius_scale = std::pow(mu_ref / mu_L, 0.78) * (1.0 + 0.016 * (T_K - 298.15));
            const double mobility_scale = arrhenius_scale * water_hop_factor;
            const double kappa =
                c_tot * (xs[2] * 0.03496 + xs[5] * 0.02500 + xs[3] * 0.00520 + 4.0 * xs[4] * (0.01600 / 2.0))
                * mobility_scale;
            return std::max(kappa, 0.01);
        }

        if (model == AcidModel::HF && n_spec >= 6) {
            constexpr std::array<double, 6> M_vec = {
                18.015e-3, 20.006e-3, 1.008e-3, 18.998e-3, 39.004e-3, 59.010e-3
            };
            std::array<double, 6> xs{};
            double avg_M = 0.0;
            for (int i = 0; i < 6; ++i) {
                xs[i] = x_speciation[i] / sum_x;
                avg_M += xs[i] * M_vec[i];
            }
            const double c_tot = rho / std::max(avg_M, 1e-6);
            const double mobility_scale = std::pow(mu_ref / mu_L, 0.75) * (1.0 + 0.015 * (T_K - 298.15));
            const double kappa =
                c_tot * (xs[2] * 0.03496 + xs[3] * 0.00554 + xs[4] * 0.00750 + xs[5] * 0.00600)
                * mobility_scale;
            return std::max(kappa, 0.01);
        }

        if (model == AcidModel::H2O2 && n_spec >= 6) {
            constexpr std::array<double, 6> M_vec = {
                18.015e-3, 34.0147e-3, 19.018e-3, 33.0067e-3, 17.0073e-3, 35.0227e-3
            };
            std::array<double, 6> xs{};
            double avg_M = 0.0;
            for (int i = 0; i < 6; ++i) {
                xs[i] = x_speciation[i] / sum_x;
                avg_M += xs[i] * M_vec[i];
            }
            const double c_tot = rho / std::max(avg_M, 1e-6);
            const double mobility_scale = std::pow(mu_ref / mu_L, 0.80) * (1.0 + 0.016 * (T_K - 298.15));
            const double kappa =
                c_tot * (xs[2] * 0.03496 + xs[3] * 0.00550 + xs[4] * 0.01980 + xs[5] * 0.02200)
                * mobility_scale;
            return std::max(kappa, 1e-7);
        }
    }

    const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
    if (model == AcidModel::H2O2) {
        const double kappa_298 = 3.5e-4 * w * (1.0 - w) + 5.5e-6;
        return std::max(kappa_298 * (1.0 + 0.018 * (T_K - 298.15)), 1e-7);
    }
    const double kappa_298 = 380.0 * w * std::pow(1.0 - 0.92 * w, 1.8) + 8.5 * (w * w) * (1.0 - w);
    return std::max(kappa_298 * (1.0 + 0.018 * (T_K - 298.15)), 0.01);
}

GasProperties get_gas_properties(double T_K, double P_Pa) noexcept {
    constexpr double M_air = 0.02896;
    const double rho_g = (P_Pa * M_air) / (R_GAS * T_K);
    const double mu_g = 1.716e-5 * std::pow(T_K / 273.15, 1.5) * ((273.15 + 110.4) / (T_K + 110.4));
    const double nu_g = mu_g / std::max(rho_g, 1e-6);
    const double Cp_g = 1006.0 + 0.05 * (T_K - 298.15);
    const double k_g = 0.0241 * std::pow(T_K / 273.15, 0.82);
    const double Pr_g = (Cp_g * mu_g) / k_g;
    return GasProperties{rho_g, mu_g, nu_g, k_g, Cp_g, Pr_g};
}

std::pair<double, double> calculate_pure_pr_parameters(
    double T, double Tc, double Pc, double omega
) noexcept {
    const double Tr = T / Tc;
    const double m = 0.37464 + 1.54226 * omega - 0.26992 * (omega * omega);
    const double one_plus = 1.0 + m * (1.0 - std::sqrt(Tr));
    const double alpha = one_plus * one_plus;
    const double a_pure = 0.45724 * (R_GAS * R_GAS * Tc * Tc / Pc) * alpha;
    const double b_pure = 0.07780 * (R_GAS * Tc / Pc);
    return {a_pure, b_pure};
}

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
) noexcept {
    if (N == 0 || N > 8) return;
    std::array<double, 8> pure_a{};
    std::array<double, 8> pure_b{};
    for (std::size_t i = 0; i < N; ++i) {
        auto [ai, bi] = calculate_pure_pr_parameters(T, Tc_list[i], Pc_list[i], omega_list[i]);
        pure_a[i] = ai;
        pure_b[i] = bi;
    }

    double amix = 0.0;
    double bmix = 0.0;
    std::array<std::array<double, 8>, 8> aij_mat{};
    for (std::size_t i = 0; i < N; ++i) {
        bmix += y[i] * pure_b[i];
        for (std::size_t j = 0; j < N; ++j) {
            const double kij_val = (kij_flat != nullptr) ? kij_flat[i * N + j] : 0.0;
            aij_mat[i][j] = std::sqrt(pure_a[i] * pure_a[j]) * (1.0 - kij_val);
            amix += y[i] * y[j] * aij_mat[i][j];
        }
    }

    const double A = amix * P / (R_GAS * R_GAS * T * T);
    const double B = bmix * P / (R_GAS * T);

    const CubicRealRoots roots = solve_cubic_monic_real(
        -(1.0 - B),
        A - 2.0 * B - 3.0 * B * B,
        -(A * B - B * B - B * B * B)
    );
    const double Z = roots.roots[roots.count - 1];
    const double sqrt2 = std::sqrt(2.0);
    const double term_log_Z_B = std::log(std::max(Z - B, 1e-10));
    const double term_log_fraction = std::log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B));

    for (std::size_t i = 0; i < N; ++i) {
        double sum_y_aij = 0.0;
        for (std::size_t j = 0; j < N; ++j) {
            sum_y_aij += y[j] * aij_mat[i][j];
        }
        const double term1 = (pure_b[i] / bmix) * (Z - 1.0);
        const double bracket = (2.0 * sum_y_aij / amix) - (pure_b[i] / bmix);
        const double term3 = (A / (2.0 * sqrt2 * B)) * bracket * term_log_fraction;
        phi_out[i] = std::exp(term1 - term_log_Z_B - term3);
    }
}

double get_psat_hf(double T_system) noexcept {
    constexpr double A = 6.193484;
    constexpr double B = 2530.1363;
    constexpr double C = 116.03495;
    const double log10_P_bar = A - (B / (T_system + C));
    return std::pow(10.0, log10_P_bar) * 100000.0;
}

double get_psat_h2o2(double T_system, std::string_view correlation) noexcept {
    double log10_P_mmHg = 0.0;
    if (correlation == "manatt") {
        log10_P_mmHg = 30.98269 - (3622.309 / T_system) - 7.75652 * std::log10(T_system) + 0.00195838 * T_system;
    } else {
        log10_P_mmHg = 44.5760 - (4025.3 / T_system) - 12.996 * std::log10(T_system) + 0.0046055 * T_system;
    }
    return std::pow(10.0, log10_P_mmHg) * 133.322368;
}

double calculate_h2o2_decomposition_rate(
    double T_system, double wt_percent, std::string_view mode
) noexcept {
    constexpr double A_foust = 728.0;
    constexpr double Ea_foust = 45100.0;
    const double k_base = A_foust * std::exp(-Ea_foust / (R_GAS * T_system));

    if (mode == "pH_dependent_inczedy") {
        const double w = clamp_val(wt_percent / 100.0, 0.0, 1.0);
        const double ho2_factor = 0.25 + 3.2 * std::pow(w, 1.2) * std::pow(1.0 - w, 0.85);
        return k_base * ho2_factor;
    }
    if (mode == "stabilized_semiconductor") {
        return k_base * 1e-3;
    }
    return k_base;
}

HFVaporAssociationResult calculate_hf_vapor_association(
    double T_K, double P_Pa, double y_hf
) noexcept {
    const double T = T_K;
    const double P_bar = std::max(P_Pa * 1e-5, 1e-12);
    const double y_A = clamp_val(y_hf, 0.0, 1.0);

    if (y_A <= 1e-12) {
        return HFVaporAssociationResult{
            1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, {1.0, 0.0, 0.0, 0.0}, 20.0063
        };
    }

    const double ln_K =
        4174.107 / T
        + 33.6226 * std::log(T)
        - 0.1846 * T
        + 0.0001304 * (T * T)
        - 164.1108;
    const double K_dim = std::exp(ln_K);

    constexpr double kappa = 4.665;
    constexpr double f0 = 1.0;
    constexpr double f1 = kappa;
    constexpr double f2 = (kappa * kappa) / 2.0;
    constexpr double f3 = (kappa * kappa * kappa) / 6.0;
    constexpr double f4 = (kappa * kappa * kappa * kappa) / 24.0;
    constexpr double f5 = (kappa * kappa * kappa * kappa * kappa) / 120.0;
    constexpr double f6 = (kappa * kappa * kappa * kappa * kappa * kappa) / 720.0;

    const double K_dim_5 = K_dim * K_dim * K_dim * K_dim * K_dim;
    const double K_dim_7 = K_dim_5 * K_dim * K_dim;
    const double K2 = f0 * K_dim;
    const double K6 = (f0 * f1 * f2 * f3 * f4) * K_dim_5;
    const double K8 = (f0 * f1 * f2 * f3 * f4 * f5 * f6) * K_dim_7;

    const double P_bar_5 = P_bar * P_bar * P_bar * P_bar * P_bar;
    const double P_bar_7 = P_bar_5 * P_bar * P_bar;

    auto max_fn = [&](double z) noexcept {
        const double z2p = z * z;
        const double z6p = z2p * z2p * z2p;
        const double z8p = z6p * z2p;
        return z + K2 * P_bar * z2p + K6 * P_bar_5 * z6p + K8 * P_bar_7 * z8p - 1.0;
    };

    double z1_max = 1.0;
    brentq_solve(max_fn, 0.0, 1.0, z1_max);

    double z1 = z1_max;
    if (y_A < 1.0 - 1e-12) {
        auto res_fn = [&](double z) noexcept {
            const double z2p = z * z;
            const double z6p = z2p * z2p * z2p;
            const double z8p = z6p * z2p;
            const double z2 = K2 * P_bar * z2p;
            const double z6 = K6 * P_bar_5 * z6p;
            const double z8 = K8 * P_bar_7 * z8p;
            const double S_true = z + z2 + z6 + z8;
            const double S_HF = z + 2.0 * z2 + 6.0 * z6 + 8.0 * z8;
            return y_A * (1.0 - S_true + S_HF) - S_HF;
        };
        brentq_solve(res_fn, 0.0, z1_max, z1);
    }

    const double z1_2 = z1 * z1;
    const double z1_6 = z1_2 * z1_2 * z1_2;
    const double z1_8 = z1_6 * z1_2;
    const double z2 = K2 * P_bar * z1_2;
    const double z6 = K6 * P_bar_5 * z1_6;
    const double z8 = K8 * P_bar_7 * z1_8;
    const double S_true = z1 + z2 + z6 + z8;
    const double S_HF = z1 + 2.0 * z2 + 6.0 * z6 + 8.0 * z8;
    const double z_h2o = std::max(0.0, 1.0 - S_true);

    const double inv_Z = S_HF + z_h2o;
    const double Z_ch = 1.0 / inv_Z;
    const double phi_hf_ch = z1 / std::max(y_A * Z_ch, 1e-30);
    const double phi_h2o_ch = 1.0 / Z_ch;

    const double s_denom = std::max(S_true, 1e-30);
    const std::array<double, 4> olig_dist = {z1 / s_denom, z2 / s_denom, z6 / s_denom, z8 / s_denom};
    const double MW_eff_hf = 20.0063 * (S_HF / s_denom);

    return HFVaporAssociationResult{
        Z_ch, inv_Z, phi_hf_ch, phi_h2o_ch, z1, z2, z6, z8, z_h2o, olig_dist, MW_eff_hf
    };
}

ZeleznikEnthalpyResult calculate_h2so4_excess_enthalpy(
    double wt_or_x, double T_K, bool input_is_wt
) noexcept {
    const double T = clamp_val(T_K, 250.0, 550.0);
    const double dT = T - 298.15;

    double x1 = 0.0;
    if (input_is_wt) {
        const double w = clamp_val(wt_or_x, 0.0, 100.0) / 100.0;
        const double n1 = w / 98.079;
        const double n2 = (1.0 - w) / 18.01528;
        x1 = clamp_val(n1 / std::max(n1 + n2, 1e-30), 0.0, 1.0);
    } else {
        x1 = clamp_val(wt_or_x, 0.0, 1.0);
    }
    const double x2 = 1.0 - x1;

    double hE_298 = 0.0, dhE_dx1_298 = 0.0;
    eval_zeleznik_spline(ZELEZNIK_SPLINE_HE_C, x1, hE_298, dhE_dx1_298);

    double cp_298 = 0.0, dcp_dx1_298 = 0.0;
    eval_zeleznik_spline(ZELEZNIK_SPLINE_CP_C, x1, cp_298, dcp_dx1_298);

    double dcp_dT_raw = 0.0, ddcp_dx1_dT_raw = 0.0;
    eval_zeleznik_spline(ZELEZNIK_SPLINE_DCP_C, x1, dcp_dT_raw, ddcp_dx1_dT_raw);
    const double dcp_dT = clamp_val(dcp_dT_raw, -0.05, 0.35);
    const double ddcp_dx1_dT = clamp_val(ddcp_dx1_dT_raw, -1.0, 1.0);

    double cp0_w_298 = 0.0, dummy = 0.0;
    double cp0_s_298 = 0.0;
    double dcp0_w_dT = 0.0;
    double dcp0_s_dT = 0.0;
    eval_zeleznik_spline(ZELEZNIK_SPLINE_CP_C, 0.0, cp0_w_298, dummy);
    eval_zeleznik_spline(ZELEZNIK_SPLINE_CP_C, 1.0, cp0_s_298, dummy);
    eval_zeleznik_spline(ZELEZNIK_SPLINE_DCP_C, 0.0, dcp0_w_dT, dummy);
    eval_zeleznik_spline(ZELEZNIK_SPLINE_DCP_C, 1.0, dcp0_s_dT, dummy);

    const double cp_id_298 = x1 * cp0_s_298 + x2 * cp0_w_298;
    const double dcp_id_dx1_298 = cp0_s_298 - cp0_w_298;
    const double dcp_id_dT = x1 * dcp0_s_dT + x2 * dcp0_w_dT;
    const double ddcp_id_dx1_dT = dcp0_s_dT - dcp0_w_dT;

    const double cpE_298 = cp_298 - cp_id_298;
    const double dcpE_dx1_298 = dcp_dx1_298 - dcp_id_dx1_298;
    const double dcpE_dT = dcp_dT - dcp_id_dT;
    const double ddcpE_dx1_dT = ddcp_dx1_dT - ddcp_id_dx1_dT;

    double hE_T = hE_298 + cpE_298 * dT + 0.5 * dcpE_dT * (dT * dT);
    const double dhE_dx1_T = dhE_dx1_298 + dcpE_dx1_298 * dT + 0.5 * ddcpE_dx1_dT * (dT * dT);
    if (x1 <= 1e-14 || x1 >= 1.0 - 1e-14) {
        hE_T = 0.0;
    }

    const double H1_E = hE_T + x2 * dhE_dx1_T;
    const double H2_E = hE_T - x1 * dhE_dx1_T;

    const double cp_mol_T = std::max(cp_298 + dcp_dT * dT, 55.0);
    const double MW_mix_kg = (x1 * 98.079 + x2 * 18.01528) * 1e-3;
    const double cp_kg_T = cp_mol_T / std::max(MW_mix_kg, 1e-6);

    const double wt_out = (x1 * 98.079 / std::max(x1 * 98.079 + x2 * 18.01528, 1e-30)) * 100.0;
    return ZeleznikEnthalpyResult{
        x1, wt_out, hE_T, H1_E, H2_E, cp_mol_T, cp_kg_T, cpE_298 + dcpE_dT * dT
    };
}

double calculate_hammett_H0(double wt_h2so4, double T_K) noexcept {
    const double wt = clamp_val(wt_h2so4, 0.0, 100.0);
    const double T = clamp_val(T_K, 250.0, 600.0);
    const double h0_298 = interp_1d(HAMMETT_WT_GRID.data(), HAMMETT_H0_298.data(), HAMMETT_WT_GRID.size(), wt);
    if (h0_298 < 0.0) {
        return h0_298 * std::pow(298.15 / T, 0.82);
    }
    return h0_298;
}

double calculate_o2_solubility_h2so4(double wt_h2so4, double T_K, double P_O2_Pa) noexcept {
    const double T = clamp_val(T_K, 273.15, 550.0);
    const double P_atm = std::max(P_O2_Pa / 101325.0, 0.0);
    const double c0_w = 1.26e-3 * std::exp((-12000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double w = clamp_val(wt_h2so4, 0.0, 100.0) / 100.0;
    const double salting_factor = std::exp(-1.55 * w * (1.0 - 0.38 * (w * w)));
    return std::max(c0_w * salting_factor * P_atm, 1e-9);
}

CaroKineticsResult calculate_caro_kinetics_and_radicals(
    double T_K,
    double c_H2SO4_M,
    double c_H2O2_M,
    double c_Caro_M,
    double c_H2O_M,
    double wt_h2so4_eq,
    std::optional<double> K_eq_app,
    double pH_eff,
    double trace_metal_ppm
) noexcept {
    const double T = clamp_val(T_K, 260.0, 600.0);
    const double cS = std::max(c_H2SO4_M, 0.0);
    const double cP = std::max(c_H2O2_M, 0.0);
    const double cC = std::max(c_Caro_M, 0.0);
    const double cW = std::max(c_H2O_M, 1e-9);
    const double wt_eq = clamp_val(wt_h2so4_eq, 0.0, 100.0);

    const double H0 = calculate_hammett_H0(wt_eq, T);
    const double acid_drive =
        std::pow(10.0, 0.48 * std::max(-H0 - 4.0, 0.0))
        / (1.0 + 0.02 * std::pow(10.0, 0.48 * std::max(-H0 - 9.2, 0.0)));
    const double arr_form = std::exp((-56500.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double k_f = 1.65e-5 * acid_drive * arr_form;

    double K_eq_val = 0.0;
    if (K_eq_app.has_value()) {
        K_eq_val = *K_eq_app;
    } else {
        K_eq_val = std::pow(10.0, -1.92 + 0.187 * std::min(cS, 18.0))
            * std::exp((-5720.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    }
    const double K_eq_eff = std::max(K_eq_val, 1e-8);
    const double k_b = k_f / K_eq_eff;

    const double r_form_fwd = k_f * cS * cP;
    const double r_form_rev = k_b * cC * cW;
    const double r_caro_net = r_form_fwd - r_form_rev;

    const double f_mol_caro = 1.0 / (1.0 + std::pow(10.0, 9.3 + H0));
    double k_hom_C = (2.8e-9 + 1.4e-8 * f_mol_caro) * std::exp((-106000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    if (trace_metal_ppm > 0.0) {
        k_hom_C *= (1.0 + 0.35 * trace_metal_ppm);
    }
    const double r_hom_C = k_hom_C * cC;

    const double k_hom_P = 3.2e-8 * std::exp((-92000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double acid_p_factor = 1.0 + 0.18 * std::pow(10.0, 0.35 * std::max(-H0 - 6.5, 0.0));
    double k_dec_P = (1.8e-7 * acid_p_factor) * std::exp((-82000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    if (trace_metal_ppm > 0.0) {
        k_dec_P *= (1.0 + 0.80 * trace_metal_ppm);
    }
    const double r_hom_P = k_hom_P * cP;
    const double r_dec_P_total = (k_hom_P + k_dec_P) * cP;

    const double k_cross = 2.4e-4 * (1.0 + 2.5 * f_mol_caro) * std::exp((-68000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double r_cross = k_cross * cC * cP;

    const double pKa2_T = 9.40 - 0.012 * (T - 298.15);
    const double ratio_so5_hso5 = std::pow(10.0, clamp_val(pH_eff - pKa2_T, -25.0, 2.0));
    const double c_HSO5_est = cC / (1.0 + ratio_so5_hso5);
    const double c_SO5_est = c_HSO5_est * ratio_so5_hso5;
    const double k_BE = 0.041 * std::exp((-45200.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double r_BE = k_BE * c_HSO5_est * c_SO5_est;

    const double r_O2_gen = 0.5 * r_dec_P_total + 0.5 * r_hom_C + 1.0 * r_cross + 1.0 * r_BE;

    const double arr_diff = std::exp((-14000.0 / R_GAS) * ((1.0 / T) - (1.0 / 298.15)));
    const double k_OH_P = 2.7e7 * arr_diff;
    const double k_OH_C = 1.7e7 * arr_diff;
    const double k_OH_HSO4 = 4.7e5 * arr_diff;
    const double k_SO4_P = 1.2e7 * arr_diff;
    const double k_SO4_C = 1.0e5 * arr_diff;
    const double k_SO4_W = 25.0 * arr_diff;
    const double k_term_rad = 5.0e8 * arr_diff;

    const double R_init_OH = 2.0 * r_hom_P + r_hom_C;
    const double R_init_SO4 = r_hom_C;
    const double R_init_tot = R_init_OH + R_init_SO4;

    const double term_floor = std::sqrt(std::max(2.0 * k_term_rad * R_init_tot, 1e-30));
    const double sink_OH = k_OH_P * cP + k_OH_C * cC + k_OH_HSO4 * cS + term_floor + 1e2;
    const double c_OH_rad = R_init_OH / sink_OH;

    const double R_prod_SO4 = R_init_SO4 + (k_OH_HSO4 * cS) * c_OH_rad;
    const double sink_SO4 = k_SO4_P * cP + k_SO4_C * cC + k_SO4_W * std::min(cW / 55.5, 1.0) + term_floor + 20.0;
    const double c_SO4_rad = R_prod_SO4 / sink_SO4;

    const double R_prod_HO2 =
        (k_OH_P * c_OH_rad + k_SO4_P * c_SO4_rad) * cP
        + (k_OH_C * c_OH_rad + k_SO4_C * c_SO4_rad) * cC;
    const double k_t_HO2 = 8.3e5 * arr_diff;
    const double c_HO2_rad = std::sqrt(std::max(R_prod_HO2 / std::max(2.0 * k_t_HO2, 1.0), 0.0));

    constexpr double k_quench_1O2 = 2.5e5;
    const double c_1O2 = (r_cross + r_BE) / k_quench_1O2;

    return CaroKineticsResult{
        k_f, k_b, r_form_fwd, r_form_rev, r_caro_net, r_hom_C, r_hom_P,
        r_dec_P_total, r_cross, r_BE, r_O2_gen, R_init_tot,
        c_OH_rad, c_SO4_rad, c_HO2_rad, c_1O2, H0, f_mol_caro
    };
}

std::array<double, 3> D_ij(double T, double P, AcidModel model) noexcept {
    CompIndex acid_idx = CompIndex::H2SO4;
    if (model == AcidModel::HF) acid_idx = CompIndex::HF;
    else if (model == AcidModel::H2O2) acid_idx = CompIndex::H2O2;
    else if (model == AcidModel::CARO) acid_idx = CompIndex::CARO;

    const CompEntry& air_info = COMP_DATA[static_cast<int>(CompIndex::Air)];
    const CompEntry& acid_info = COMP_DATA[static_cast<int>(acid_idx)];
    const CompEntry& h2o_info = COMP_DATA[static_cast<int>(CompIndex::H2O)];

    const std::array<double, 3> M_g = {air_info.MW_g_mol, acid_info.MW_g_mol, h2o_info.MW_g_mol};
    const std::array<double, 3> v_cbrt = {
        std::cbrt(air_info.dif_vol),
        std::cbrt(acid_info.dif_vol),
        std::cbrt(h2o_info.dif_vol)
    };

    const double T175 = std::pow(T, 1.75);
    const double P_atm = P / 101325.0;

    auto pair_d = [&](int i, int j) noexcept {
        const double m_term = std::sqrt((1.0 / M_g[i]) + (1.0 / M_g[j]));
        const double v_sum = v_cbrt[i] + v_cbrt[j];
        return (1e-3 * T175 * m_term) / (P_atm * (v_sum * v_sum));
    };

    return {pair_d(0, 1), pair_d(0, 2), pair_d(1, 2)};
}

std::array<double, 3> Dif_imix(
    const std::array<double, 3>& y, double T, double P_tot, AcidModel model
) noexcept {
    std::array<double, 3> Dij = D_ij(T, P_tot, model);
    Dij[0] *= 1e-4;
    Dij[1] *= 1e-4;
    Dij[2] *= 1e-4;

    std::array<double, 3> D_imix{};
    const double denom_0 = y[1] / Dij[0] + y[2] / Dij[1];
    D_imix[0] = (denom_0 > 1e-30) ? ((1.0 - y[0]) / denom_0) : Dij[1];

    const double denom_1 = y[0] / Dij[0] + y[2] / Dij[2];
    D_imix[1] = (denom_1 > 1e-30) ? ((1.0 - y[1]) / denom_1) : Dij[0];

    const double denom_2 = y[0] / Dij[1] + y[1] / Dij[2];
    D_imix[2] = (denom_2 > 1e-30) ? ((1.0 - y[2]) / denom_2) : Dij[1];

    return D_imix;
}

double get_latent_heat_vaporization(std::string_view component, double T_K) noexcept {
    double dh_ref = 40683.0, t_ref = 373.20, tc = 647.13, n_exp = 0.3106;
    if (component == "H2SO4") {
        dh_ref = 85000.0; t_ref = 298.15; tc = 925.00; n_exp = 0.3800;
    } else if (component == "SO3") {
        dh_ref = 40679.0; t_ref = 318.00; tc = 490.85; n_exp = 0.3633;
    } else if (component == "HF") {
        dh_ref = 30250.0; t_ref = 292.66; tc = 461.15; n_exp = 0.3700;
    } else if (component == "H2O2") {
        dh_ref = 51630.0; t_ref = 298.15; tc = 730.15; n_exp = 0.3500;
    } else if (component == "H2SO5" || component == "CARO") {
        dh_ref = 74000.0; t_ref = 298.15; tc = 860.00; n_exp = 0.3700;
    }
    const double tr_num = std::max(1.0 - T_K / tc, 0.02);
    const double tr_den = std::max(1.0 - t_ref / tc, 0.02);
    return dh_ref * std::pow(tr_num / tr_den, n_exp);
}

} // namespace acid_vle
