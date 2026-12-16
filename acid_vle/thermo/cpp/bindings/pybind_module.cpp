#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <omp.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "acid_vle/activity_enrtl.hpp"
#include "acid_vle/activity_helpers.hpp"
#include "acid_vle/activity_model.hpp"
#include "acid_vle/activity_parameters_gen.hpp"
#include "acid_vle/activity_pdh.hpp"
#include "acid_vle/constants_gen.hpp"
#include "acid_vle/gas_phase.hpp"
#include "acid_vle/properties.hpp"
#include "acid_vle/reaction.hpp"
#include "acid_vle/utils.hpp"
#include "acid_vle/vapour_pressure.hpp"
#include "acid_vle/vle_solver.hpp"

namespace py = pybind11;
using namespace acid_vle;

namespace {

constexpr std::array<const char*, 8> NAMES_H2SO4 = {
    "H2O", "H2SO4", "H3O+", "HSO4-", "SO4--", "H5O2+", "SO3", "H2S2O7"
};
constexpr std::array<const char*, 6> NAMES_HF = {
    "H2O", "HF", "H+", "F-", "HF2-", "H2F3-"
};
constexpr std::array<const char*, 6> NAMES_H2O2 = {
    "H2O", "H2O2", "H3O+", "HO2-", "OH-", "H3O2+"
};
constexpr std::array<const char*, 12> NAMES_CARO = {
    "H2O", "H2SO4", "H2O2", "H2SO5",
    "H3O+", "HSO4-", "SO4--", "H5O2+",
    "SO3", "H2S2O7", "H3O2+", "HSO5-"
};

template <std::size_t N>
py::array_t<double> to_np_array(const std::array<double, N>& arr, std::size_t len = N) {
    py::array_t<double> out(static_cast<py::ssize_t>(len));
    auto ptr = out.mutable_unchecked<1>();
    for (std::size_t i = 0; i < len; ++i) {
        ptr(static_cast<py::ssize_t>(i)) = arr[i];
    }
    return out;
}

py::array_t<double> vec_to_np_array(const std::vector<double>& vec) {
    py::array_t<double> out(static_cast<py::ssize_t>(vec.size()));
    auto ptr = out.mutable_unchecked<1>();
    for (std::size_t i = 0; i < vec.size(); ++i) {
        ptr(static_cast<py::ssize_t>(i)) = vec[i];
    }
    return out;
}

py::dict activity_result_to_dict(const ActivityResult& r, AcidModel model) {
    py::dict d;
    d["ln_gamma"] = to_np_array(r.ln_gamma, r.n_species);
    d["ln_gamma_lc"] = to_np_array(r.ln_gamma_lc, r.n_species);
    d["ln_gamma_pdh"] = to_np_array(r.ln_gamma_pdh, r.n_species);
    d["ln_gamma_born"] = to_np_array(r.ln_gamma_born, r.n_species);
    d["Ix"] = r.Ix;
    d["Aj"] = r.Aj;
    d["density"] = r.density;

    if (model == AcidModel::HF) {
        d["gamma_molal"] = to_np_array(r.gamma_molal);
        d["gamma_pm_stoich"] = r.gamma_pm_stoich;
        d["gamma_pm_mean"] = r.gamma_pm_mean;
        d["phi_osmotic"] = r.phi_osmotic;
        d["pH"] = r.pH;
    } else if (model == AcidModel::H2O2) {
        d["gE_cal_mol"] = r.gE_cal_mol;
        d["hE_cal_mol"] = r.hE_cal_mol;
        d["tsE_cal_mol"] = r.tsE_cal_mol;
        d["gE_J_mol"] = r.gE_J_mol;
        d["hE_J_mol"] = r.hE_J_mol;
        d["tsE_J_mol"] = r.tsE_J_mol;
        d["vE_cm3_mol"] = r.vE_cm3_mol;
        d["contraction_pct"] = r.contraction_pct;
        d["gamma_H2O2_inf"] = r.gamma_H2O2_inf;
        d["K_Henry_M_atm"] = r.K_Henry_M_atm;
        d["pH_true"] = r.pH_true;
        d["pH_apparent"] = r.pH_apparent;
        d["eps_mix"] = r.eps_mix;
    } else if (model == AcidModel::CARO) {
        d["eps_mix"] = r.eps_mix;
        d["c_tot_M"] = r.c_tot_M;
        d["gamma_H2O2_inf_w"] = r.gamma_H2O2_inf_w;
        d["gamma_H2O2_ermakov"] = r.gamma_H2O2_ermakov;
        d["gamma_H2O_ermakov"] = r.gamma_H2O_ermakov;
        d["gamma_ratio_HSO5_HSO4"] = r.gamma_ratio_HSO5_HSO4;
        d["gamma_ratio_H3O2_H3O"] = r.gamma_ratio_H3O2_H3O;
        d["K_Henry_phys_M_atm"] = r.K_Henry_phys_M_atm;
        d["K_Henry_eff_M_atm"] = r.K_Henry_eff_M_atm;
        d["H0_hammett"] = r.H0_hammett;
        d["H_E_J_mol"] = r.H_E_J_mol;
        d["H_H2SO4_E_J_mol"] = r.H_H2SO4_E_J_mol;
        d["H_H2O_E_J_mol"] = r.H_H2O_E_J_mol;
        d["Cp_J_kg_K"] = r.Cp_J_kg_K;
    }
    return d;
}

py::dict hf_assoc_to_dict(const HFVaporAssociationResult& r) {
    py::dict d;
    d["Z_ch"] = r.Z_ch;
    d["inv_Z"] = r.inv_Z;
    d["phi_hf_ch"] = r.phi_hf_ch;
    d["phi_h2o_ch"] = r.phi_h2o_ch;
    d["z_monomer"] = r.z_monomer;
    d["z_dimer"] = r.z_dimer;
    d["z_hexamer"] = r.z_hexamer;
    d["z_octamer"] = r.z_octamer;
    d["z_h2o"] = r.z_h2o;
    d["oligomer_distribution"] = to_np_array(r.oligomer_distribution);
    d["MW_eff_hf"] = r.MW_eff_hf;
    return d;
}

py::dict caro_rxn_to_dict(const CaroRxnEquiResult& r) {
    py::dict d;
    d["K_array"] = to_np_array(r.K_array);
    d["K1_ermakov"] = r.K1_ermakov;
    d["K2_ermakov"] = r.K2_ermakov;
    d["gamma_H2O2_inf_sym"] = r.gamma_H2O2_inf_sym;
    d["Ka2_molal"] = r.Ka2_molal;
    d["dH_caro_rxn_J_mol"] = r.dH_caro_rxn_J_mol;
    return d;
}

} // namespace

PYBIND11_MODULE(acid_vle_cpp, m) {
    m.doc() = "C++17 thermodynamic, speciation, iso-fugacity VLCE, and transport backend (acid_vle_cpp)";

    m.def("parameter_sha256", []() { return std::string(PARAMETER_SHA256); });
    m.def("omp_max_threads", []() { return omp_get_max_threads(); });

    // ==========================================================================
    // 1. Utils & Vapor Pressure & Gas Phase EOS
    // ==========================================================================
    m.def("thickness_to_volof_liquid", &thickness_to_volof_liquid,
          py::arg("thickness"), py::arg("diameter") = 0.30);

    m.def("h2so4_mole_fraction",
          [](double mass_percent, double T_system, double thickness, const std::string& model, double diameter) {
              const auto r = h2so4_mole_fraction(
                  mass_percent, T_system, thickness, parse_acid_model(model), diameter
              );
              py::dict d;
              d["moles_H2SO4"] = r.moles_acid;
              d["moles_H2O"] = r.moles_H2O;
              d["mole_fraction_H2SO4"] = r.mole_fraction_acid;
              d["mole_fraction_H2O"] = r.mole_fraction_H2O;
              d["concentration_H2SO4_M"] = r.concentration_acid_M;
              d["concentration_H2SO4"] = r.concentration_acid_M;
              d["concentration_H2O_M"] = r.concentration_H2O_M;
              d["volume_m3"] = r.volume_m3;
              d["density_kg_m3"] = r.density_kg_m3;
              return d;
          },
          py::arg("mass_percent"),
          py::arg("T_system"),
          py::arg("thickness") = 0.00025,
          py::arg("model") = "H2SO4",
          py::arg("diameter") = 0.30);

    m.def("water_mole_fraction", &water_mole_fraction,
          py::arg("T_K"), py::arg("RH") = 0.01, py::arg("P_total") = 101325.0);
    m.def("reynolds_number_radial", &reynolds_number_radial);
    m.def("scmidt_number", &scmidt_number);

    m.def("antopine_pressure", &antopine_pressure);
    m.def("antoine_pressure_H2O", &antoine_pressure_H2O);
    m.def("get_psat_water", &get_psat_water);
    m.def("get_psat_h2so4_extended", &get_psat_h2so4_extended);
    m.def("get_psat_h20_yaws", &get_psat_h20_yaws);
    m.def("wilsons_equation_k", &wilsons_equation_k);

    m.def("peng_robinson_solve_vm_lnphi",
          [](double T, double P, double amix, double bmix, const std::string& phase) {
              const auto r = peng_robinson_solve_vm_lnphi(T, P, amix, bmix, phase);
              return py::make_tuple(r.Vm, r.Z, r.lnphi);
          },
          py::arg("T"), py::arg("P"), py::arg("amix"), py::arg("bmix"), py::arg("phase") = "liquid");

    m.def("rachford_rice_psi",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> z,
             py::array_t<double, py::array::c_style | py::array::forcecast> K) {
              if (z.ndim() != 1 || K.ndim() != 1 || z.shape(0) != K.shape(0)) {
                  throw std::invalid_argument("The number of components in z and K must be the same.");
              }
              return rachford_rice_psi(z.data(), K.data(), static_cast<std::size_t>(z.shape(0)));
          });

    m.def("get_psat_h2so4_que", &get_psat_h2so4_que);
    m.def("get_psat_so3_que", &get_psat_so3_que);
    m.def("calculate_h2so4_gas_dissociation_kp", &calculate_h2so4_gas_dissociation_kp);

    m.def("calculate_rk_pure_fugacity_coeff",
          [](const std::string& comp, double T_K, double P_Pa) {
              return calculate_rk_pure_fugacity_coeff(parse_rk_component(comp), T_K, P_Pa);
          });

    m.def("calculate_rk_mixture_fugacity_coeffs",
          [](double T_K,
             double P_Pa,
             py::array_t<double, py::array::c_style | py::array::forcecast> y_vec,
             const std::vector<std::string>& components) {
              const std::size_t n_c = components.size();
              if (static_cast<std::size_t>(y_vec.size()) != n_c) {
                  throw std::invalid_argument("y_vec length must match components.");
              }
              std::vector<RKComponent> rk_comps(n_c);
              for (std::size_t i = 0; i < n_c; ++i) rk_comps[i] = parse_rk_component(components[i]);
              py::array_t<double> phi(static_cast<py::ssize_t>(n_c));
              calculate_rk_mixture_fugacity_coeffs_n(
                  T_K, P_Pa, y_vec.data(), rk_comps.data(), n_c, phi.mutable_data()
              );
              return phi;
          },
          py::arg("T_K"),
          py::arg("P_Pa"),
          py::arg("y_vec"),
          py::arg("components") = std::vector<std::string>{"H2SO4", "H2O", "SO3"});

    // ==========================================================================
    // 2. Thermophysical & Transport Properties
    // ==========================================================================
    m.def("calculate_h2so4_density", &calculate_h2so4_density);
    m.def("calculate_hf_density", &calculate_hf_density);
    m.def("calculate_h2o2_density", &calculate_h2o2_density);
    m.def("calculate_caro_density", &calculate_caro_density,
          py::arg("wt_acid"), py::arg("T_K") = 298.15,
          py::arg("wt_peroxide") = 0.0, py::arg("wt_caro") = 0.0);

    m.def("calculate_h2o2_excess_volume", [](double wt_percent, double T_K) {
        const auto r = calculate_h2o2_excess_volume(wt_percent, T_K);
        py::dict d;
        d["x_H2O2"] = r.x_H2O2;
        d["V_m_cm3_mol"] = r.V_m_cm3_mol;
        d["V_id_cm3_mol"] = r.V_id_cm3_mol;
        d["V_E_cm3_mol"] = r.V_E_cm3_mol;
        d["contraction_pct"] = r.contraction_pct;
        return d;
    });

    m.def("get_surface_tension",
          [](double T_K, double wt_percent, const std::string& model, double wt_peroxide) {
              return get_surface_tension(T_K, wt_percent, parse_acid_model(model), wt_peroxide);
          },
          py::arg("T_K"), py::arg("wt_percent"),
          py::arg("model") = "H2SO4", py::arg("wt_peroxide") = 0.0);

    m.def("get_silicon_wafer_properties",
          [](double T_K, double thickness_m) {
              const auto r = get_silicon_wafer_properties(T_K, thickness_m);
              py::dict d;
              d["rho_Si"] = r.rho_Si;
              d["k_Si"] = r.k_Si;
              d["Cp_Si"] = r.Cp_Si;
              d["alpha_Si"] = r.alpha_Si;
              d["thickness_m"] = r.thickness_m;
              d["emissivity_Si"] = r.emissivity_Si;
              return d;
          },
          py::arg("T_K"), py::arg("thickness_m") = 775e-6);

    m.def("get_wafer_contact_angle_deg",
          [](const std::string& surface_state,
             const std::string& model,
             double wt_percent,
             double T_K,
             double wt_peroxide,
             std::optional<double> contact_angle_deg) {
              return get_wafer_contact_angle_deg(
                  surface_state, parse_acid_model(model), wt_percent, T_K, wt_peroxide, contact_angle_deg
              );
          },
          py::arg("surface_state") = "hydrophilic",
          py::arg("model") = "H2SO4",
          py::arg("wt_percent") = 50.0,
          py::arg("T_K") = 298.15,
          py::arg("wt_peroxide") = 0.0,
          py::arg("contact_angle_deg") = py::none());

    m.def("get_liquid_thermal_conductivity",
          [](double T_K, double wt_percent, const std::string& model) {
              return get_liquid_thermal_conductivity(T_K, wt_percent, parse_acid_model(model));
          },
          py::arg("T_K"), py::arg("wt_percent"), py::arg("model") = "H2SO4");

    m.def("get_liquid_cp",
          [](double T_K, double wt_percent, const std::string& model) {
              return get_liquid_cp(T_K, wt_percent, parse_acid_model(model));
          },
          py::arg("T_K"), py::arg("wt_percent"), py::arg("model") = "H2SO4");

    m.def("get_thermal_properties",
          [](double T_K, double wt_percent, const std::string& model) {
              return get_thermal_properties(T_K, wt_percent, parse_acid_model(model));
          },
          py::arg("T_K"), py::arg("wt_percent"), py::arg("model") = "H2SO4");

    m.def("get_liquid_viscosity",
          [](double T_K, double wt_percent, const std::string& model) {
              return get_liquid_viscosity(T_K, wt_percent, parse_acid_model(model));
          },
          py::arg("T_K"), py::arg("wt_percent"), py::arg("model") = "H2SO4");

    m.def("get_liquid_diffusivity",
          [](double T_K, double wt_percent, const std::string& model) {
              return get_liquid_diffusivity(T_K, wt_percent, parse_acid_model(model));
          },
          py::arg("T_K"), py::arg("wt_percent"), py::arg("model") = "H2SO4");

    m.def("get_liquid_ionic_conductivity",
          [](double T_K,
             double wt_percent,
             py::object x_speciation_obj,
             std::optional<double> density_kg_m3,
             const std::string& model) {
              const AcidModel mdl = parse_acid_model(model);
              if (x_speciation_obj.is_none()) {
                  return get_liquid_ionic_conductivity(T_K, wt_percent, nullptr, 0, density_kg_m3, mdl);
              }
              auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(x_speciation_obj);
              return get_liquid_ionic_conductivity(
                  T_K, wt_percent, arr.data(), static_cast<std::size_t>(arr.size()), density_kg_m3, mdl
              );
          },
          py::arg("T_K"),
          py::arg("wt_percent"),
          py::arg("x_speciation") = py::none(),
          py::arg("density_kg_m3") = py::none(),
          py::arg("model") = "H2SO4");

    m.def("get_gas_properties",
          [](double T_K, double P_Pa) {
              const auto r = get_gas_properties(T_K, P_Pa);
              py::dict d;
              d["rho_g"] = r.rho_g;
              d["mu_g"] = r.mu_g;
              d["nu_g"] = r.nu_g;
              d["k_g"] = r.k_g;
              d["Cp_g"] = r.Cp_g;
              d["Pr_g"] = r.Pr_g;
              return d;
          },
          py::arg("T_K"), py::arg("P_Pa") = 101325.0);

    m.def("get_psat_hf", &get_psat_hf);
    m.def("get_psat_h2o2",
          [](double T_system, const std::string& correlation) {
              return get_psat_h2o2(T_system, correlation);
          },
          py::arg("T_system"), py::arg("correlation") = "scatchard");

    m.def("calculate_h2o2_decomposition_rate",
          [](double T_system, double wt_percent, const std::string& mode) {
              return calculate_h2o2_decomposition_rate(T_system, wt_percent, mode);
          },
          py::arg("T_system"), py::arg("wt_percent") = 50.0, py::arg("mode") = "unstabilized_hydrothermal");

    m.def("calculate_hf_vapor_association",
          [](double T_K, double P_Pa, double y_hf) {
              return hf_assoc_to_dict(calculate_hf_vapor_association(T_K, P_Pa, y_hf));
          },
          py::arg("T_K"), py::arg("P_Pa") = 101325.0, py::arg("y_hf") = 1.0);

    m.def("calculate_h2so4_excess_enthalpy",
          [](double wt_or_x, double T_K, bool input_is_wt) {
              const auto r = calculate_h2so4_excess_enthalpy(wt_or_x, T_K, input_is_wt);
              py::dict d;
              d["x_H2SO4"] = r.x_H2SO4;
              d["wt_H2SO4"] = r.wt_H2SO4;
              d["H_E_J_mol"] = r.H_E_J_mol;
              d["H_H2SO4_E_J_mol"] = r.H_H2SO4_E_J_mol;
              d["H_H2O_E_J_mol"] = r.H_H2O_E_J_mol;
              d["Cp_J_mol_K"] = r.Cp_J_mol_K;
              d["Cp_J_kg_K"] = r.Cp_J_kg_K;
              d["Cp_E_J_mol_K"] = r.Cp_E_J_mol_K;
              return d;
          },
          py::arg("wt_or_x"), py::arg("T_K") = 298.15, py::arg("input_is_wt") = true);

    m.def("calculate_hammett_H0", &calculate_hammett_H0,
          py::arg("wt_h2so4"), py::arg("T_K") = 298.15);

    m.def("calculate_o2_solubility_h2so4", &calculate_o2_solubility_h2so4,
          py::arg("wt_h2so4"), py::arg("T_K") = 298.15, py::arg("P_O2_Pa") = 101325.0);

    m.def("calculate_caro_kinetics_and_radicals",
          [](double T_K,
             double c_H2SO4_M,
             double c_H2O2_M,
             double c_Caro_M,
             double c_H2O_M,
             double wt_h2so4_eq,
             std::optional<double> K_eq_app,
             double pH_eff,
             double trace_metal_ppm) {
              const auto r = calculate_caro_kinetics_and_radicals(
                  T_K, c_H2SO4_M, c_H2O2_M, c_Caro_M, c_H2O_M, wt_h2so4_eq,
                  K_eq_app, pH_eff, trace_metal_ppm
              );
              py::dict d;
              d["k_f_M_s"] = r.k_f_M_s;
              d["k_b_M_s"] = r.k_b_M_s;
              d["r_form_fwd_M_s"] = r.r_form_fwd_M_s;
              d["r_form_rev_M_s"] = r.r_form_rev_M_s;
              d["r_caro_net_M_s"] = r.r_caro_net_M_s;
              d["r_hom_Caro_M_s"] = r.r_hom_Caro_M_s;
              d["r_hom_H2O2_M_s"] = r.r_hom_H2O2_M_s;
              d["r_dec_H2O2_M_s"] = r.r_dec_H2O2_M_s;
              d["r_cross_M_s"] = r.r_cross_M_s;
              d["r_BallEdwards_M_s"] = r.r_BallEdwards_M_s;
              d["r_O2_gen_M_s"] = r.r_O2_gen_M_s;
              d["r_radical_init_M_s"] = r.r_radical_init_M_s;
              d["c_OH_rad_M"] = r.c_OH_rad_M;
              d["c_SO4_rad_M"] = r.c_SO4_rad_M;
              d["c_HO2_rad_M"] = r.c_HO2_rad_M;
              d["c_1O2_M"] = r.c_1O2_M;
              d["H0_hammett"] = r.H0_hammett;
              d["f_molecular_H2SO5"] = r.f_molecular_H2SO5;
              return d;
          },
          py::arg("T_K"),
          py::arg("c_H2SO4_M"),
          py::arg("c_H2O2_M"),
          py::arg("c_Caro_M"),
          py::arg("c_H2O_M"),
          py::arg("wt_h2so4_eq"),
          py::arg("K_eq_app") = py::none(),
          py::arg("pH_eff") = -1.0,
          py::arg("trace_metal_ppm") = 0.0);

    m.def("D_ij",
          [](double T, double P, const std::string& model) {
              return to_np_array(D_ij(T, P, parse_acid_model(model)));
          },
          py::arg("T"), py::arg("P"), py::arg("model") = "H2SO4");

    m.def("Dif_imix",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> y,
             double T,
             double P_tot,
             const std::string& model) {
              if (y.size() < 3) throw std::invalid_argument("y must have 3 elements [y_air, y_acid, y_H2O].");
              const std::array<double, 3> y3 = {y.data()[0], y.data()[1], y.data()[2]};
              return to_np_array(Dif_imix(y3, T, P_tot, parse_acid_model(model)));
          },
          py::arg("y"), py::arg("T"), py::arg("P_tot"), py::arg("model") = "H2SO4");

    m.def("get_latent_heat_vaporization",
          [](const std::string& component, double T_K) {
              return get_latent_heat_vaporization(component, T_K);
          },
          py::arg("component"), py::arg("T_K"));

    // ==========================================================================
    // 3. Activity Models & Speciation Solvers
    // ==========================================================================
    m.def("ln_gamma_PDH_molecular", &ln_gamma_PDH_molecular,
          py::arg("Aj"), py::arg("Ix"), py::arg("F") = 14.9, py::arg("T_system") = 298.15);
    m.def("ln_gamma_PDH_ionic", &ln_gamma_PDH_ionic,
          py::arg("Aj"), py::arg("zi"), py::arg("Ix"), py::arg("F") = 14.9,
          py::arg("I0x") = 0.0, py::arg("T_system") = 298.15,
          py::arg("symmetric") = false, py::arg("sum_x_ion") = 0.0);

    m.def("eval_caro_ternary_solvation",
          [](double NS, double NW, double NP, double T_system, const std::string& rk_mode) {
              const auto r = eval_caro_ternary_solvation(NS, NW, NP, T_system, rk_mode);
              return py::make_tuple(r.g0, r.mu_S, r.mu_W, r.mu_P);
          },
          py::arg("NS"), py::arg("NW"), py::arg("NP"), py::arg("T_system"),
          py::arg("rk_mode") = "scatchard_manatt");

    m.def("eNRTL_activity_coefficients",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
             double T_system,
             double P_system,
             double wt,
             double born_scale,
             double mid_range_A,
             const std::string& model,
             const std::string& h2o2_rk_mode) {
              const AcidModel mdl = parse_acid_model(model);
              const auto r = eNRTL_activity_coefficients(
                  x.data(), static_cast<std::size_t>(x.size()),
                  T_system, P_system, wt, born_scale, mid_range_A, mdl, h2o2_rk_mode
              );
              return activity_result_to_dict(r, mdl);
          },
          py::arg("x"),
          py::arg("T_system"),
          py::arg("P_system"),
          py::arg("wt"),
          py::arg("born_scale") = 0.0,
          py::arg("mid_range_A") = 1.0,
          py::arg("model") = "H2SO4",
          py::arg("h2o2_rk_mode") = "scatchard_manatt");

    m.def("rxn_equi",
          [](double T, double suppression_factor) {
              return to_np_array(rxn_equi_default(T, suppression_factor));
          },
          py::arg("T"), py::arg("suppression_factor") = 1.0);

    m.def("calculate_hf_rxn_equi", [](double T) {
        const auto K = calculate_hf_rxn_equi(T);
        return std::vector<double>{K[0], K[1], K[2]};
    });

    m.def("calculate_h2o2_rxn_equi", [](double T) {
        const auto K = calculate_h2o2_rxn_equi(T);
        return std::vector<double>{K[0], K[1], K[2], K[3]};
    });

    m.def("calculate_caro_rxn_equi", [](double T) {
        return caro_rxn_to_dict(calculate_caro_rxn_equi(T));
    });

    m.def("calculate_sulfuric_equilibrium",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> K_vals,
             double n_H2SO4_init,
             double n_H2O_init,
             py::object gamma_array_obj,
             std::optional<double> T_system,
             bool use_activity) {
              if (K_vals.size() < 5) throw std::invalid_argument("K_vals must have 5 elements.");
              const std::array<double, 5> K5 = {
                  K_vals.data()[0], K_vals.data()[1], K_vals.data()[2], K_vals.data()[3], K_vals.data()[4]
              };
              std::array<double, 8> sp{};
              if (gamma_array_obj.is_none()) {
                  sp = calculate_sulfuric_equilibrium(K5, n_H2SO4_init, n_H2O_init, nullptr, T_system, use_activity);
              } else {
                  auto g_arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(gamma_array_obj);
                  if (g_arr.size() < 8) throw std::invalid_argument("gamma_array must have 8 elements.");
                  sp = calculate_sulfuric_equilibrium(
                      K5, n_H2SO4_init, n_H2O_init, g_arr.data(), T_system, use_activity
                  );
              }
              py::dict d;
              for (int i = 0; i < 8; ++i) d[NAMES_H2SO4[i]] = sp[i];
              return d;
          },
          py::arg("K_vals"),
          py::arg("n_H2SO4_init"),
          py::arg("n_H2O_init"),
          py::arg("gamma_array") = py::none(),
          py::arg("T_system") = py::none(),
          py::arg("use_activity") = true);

    m.def("calculate_hf_equilibrium",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> K_vals,
             double m_HF_init,
             double m_H2O_init,
             py::object gamma_array_obj,
             std::optional<double> T_system,
             bool coupled_activity) {
              if (K_vals.size() < 3) throw std::invalid_argument("K_vals must have 3 elements.");
              const std::array<double, 3> K3 = {K_vals.data()[0], K_vals.data()[1], K_vals.data()[2]};
              std::array<double, 6> sp{};
              if (gamma_array_obj.is_none()) {
                  sp = calculate_hf_equilibrium(K3, m_HF_init, m_H2O_init, nullptr, T_system, coupled_activity);
              } else {
                  auto g_arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(gamma_array_obj);
                  if (g_arr.size() < 6) throw std::invalid_argument("gamma_array must have 6 elements.");
                  sp = calculate_hf_equilibrium(
                      K3, m_HF_init, m_H2O_init, g_arr.data(), T_system, coupled_activity
                  );
              }
              py::dict d;
              for (int i = 0; i < 6; ++i) d[NAMES_HF[i]] = sp[i];
              return d;
          },
          py::arg("K_vals"),
          py::arg("m_HF_init"),
          py::arg("m_H2O_init"),
          py::arg("gamma_array") = py::none(),
          py::arg("T_system") = py::none(),
          py::arg("coupled_activity") = true);

    m.def("calculate_h2o2_equilibrium",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> K_vals,
             double n_H2O2_init,
             double n_H2O_init,
             double T_system,
             bool return_molarity) -> py::object {
              if (K_vals.size() < 3) throw std::invalid_argument("K_vals must have >= 3 elements.");
              const std::array<double, 4> K4 = {
                  K_vals.data()[0], K_vals.data()[1], K_vals.data()[2],
                  (K_vals.size() >= 4) ? K_vals.data()[3] : 0.0
              };
              const auto r = calculate_h2o2_equilibrium(K4, n_H2O2_init, n_H2O_init, T_system, return_molarity);
              py::dict spec_d;
              for (int i = 0; i < 6; ++i) spec_d[NAMES_H2O2[i]] = r.spec_moles[i];
              if (!return_molarity) return spec_d;
              py::dict mol_d;
              for (int i = 0; i < 6; ++i) mol_d[NAMES_H2O2[i]] = r.molarity[i];
              return py::make_tuple(spec_d, mol_d);
          },
          py::arg("K_vals"),
          py::arg("n_H2O2_init"),
          py::arg("n_H2O_init"),
          py::arg("T_system") = 298.15,
          py::arg("return_molarity") = false);

    m.def("calculate_caro_equilibrium",
          [](double n_H2SO4_init,
             double n_H2O2_init,
             double n_H2O_init,
             double n_H2SO5_init,
             double T_system,
             bool equilibrate_caro,
             bool use_activity,
             bool return_details) -> py::object {
              const auto r = calculate_caro_equilibrium(
                  n_H2SO4_init, n_H2O2_init, n_H2O_init, n_H2SO5_init,
                  T_system, equilibrate_caro, use_activity, return_details
              );
              py::dict spec_d;
              for (int i = 0; i < 12; ++i) spec_d[NAMES_CARO[i]] = r.x_speciation[i];
              if (!return_details) return spec_d;

              py::dict mol_d;
              for (int i = 0; i < 12; ++i) mol_d[NAMES_CARO[i]] = r.molarity[i];
              py::dict det;
              det["molarity"] = mol_d;
              det["activity"] = activity_result_to_dict(r.activity, AcidModel::CARO);
              det["zeta_caro"] = r.zeta_caro;
              det["SO5--_M"] = r.SO5_dianion_M;
              det["K_info"] = caro_rxn_to_dict(r.K_info);
              det["n_equil_per_input_mol"] = r.n_equil_per_input_mol;
              return py::make_tuple(spec_d, det);
          },
          py::arg("n_H2SO4_init"),
          py::arg("n_H2O2_init"),
          py::arg("n_H2O_init"),
          py::arg("n_H2SO5_init") = 0.0,
          py::arg("T_system") = 298.15,
          py::arg("equilibrate_caro") = true,
          py::arg("use_activity") = true,
          py::arg("return_details") = false);

    // ==========================================================================
    // 4. VLCE Flash, Interfacial VLE, Bubble-Point & T-x-y Solvers
    // ==========================================================================
    m.def("evaluate_thermo_state",
          [](double x_acid,
             double x_water,
             double y_acid,
             double y_water,
             double T_system,
             double P_system,
             const std::string& model,
             bool interfacial) {
              const auto r = evaluate_thermo_state(
                  x_acid, x_water, y_acid, y_water, T_system, P_system, parse_acid_model(model), interfacial
              );
              py::dict d;
              d["f_L_acid"] = r.f_L_acid;
              d["f_L_H2O"] = r.f_L_H2O;
              d["f_L_H2SO4_molecular"] = r.f_L_H2SO4_molecular;
              d["f_L_SO3"] = r.f_L_SO3;
              d["gamma_acid"] = r.gamma_acid;
              d["gamma_H2O"] = r.gamma_H2O;
              d["x_free_acid"] = r.x_free_acid;
              d["x_free_H2O"] = r.x_free_H2O;
              d["P_sat_acid"] = r.P_sat_acid;
              d["P_sat_H2O"] = r.P_sat_H2O;
              d["phi_gas"] = to_np_array(r.phi_gas);
              if (r.has_hf_assoc) {
                  d["vapor_association"] = hf_assoc_to_dict(r.hf_assoc);
              } else if (r.has_h2so4_dissoc) {
                  py::dict va;
                  va["f_L_H2SO4_molecular"] = r.f_L_H2SO4_molecular;
                  va["f_L_SO3"] = r.f_L_SO3;
                  va["phi_SO3"] = r.phi_SO3;
                  va["Kp_dissociation_Pa"] = r.Kp_dissociation_Pa;
                  d["vapor_association"] = va;
              } else {
                  d["vapor_association"] = py::none();
              }
              d["density"] = r.density;
              d["x_speciation"] = to_np_array(r.x_speciation, r.n_spec);
              d["wt_percent"] = r.wt_percent;
              return d;
          },
          py::arg("x_acid"),
          py::arg("x_water"),
          py::arg("y_acid"),
          py::arg("y_water"),
          py::arg("T_system"),
          py::arg("P_system"),
          py::arg("model") = "H2SO4",
          py::arg("interfacial") = false);

    m.def("run_vlce_flash_calculation",
          [](double mass_percentage_H2SO4,
             double T_system,
             double P_system,
             const std::string& model,
             int max_iter,
             double alpha_h,
             double thickness,
             bool interfacial) {
              const auto r = run_vlce_flash_calculation(
                  mass_percentage_H2SO4, T_system, P_system,
                  parse_acid_model(model), max_iter, alpha_h, thickness, interfacial
              );
              return py::make_tuple(to_np_array(r.x_equil), to_np_array(r.y_equil), r.density);
          },
          py::arg("mass_percentage_H2SO4"),
          py::arg("T_system"),
          py::arg("P_system"),
          py::arg("model") = "H2SO4",
          py::arg("max_iter") = 2000,
          py::arg("alpha_h") = 0.25,
          py::arg("thickness") = 0.00025,
          py::arg("interfacial") = false);

    // Lightweight tuple-only flash helper for 0D stiff ODE inner loops (zero numpy allocation)
    m.def("flash_scalar_fast",
          [](double wt, double T, double P, int model_id, bool interfacial) {
              const auto r = run_vlce_flash_calculation(
                  wt, T, P, static_cast<AcidModel>(model_id), 2000, 0.25, 0.00025, interfacial
              );
              return std::array<double, 5>{r.x_equil[0], r.x_equil[1], r.y_equil[0], r.y_equil[1], r.density};
          });

    m.def("solve_bubble_point_temperature",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> x_target,
             double P_system,
             const std::string& model,
             bool return_y,
             double xtol) -> py::object {
              if (x_target.size() < 2) throw std::invalid_argument("x_target must have 2 elements.");
              const auto r = solve_bubble_point_temperature(
                  {x_target.data()[0], x_target.data()[1]}, P_system, parse_acid_model(model), xtol
              );
              if (!r.converged) {
                  return return_y ? py::object(py::make_tuple(py::none(), py::none())) : py::none();
              }
              if (return_y) {
                  return py::make_tuple(r.T_bub, to_np_array(r.y_equil));
              }
              return py::float_(r.T_bub);
          },
          py::arg("x_target"),
          py::arg("P_system"),
          py::arg("model") = "H2SO4",
          py::arg("return_y") = false,
          py::arg("xtol") = 1e-3);

    m.def("generate_Txy_diagram",
          [](double P_system, int num_x_len, const std::string& model, bool verbose) {
              const auto r = generate_Txy_diagram(P_system, num_x_len, parse_acid_model(model), verbose);
              return py::make_tuple(
                  vec_to_np_array(r.T),
                  vec_to_np_array(r.x),
                  vec_to_np_array(r.y),
                  vec_to_np_array(r.c_x),
                  vec_to_np_array(r.c_y)
              );
          },
          py::arg("P_system"),
          py::arg("num_x_len"),
          py::arg("model") = "H2SO4",
          py::arg("verbose") = false);

    auto caro_vle_to_dict = [](const CaroVLEStateResult& r, bool full_details) {
        py::dict d;
        d["P_H2O_Pa"] = r.P_H2O_Pa;
        d["P_H2O2_Pa"] = r.P_H2O2_Pa;
        d["P_H2SO4_Pa"] = r.P_H2SO4_Pa;
        d["P_SO3_Pa"] = r.P_SO3_Pa;
        d["P_total_vap_Pa"] = r.P_total_vap_Pa;
        d["y_H2O_interface"] = r.y_H2O_interface;
        d["y_H2O2_interface"] = r.y_H2O2_interface;
        d["y_acid_interface"] = r.y_acid_interface;
        d["a_H2O"] = r.a_H2O;
        d["a_H2O2"] = r.a_H2O2;
        d["a_H2SO4"] = r.a_H2SO4;
        d["density"] = r.density;
        d["zeta_caro"] = r.zeta_caro;
        if (full_details) {
            py::dict spec_d, mol_d;
            for (int i = 0; i < 12; ++i) {
                spec_d[NAMES_CARO[i]] = r.details.x_speciation[i];
                mol_d[NAMES_CARO[i]] = r.details.molarity[i];
            }
            d["speciation"] = spec_d;
            d["molarity"] = mol_d;
            d["activity"] = activity_result_to_dict(r.details.activity, AcidModel::CARO);
        }
        return d;
    };

    m.def("evaluate_caro_vle_state",
          [caro_vle_to_dict](
              double n_H2SO4,
              double n_H2O2,
              double n_H2O,
              double n_H2SO5,
              double T_system,
              double P_system,
              bool equilibrate_caro,
              bool include_full_details) {
              const auto r = evaluate_caro_vle_state(
                  n_H2SO4, n_H2O2, n_H2O, n_H2SO5, T_system, P_system, equilibrate_caro, include_full_details
              );
              return caro_vle_to_dict(r, include_full_details);
          },
          py::arg("n_H2SO4"),
          py::arg("n_H2O2"),
          py::arg("n_H2O"),
          py::arg("n_H2SO5") = 0.0,
          py::arg("T_system") = 298.15,
          py::arg("P_system") = 101325.0,
          py::arg("equilibrate_caro") = true,
          py::arg("include_full_details") = true);

    m.def("solve_caro_bubble_point_temperature",
          [caro_vle_to_dict](
              double n_H2SO4,
              double n_H2O2,
              double n_H2O,
              double P_system,
              bool equilibrate_caro,
              double xtol) {
              const auto [T_bub, st] = solve_caro_bubble_point_temperature(
                  n_H2SO4, n_H2O2, n_H2O, P_system, equilibrate_caro, xtol
              );
              return py::make_tuple(T_bub, caro_vle_to_dict(st, true));
          },
          py::arg("n_H2SO4"),
          py::arg("n_H2O2"),
          py::arg("n_H2O"),
          py::arg("P_system") = 101325.0,
          py::arg("equilibrate_caro") = true,
          py::arg("xtol") = 1e-2);

    // ==========================================================================
    // 5. OpenMP Zero-Copy 1D Batch Evaluators (1D Radial Wafer & 10^6 CFD Mesh)
    // ==========================================================================
    m.def("batch_run_vlce_flash",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> wt_arr,
             py::array_t<double, py::array::c_style | py::array::forcecast> T_arr,
             double P_system,
             const std::string& model,
             bool interfacial,
             int num_threads) {
              const std::size_t n = static_cast<std::size_t>(wt_arr.size());
              if (static_cast<std::size_t>(T_arr.size()) != n) {
                  throw std::invalid_argument("wt_arr and T_arr must have equal length.");
              }
              const AcidModel mdl = parse_acid_model(model);
              py::array_t<double> x_acid(static_cast<py::ssize_t>(n));
              py::array_t<double> x_h2o(static_cast<py::ssize_t>(n));
              py::array_t<double> y_acid(static_cast<py::ssize_t>(n));
              py::array_t<double> y_h2o(static_cast<py::ssize_t>(n));
              py::array_t<double> dens(static_cast<py::ssize_t>(n));

              const double* wt_p = wt_arr.data();
              const double* T_p = T_arr.data();
              double* xa_p = x_acid.mutable_data();
              double* xw_p = x_h2o.mutable_data();
              double* ya_p = y_acid.mutable_data();
              double* yw_p = y_h2o.mutable_data();
              double* d_p = dens.mutable_data();

              {
                  py::gil_scoped_release release;
                  batch_run_vlce_flash(wt_p, T_p, P_system, mdl, interfacial, n, xa_p, xw_p, ya_p, yw_p, d_p, num_threads);
              }
              return py::make_tuple(x_acid, x_h2o, y_acid, y_h2o, dens);
          },
          py::arg("wt_arr"),
          py::arg("T_arr"),
          py::arg("P_system") = 101325.0,
          py::arg("model") = "H2SO4",
          py::arg("interfacial") = false,
          py::arg("num_threads") = 0);

    m.def("batch_evaluate_caro_interfacial_vle",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> nS_arr,
             py::array_t<double, py::array::c_style | py::array::forcecast> nP_arr,
             py::array_t<double, py::array::c_style | py::array::forcecast> nC_arr,
             py::array_t<double, py::array::c_style | py::array::forcecast> nW_arr,
             py::array_t<double, py::array::c_style | py::array::forcecast> T_arr,
             double P_system,
             bool equilibrate_caro,
             int num_threads) {
              const std::size_t n = static_cast<std::size_t>(nS_arr.size());
              if (static_cast<std::size_t>(nP_arr.size()) != n ||
                  static_cast<std::size_t>(nC_arr.size()) != n ||
                  static_cast<std::size_t>(nW_arr.size()) != n ||
                  static_cast<std::size_t>(T_arr.size()) != n) {
                  throw std::invalid_argument("All input arrays must have equal length.");
              }
              py::array_t<double> y_w(static_cast<py::ssize_t>(n));
              py::array_t<double> y_p(static_cast<py::ssize_t>(n));
              py::array_t<double> y_a(static_cast<py::ssize_t>(n));
              py::array_t<double> P_vap(static_cast<py::ssize_t>(n));
              py::array_t<double> dens(static_cast<py::ssize_t>(n));
              py::array_t<double> zeta(static_cast<py::ssize_t>(n));

              const double* ns_p = nS_arr.data();
              const double* np_p = nP_arr.data();
              const double* nc_p = nC_arr.data();
              const double* nw_p = nW_arr.data();
              const double* T_p = T_arr.data();
              double* yw_out = y_w.mutable_data();
              double* yp_out = y_p.mutable_data();
              double* ya_out = y_a.mutable_data();
              double* pv_out = P_vap.mutable_data();
              double* d_out = dens.mutable_data();
              double* z_out = zeta.mutable_data();

              {
                  py::gil_scoped_release release;
                  batch_evaluate_caro_interfacial_vle(
                      ns_p, np_p, nc_p, nw_p, T_p, P_system, equilibrate_caro, n,
                      yw_out, yp_out, ya_out, pv_out, d_out, z_out, num_threads
                  );
              }
              return py::make_tuple(y_w, y_p, y_a, P_vap, dens, zeta);
          },
          py::arg("nS_arr"),
          py::arg("nP_arr"),
          py::arg("nC_arr"),
          py::arg("nW_arr"),
          py::arg("T_arr"),
          py::arg("P_system") = 101325.0,
          py::arg("equilibrate_caro") = false,
          py::arg("num_threads") = 0);

    m.def("batch_evaluate_binary_wafer_props",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> Y_acid,
             py::array_t<double, py::array::c_style | py::array::forcecast> Y_water,
             py::array_t<double, py::array::c_style | py::array::forcecast> T_arr,
             const std::string& model,
             int num_threads) {
              const std::size_t n = static_cast<std::size_t>(Y_acid.size());
              if (static_cast<std::size_t>(Y_water.size()) != n || static_cast<std::size_t>(T_arr.size()) != n) {
                  throw std::invalid_argument("Input arrays must have equal length.");
              }
              const AcidModel mdl = parse_acid_model(model);
              py::array_t<double> rho(static_cast<py::ssize_t>(n));
              py::array_t<double> mu(static_cast<py::ssize_t>(n));
              py::array_t<double> sig(static_cast<py::ssize_t>(n));
              py::array_t<double> cp(static_cast<py::ssize_t>(n));
              py::array_t<double> kL(static_cast<py::ssize_t>(n));
              py::array_t<double> wt(static_cast<py::ssize_t>(n));
              py::array_t<double> wt_p(static_cast<py::ssize_t>(n));
              py::array_t<double> wt_c(static_cast<py::ssize_t>(n));
              std::fill_n(wt_p.mutable_data(), n, 0.0);
              std::fill_n(wt_c.mutable_data(), n, 0.0);

              const double* ya_p = Y_acid.data();
              const double* yw_p = Y_water.data();
              const double* T_p = T_arr.data();
              double* r_o = rho.mutable_data();
              double* m_o = mu.mutable_data();
              double* s_o = sig.mutable_data();
              double* c_o = cp.mutable_data();
              double* k_o = kL.mutable_data();
              double* w_o = wt.mutable_data();

              {
                  py::gil_scoped_release release;
                  batch_evaluate_binary_wafer_props(
                      ya_p, yw_p, T_p, mdl, n, r_o, m_o, s_o, c_o, k_o, w_o, num_threads
                  );
              }
              return py::make_tuple(rho, mu, sig, cp, kL, wt, wt_p, wt_c);
          },
          py::arg("Y_acid"),
          py::arg("Y_water"),
          py::arg("T_arr"),
          py::arg("model") = "H2SO4",
          py::arg("num_threads") = 0);

    m.def("batch_evaluate_caro_wafer_props",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> Y_S,
             py::array_t<double, py::array::c_style | py::array::forcecast> Y_P,
             py::array_t<double, py::array::c_style | py::array::forcecast> Y_C,
             py::array_t<double, py::array::c_style | py::array::forcecast> Y_W,
             py::array_t<double, py::array::c_style | py::array::forcecast> T_arr,
             int num_threads) {
              const std::size_t n = static_cast<std::size_t>(Y_S.size());
              if (static_cast<std::size_t>(Y_P.size()) != n ||
                  static_cast<std::size_t>(Y_C.size()) != n ||
                  static_cast<std::size_t>(Y_W.size()) != n ||
                  static_cast<std::size_t>(T_arr.size()) != n) {
                  throw std::invalid_argument("Input arrays must have equal length.");
              }
              py::array_t<double> rho(static_cast<py::ssize_t>(n));
              py::array_t<double> mu(static_cast<py::ssize_t>(n));
              py::array_t<double> sig(static_cast<py::ssize_t>(n));
              py::array_t<double> cp(static_cast<py::ssize_t>(n));
              py::array_t<double> kL(static_cast<py::ssize_t>(n));
              py::array_t<double> wt_b(static_cast<py::ssize_t>(n));
              py::array_t<double> wt_p(static_cast<py::ssize_t>(n));
              py::array_t<double> wt_c(static_cast<py::ssize_t>(n));

              const double* ys_p = Y_S.data();
              const double* yp_p = Y_P.data();
              const double* yc_p = Y_C.data();
              const double* yw_p = Y_W.data();
              const double* T_p = T_arr.data();
              double* r_o = rho.mutable_data();
              double* m_o = mu.mutable_data();
              double* s_o = sig.mutable_data();
              double* c_o = cp.mutable_data();
              double* k_o = kL.mutable_data();
              double* wb_o = wt_b.mutable_data();
              double* wp_o = wt_p.mutable_data();
              double* wc_o = wt_c.mutable_data();

              {
                  py::gil_scoped_release release;
                  batch_evaluate_caro_wafer_props(
                      ys_p, yp_p, yc_p, yw_p, T_p, n, r_o, m_o, s_o, c_o, k_o, wb_o, wp_o, wc_o, num_threads
                  );
              }
              return py::make_tuple(rho, mu, sig, cp, kL, wt_b, wt_p, wt_c);
          },
          py::arg("Y_S"),
          py::arg("Y_P"),
          py::arg("Y_C"),
          py::arg("Y_W"),
          py::arg("T_arr"),
          py::arg("num_threads") = 0);
}
