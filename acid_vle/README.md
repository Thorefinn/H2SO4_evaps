# Acid–Water Iso-Fugacity VLCE & Rotating-Wafer Film Evaporation Model (`acid_vle`)

A modular thermodynamic, chemical-speciation, and mesoscale mass-transfer simulation framework for concentrated aqueous acid and peroxide systems ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}$, $\text{HF–H}_2\text{O}$, $\text{H}_2\text{O}_2\text{–H}_2\text{O}$, and Caro's acid / SPM $\text{H}_2\text{SO}_4\text{–H}_2\text{O}_2\text{–H}_2\text{SO}_5\text{–H}_2\text{O}$). On the `thermoModelCpp` branch, backend thermodynamics/properties are organized symmetrically under [`thermo/python/src/`](./thermo/python/src/) (reference Python backend) and [`thermo/cpp/`](./thermo/cpp/) (standalone OpenFOAM-ready C++17 backend + `pybind11` wrapper), while mesoscale PDE/ODE frontends remain at the top level of [`acid_vle/`](./). The package couples:
1. **Liquid-phase chemical equilibrium speciation** ([`thermo/python/src/reaction.py`](./thermo/python/src/reaction.py) — including 4-element $\text{S, H, O, Charge}$ conservation for 12-species `model='CARO'`),
2. **Electrolyte-NRTL (eNRTL) + Pitzer–Debye–Hückel (PDH) + reaction-invariant solvation & 4-term Redlich–Kister excess Gibbs energy activity coefficients** ([`thermo/python/src/activity_eNRTL_and_PDH.py`](./thermo/python/src/activity_eNRTL_and_PDH.py), [`thermo/python/src/activity_eNRTL.py`](./thermo/python/src/activity_eNRTL.py), [`thermo/python/src/activity_PDH.py`](./thermo/python/src/activity_PDH.py), `born_scale = 0.0`),
3. **Gas-Phase Thermal Dissociation ($\text{SO}_3$), Redlich–Kwong / Peng–Robinson EOS, and Schotte / Lee & Kim Chemical Association EOS** ([`thermo/python/src/gas_phase.py`](./thermo/python/src/gas_phase.py), [`thermo/python/src/properties.py`](./thermo/python/src/properties.py), [`thermo/python/src/vapour_pressure.py`](./thermo/python/src/vapour_pressure.py)),
4. **Implicit nonlinear iso-fugacity VLCE flash, bubble-point, dew-point, and reactive ternary SPM phase-equilibrium solvers** ([`thermo/python/src/vle_solver.py`](./thermo/python/src/vle_solver.py)), and
5. **Implicit stiff ODE (BDF / Radau IIA) captive-puddle & axisymmetric `1D1D` top-jet rotating-wafer Two-Film evaporation, non-fixed conjugate silicon wafer conduction, wetting/hydraulic-jump/rivulet hydrodynamics, Taylor–Aris radial dispersion, Zeleznik (1991) exothermic mixing calorimetry, Vogt (1987) $\text{O}_2$ bubble-enhanced transport, & stationary (`RPM = 0`) droplet-into-puddle radical/decomposition kinetics** ([`linking_scale.py`](./linking_scale.py), [`mass_transfer.py`](./mass_transfer.py), [`heat_transfer.py`](./heat_transfer.py), [`thermo/python/src/properties.py`](./thermo/python/src/properties.py)).

---

## Table of Contents
0. [C++17 Thermo Backend & Multi-Scale Integration Roadmap (`thermoModelCpp` Branch)](#0-c17-thermo-backend--multi-scale-integration-roadmap-thermomodelcpp-branch)
   - [0.1 Motivation: Single-Run Latency vs. Multi-Million-Cell CFD Scaling](#01-motivation-single-run-latency-vs-multi-million-cell-cfd-scaling)
   - [0.2 Dual-Backend Directory Architecture (`acid_vle/thermo/cpp` & `acid_vle/thermo/python`) & Branch Workflow](#02-dual-backend-directory-architecture-acid_vlethermocpp--acid_vlethermopython--branch-workflow)
   - [0.3 Two-Target C++17 Library Design (`acid_vle_core` for OpenFOAM & `acid_vle_cpp` for Python)](#03-two-target-c17-library-design-acid_vle_core-for-openfoam--acid_vle_cpp-for-python)
   - [0.4 Single-Source Python-to-C++ Parameter Synchronization & SHA-256 Parity Gate](#04-single-source-python-to-c-parameter-synchronization--sha-256-parity-gate)
   - [0.5 Six-Phase Master Implementation Roadmap (Phases 1–6)](#05-six-phase-master-implementation-roadmap-phases-16)
   - [0.6 1-to-1 Backend Module Mapping (`thermo/python/src` to `thermo/cpp`)](#06-1-to-1-backend-module-mapping-thermopythonsrc-to-thermocpp)
   - [0.7 Manual Physics-Audit Navigation Landmarks (Caro's Acid, Jet Impingement & Heat Transfer)](#07-manual-physics-audit-navigation-landmarks-caros-acid-jet-impingement--heat-transfer)
   - [0.8 Build Commands, Numerical Parity Verification & Measured Speedup Benchmarks](#08-build-commands-numerical-parity-verification--measured-speedup-benchmarks)
1. [Summary of Recent AI Improvements (`argon` Branch)](#1-summary-of-recent-ai-improvements-argon-branch)
2. [Workflow of Solver (Thermodynamic & Iso-Fugacity VLCE Engine)](#2-workflow-of-solver-thermodynamic--iso-fugacity-vlce-engine)
   - [2.1 Solver Architecture & Workflow Tree Diagram](#21-solver-architecture--workflow-tree-diagram)
   - [2.2 Step 1: Initial Condition & Feed Conversion (`initial_condition`)](#22-step-1-initial-condition--feed-conversion-initial_condition)
   - [2.3 Step 2: Liquid Chemical Speciation (`reaction.py` — $\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$, & $\text{CARO}$)](#23-step-2-liquid-chemical-speciation-reactionpy--h2so4-hf-h2o2--caro)
   - [2.4 Step 3: Electrolyte Activity Coefficients (`eNRTL` + `PDH` + Solvation / Redlich–Kister)](#24-step-3-electrolyte-activity-coefficients-enrtl--pdh--solvation--redlichkister)
   - [2.5 Step 4: Reactive $\text{SO}_3$ + Redlich–Kwong EOS, $\text{HF}$ Vapor Oligomerization, & Saturation Pressures](#25-step-4-reactive-so3--redlichkwong-eos-hf-vapor-oligomerization--saturation-pressures)
   - [2.6 Step 5: Iso-Fugacity Criterion & Implicit Solver Update (`Flash`, `Bubble Point`, `Dew Point`)](#26-step-5-iso-fugacity-criterion--implicit-solver-update-flash-bubble-point-dew-point)
3. [Linking Scale Workflow (Mesoscale Two-Film Rotating-Wafer Evaporation)](#3-linking-scale-workflow-mesoscale-two-film-rotating-wafer-evaporation)
   - [3.1 Control Volume Schematic & Two-Film Concentration Gradients](#31-control-volume-schematic--two-film-concentration-gradients)
   - [3.2 Linking-Scale ODE Workflow Tree](#32-linking-scale-ode-workflow-tree)
   - [3.3 Control Volume Conservation ODEs & Terminal Events](#33-control-volume-conservation-odes--terminal-events)
   - [3.4 Gas & Liquid Diffusion and Two-Film Mass Transfer Coefficients (MTC)](#34-gas--liquid-diffusion-and-two-film-mass-transfer-coefficients-mtc)
   - [3.5 Liquid Electrical (Ionic) Conductivity ($\kappa$)](#35-liquid-electrical-ionic-conductivity-kappa)
   - [3.6 Coupled Thin-Film Heat Transfer & Thermal Operating Modes (`heat_transfer.py`, `linking_scale.py`)](#36-coupled-thin-film-heat-transfer--thermal-operating-modes-heat_transferpy-linking_scalepy)
   - [3.7 Key Assumptions in the Linking-Scale Model](#37-key-assumptions-in-the-linking-scale-model)
   - [3.8 Stationary (`RPM = 0`) Single-Droplet-into-Puddle Reactive Plume, Bubbling & Radical Model (`simulate_caro_droplet_puddle`)](#38-stationary-rpm--0-single-droplet-into-puddle-reactive-plume-bubbling--radical-model-simulate_caro_droplet_puddle)
   - [3.9 Axisymmetric 1D-Radial Liquid & 1D-Radial Conjugate Silicon Wafer (`1D1D`) Top-Jet Dispense Model (`solve_wafer_1d1d_linking_scale`)](#39-axisymmetric-1d-radial-liquid--1d-radial-conjugate-silicon-wafer-1d1d-top-jet-dispense-model-solve_wafer_1d1d_linking_scale)
4. [Theoretical Deep-Dive: Mathematical Procedures, Unit Derivations & Physical Rationale](#4-theoretical-deep-dive-mathematical-procedures-unit-derivations--physical-rationale)
   - [4.1 Activity-Coupled vs. Uncoupled Speciation, Concentration Scales, & Multi-Panel HF Speciation Mapping](#41-activity-coupled-vs-uncoupled-speciation-concentration-scales--multi-panel-hf-speciation-mapping)
   - [4.2 From Excess Gibbs Energy (`G^E`) to `ln(gamma_i)`, Solver Convergence, & Why the Born Term Is Omitted (`born_scale = 0.0`)](#42-from-excess-gibbs-energy-ge-to-lngamma_i-solver-convergence--why-the-born-term-is-omitted-born_scale--00)
   - [4.3 Symmetric vs. Unsymmetric Reference States & Physical Origin of `rho = 14.9` and `I_x^0`](#43-symmetric-vs-unsymmetric-reference-states--physical-origin-of-rho--149-and-i_x0)
   - [4.4 Gibbs–Duhem Equation, Legendre Operator, & Step-by-Step Reaction-Invariant Procedure (`H2SO4`, `HF`, `H2O2`)](#44-gibbsduhem-equation-legendre-operator--step-by-step-reaction-invariant-procedure-h2so4-hf-h2o2)
   - [4.5 Concentrated 98–100 wt% `H2SO4`: Autoprotolysis / Self-Dehydration & Out-of-Sample VLE Prediction](#45-concentrated-98100-wt-h2so4-autoprotolysis--self-dehydration--out-of-sample-vle-prediction)
   - [4.6 Gas-Phase Fugacity (`phi_i^V`): `Redlich–Kwong` (Gas EOS) vs. `Redlich–Kister` (Liquid `G^E`) Across All 3 Acids](#46-gas-phase-fugacity-phi_iv-redlichkwong-gas-eos-vs-redlichkister-liquid-ge-across-all-3-acids)
   - [4.7 Parameter Units, Temperature Conversions (`B0 = -1015.4 + 0.9637 T cal/mol`), & Regression Origins (`H2O2` & `HF`)](#47-parameter-units-temperature-conversions-b0---10154--09637-t-calmol--regression-origins-h2o2--hf)
   - [4.8 Why Unbridged Aqueous `eNRTL` Fails Above 38 wt% `HF`, Why `H2O2` Links `H^E` to Isothermal VLE, & Literature Sign/Axis Conventions](#48-why-unbridged-aqueous-enrtl-fails-above-38-wt-hf-why-h2o2-links-he-to-isothermal-vle--literature-signaxis-conventions)
   - [4.9 Gibbs–Duhem / Redlich–Kister Equal-Area Consistency Test: Positive & Negative Lobes](#49-gibbsduhem--redlichkister-equal-area-consistency-test-positive--negative-lobes)
   - [4.10 True vs. Apparent `pH` & Limiting Behavior at Pure Water and Pure Acid (`HF` & `H2O2`)](#410-true-vs-apparent-ph--limiting-behavior-at-pure-water-and-pure-acid-hf--h2o2)
   - [4.11 Rotating-Wafer Evaporation Modes: Captive Puddle vs. Continuous Flow, Isothermal Validity, & Bidirectional Azeotrope Convergence](#411-rotating-wafer-evaporation-modes-captive-puddle-vs-continuous-flow-isothermal-validity--bidirectional-azeotrope-convergence)
5. [Current Model Limitations & Future Roadmap](#5-current-model-limitations--future-roadmap)
6. [Validation Suite (`tests/`) & Generated Plots (`media/`)](#6-validation-suite-tests--generated-plots-media)
7. [References](#7-references)

---

## 0. C++17 Thermo Backend & Multi-Scale Integration Roadmap (`thermoModelCpp` Branch)

This section documents the architecture, folder organization, synchronization workflow, and 6-phase engineering roadmap for porting the complete thermodynamic, chemical speciation, iso-fugacity VLCE, and thermophysical/transport property backend across all four acid systems (`H2SO4`, `HF`, `H2O2`, and `CARO`) into a standalone, OpenFOAM-ready C++17 library (`acid_vle_core`) with a `pybind11` Python interface (`acid_vle_cpp`).

### 0.1 Motivation: Single-Run Latency vs. Multi-Million-Cell CFD Scaling

The pure-Python thermodynamic engine resolves coupled nonlinear chemical speciation (`scipy.optimize.root` / `least_squares`), dense `eNRTL + PDH + Solvation/Redlich–Kister` activity arrays, complex-step ternary Gibbs–Duhem partial molar derivatives, and cubic gas-phase EOS roots (`numpy.roots` companion-matrix eigenvalues) at every interfacial or bulk state evaluation. Moving this backend into zero-allocation C++17 addresses two distinct computational regimes:

1. **Single-Run & Mesoscale Discretized Latency ($N = 1$ to $N \sim 10^2$ radial rings)**:
   * Eliminates Python interpreter call overhead, dictionary string-hashing inside inner $O(N_{\text{species}}^3)$ `eNRTL` loops, and `scipy.optimize` wrapper overhead during adaptive stiff `BDF` / `Radau` time-stepping in [`linking_scale.py`](./linking_scale.py).
   * Replaces the quantized `(w_round, T_round)` `_vle_cache` lookup approximation and per-ring Python property loop (`_eval_local_props`) inside `solve_wafer_1d1d_linking_scale` with exact vectorized C++ batch evaluations across all radial wafer cells, accelerating full parametric sweeps and figure generation in [`tests/generate_presentation_plots.py`](./tests/generate_presentation_plots.py).
2. **Multi-Million-Cell 2D/3D CFD Throughput ($N = 10^3 \to 10^6+$ cells/faces per outer PIMPLE step)**:
   * Direct shared/static C++ linking into OpenFOAM (`interIsoFoam`, `reactingParcelFoam`, `finiteArea` liquid-film models) requires zero Python runtime/GIL dependencies, zero heap allocations on hot paths, fixed-size stack `Eigen::Matrix` Newton/LM solvers, closed-form Cardano cubic EOS roots, and thread-safe OpenMP/MPI domain execution.

### 0.2 Dual-Backend Directory Architecture (`acid_vle/thermo/cpp` & `acid_vle/thermo/python`) & Branch Workflow

To separate **backend thermodynamic & property calculations** cleanly from **frontend mesoscale PDE/ODE discretization** while keeping a 1-to-1 mirror between Python and C++, `acid_vle/` is structured on the `thermoModelCpp` branch as follows:

```text
acid_vle/
├── thermo/                                  # Dual-backend thermodynamics, speciation, VLCE & properties
│   ├── .gitignore                           # Ignores CMake build/, *.so, *.a, *.o & __pycache__/ across branches
│   ├── __init__.py
│   ├── cpp/                                 # Standalone OpenFOAM-ready C++17 backend
│   │   ├── CMakeLists.txt                   # Two-target build: acid_vle_core (C++17) + acid_vle_cpp (pybind11)
│   │   ├── include/acid_vle/                # Public C++17 headers (constants_gen.hpp, reaction.hpp, ...)
│   │   ├── src/                             # Pure C++17 implementation (zero Python dependencies)
│   │   ├── bindings/                        # pybind11 scalar + OpenMP 1D numpy batch wrappers
│   │   └── tools/                           # sync_params_to_cpp.py constexpr parameter & SHA-256 generator
│   └── python/                              # Reference & parameter-authoritative Python backend
│       ├── __init__.py
│       └── src/                             # 12 pure backend thermo, speciation, VLCE & property modules
│           ├── constants.py
│           ├── activity_parameters.py
│           ├── activity_helper_functions.py
│           ├── activity_PDH.py
│           ├── activity_eNRTL.py
│           ├── activity_eNRTL_and_PDH.py
│           ├── reaction.py
│           ├── vapour_pressure.py
│           ├── gas_phase.py
│           ├── properties.py
│           ├── utils.py
│           └── vle_solver.py
├── __init__.py                              # Package __path__ bridge preserving `from acid_vle.<mod> import ...`
├── linking_scale.py                         # Frontend: 0D BDF/Radau, Caro droplet-puddle & 1D1D rotating wafer
├── heat_transfer.py                         # Frontend: Thin-film & non-fixed 1D Si wafer energy balances
├── mass_transfer.py                         # Frontend: Two-Film k_G/k_L, Vogt bubbling, Taylor-Aris & Damkohler
├── build_readme_pdf.py                      # Markdown + MathJax + Mermaid -> README.pdf compiler
├── README.md / README.pdf                   # Synchronized technical documentation & C++ roadmap
└── tests/ & media/                          # Literature validation suites, C++ parity gate & timing benchmarks
```

* **Local Git Branch Isolation (`thermoModelCpp` vs. `argon`)**:
  * Switching back to `argon` (`git switch argon`) automatically restores the pre-C++ workspace layout; switching to `thermoModelCpp` (`git switch thermoModelCpp`) activates the dual `thermo/cpp/` + `thermo/python/src/` layout. Compiled artifacts (`build/`, `*.so`, `*.a`) are excluded by [`thermo/.gitignore`](./thermo/.gitignore) so untracked binaries do not leak across branch switches.
  * On `thermoModelCpp`, both `thermo/python/src/` and `thermo/cpp/` intentionally coexist locally so that (i) Python remains the human-readable parameter source of truth, (ii) [`linking_scale.py`](./linking_scale.py) and plot scripts can toggle `backend='python' | 'cpp' | 'auto'`, and (iii) `pytest` runs live Python-vs-C++ numerical parity checks on every change.

### 0.3 Two-Target C++17 Library Design (`acid_vle_core` for OpenFOAM & `acid_vle_cpp` for Python)

```mermaid
flowchart TB
    subgraph PY_SOT["Python Source of Truth (thermo/python/src/)"]
        direction LR
        P1["constants.py & activity_parameters.py"]
        P2["Reference Speciation, eNRTL+PDH, VLCE & Properties"]
    end

    subgraph CODEGEN["Automated Parameter Sync (Phase 2)"]
        CG["thermo/cpp/tools/sync_params_to_cpp.py — Dense constexpr std::array (8x8, 6x6, 12x12) + SHA-256"]
    end

    subgraph CPP_CORE["Target 1: acid_vle_core (Pure C++17 + Eigen3 + OpenMP — Zero Python Dependencies)"]
        direction LR
        C1["constants_gen.hpp &\nactivity_parameters_gen.hpp"]
        C2["Fixed-Stack Speciation (8 / 6 / 6 / 12)\neNRTL + PDH + Complex-Step Solvation"]
        C3["Cardano RK/PR EOS, HF Oligomers,\nIso-Fugacity VLCE & Properties"]
        C1 --> C2 --> C3
    end

    subgraph CONSUMERS["Multi-Scale Consumers & Verification"]
        direction LR
        B1["Target 2: acid_vle_cpp (pybind11)\nScalar + OpenMP Batch Evaluators"]
        F1["Python Frontends (linking_scale.py,\n1D1D Wafer & Presentation Plots)"]
        OF["OpenFOAM 2D/3D CFD\n(interIsoFoam / reactingParcelFoam / finiteArea)"]
        PT["Pytest SHA-256 & < 1e-8 Parity Gate\n+ N=1 vs. 1e6 Cell Benchmarks"]
        B1 --> F1
    end

    P1 --> CG --> C1
    C3 --> B1
    C3 --> OF
    P2 --> PT
    B1 --> PT
```

* **Included in C++ Scope (`thermo/cpp/`)**: Complete liquid speciation, electrolyte activity (`eNRTL + PDH + Solvation/Redlich–Kister`), gas-phase dissociation/oligomerization EOS, iso-fugacity flash & bubble-point solvers, and all liquid/vapor thermophysical & transport correlations across `H2SO4`, `HF`, `H2O2`, and `CARO`.
* **Excluded from C++ Scope (Retained in Python Frontend)**: Spatial and temporal ODE/PDE discretization drivers (`linking_scale` `solve_ivp` wrapper, `simulate_caro_droplet_puddle`, `solve_ipatova_2021_ode`, `solve_wafer_1d_hydrodynamics`, `_solve_coupled_1d1d_thermal_system`) remain in Python for rapid physics prototyping and map directly onto OpenFOAM's native finite-volume/finite-area mesh in 2D/3D CFD.

### 0.4 Single-Source Python-to-C++ Parameter Synchronization & SHA-256 Parity Gate

* [`thermo/python/src/constants.py`](./thermo/python/src/constants.py) and [`thermo/python/src/activity_parameters.py`](./thermo/python/src/activity_parameters.py) remain the **single human-editable source of truth** for all thermodynamic constants and regressed interaction parameters.
* `thermo/cpp/tools/sync_params_to_cpp.py` deterministically serializes critical constants (`comp_data`), reaction coefficients (`A`, `B`), binary interaction matrices (`tau_params_H2SO4`, `tau_params_HF`, `tau_params_H2O2`, `tau_params_CARO`, `alpha_ij`), mixed-solvent dielectric polynomials, the 33-coefficient Chebyshev solvation basis (`h2so4_invariant_rk_coeffs`), and the 4-term Redlich–Kister bridges (`hf_rk_params`, `h2o2_rk_params`) into $O(1)$ integer-indexed C++17 `constexpr std::array` tables (`8×8`, `6×6`, `12×12`).
* Both Python and generated C++ headers embed an identical canonical **SHA-256 parameter digest**. If any parameter in Python is modified during physics tuning without re-running `sync_params_to_cpp.py`, the `pytest` parity gate fails immediately with an explicit sync mismatch diagnostic.

### 0.5 Six-Phase Master Implementation Roadmap (Phases 1–6)

1. **Phase 1 — Branch Creation, Dual-Backend Folder Structure & Master Roadmap in README** *(Completed)*:
   * **Step 1**: Create and switch to branch `thermoModelCpp` off `argon`, and organize [`thermo/python/src/`](./thermo/python/src/) + [`thermo/cpp/`](./thermo/cpp/) cleanly while preserving full `pytest` compatibility.
   * **Step 2**: Prepend this architecture overview and 6-phase master roadmap at the top of [`README.md`](./README.md) while keeping all existing `argon` summaries and theoretical derivations intact below.
   * **Step 3**: Regenerate [`README.pdf`](./README.pdf) via [`build_readme_pdf.py`](./build_readme_pdf.py) with zero MathJax or Mermaid errors.
2. **Phase 2 — Build System & Automated Python-to-C++ Parameter Synchronization** *(Completed)*:
   * **Step 4**: Implement [`thermo/cpp/tools/sync_params_to_cpp.py`](./thermo/cpp/tools/sync_params_to_cpp.py) exporting dense $O(1)$ `constexpr std::array` parameter tables (`8×8`, `6×6`, `12×12`), Zeleznik (1991) piecewise cubic spline tables, and Perry's density grid with canonical SHA-256 checksum verification (`4321f134ef294e06...`).
   * **Step 5**: Configure the two-target [`thermo/cpp/CMakeLists.txt`](./thermo/cpp/CMakeLists.txt) (`Eigen3` + `OpenMP` + `pybind11`) building `libacid_vle_core.so` (pure C++17 shared library, zero `libpython` dependencies, zero hot-path heap allocations) and `acid_vle_cpp` (`pybind11` scalar + OpenMP batch module).
3. **Phase 3 — C++ Port of Vapor EOS, Thermophysical & Transport Properties** *(Completed)*:
   * **Step 6**: Port `get_psat_water`, `get_psat_h2so4_extended`, `peng_robinson_solve_vm_lnphi`, and `wilsons_equation_k` from [`thermo/python/src/vapour_pressure.py`](./thermo/python/src/vapour_pressure.py), `get_psat_h2so4_que`, `get_psat_so3_que`, `calculate_h2so4_gas_dissociation_kp`, `calculate_rk_pure_fugacity_coeff`, and `calculate_rk_mixture_fugacity_coeffs` from [`thermo/python/src/gas_phase.py`](./thermo/python/src/gas_phase.py) using closed-form Cardano cubic roots, plus `get_psat_hf`, `get_psat_h2o2`, and `calculate_hf_vapor_association` from [`thermo/python/src/properties.py`](./thermo/python/src/properties.py).
   * **Step 7**: Port liquid densities (`H2SO4`, `HF`, `H2O2`, `CARO`), viscosity, diffusivity, surface tension, $C_p$, thermal & speciated ionic conductivity, gas film properties, Zeleznik (1991) excess enthalpy, and $\text{H}_2\text{O}_2$/Caro kinetics from [`thermo/python/src/properties.py`](./thermo/python/src/properties.py), plus `D_ij` / `Dif_imix` ([`mass_transfer.py`](./mass_transfer.py)) and `get_latent_heat_vaporization` ([`heat_transfer.py`](./heat_transfer.py)).
4. **Phase 4 — C++ Port of Activity (`eNRTL` + `PDH` + Solvation), Speciation & VLCE Solvers** *(Completed)*:
   * **Step 8**: Port permittivity/ionic-strength helpers, `PDH`, `eNRTL`, and reaction-invariant solvation, implementing `eval_caro_ternary_solvation` via C++ scalar templating (`double` and `std::complex<double>` with step $10^{-20}$) to preserve exact $< 10^{-15}$ partial molar chemical potentials (`mu_S`, `mu_W`, `mu_P`).
   * **Step 9**: Port all four coupled chemical speciation solvers (`calculate_sulfuric_equilibrium` 8-species, `calculate_hf_equilibrium` 6-species, `calculate_h2o2_equilibrium` 6-species, and `calculate_caro_equilibrium` 12-species in both `equilibrate_caro=True` R1–R8 and `equilibrate_caro=False` R1–R7 kinetic modes) using analytical Jacobians + stack-allocated damped Newton–Raphson / Levenberg–Marquardt over fixed-size `Eigen::Matrix` systems.
   * **Step 10**: Port `_evaluate_thermo_state`, `initial_condition`, `run_vlce_flash_calculation` (including fast subcooled bypass and `interfacial=True`), Brent–Dekker `solve_bubble_point_temperature`, `generate_Txy_diagram`, `evaluate_caro_vle_state`, and `solve_caro_bubble_point_temperature`.
5. **Phase 5 — Python Frontend Integration, Parity Suite & 1-Run vs. Mesh Benchmarks** *(Completed)*:
   * **Step 11**: Wire `backend='auto' | 'cpp' | 'python'` dispatch (and `ACID_VLE_BACKEND` override) into [`thermo/backend.py`](./thermo/backend.py), [`thermo/python/src/vle_solver.py`](./thermo/python/src/vle_solver.py), [`thermo/python/src/reaction.py`](./thermo/python/src/reaction.py), [`thermo/python/src/activity_eNRTL_and_PDH.py`](./thermo/python/src/activity_eNRTL_and_PDH.py), [`heat_transfer.py`](./heat_transfer.py), and [`linking_scale.py`](./linking_scale.py) (`linking_scale`, `simulate_caro_droplet_puddle`, and exact unquantized OpenMP batch evaluation in `solve_wafer_1d1d_linking_scale`).
   * **Step 12**: Build automated `pytest` parity tests ([`tests/test_cpp_parity_and_benchmarks.py`](./tests/test_cpp_parity_and_benchmarks.py)) enforcing SHA-256 sync + perturbation detection and $< 10^{-8}$ relative agreement across $(w, T, P)$ sweeps for all 4 acids, plus [`thermo/cpp/tools/benchmark_cpp_vs_python.py`](./thermo/cpp/tools/benchmark_cpp_vs_python.py) measuring **1-run latency** vs. **$10^3\text{–}10^6$ CFD-mesh throughput** (Section [0.8](#08-build-commands-numerical-parity-verification--measured-speedup-benchmarks)).
6. **Phase 6 — User-Led Manual Physics Audit** *(Landmarks Verified & Ready)*:
   * **Step 13**: Perform manual physics review of Caro's acid, jet-impingement hydrodynamics, and conjugate heat transfer using the verified code landmarks in Section [0.7](#07-manual-physics-audit-navigation-landmarks-caros-acid-jet-impingement--heat-transfer); any Python parameter refinements propagate into C++ via Step 4 codegen and Step 12 parity verification.

### 0.6 1-to-1 Backend Module Mapping (`thermo/python/src` to `thermo/cpp`)

| Python Backend Module (`thermo/python/src/`) | C++17 Header & Source (`thermo/cpp/`) | Core Responsibility & Numerical Method |
| :--- | :--- | :--- |
| `constants.py` | `include/acid_vle/constants_gen.hpp` | Species indices (`8`, `6`, `6`, `12`), MW, critical `comp_data`, reaction `A`/`B` arrays |
| `activity_parameters.py` | `include/acid_vle/activity_parameters_gen.hpp` | `tau_params_*`, `alpha_ij`, Chebyshev 33-term solvation & 4-term RK bridges + SHA-256 |
| `activity_helper_functions.py` | `activity_helpers.hpp` / `.cpp` | Mixed-solvent $\varepsilon_s(w, T)$, Debye–Hückel $A_\varphi$, $I_x$, fused-salt $I_x^0$, $\tau_{ij}, G_{ij}$ |
| `activity_PDH.py` | `activity_pdh.hpp` / `.cpp` | Symmetric ($\text{H}_2\text{SO}_4$, $\text{CARO}$) & unsymmetric ($\text{HF}$, $\text{H}_2\text{O}_2$) long-range PDH |
| `activity_eNRTL.py` | `activity_enrtl.hpp` / `.cpp` | Fixed-array stack `eNRTL` local-composition $\ln \gamma_i^{\text{eNRTL}}$ (`born_scale = 0.0`) |
| `activity_eNRTL_and_PDH.py` | `activity_model.hpp` / `.cpp` | Full $\ln \gamma_i$ assembly + templated `std::complex<double>` Caro ternary solvation |
| `reaction.py` | `reaction.hpp` / `.cpp` | Fixed-stack `Eigen::Matrix` damped Newton / LM speciation (`H2SO4`, `HF`, `H2O2`, `CARO`) |
| `vapour_pressure.py` | `vapour_pressure.hpp` / `.cpp` | Pure $P_i^{\text{sat}}(T)$, Wilson $K_i$, Rachford–Rice, Peng–Robinson EOS |
| `gas_phase.py` | `gas_phase.hpp` / `.cpp` | $\text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_2\text{O} + \text{SO}_3$ $K_p(T)$ + Cardano Redlich–Kwong $\hat{\phi}_i^V$ |
| `properties.py` | `properties.hpp` / `.cpp` | $\rho, \mu, D_L, \sigma, C_p, k_L, \kappa$, HF $(1,2,6,8)$-mer EOS, Zeleznik $H^E$, SPM kinetics |
| `utils.py` | `utils.hpp` / `.cpp` | Feed composition/molar conversions, humid-air $y_{\text{H}_2\text{O}}$, $\text{Re}$, $\text{Sc}$ |
| `vle_solver.py` | `vle_solver.hpp` / `.cpp` | Iso-fugacity VLCE flash, interfacial VLE, Brent–Dekker $T_{\text{bub}}$, `evaluate_caro_vle_state` |

### 0.7 Manual Physics-Audit Navigation Landmarks (Caro's Acid, Jet Impingement & Heat Transfer)

For manual verification of equations, literature correlations, and boundary conditions across both the authoritative Python modules and their C++17 mirrors:

* **Caro's Acid (`model='CARO'`) Speciation, VLE & Droplet–Puddle Reactive Kinetics**:
  * Equilibrium constants $K_1\text{–}K_8(T)$ & 12-species conservation solver: `calculate_caro_rxn_equi` ([`thermo/python/src/reaction.py`](./thermo/python/src/reaction.py) line 795) and `calculate_caro_equilibrium` ([`thermo/python/src/reaction.py`](./thermo/python/src/reaction.py) line 863) — C++17 mirror: [`thermo/cpp/src/reaction.cpp`](./thermo/cpp/src/reaction.cpp).
  * Complex-step ternary solvation & Gibbs–Duhem closure: `_eval_caro_ternary_solvation` ([`thermo/python/src/activity_eNRTL_and_PDH.py`](./thermo/python/src/activity_eNRTL_and_PDH.py) line 97) — C++17 mirror: [`thermo/cpp/src/activity_model.cpp`](./thermo/cpp/src/activity_model.cpp).
  * Reactive ternary SPM interfacial VLE & bubble point: `evaluate_caro_vle_state` ([`thermo/python/src/vle_solver.py`](./thermo/python/src/vle_solver.py) line 563) and `solve_caro_bubble_point_temperature` ([`thermo/python/src/vle_solver.py`](./thermo/python/src/vle_solver.py) line 673) — C++17 mirror: [`thermo/cpp/src/vle_solver.cpp`](./thermo/cpp/src/vle_solver.cpp).
  * Stationary (`RPM = 0`) exothermic droplet-into-puddle plume, $\text{O}_2$ bubbling, and radical kinetics: `simulate_caro_droplet_puddle` ([`linking_scale.py`](./linking_scale.py) line 546) and [`tests/test_caro_validations.py`](./tests/test_caro_validations.py).
* **Top-Jet Impingement Hydrodynamics, Hydraulic Jump & Wetting Stability**:
  * Exact 4-regime viscous shallow-water + non-synchronous Coriolis-slip ODEs (`Ipatova, Smirnov & Mogilevskiy, 2021`): `solve_ipatova_2021_ode` ([`linking_scale.py`](./linking_scale.py) line 1075).
  * Unified rotating-wafer $h(r)$, hydraulic-jump washout, contact-angle wetting/rivulet breakup, and rim spin-off $Q_{\text{out}}$: `solve_wafer_1d_hydrodynamics` ([`linking_scale.py`](./linking_scale.py) line 1488) and [`tests/test_wafer_dispense_validations.py`](./tests/test_wafer_dispense_validations.py).
* **Non-Fixed Conjugate Silicon Wafer & Exothermic Film Heat Transfer**:
  * 0D thin-film & SPM enthalpy balances: `compute_film_temperature_rhs` ([`heat_transfer.py`](./heat_transfer.py) line 108), `compute_caro_thermal_sources` ([`heat_transfer.py`](./heat_transfer.py) line 153), `compute_adiabatic_spm_mixing` ([`heat_transfer.py`](./heat_transfer.py) line 216), and `compute_wafer_0d_temperature_rhs` ([`heat_transfer.py`](./heat_transfer.py) line 472).
  * Coupled radial `1D` liquid film + `1D` crystalline silicon substrate conduction ($T_L(r), T_w(r)$ without fixed-temperature wafer Dirichlet clamping): `solve_conjugate_wafer_temperature_1d` ([`heat_transfer.py`](./heat_transfer.py) line 512), `_solve_coupled_1d1d_thermal_system` ([`linking_scale.py`](./linking_scale.py) line 2099), and `solve_wafer_1d1d_linking_scale` ([`linking_scale.py`](./linking_scale.py) line 2276).

### 0.8 Build Commands, Numerical Parity Verification & Measured Speedup Benchmarks

#### Parameter Codegen, CMake Compilation & Verification Commands

```bash
# 1. Regenerate C++17 constexpr parameter tables & SHA-256 digest from Python source of truth
python3 acid_vle/thermo/cpp/tools/sync_params_to_cpp.py

# 2. Configure & compile pure C++17 core (libacid_vle_core.so) + pybind11 wrapper (acid_vle_cpp)
cmake -S acid_vle/thermo/cpp -B acid_vle/thermo/cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build acid_vle/thermo/cpp/build -j

# 3. Run full validation + Python-vs-C++ parity gate (29 tests: 24 literature + 5 parity/SHA-256)
python3 -m pytest acid_vle/tests/ -v

# 4. Run 1-run latency & 10^3-10^6 CFD-mesh throughput benchmark suite
python3 acid_vle/thermo/cpp/tools/benchmark_cpp_vs_python.py
```

* **Verified Parameter Digest**: `SHA-256 = 4321f134ef294e06e41dd068d13ccd2ed04eb2711e0e635f4b24b8f2e1875f28` (enforced live by `verify_parameter_sync()` in [`thermo/backend.py`](./thermo/backend.py)).
* **OpenFOAM Linkage Isolation**: `ldd acid_vle/thermo/cpp/build/libacid_vle_core.so` confirms zero `libpython` linkage (`libgomp`, `libstdc++`, `libm`, `libc` only).
* **Numerical Parity (`tests/test_cpp_parity_and_benchmarks.py`)**: $< 10^{-8}$ max relative error across all 4 acid systems (`H2SO4`, `HF`, `H2O2`, `CARO`) for speciation, $\ln \gamma_i$, complex-step partial molar solvation ($< 10^{-14}$), VLCE flash, bubble point, `0D` `linking_scale` ($2.6 \times 10^{-13}$), and `1D1D` `solve_wafer_1d1d_linking_scale` ($< 1.4 \times 10^{-14}$).

#### Table 0.8a — Single-Call ($N = 1$) Thermodynamic & Mesoscale Solver Latency (22-Thread Linux Workstation)

| Workload / Kernel | Pure Python | C++17 (`acid_vle_cpp`) | Speedup |
| :--- | ---: | ---: | ---: |
| `H2SO4` 8-species coupled speciation ($N = 1$) | $14{,}564.8\ \mu\text{s}$ | $77.96\ \mu\text{s}$ | **186.8x** |
| `eNRTL + PDH + Solvation` activity ($N = 1$) | $279.4\ \mu\text{s}$ | $3.34\ \mu\text{s}$ | **83.8x** |
| `H2SO4` interfacial VLCE flash ($N = 1$) | $15{,}431.2\ \mu\text{s}$ | $75.63\ \mu\text{s}$ | **204.0x** |
| `HF` oligomerizing VLCE flash ($N = 1$) | $8{,}494.2\ \mu\text{s}$ | $34.20\ \mu\text{s}$ | **248.4x** |
| `H2O2` VLCE flash ($N = 1$) | $382.3\ \mu\text{s}$ | $1.02\ \mu\text{s}$ | **374.4x** |
| `HF` $1\text{ atm}$ bubble-point solve ($N = 1$) | $428.06\ \text{ms}$ | $1.74\ \text{ms}$ | **245.7x** |
| `CARO` 12-species equilibrium VLE ($N = 1$) | $44{,}581.5\ \mu\text{s}$ | $212.87\ \mu\text{s}$ | **209.4x** |
| `0D` `linking_scale` (`H2SO4` conjugate wafer) | $2{,}836.86\ \text{ms}$ | $46.21\ \text{ms}$ | **61.4x** |
| `0D` `simulate_caro_droplet_puddle` ($180\text{ s}$ BDF) | $317.25\ \text{ms}$ | $62.74\ \text{ms}$ | **5.1x** |
| `1D1D` rotating wafer (`H2SO4`, $N = 60$ rings) | $8{,}505.05\ \text{ms}$ | $324.47\ \text{ms}$ | **26.2x** |
| `1D1D` rotating wafer (`HF`, $N = 60$ rings) | $3{,}553.87\ \text{ms}$ | $268.99\ \text{ms}$ | **13.2x** |
| `1D1D` rotating wafer (`CARO` SPM, $N = 60$ rings) | $32{,}214.07\ \text{ms}$ | $508.05\ \text{ms}$ | **63.4x** |
| Presentation plot suite (`generate_presentation_plots.py`) | $31.51\ \text{s}$ | $2.06\ \text{s}$ | **15.3x** |

#### Table 0.8b — CFD-Mesh Batch Throughput ($N = 10^3, 10^5, 10^6$ Cells, OpenMP 22 Threads)

| Batch Evaluator Kernel | Mesh Cells ($N$) | Python ($1\text{T}$)\* | C++17 ($1\text{T}$) | C++17 OpenMP ($22\text{T}$) | $1\text{T}$ Speedup | OpenMP Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `H2SO4` Wafer Thermo/Transport Props | $10^3$ | $0.0809\ \text{s}$ | $0.00010\ \text{s}$ | $0.00028\ \text{s}$ | **824.3x** | **288.9x** |
| `H2SO4` Wafer Thermo/Transport Props | $10^5$ | $8.09\ \text{s}$ | $0.01108\ \text{s}$ | $0.00298\ \text{s}$ | **730.2x** | **2,716.1x** |
| `H2SO4` Wafer Thermo/Transport Props | $10^6$ | $80.90\ \text{s}$ | $0.10700\ \text{s}$ | $0.01835\ \text{s}$ | **756.0x** | **4,408.9x** |
| `H2SO4` Full Coupled VLCE Flash | $10^3$ | $82.44\ \text{s}$ | $0.35547\ \text{s}$ | $0.04132\ \text{s}$ | **231.9x** | **1,995.1x** |
| `H2SO4` Full Coupled VLCE Flash | $10^5$ | $8{,}243.58\ \text{s}$ | $37.38\ \text{s}$ | $4.38\ \text{s}$ | **220.5x** | **1,882.1x** |
| `H2SO4` Full Coupled VLCE Flash | $10^6$ | $82{,}435.76\ \text{s}$ | $376.15\ \text{s}$ | $47.79\ \text{s}$ | **219.2x** | **1,724.9x** |
| `CARO` 12-Species Interfacial VLE | $10^3$ | $44.23\ \text{s}$ | $0.22473\ \text{s}$ | $0.02370\ \text{s}$ | **196.8x** | **1,866.0x** |
| `CARO` 12-Species Interfacial VLE | $10^5$ | $4{,}422.55\ \text{s}$ | $22.54\ \text{s}$ | $2.63\ \text{s}$ | **196.2x** | **1,678.8x** |
| `CARO` 12-Species Interfacial VLE | $10^6$ | $44{,}225.52\ \text{s}$ | $225.36\ \text{s}$\* | $27.71\ \text{s}$ | **196.2x** | **1,596.1x** |

*\*Multi-hour $10^5\text{–}10^6$ single-threaded Python baselines (and $10^6$ single-thread `CARO`) are scaled linearly from directly measured $10^3$/$10^5$-cell per-cell throughput; all OpenMP $10^3, 10^5, 10^6$ timings are measured directly.*

---

## 1. Summary of Recent AI Improvements (`argon` Branch)

### 1.1 Implicit Stiff ODE Integration & Two-Film Rotating-Wafer Evaporation (`linking_scale.py`, `mass_transfer.py`)
* **Replaced Explicit Forward Euler with Implicit BDF / Radau IIA (`scipy.integrate.solve_ivp`)**:
  * Formulated the time-dependent liquid film evaporation as a stiff Initial Value Problem (IVP) tracking the extensive molar inventory vector $\mathbf{n}(t) = [n_{\text{acid}}(t), \, n_{\text{H}_2\text{O}}(t)]^\top$.
  * Eliminated the volume-reset bug where `h2so4_mole_fraction` was called inside the time loop and reset the film thickness to $0.25\text{ mm}$ at every step.
  * Added exact terminal event detection (`target_wt_event` and `zero_flux_event`) to stop integration precisely when the target acid concentration (`mass_frac_required`) or gas-liquid equilibrium is reached.
* **Physically Rigorous Gas + Liquid (Two-Film) Mass Transfer for Rotating Wafers (`mass_transfer.py`, `properties.py`)**:
  * Fixed the rotating-wafer mass transfer correlation (`mode="spinning_wafer"`), which previously used a stationary-disk correlation (`mode="lam disk"`) and passed liquid density ($\sim 1700\text{ kg/m}^3$) and a dummy viscosity ($1.0\text{ Pa}\cdot\text{s}$) instead of true gas-phase film density and viscosity (`get_gas_properties`).
  * Coupled **gas-phase boundary-layer diffusion** (Sparrow & Gregg / Levich laminar spinning disk for $\text{Re}_r < 2.5\times 10^5$ and Kreith / Dorfman turbulent spinning disk for $\text{Re}_r \ge 2.5\times 10^5$) with **liquid-phase ionic & molecular diffusion** ($k_L$ from Nernst–Haskell + Stokes–Einstein diffusivity `get_liquid_diffusivity` and thin-film + Levich liquid boundary layer) via **Two-Film Theory** ($\frac{1}{K_{G,i}} = \frac{1}{k_{G,i}} + \frac{m_i}{k_{L,i}}$).
  * Added true speciated **liquid electrical (ionic) conductivity** $\kappa(w, T)$ (`get_liquid_ionic_conductivity` in `properties.py`) using viscosity- and proton-hopping-corrected Nernst–Einstein ionic mobilities for $\text{H}_3\text{O}^+$, $\text{H}_5\text{O}_2^+$, $\text{HSO}_4^-$, and $\text{SO}_4^{2-}$ (or $\text{H}^+$, $\text{F}^-$, $\text{HF}_2^-$, $\text{H}_2\text{F}_3^-$ for $\text{HF}$).
  * Refactored `comp_data` in `constants.py` into a modular acid registry (`MW`, `mol_weight`, `dif_vol`, `Tc`, `Pc`, `omega`) so new acids can be added without modifying solver logic.
  * Removed broken 3D projection calls (`projection="3d"`) in `tests/test_linking_scale.py` and added a unified 4-panel 2D parametric heatmap dashboard (`media/h2so4_parametric_dashboard_heatmaps.png`).

### 1.2 Implicit Nonlinear Iso-Fugacity VLCE Flash Solver (`vle_solver.py`)
* **Replaced Heuristic $K$-Value Relaxation with Implicit Root Finding (`scipy.optimize.root`)**:
  * Removed the manual fixed-point substitution loop and ad-hoc step-damping (`alpha = 1.0, 0.5, 0.25`) in `run_vlce_flash_calculation`.
  * Formulated the coupled iso-fugacity condition ($f_i^V = f_i^L$) and Rachford–Rice phase-split equation in logarithmic $K$-space ($\mathbf{u} = \ln \mathbf{K}$), solved implicitly via Powell's hybrid method (`'hybr'`) with Levenberg–Marquardt (`'lm'`) fallback.

### 1.3 Thermodynamic & Iso-Fugacity Model Corrections (`vle_solver.py`, `reaction.py`, `activity_eNRTL_and_PDH.py`)
* **True Free-Species Mole Fractions in Liquid Fugacity**:
  * Updated liquid fugacity calculations ($f_i^L = x_{i,\text{free}} \, \gamma_i \, \phi_i^{\text{sat}}(T) \, P_i^{\text{sat}}(T)$) to use the **true equilibrium mole fractions of undissociated molecules** (`x_speciation[0]` for free $\text{H}_2\text{O}$ and `x_speciation[1]` for undissociated $\text{H}_2\text{SO}_4$, $\text{HF}$, or $\text{H}_2\text{O}_2$, plus `x_speciation[6]` for $\text{SO}_3$ in concentrated $\text{H}_2\text{SO}_4$) rather than stoichiometric/apparent mole fractions.
* **3-Equation No-Born Excess Gibbs Energy (`eNRTL + PDH + Solvation/Redlich–Kister`, `born_scale = 0.0`)**:
  * For $\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ (`model='H2SO4'`), paired the **symmetric fused-salt eNRTL + PDH reference state** (`Que, Song & Chen, 2011` Eqs. 16 & 21) with a **33-coefficient ($11 \times 3$) reaction-invariant Chebyshev/Pitzer solvation excess Gibbs energy** $G^{E,\text{solv}}(N_{\text{S}}, N_{\text{W}}, T)$ (`h2so4_invariant_rk_coeffs`, calibrated with `born_scale = 0.0`), guaranteeing exact 8-species and binary Gibbs–Duhem consistency ($<10^{-14}$) from $0\text{–}100\text{ wt\%}$ and $0\text{–}330^\circ\text{C}$.
  * For $\text{HF–H}_2\text{O}$ (`model='HF'`) and $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`), normalized ionic short-range eNRTL activity coefficients to the **unsymmetric aqueous infinite-dilution reference state** ($\ln \gamma_i^{\text{lc},*} = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T) - \ln \gamma_i^{\text{lc}}(\mathbf{x}_w^\infty, T)$) and coupled full-range ($0\text{–}100\text{ wt\%}$) 4-term Redlich–Kister reference-state bridges (`hf_rk_params`, `h2o2_rk_params`).
* **Consistent Non-Ideal Vapor Fugacity ($\hat{\phi}_i^V$) in $T\text{–}x\text{–}y$ Diagrams**:
  * Updated `solve_bubble_point_temperature` to refine $\mathbf{y}$ and $\hat{\phi}_i^V(T, P, \mathbf{y})$ self-consistently and return `(T_bub, y_equil)` directly to `generate_Txy_diagram`.
* **Molality-Basis Normalization & Coupled eNRTL+PDH Speciation for $\text{HF–H}_2\text{O}$ (`reaction.py`, `activity_parameters.py`, `activity_eNRTL_and_PDH.py`)**:
  * Fixed the inverted mass-action law for $K_2$ (`HF + F- <=> HF2-`: $K_2 = \frac{a_{\text{HF}_2^-}}{a_{\text{HF}} a_{\text{F}^-}}$) and $K_3$ (`HF + HF2- <=> H2F3-`: $K_3 = \frac{a_{\text{H}_2\text{F}_3^-}}{a_{\text{HF}} a_{\text{HF}_2^-}}$) in `calculate_hf_equilibrium` (`reaction.py`), which previously divided by $a_{\text{HF}_2^-}$ and $a_{\text{H}_2\text{F}_3^-}$ due to a typographical inversion in Eq. (2)–(3) of Elmaazouzi et al. (2021).
  * Fixed `tau_params_HF` in `activity_parameters.py` to populate species-level keys `('H2O', 'F-')`, `('F-', 'H2O')`, `('H2O', 'HF2-')`, `('HF2-', 'H2O')`, `('H2O', 'H2F3-')`, `('H2F3-', 'H2O')` and anion-fraction-weighted `('H2O', 'H+')`/`('H+', 'H2O')` with the exact Elmaazouzi et al. (2021) Table 2 parameters ($C_1 = \tau_0 - \tau_h/T_0, \, C_2 = \tau_h, \, C_3 = \tau_c$), and coupled $\gamma_i^{(m)}$ self-consistently inside `calculate_hf_equilibrium`, reproducing Tables 4, 5, 6, and 7 of Elmaazouzi et al. (2021) across $0.001\text{–}20\text{ mol/kg}$ and $273.15\text{–}473.15\text{ K}$ to 4 significant figures.
  * Added **Gibbs–Duhem Consistent Redlich–Kister Reference-State Bridge (`hf_rk_params`)** in `activity_eNRTL_and_PDH.py` and calibrated pure-$\text{HF}$ Antoine vapor pressure in `properties.py :: get_psat_hf` to bridge the unsymmetrical aqueous molality reference state to the full-range ($0\text{–}100\text{ wt\% HF}$) pure-liquid Raoult reference state, reproducing the **Munter, Aepli & Kossatz (1947)** $1\text{ atm}$ $T\text{–}x\text{–}y$ diagram (maximum-boiling azeotrope at $\sim 38.3\text{–}38.8\text{ wt\% HF}, \, 111.8^\circ\text{C}$) and **Brosheer, Lenfesty & Elmore (1947)** partial pressures ($2\text{–}30\text{ wt\% HF}, \, 25\text{–}75^\circ\text{C}$).
  * Implemented the **Schotte (1980) / Lee & Kim (2001)** vapor-phase $\text{HF}$ oligomerization model ($i\,\text{HF} \rightleftharpoons (\text{HF})_i, \, i = 2, 6, 8$) in `properties.py :: calculate_hf_vapor_association`, reproducing experimental $1/Z$ vs. $P$ isotherms of **Long, Hildebrand & Morrell (1943)** and vapor speciation of **Wang, Anderko & Young (2002)**.
  * Added **HF-Specific Nernst–Haskell Liquid Diffusivity** (`properties.py :: get_liquid_diffusivity`), **Stefan-Flow High-Flux Mass-Transfer Correction** (`linking_scale.py`, `use_stefan_flow=True`), and **Bidirectional Target Event Detection** in `linking_scale.py` to capture **azeotrope reversal** (sub-azeotropic $<38.2\text{ wt\% HF}$ concentrating upward vs. super-azeotropic $49\text{–}70\text{ wt\% HF}$ depleting downward toward $\sim 38\text{ wt\% HF}$).
  * Added **Jacobian Covariance Parameter Uncertainty Estimates ($\pm 1\sigma$)** in `activity_parameters.py` (`hf_rk_params`) alongside the 33-coefficient reaction-invariant basis `h2so4_invariant_rk_coeffs` (`born_scale = 0.0`) and **Gibbs–Duhem Area Consistency Verification** ($R < 10^{-4}$).

### 1.4 Bug Fixes Across Supporting Modules
* **Unit Consistency (`properties.py`, `utils.py`, `vle_solver.py`)**: Added `MW_HF = 20.006` and `MW_H2O2 = 34.0147` ($\text{g/mol}$) and fixed `h2so4_mole_fraction` in `utils.py` to use consistent $\text{kg/mol}$ molar masses.
* **Model-Specific Liquid Density & Critical Properties**: Added `calculate_hf_density(wt_percent, temperature_kelvin)` and `calculate_h2o2_density(wt_percent, temperature_kelvin)` in `properties.py` and dynamic critical property selection via `comp_data[model]`.
* **Water Antoine Equation (`vapour_pressure.py`)**: Fixed `antoine_pressure_H2O` to use subtraction and base-10 exponentiation (`10 ** log10_P_mmHg`).

### 1.5 Full $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`) Thermodynamic, Speciation, Transport & Film Evaporation Implementation
* **Weak-Acid & Autoprotolysis 6-Species Chemical Speciation (`reaction.py`)**:
  * Implemented `calculate_h2o2_rxn_equi(T)` and `calculate_h2o2_equilibrium(...)` tracking `['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+']` across $0\text{–}100\text{ wt\% H}_2\text{O}_2$ by coupling perhydroxyl dissociation ($\text{H}_2\text{O}_2 + \text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{HO}_2^-$, $\text{p}K_a = 11.75$ at $20^\circ\text{C}$, $\Delta H^\circ = +8.2\text{ kcal/mol}$, Evans & Uri, 1949), water autoprotolysis ($2\text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{OH}^-$), and concentrated $\text{H}_2\text{O}_2$ autoprotolysis ($2\text{H}_2\text{O}_2 \rightleftharpoons \text{H}_3\text{O}_2^+ + \text{HO}_2^-$, $K_2 = 3\times 10^{-17}\text{ M}^2$, Inczédy & Erdey, 1962), reproducing Inczédy & Erdey (1962) Table 1 (including the $[\text{HO}_2^-]$ maximum of $4.2\times 10^{-6}\text{ M}$ at $65\text{ wt\% H}_2\text{O}_2$) and the true vs. apparent glass-electrode $\text{pH}$ curves of Kosinski, Wang, Springer & Anderko (2007).
* **Molecular NRTL + Scatchard (1952) / Manatt & Manatt (2004) 4-Parameter Redlich–Kister VLE & Excess Functions (`activity_parameters.py`, `activity_eNRTL_and_PDH.py`)**:
  * Implemented `tau_params_H2O2`, `h2o2_rk_params`, and `dielectric_mix_H2O2` (incorporating the Gross & Taylor, 1950 excess dielectric polarization).
  * Reproduces the **Scatchard, Kavanagh & Ticknor (1952)** Table I isothermal $P\text{–}x\text{–}y$ dataset ($44.5\text{–}105^\circ\text{C}$, $34$ points, total pressure $\text{MAPE} = 0.40\%$, vapor composition $\text{MAE} = 0.0016$), **Manatt & Manatt (2004)** $0\text{–}160^\circ\text{C}$ VLE tables, **Giguère et al. (1955, 1958)** calorimetric heat of mixing $H^E$ ($0^\circ\text{C}$ and $25^\circ\text{C}$), excess Gibbs energy $G^E$, excess entropy $T S^E$, excess molar volume $V^E$, and the infinite-dilution atmospheric Henry's law constant $K_H(T)$ of **O'Sullivan et al. (1996)** and **Huang & Chen (2010)**.
* **Physical & Transport Properties and Simultaneous Co-Evaporation + Thermal Decomposition (`properties.py`, `linking_scale.py`)**:
  * Added **Easton, Mitchell & Wynne-Jones (1952) / Huckaba & Keyes (1948)** temperature-dependent cubic liquid density correlation (`calculate_h2o2_density`, accurate to $<2\times 10^{-4}\text{ g/cm}^3$ across $0\text{–}96^\circ\text{C}$), **Scatchard (1952) Eq. (8) / Manatt & Manatt (2004) Eq. (11)** pure $\text{H}_2\text{O}_2$ saturation vapor pressure (`get_psat_h2o2`, $T_b = 150.2^\circ\text{C}$), **Phibbs & Giguère (1951)** liquid viscosity, **Giguère et al. (1955)** specific heat capacity, **Borggaard (1972) / van Stroe-Biezen (1993)** liquid diffusivity, and **Foustoukos et al. (2011) / Lin et al. (1991)** first-order thermal decomposition kinetics (`calculate_h2o2_decomposition_rate`) coupled into `linking_scale.py`.

### 1.6 Exact Gibbs–Duhem, Reactive Vapor, Wafer Geometry & Coupled Heat-Transfer Upgrades
* **Exact Multivalent eNRTL, Mole-Fraction PDH & Reaction-Invariant Solvation (`activity_eNRTL.py`, `activity_PDH.py`, `activity_eNRTL_and_PDH.py`)**:
  * Fixed ionic local-composition derivatives in `activity_eNRTL.py` to **multiply** by ion charge magnitude $|z_i|$ (eliminating the $z_a^2 = 4\times$ scaling error on divalent $\text{SO}_4^{2-}$).
  * Fixed the solvent PDH contribution in `activity_PDH.py` to the exact positive derivative $+\frac{2 A_x I_x^{3/2}}{1 + \rho I_x^{1/2}} \ge 0$ and added the mole-fraction $-2 I_x^{3/2}$ term plus symmetric fused-salt $I_x^0$ normalization (`Que, Song & Chen, 2011` Eqs. 16 & 21), eliminating the need for an empirical Born charging term (`born_scale = 0.0` default across all three acids).
  * Replaced the legacy water-only $\ln\gamma_{\text{H}_2\text{O}}^{\text{mid}}$ patch and $40\text{ wt\%}$ logistic sigmoid with a **reaction-invariant Chebyshev/Pitzer solvation excess Gibbs energy** $G^{E,\text{solv}}(N_{\text{S}}, N_{\text{W}})$, guaranteeing exact 8-species and binary Gibbs–Duhem satisfaction ($<10^{-14}$) with zero kink.
* **Activity-Coupled $\text{H}_2\text{SO}_4$ Speciation, Gas-Phase $\text{SO}_3$ Dissociation & Explicit $\text{HF}$ Vapor Association (`reaction.py`, `gas_phase.py`, `vle_solver.py`)**:
  * Coupled `calculate_sulfuric_equilibrium` self-consistently with `eNRTL + PDH` using exact `Que et al. (2011)` Table 10 constants (`suppression_factor = 1.0`).
  * Implemented `gas_phase.py` modeling $\text{H}_2\text{SO}_4(\text{g}) \rightleftharpoons \text{H}_2\text{O}(\text{g}) + \text{SO}_3(\text{g})$ thermal dissociation (Gmitro & Vermeulen, 1964 Eq. 25) and ternary Redlich–Kwong fugacity coefficients (`Que et al., 2011` Table 6), naturally capturing the $\sim 98.3\text{–}99.0\text{ wt\%}$ maximum-boiling azeotrope.
  * Coupled `calculate_hf_vapor_association` fugacity ratios $\hat{\phi}_i^{\text{ch}}(T, P, y_{\text{HF}}) / \phi_i^{\text{sat}}(T)$ directly into `vle_solver.py` for both closed binary VLE and low-partial-pressure open-air wafer evaporation.
* **Exact Wafer Area, Film-Temperature Transport, Stagnant-Air Stefan Flow & Coupled Heat Transfer (`linking_scale.py`, `mass_transfer.py`, `heat_transfer.py`, `utils.py`)**:
  * Fixed wafer area to $A_{\text{wafer}} = \frac{\pi}{4}d^2$ (`linking_scale.py`) and passed `diameter` into `utils.py :: thickness_to_volof_liquid` ($V_0 = \frac{\pi}{4}d^2 h_0$).
  * Evaluated liquid-side $k_L$ at true liquid temperature $T_L(t)$ (`T_liquid`) rather than gas-film temperature, gas molar density at $c_G = P/(R T_{\text{film}})$, multicomponent Stefan blowing factor via stagnant-inert film theory ($N_{\text{air}} = 0$), and chamber exhaust concentration via purge-gas dilution (`purge_flow_slpm`).
  * Implemented `heat_transfer.py` (Watson $\Delta H_{\text{vap},i}(T)$ + Sparrow–Gregg/Dorfman rotating-disk $h_G$ + chuck conductance $h_{\text{chuck}}$) and coupled non-isothermal `thermal_mode="coupled" | "adiabatic"` into `linking_scale.py`.

### 1.7 Full Caro's Acid / SPM (`model='CARO'`) Thermodynamics, Calorimetry & Stationary (`RPM = 0`) Droplet–Puddle Implementation
* **12-Species Speciation with Explicit 4th Non-Redundant Oxygen Balance (`reaction.py`, `constants.py`)**:
  * Implemented `species_CARO` (`[H2O, H2SO4, H2O2, H2SO5, H3O+, HSO4-, SO4--, H5O2+, H3O2+, HSO5-, SO5--, SO3]`) with an explicit **4-element conservation system (`S, H, O, Charge`)** because active peroxide oxygen breaks the linear redundancy between $\text{S, H}$ and $\text{O}$ that holds in binary $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$.
  * Anchored standard thermochemistry ($\Delta_f H^\circ, \Delta_f G^\circ, S^\circ, C_p^\circ$) to **Steele & Appelman (1982)**, **O'Hare, Basile & Appelman (1985)**, and **Wagman et al. (1982)** ($\Delta_r H^\circ = -5.72\text{ kJ/mol}$ for $\text{H}_2\text{O}_2 + \text{HSO}_4^- \rightleftharpoons \text{HSO}_5^- + \text{H}_2\text{O}$, confirming only a $\sim 2\times$ equilibrium shift from $25^\circ\text{C}$ to $150^\circ\text{C}$), and anchored ternary protonation/formation constants to **Ermakov, Larin, Kozlov & Purmal' (2006)** ($K_1(298\text{ K}) = 8.0\times 10^{-4}$, $K_2(298\text{ K}) = 1.2\times 10^{-2}$), **Monger & Redlich (1956)**, and **Ball & Edwards (1956)** ($\text{p}K_{a2} = 9.40$, proving $[\text{SO}_5^{2-}]/[\text{HSO}_5^-] < 10^{-11}$ in concentrated SPM).
  * Supports both full thermodynamic Caro equilibration (`equilibrate_caro=True` for VLCE/equilibrium yield validation) and frozen total-peroxymonosulfate protonation (`equilibrate_caro=False` for finite-rate kinetic ODEs).
* **Gibbs–Duhem-Exact No-Born (`born_scale = 0.0`) Ternary Electrolyte Activity & Henry's Law (`activity_eNRTL_and_PDH.py`, `vle_solver.py`)**:
  * Extended symmetric fused-salt 6-ion PDH (`Pitzer & Simonson, 1986`; `Clegg, Brimblecombe & Wexler, 1998`) plus reaction-invariant ternary excess Gibbs energy $G^{E,\text{mid}}(N_{\text{S}}, N_{\text{W}}, N_{\text{P}})$ via exact complex-step differentiation ($\sum_i x_i \ln\gamma_i = g^E/(RT)$ to $<10^{-12}$), reproducing both physical $K_H^{\text{phys}}(\text{H}_2\text{O}_2)$ and reactive effective $K_H^{\text{eff}}(\text{H}_2\text{O}_2)$ across $0\text{–}96\text{ wt\% }\text{H}_2\text{SO}_4$ (**Ermakov et al., 2006** Table 1; **Larin & Yermakov, 2010**).
* **Exact Zeleznik (1991) Excess Enthalpy / $C_p$ Splines & Exothermic SPM Calorimetry (`properties.py`, `heat_transfer.py`)**:
  * Transcribed the exact 51-point **Zeleznik (1991)** Table 7 (`298.150 K` and `300.000 K`) dimensionless excess enthalpy $H^{(r)}/(RT)$ and heat capacity $C_p/R$ arrays across $x_{\text{H}_2\text{SO}_4} \in [0, 1]$, enforcing exact Gibbs–Duhem partial molar enthalpies $\bar{H}_{\text{H}_2\text{SO}_4}^E, \bar{H}_{\text{H}_2\text{O}}^E$ and Kirchhoff $\partial H^E / \partial T = C_p^E$.
  * Implemented `compute_adiabatic_spm_mixing` and `compute_caro_thermal_sources` coupling sulfuric acid hydration heat ($\sim -75\text{ to }-88\text{ kJ/mol }\text{H}_2\text{O}$), Caro synthesis enthalpy ($-5.72\text{ kJ/mol}$), and exothermic peroxide/Caro decomposition ($-98.0\text{ to }-103.8\text{ kJ/mol}$, **Wu et al., 2008**), accurately reproducing **Christenson et al. (2008)** adiabatic SPM mixing temperature spikes ($72\text{–}138^\circ\text{C}$ across $10:1$ to $2:1$ mixes).
* **Stationary (`RPM = 0`) Single-Droplet-into-$\text{H}_2\text{SO}_4$-Puddle Bubbling & Radical Solver (`linking_scale.py :: simulate_caro_droplet_puddle`, `mass_transfer.py`)**:
  * Coupled **Dalleska et al. (2000)** / **Johnson, Katritzky & Shapiro (1969)** Hammett-$H_0(w, T)$-catalyzed Caro formation/hydrolysis, **Wu et al. (2008)** thermal + cross-peroxide decomposition, **Vogt (1987)** $\text{O}_2$ micro-bubble mass-transfer enhancement ($k_L / k_{L,0}$), and quasi-steady-state free-radical speciation ($\text{SO}_4^{\bullet -}/\text{HSO}_4^\bullet$, $\bullet\text{OH}$, $\text{HO}_2^\bullet$, ${}^1\text{O}_2$) for a single stationary droplet (`droplet_type="CARO"` or violent-bubbling `droplet_type="H2O2"`) impacting a stationary $\text{H}_2\text{SO}_4$ puddle (`RPM = 0`).

### 1.8 Axisymmetric `1D1D` Top-Jet Rotating-Wafer Hydrodynamics, Non-Fixed Conjugate-Wafer Heat Transfer, Wetting/Puddle Physics & Multi-Acid Coupling
* **Axisymmetric 1D Shallow-Water + Non-Synchronous Coriolis Slip + 4-Regime Hydraulic-Jump + Wetting/Rivulet Hydrodynamics (`linking_scale.py :: solve_ipatova_2021_ode`, `solve_wafer_1d_hydrodynamics`, `properties.py`)**:
  * Implemented the exact 4-regime depth-averaged Kármán–Pohlhausen shallow-water + non-synchronous Coriolis azimuthal-slip ODE system of **Ipatova, Smirnov & Mogilevskiy (2021)** (`solve_ipatova_2021_ode`, `classify_ipatova_fixed_point`, `ipatova_2021_simplified_static_jump`) alongside the dimensional evaporative top-jet wafer solver (`solve_wafer_1d_hydrodynamics`; **Wang & Khayat, 2018**; **Burns, Ramshaw & Jachuck, 2003**), capturing gravitational free-fall nozzle acceleration ($V_{\text{imp}} = \sqrt{V_{\text{noz}}^2 + 2 g H_{\text{noz}}}$), potential-core stagnation transition, radial inertia, coupled Coriolis azimuthal slip $v_1(r) \in [-1, 0]$ with counter-rotation prevention ($v_m = -68/175$), effective centrifugal-Coriolis factor $K_{\text{Cor}}(v_1) = 1 + 2v_1 + \frac{155}{126}v_1^2$, all four rotational jump regimes (`Regime I` $\omega < 1$, `Regime II` $1 < \omega < \omega_* \approx 1.31$ with outer sonic saddle $r_t$, `Regime III` $\omega_* < \omega < \omega_{**} \approx 1.35$ continuous subcritical hump $\Delta h = 0$, and `Regime IV` $\omega > \omega_{**}$ globally supercritical spin-off), and Nusselt outer asymptotics.
  * Coupled inward subcritical capillary/centrifugal puddle backwater integration, Rayleigh–Bush–Aristoff + capillary Weber ($\text{We} = 1$) circular hydraulic jump location, bounded ~30–38% rotational jump displacement & smoothing $\Delta h \to 0$ (**Ipatova et al., 2021**; **Thomas, Faghri & Hankey, 1991**; **Ozar, Cetegen & Faghri, 2003**; **Bhagat et al., 2018**; **Bush & Aristoff, 2003**; **Wang et al., 2020**), hydrophilic vs. hydrophobic Young/Zisman contact angles (`get_wafer_contact_angle_deg`), Young–Laplace rim capillary dam ($h_{\text{cap}} = 2\ell_c \sin(\theta_e/2)$), advancing dry-wafer puddle arrest ($r_{\text{puddle}}$), and **El-Genk & Saber (2001)** / **Yan & Okamoto (2022)** minimum wetting film thickness $h_{\min}(\theta_e)$ with partial-wetting rivulet fraction $f_{\text{wet}}(r) \in [0, 1]$ and captive zero-outlet dryout ($Q_{\text{out}}(R) = 0$ when $\dot{V}_{\text{evap}} \ge Q_{\text{in}}$).
* **Non-Fixed Conjugate Silicon Wafer Conduction (`heat_transfer.py`, `linking_scale.py`)**:
  * Eliminated the fixed isothermal wafer-boundary assumption by adding dynamic crystalline silicon substrate properties ($k_{\text{Si}}(T) = 148(300/T)^{1.3}\text{ W/(m}\cdot\text{K)}$, $c_{p,\text{Si}}(T)$, **Glassbrenner & Slack, 1964**), 0D `thermal_mode="conjugate_wafer"` in `linking_scale(...)`, and simultaneous $2N \times 2N$ block-coupled 1D radial liquid energy + 1D radial silicon wafer conduction (`_solve_coupled_1d1d_thermal_system`, `solve_conjugate_wafer_temperature_1d`) with `free_spinning_air`, `n2_cushion_chuck`, and `insulated` backside boundary conditions (**Rice, Faghri & Cetegen, 2005**).
* **Local Jet/Rotation Heat & Mass Transfer, Gill–Sankarasubramanian Taylor–Aris Dispersion & Unified 4-Acid Solver (`mass_transfer.py`, `linking_scale.py :: solve_wafer_1d1d_linking_scale`)**:
  * Coupled core stagnation-jet Sherwood/Nusselt blending + **Prieling & Steiner (2013)** Kapitza wavy-film liquid mass-transfer enhancement (`local_wafer_mass_transfer_coefficient`), **Gill & Sankarasubramanian (1970)** developing semi-parabolic **Taylor–Aris** radial dispersion $D_{r,\text{eff}}(r)$, radial Peclet and evaporative/dispersive/reactive Damköhler numbers ($\text{Pe}_r, \text{Da}_{\text{evap}}, \text{Da}_{\text{disp}}, \text{Da}_{\text{rxn}}$) under axisymmetric perfect angular mixing ($\partial/\partial\theta = 0$), and full steady-state + transient multi-acid coupling across `H2SO4`, `HF`, `H2O2`, and `CARO` (including Zeleznik differential dilution heat and exothermic SPM synthesis/decomposition).

---

## 2. Workflow of Solver (Thermodynamic & Iso-Fugacity VLCE Engine)

The core phase-equilibrium engine resides in `vle_solver.py` and supports **$\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ (`model='H2SO4'`)**, **$\text{HF–H}_2\text{O}$ (`model='HF'`)**, **$\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`)**, and **Caro's Acid / SPM (`model='CARO'`)** through a unified modular pipeline (`_evaluate_thermo_state` and `evaluate_caro_vle_state`).

### 2.1 Solver Architecture & Workflow Tree Diagram

```text
====================================================================================================
                  THERMODYNAMIC & ISO-FUGACITY VLCE SOLVER WORKFLOW TREE
====================================================================================================

 [INPUT STATE]
  ├── Mass % Acid (wt%), System Temperature T [K], System Pressure P [Pa], Model ('H2SO4', 'HF', or 'H2O2')
  │
  ▼
 [STEP 1: INITIAL CONDITION & STOICHIOMETRIC FEED]  ──► (vle_solver.py :: initial_condition)
  ├── Convert wt% ──► Apparent Feed Mole Fractions z = [z_acid, z_H2O]  (utils.py :: h2so4_mole_fraction)
  ├── Estimate ideal K-values: K_i^(0) = (Pc_i/P)*exp(5.37*(1+omega_i)*(1 - Tc_i/T))  (Wilson, 1969)
  └── Solve initial Rachford-Rice vapor fraction psi_0 & seed log-K vector: u^(0) = [ln K_acid, ln K_H2O]
  │
  ▼
 ╔════════════════════════════════════════════════════════════════════════════════════════════════╗
 ║                   IMPLICIT NONLINEAR SOLVER LOOP (vle_solver.py)                              ║
 ║   • Flash Mode (run_vlce_flash_calculation):  scipy.optimize.root ('hybr' / 'lm') on u = ln K  ║
 ║   • Bubble/Dew Mode (solve_bubble_point_temperature): scipy.optimize.brentq on T_bub          ║
 ╠════════════════════════════════════════════════════════════════════════════════════════════════╣
 ║                                                                                                ║
 ║  ├──► [STEP 2A: PHASE SPLIT (Flash Only)]  ──► (vapour_pressure.py :: rachford_rice_psi)       ║
 ║  │     ├── Fast subcooled check: if sum(z_i * K_i^(0)) <= 1 ──► psi = 0, x = z_feed            ║
 ║  │     ├── Otherwise solve Rachford-Rice for psi = V/F in [0, 1]                               ║
 ║  │     └── Apparent Liquid x_i = z_i / (1 + psi*(K_i - 1)),  Trial Vapor y_i = K_i * x_i       ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 2B: LIQUID CHEMICAL SPECIATION] ──► (reaction.py)                                  ║
 ║  │     ├── IF model == 'H2SO4': (rxn_equi & calculate_sulfuric_equilibrium)                    ║
 ║  │     │    ├── 5 Equilibria: K_1..K_5(T) via ln K_r = A_r + B_r/T (coupled with eNRTL+PDH)    ║
 ║  │     │    ├── Solve 8x8 nonlinear system in log-mole space (w_k = ln n_k) via root('lm')     ║
 ║  │     │    └── Outputs 8 true species mole fractions x_spec:                                  ║
 ║  │     │         [H2O, H2SO4, H3O+, HSO4-, SO4--, H5O2+, SO3, H2S2O7]                          ║
 ║  │     │                                                                                       ║
 ║  │     ├── IF model == 'HF': (calculate_hf_rxn_equi & calculate_hf_equilibrium)                ║
 ║  │     │    ├── Scale (x_HF, x_H2O) to 1 kg H2O molality basis (m_H2O = 55.5093 mol/kg)        ║
 ║  │     │    ├── 3 Equilibria: K_1..K_3(T) (coupled with eNRTL+PDH & water-limited K1)          ║
 ║  │     │    ├── Solve 5x5 molality system via root('lm') and rescale to mole fractions         ║
 ║  │     │    └── Outputs 6 true species mole fractions x_spec:                                  ║
 ║  │     │         [H2O, HF, H+, F-, HF2-, H2F3-]                                                ║
 ║  │     │                                                                                       ║
 ║  │     └── IF model == 'H2O2': (calculate_h2o2_rxn_equi & calculate_h2o2_equilibrium)          ║
 ║  │          ├── 3 Protolysis & Autoprotolysis Equilibria (K_1, K_w, K_p)                       ║
 ║  │          └── Closed-form electroneutral solution ──► 6 true species mole fractions x_spec:  ║
 ║  │               [H2O, H2O2, H3O+, HO2-, OH-, H3O2+]                                           ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 3: 3-TERM ELECTROLYTE ACTIVITY COEFFICIENTS] ──► (activity_eNRTL_and_PDH.py)       ║
 ║  │     ├── Liquid Density rho_L(wt%, T) & Mixed Dielectric Constant epsilon_mix(x_spec, T)     ║
 ║  │     ├── (1) Short-Range eNRTL: ln gamma_i^eNRTL  (symmetric for H2SO4; unsymmetric HF/H2O2) ║
 ║  │     ├── (2) Long-Range Electrostatics: ln gamma_i^PDH  (symmetric I_x^0 for H2SO4)          ║
 ║  │     ├── (3) Reaction-Invariant Solvation (H2SO4) / 4-Term Redlich-Kister Bridge (HF, H2O2)  ║
 ║  │     └── Combine (no Born term, born_scale = 0):                                             ║
 ║  │          gamma_i = exp(ln gamma_i^eNRTL + ln gamma_i^PDH + ln gamma_i^mid)                  ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 4: LIQUID & REACTIVE VAPOR FUGACITIES] ──► (gas_phase.py, properties.py)           ║
 ║  │     ├── Pure Saturation Pressures P_i^sat(T):                                               ║
 ║  │     │    ├── H2O: get_psat_water   │ H2SO4 & SO3: get_psat_h2so4_extended, get_psat_so3_que ║
 ║  │     │    ├── HF:  get_psat_hf      │ H2O2:        get_psat_h2o2 (Scatchard / Manatt)        ║
 ║  │     ├── True Liquid Fugacity: f_i^L = x_{i,free} * gamma_i * phi_i^sat(T) * P_i^sat(T)      ║
 ║  │     │    └── H2SO4 total sulfur vapor fugacity includes dissolved/reactive SO3 contribution ║
 ║  │     └── Gas-Phase Fugacity Coefficient phi_i^V(T, P, y):                                    ║
 ║  │          ├── H2SO4: H2SO4(g) <=> H2O(g) + SO3(g) + Ternary Redlich-Kwong EOS (gas_phase.py) ║
 ║  │          ├── HF:    Schotte / Lee & Kim (HF)_{1,2,6,8} Chemical Association EOS             ║
 ║  │          └── H2O2:  Ideal low-pressure vapor (phi_i^V = 1.0)                                ║
 ║  │                                                                                             ║
 ║  └──► [STEP 5: ISO-FUGACITY RESIDUAL & JACOBIAN UPDATE]                                        ║
 ║        ├── Thermodynamic K-value: K_i^thermo = f_i^L / (x_i * phi_i^V * P)                     ║
 ║        ├── Flash Residual:   R_i(u) = u_i - ln(K_i^thermo) = 0   ──► Update u via Powell/LM    ║
 ║        └── Bubble Residual:  R_bub(T) = sum_i [ f_i^L(T) / (phi_i^V(T)*P) ] - 1 = 0 ──► Brentq ║
 ╚════════════════════════════════════════════════════════════════════════════════════════════════╝
  │
  ▼
 [CONVERGED OUTPUTS]
  └── Equilibrium Liquid x_equil, Equilibrium/Interfacial Vapor y_equil, Speciation x_spec, Density rho_L
```

```mermaid
flowchart TD
    A["Input State: wt% Solute, T, P, model ('H2SO4', 'HF', or 'H2O2')"] --> B["Step 1: initial_condition (vle_solver.py)<br/>Stoichiometric feed z_i, Wilson K_i^0, initial Rachford-Rice psi_0"]
    B --> C{"Solver Mode?"}
    C -->|Isothermal Flash| D["Trial u = ln K<br/>Rachford-Rice Phase Split (psi)<br/>x_i = z_i / (1 + psi*(K_i - 1)), y_i = K_i*x_i"]
    C -->|Bubble / Dew Point| E["Fixed Apparent Liquid x_i<br/>Trial Temperature T_bub & Vapor y_i"]
    D --> F{"Step 2: Chemical Speciation<br/>(reaction.py)"}
    E --> F
    F -->|model == 'H2SO4'| G["5 Reactions (K1..K5) coupled with eNRTL+PDH<br/>8 Species: H2O, H2SO4, H3O+, HSO4-, SO4--, H5O2+, SO3, H2S2O7"]
    F -->|model == 'HF'| H["3 Reactions (K1..K3) on 55.51 m molality scale<br/>6 Species: H2O, HF, H+, F-, HF2-, H2F3-"]
    F -->|model == 'H2O2'| H2["3 Protolysis/Autoprotolysis Equilibria (K1, Kw, Kp)<br/>6 Species: H2O, H2O2, H3O+, HO2-, OH-, H3O2+"]
    G --> I["Step 3: 3-Term Liquid Activity Coefficients (born_scale = 0)<br/>ln γ_i = ln γ_i^eNRTL + ln γ_i^PDH + ln γ_i^mid"]
    H --> I
    H2 --> I
    I --> J["Step 4: Iso-Fugacity Evaluation (_evaluate_thermo_state)<br/>Liquid: f_i^L = x_{i,free} * γ_i * φ_i^sat * P_i^sat(T)<br/>Vapor: Reactive SO3+RK EOS (H2SO4) | (HF)_{1,2,6,8} Assoc. EOS (HF) | Ideal (H2O2)"]
    J --> K{"Step 5: Converged?"}
    K -->|No - Flash| L["Update u = ln K via scipy.optimize.root ('hybr'/'lm')<br/>Residual: R_i = u_i - ln(K_i^thermo) = 0"]
    L --> D
    K -->|No - Bubble/Dew| M["Update T_bub via scipy.optimize.brentq<br/>Residual: sum(y_i^*) - 1 = 0"]
    M --> E
    K -->|Yes| N["Output Converged (x_equil, y_equil, T_bub, x_speciation, rho_L)"]
```

---

### 2.2 Step 1: Initial Condition & Feed Conversion (`initial_condition`)
* **Files & Functions**: `vle_solver.py :: initial_condition` $\to$ `utils.py :: h2so4_mole_fraction`, `vapour_pressure.py :: wilsons_equation_k`, `vapour_pressure.py :: rachford_rice_psi`.
* **Equations Used**:
  1. **Mass Fraction to Apparent Mole Fraction Conversion**:
     Given acid weight percentage $w_{\text{acid}} \in (0, 100)$, the apparent (stoichiometric) binary feed mole fractions $\mathbf{z} = [z_{\text{acid}}, z_{\text{H}_2\text{O}}]^\top$ are:
     $$z_{\text{acid}} = \frac{\frac{w_{\text{acid}}}{M_{\text{acid}}}}{\frac{w_{\text{acid}}}{M_{\text{acid}}} + \frac{100 - w_{\text{acid}}}{M_{\text{H}_2\text{O}}}}, \qquad z_{\text{H}_2\text{O}} = 1 - z_{\text{acid}}$$
  2. **Wilson's $K$-Value Seed**:
     $$K_i^{(0)} = \frac{P_{c,i}}{P} \exp\!\left[5.37(1 + \omega_i)\left(1 - \frac{T_{c,i}}{T}\right)\right]$$
  3. **Rachford–Rice Phase Split Equation**:
     Solves for the molar vapor-to-feed fraction $\psi = \frac{V}{F} \in [0, 1]$ using Brent's root-finding method (`brentq`):
     $$g(\psi) = \sum_{i \in \{\text{acid}, \text{H}_2\text{O}\}} \frac{z_i (K_i - 1)}{1 + \psi (K_i - 1)} = 0$$
     * If $g(0) \le 0$: the mixture is subcooled liquid ($\psi = 0$).
     * If $g(1) \ge 0$: the mixture is superheated vapor ($\psi = 1$).
* **Assumptions**: Wilson's correlation assumes ideal Raoult/corresponding-states behavior solely to construct a starting guess $\psi_0$; it is immediately superseded by the full electrolyte thermodynamic evaluation in Step 2–5.
* **References**: Wilson (1969); Rachford & Rice (1952).

---

### 2.3 Step 2: Liquid Chemical Speciation (`reaction.py` — $\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$, & $\text{CARO}$)

Strong and associating acids do not exist simply as binary monomers in water; they dissociate into ions and form hydrated clusters or anhydrides. The solver computes the **true species mole fractions** $\mathbf{x}_{\text{spec}}$ from the apparent binary composition $(x_{\text{acid}}, x_{\text{H}_2\text{O}})$.

#### A. Sulfuric Acid–Water System (`model='H2SO4'`)
* **Files & Functions**: `reaction.py :: rxn_equi`, `reaction.py :: calculate_sulfuric_equilibrium`.
* **Species Vector ($N_s = 8$)**:
  $$\mathcal{S}_{\text{H}_2\text{SO}_4} = \big[\underbrace{\text{H}_2\text{O}}_{0}, \, \underbrace{\text{H}_2\text{SO}_4}_{1}, \, \underbrace{\text{H}_3\text{O}^+}_{2}, \, \underbrace{\text{HSO}_4^-}_{3}, \, \underbrace{\text{SO}_4^{2-}}_{4}, \, \underbrace{\text{H}_5\text{O}_2^+}_{5}, \, \underbrace{\text{SO}_3}_{6}, \, \underbrace{\text{H}_2\text{S}_2\text{O}_7}_{7}\big]$$
* **Chemical Equilibria ($5$ Independent Reactions)**:
  $$\begin{aligned}
  \text{(R1) First Dissociation:} &\quad \text{H}_2\text{SO}_4 + \text{H}_2\text{O} \rightleftharpoons \text{HSO}_4^- + \text{H}_3\text{O}^+ \qquad &K_1(T) \\
  \text{(R2) Second Dissociation:} &\quad \text{HSO}_4^- + \text{H}_2\text{O} \rightleftharpoons \text{SO}_4^{2-} + \text{H}_3\text{O}^+ \qquad &K_2(T) \\
  \text{(R3) Zundel Ion Hydration:} &\quad \text{H}_3\text{O}^+ + \text{H}_2\text{O} \rightleftharpoons \text{H}_5\text{O}_2^+ \qquad &K_3(T) \\
  \text{(R4) Anhydride Hydration:} &\quad \text{SO}_3 + \text{H}_2\text{O} \rightleftharpoons \text{H}_2\text{SO}_4 \qquad &K_4(T) \\
  \text{(R5) Disulfuric Formation:} &\quad \text{SO}_3 + \text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_2\text{S}_2\text{O}_7 \qquad &K_5(T)
  \end{aligned}$$
  where $\ln K_r(T) = A_r + \frac{B_r}{T}$ using the exact unmodified `Que, Song & Chen (2011)` Table 10 constants (`suppression_factor = 1.0` default).
* **Nonlinear Algebraic System ($8\times 8$ in Log-Mole Space $w_k = \ln n_k$)**:
  Defining $n_k = \exp(w_k)$, $n_{\text{tot}} = \sum_{k=0}^7 n_k$, $x_k = \frac{n_k}{n_{\text{tot}}}$, and chemical activities $a_k = x_k \gamma_k$:
  $$\begin{aligned}
  f_1(\mathbf{w}) &= \ln a_{\text{HSO}_4^-} + \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{H}_2\text{SO}_4} - \ln a_{\text{H}_2\text{O}} - \ln K_1 = 0 \\
  f_2(\mathbf{w}) &= \ln a_{\text{SO}_4^{2-}} + \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{HSO}_4^-} - \ln a_{\text{H}_2\text{O}} - \ln K_2 = 0 \\
  f_3(\mathbf{w}) &= \ln a_{\text{H}_5\text{O}_2^+} - \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{H}_2\text{O}} - \ln K_3 = 0 \\
  f_4(\mathbf{w}) &= \ln a_{\text{H}_2\text{SO}_4} - \ln a_{\text{SO}_3} - \ln a_{\text{H}_2\text{O}} - \ln K_4 = 0 \\
  f_5(\mathbf{w}) &= \ln a_{\text{H}_2\text{S}_2\text{O}_7} - \ln a_{\text{SO}_3} - \ln a_{\text{H}_2\text{SO}_4} - \ln K_5 = 0 \\
  f_6(\mathbf{w}) &= \underbrace{\left(n_{\text{H}_2\text{SO}_4} + n_{\text{HSO}_4^-} + n_{\text{SO}_4^{2-}} + n_{\text{SO}_3} + 2 n_{\text{H}_2\text{S}_2\text{O}_7}\right)}_{\text{Total Sulfur Moles}} - n_{\text{S}}^{\text{init}} = 0 \\
  f_7(\mathbf{w}) &= \underbrace{\left(2 n_{\text{H}_2\text{O}} + 2 n_{\text{H}_2\text{SO}_4} + 3 n_{\text{H}_3\text{O}^+} + n_{\text{HSO}_4^-} + 5 n_{\text{H}_5\text{O}_2^+} + 2 n_{\text{H}_2\text{S}_2\text{O}_7}\right)}_{\text{Total Hydrogen Moles}} - n_{\text{H}}^{\text{init}} = 0 \\
  f_8(\mathbf{w}) &= \underbrace{\left(n_{\text{H}_3\text{O}^+} + n_{\text{H}_5\text{O}_2^+}\right) - \left(n_{\text{HSO}_4^-} + 2 n_{\text{SO}_4^{2-}}\right)}_{\text{Electroneutrality}} = 0
  \end{aligned}$$
  Solved implicitly using `scipy.optimize.root(..., method='lm')` (with `'hybr'` fallback), coupled in an outer damped fixed-point loop (`use_activity=True` default, `mid_range_A=0`) with `eNRTL + symmetric PDH` activity coefficients (or ideal mole-fraction mass action $a_k = x_k$ when `use_activity=False`).

#### B. Hydrogen Fluoride–Water System (`model='HF'`)
* **Files & Functions**: `reaction.py :: calculate_hf_rxn_equi`, `reaction.py :: calculate_hf_equilibrium`.
* **Species Vector ($N_s = 6$)**:
  $$\mathcal{S}_{\text{HF}} = \big[\underbrace{\text{H}_2\text{O}}_{0}, \, \underbrace{\text{HF}}_{1}, \, \underbrace{\text{H}^+}_{2}, \, \underbrace{\text{F}^-}_{3}, \, \underbrace{\text{HF}_2^-}_{4}, \, \underbrace{\text{H}_2\text{F}_3^-}_{5}\big]$$
* **Chemical Equilibria ($3$ Molality-Scale Reactions, $T_0 = 298.15\text{ K}$)**:
  $$\begin{aligned}
  \text{(R1) Weak Acid Ionization:} &\quad \text{HF} \rightleftharpoons \text{H}^+ + \text{F}^- \qquad &K_1(T) \\
  \text{(R2) Bifluoride Formation:} &\quad \text{HF} + \text{F}^- \rightleftharpoons \text{HF}_2^- \qquad &K_2(T) \\
  \text{(R3) Dihydrogen Trifluoride:} &\quad \text{HF} + \text{HF}_2^- \rightleftharpoons \text{H}_2\text{F}_3^- \qquad &K_3(T)
  \end{aligned}$$
  $$\ln K_r(T) = \ln K_r(T_0) + K_{b,r}\!\left(\frac{1}{T} - \frac{1}{T_0}\right) + K_{c,r}\!\left(\ln\frac{T}{T_0} + \frac{T_0}{T} - 1\right)$$
* **Molality-Scale Normalization & $5\times 5$ Nonlinear System**:
  Input feed moles $(n_{\text{HF}}^{\text{init}}, n_{\text{H}_2\text{O}}^{\text{init}})$ are scaled to $1\text{ kg}$ of solvent water ($m_{\text{H}_2\text{O}}^{\text{ref}} = \frac{1000}{18.015} = 55.5093\text{ mol/kg}$):
  $$m_{\text{HF}}^{\text{init}} = n_{\text{HF}}^{\text{init}} \frac{m_{\text{H}_2\text{O}}^{\text{ref}}}{n_{\text{H}_2\text{O}}^{\text{init}}}$$
  Solving for $\mathbf{m} = [m_{\text{HF}}, \, m_{\text{H}^+}, \, m_{\text{F}^-}, \, m_{\text{HF}_2^-}, \, m_{\text{H}_2\text{F}_3^-}]^\top$ via `root(..., method='lm')`:
  $$\begin{aligned}
  K_1 \, a_{\text{HF}} - a_{\text{H}^+} a_{\text{F}^-} &= 0 \\
  K_2 \, a_{\text{HF}} a_{\text{F}^-} - a_{\text{HF}_2^-} &= 0 \\
  K_3 \, a_{\text{HF}} a_{\text{HF}_2^-} - a_{\text{H}_2\text{F}_3^-} &= 0 \\
  \left(m_{\text{HF}} + m_{\text{F}^-} + 2 m_{\text{HF}_2^-} + 3 m_{\text{H}_2\text{F}_3^-}\right) - m_{\text{HF}}^{\text{init}} &= 0 \quad \text{(Fluorine Balance)} \\
  m_{\text{H}^+} - \left(m_{\text{F}^-} + m_{\text{HF}_2^-} + m_{\text{H}_2\text{F}_3^-}\right) &= 0 \quad \text{(Electroneutrality)}
  \end{aligned}$$
* **Assumptions**:
  1. Chemical proton-transfer and association reactions reach local equilibrium instantaneously relative to macroscopic phase-transfer timescales ($\text{Da} = \frac{\tau_{\text{diff}}}{\tau_{\text{rxn}}} \gg 10^6$).
  2. Oxygen mole balance in $\text{H}_2\text{SO}_4$ is automatically satisfied by the stoichiometric combination of Sulfur, Hydrogen, and Electroneutrality balances.
* **References**: Que et al. (2011); Clegg & Brimblecombe (1995); Elmaazouzi et al. (2021); Hamer & Wu (1970).

#### C. Hydrogen Peroxide–Water System (`model='H2O2'`)
* **Files & Functions**: `reaction.py :: calculate_h2o2_rxn_equi`, `reaction.py :: calculate_h2o2_equilibrium`.
* **Species Vector ($N_s = 6$)**:
  $$\mathcal{S}_{\text{H}_2\text{O}_2} = \big[\underbrace{\text{H}_2\text{O}}_{0}, \, \underbrace{\text{H}_2\text{O}_2}_{1}, \, \underbrace{\text{H}_3\text{O}^+}_{2}, \, \underbrace{\text{HO}_2^-}_{3}, \, \underbrace{\text{OH}^-}_{4}, \, \underbrace{\text{H}_3\text{O}_2^+}_{5}\big]$$
* **Chemical Equilibria ($3$ Coupled Protolysis & Autoprotolysis Reactions)**:
  $$\begin{aligned}
  \text{(R1) Weak-Acid Perhydroxyl Dissociation:} &\quad \text{H}_2\text{O}_2 + \text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{HO}_2^- \qquad &K_1(T), \;\; \Delta H_1^\circ = +8.2\text{ kcal/mol} \\
  \text{(R2) Water Autoprotolysis:} &\quad 2\,\text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{OH}^- \qquad &K_{w,\text{sym}}(T), \;\; \Delta H_w^\circ = +13.34\text{ kcal/mol} \\
  \text{(R3) Concentrated }\text{H}_2\text{O}_2\text{ Autoprotolysis:} &\quad 2\,\text{H}_2\text{O}_2 \rightleftharpoons \text{H}_3\text{O}_2^+ + \text{HO}_2^- \qquad &K_{p,\text{sym}}(T), \;\; \Delta H_p^\circ = +12.4\text{ kcal/mol}
  \end{aligned}$$
  Because $\text{H}_2\text{O}_2$ is a very weak acid ($\text{p}K_a = 11.75$ at $20^\circ\text{C}$, $\text{p}K_a = 11.65$ at $25^\circ\text{C}$, $K_1(20^\circ\text{C}) = 2.90\times 10^{-14}$, $K_2 = [\text{H}_3\text{O}_2^+][\text{HO}_2^-] = 3.0\times 10^{-17}\text{ M}^2$ in anhydrous $\text{H}_2\text{O}_2$), ionic concentrations remain $O(10^{-6}\text{–}10^{-9}\text{ M})$. Combining $(\text{R1})\text{–}(\text{R3})$ with exact electroneutrality ($[\text{H}_3\text{O}^+] + [\text{H}_3\text{O}_2^+] = [\text{HO}_2^-] + [\text{OH}^-]$) yields the exact closed-form speciation solution:
  $$x_{\text{H}_3\text{O}^+} = \sqrt{\frac{K_1 x_w x_p + K_{w,\text{sym}} x_w^2}{1 + \dfrac{K_{p,\text{sym}}}{K_1}\dfrac{x_p}{x_w}}}, \qquad x_{\text{H}_3\text{O}_2^+} = x_{\text{H}_3\text{O}^+} \frac{K_{p,\text{sym}}}{K_1}\frac{x_p}{x_w}, \qquad x_{\text{HO}_2^-} = \frac{K_1 x_w x_p}{x_{\text{H}_3\text{O}^+}}, \qquad x_{\text{OH}^-} = \frac{K_{w,\text{sym}} x_w^2}{x_{\text{H}_3\text{O}^+}}$$
  which reproduces Table 1 of **Inczédy & Erdey (1962)** across $0\text{–}100\text{ wt\% H}_2\text{O}_2$ (including the perhydroxyl anion maximum $[\text{HO}_2^-] = 4.2\times 10^{-6}\text{ M}$ at $65\text{ wt\% H}_2\text{O}_2$ where homogeneous decomposition peaks) and the true vs. apparent glass-electrode $\text{pH}$ curves of **Kosinski, Wang, Springer & Anderko (2007)**.
* **References**: Evans & Uri (1949); Inczédy & Erdey (1962); Kosinski, Wang, Springer & Anderko (2007); Mitchell & Wynne-Jones (1955, 1956); Kolczynski et al. (1957).

#### D. Caro's Acid / Sulfuric–Peroxide Mixture (`model='CARO'`)
* **Files & Functions**: `reaction.py :: calculate_caro_rxn_equi`, `reaction.py :: calculate_caro_equilibrium`, `activity_eNRTL_and_PDH.py :: eNRTL_activity_coefficients(..., model='CARO')`.
* **Species Vector ($N_s = 12$)**:
  $$\mathcal{S}_{\text{CARO}} = \big[\underbrace{\text{H}_2\text{O}}_{0}, \, \underbrace{\text{H}_2\text{SO}_4}_{1}, \, \underbrace{\text{H}_2\text{O}_2}_{2}, \, \underbrace{\text{H}_2\text{SO}_5}_{3}, \, \underbrace{\text{H}_3\text{O}^+}_{4}, \, \underbrace{\text{HSO}_4^-}_{5}, \, \underbrace{\text{SO}_4^{2-}}_{6}, \, \underbrace{\text{H}_5\text{O}_2^+}_{7}, \, \underbrace{\text{H}_3\text{O}_2^+}_{8}, \, \underbrace{\text{HSO}_5^-}_{9}, \, \underbrace{\text{SO}_5^{2-}}_{10}, \, \underbrace{\text{SO}_3}_{11}\big]$$
* **Why an Explicit 4th Non-Redundant Oxygen Balance Is Mandatory**:
  In binary $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$, every oxygen atom satisfies $2\,n_{\text{O}} = 6\,n_{\text{S}} + n_{\text{H}} - q$, making the oxygen balance redundant with $(\text{S, H, Charge})$. Adding peroxo species ($\text{H}_2\text{O}_2, \text{H}_3\text{O}_2^+, \text{H}_2\text{SO}_5, \text{HSO}_5^-, \text{SO}_5^{2-}$) introduces an extra active oxygen per O–O bond, **breaking that redundancy** and requiring 4 independent conservation laws ($\text{S}$, $\text{H}$, $\text{O}$ or active-peroxo $\text{O}^*$, and $\text{Charge}=0$) plus 8 mass-action equilibria ($12\times 12$ system in log-mole space $w_k = \ln n_k$).
* **Coupled Chemical Equilibria ($8$ Reactions)**:
  In addition to the $4$ sulfuric acid backbone equilibria ($\text{H}_2\text{SO}_4$ 1st & 2nd dissociations, Zundel $\text{H}_5\text{O}_2^+$ hydration, and $\text{SO}_3$ dehydration from Que et al., 2011), `model='CARO'` solves:
  $$\begin{aligned}
  \text{(R5) Peroxonium Protonation (Ermakov et al., 2006):} &\quad \text{H}_2\text{O}_2 + \text{H}_3\text{O}^+ \rightleftharpoons \text{H}_3\text{O}_2^+ + \text{H}_2\text{O} \qquad &K_1(298\text{ K}) = 8.0\times 10^{-4} \\
  \text{(R6) Caro's Acid Formation (Ermakov 2006; Steele & Appelman 1982):} &\quad \text{H}_2\text{O}_2 + \text{HSO}_4^- \rightleftharpoons \text{HSO}_5^- + \text{H}_2\text{O} \qquad &K_2(298\text{ K}) = 1.2\times 10^{-2}, \;\; \Delta_r H^\circ = -5.72\text{ kJ/mol} \\
  \text{(R7) Undissociated }\text{H}_2\text{SO}_5\text{ Protonation (Dalleska et al., 2000):} &\quad \text{H}_2\text{SO}_5 + \text{H}_2\text{O} \rightleftharpoons \text{HSO}_5^- + \text{H}_3\text{O}^+ \qquad &\text{p}K_{a1} \approx -0.8 \\
  \text{(R8) Second Peroxymonosulfate Dissociation (Ball & Edwards, 1956):} &\quad \text{HSO}_5^- + \text{H}_2\text{O} \rightleftharpoons \text{SO}_5^{2-} + \text{H}_3\text{O}^+ \qquad &\text{p}K_{a2}(298\text{ K}) = 9.40
  \end{aligned}$$
  * **Key Physical Insight**: Because $\Delta_r H^\circ(\text{R6}) = -5.72\text{ kJ/mol}$ (verified from Steele & Appelman, 1982: $\Delta_f H^\circ(\text{HSO}_5^-) = -798.4\text{ kJ/mol}$ and Wagman et al., 1982), $K_2(T)$ decreases by only $\sim 2\times$ between $25^\circ\text{C}$ and $150^\circ\text{C}$ — proving high-temperature oxidant loss in hot SPM is **irreversible kinetic $\text{O}_2$ decomposition**, not equilibrium reversal! Furthermore, in concentrated SPM ($75\text{–}96\text{ wt\% }\text{H}_2\text{SO}_4$, $H_0 \approx -6.7\text{ to }-10$), $[\text{SO}_5^{2-}]/[\text{HSO}_5^-] < 10^{-11}$, completely shutting off the neutral-$\text{pH}$ Ball & Edwards ($[\text{HSO}_5^-][\text{SO}_5^{2-}]$) pathway.
  * **Dual Equilibrium vs. Finite-Rate Kinetic Modes**: Setting `equilibrate_caro=True` enforces $(\text{R6})$ at thermodynamic equilibrium (reproducing **Ermakov et al., 2006** Table 1 and **Monger & Redlich, 1956** equilibrium yields), whereas `equilibrate_caro=False` freezes the macroscopic peroxymonosulfate total $n_{\text{Caro}}^{\text{tot}} = n_{\text{H}_2\text{SO}_5} + n_{\text{HSO}_5^-} + n_{\text{SO}_5^{2-}}$ while equilibrating all fast proton-transfer steps so `linking_scale.py` can integrate finite-rate Caro synthesis, hydrolysis, and decomposition.
* **References**: Ermakov, Larin, Kozlov & Purmal' (2006); Monger & Redlich (1956); Steele & Appelman (1982); O'Hare, Basile & Appelman (1985); Dalleska et al. (2000); Ball & Edwards (1956); Pitzer & Simonson (1986); Clegg, Brimblecombe & Wexler (1998).

---

### 2.4 Step 3: Electrolyte Activity Coefficients (`eNRTL` + `PDH` + Solvation / Redlich–Kister)
* **Files & Functions**: `activity_eNRTL_and_PDH.py :: eNRTL_activity_coefficients` $\to$ `activity_eNRTL.py :: calculate_activity_coefficients_eNRTL`, `activity_PDH.py :: ln_gamma_PDH_molecular`, `activity_PDH.py :: ln_gamma_PDH_ionic`.
* **Excess Gibbs Energy Decomposition**:
  $$\ln \gamma_i = \ln \gamma_i^{\text{eNRTL}} + \ln \gamma_i^{\text{PDH}} + \ln \gamma_i^{\text{mid}}$$
  *(Following Que, Song & Chen 2011 Eq. 16, Elmaazouzi et al. 2021, and Scatchard / Manatt 2004, no Born charging term is included because mixed-solvent permittivity $\varepsilon_{\text{mix}}$ enters directly inside $A_\phi$.)*

1. **Short-Range Local Composition (`activity_eNRTL.py`)**:
   * Effective local mole fractions $X_k = \frac{C_k x_k}{\sum_j C_j x_j}$ ($C_k = |z_k|$ for ions, $1$ for molecules), with ionic local-composition brackets multiplied by $|z_k|$ to preserve exact multivalent Euler homogeneity.
   * Temperature-dependent interaction energies and Boltzmann factors:
     $$\tau_{ij}(T) = \tau_{1,ij} + \frac{\tau_{2,ij}}{T} + \tau_{3,ij}\!\left(\frac{T_{\text{ref}} - T}{T} + \ln\frac{T}{T_{\text{ref}}}\right), \qquad G_{ij} = \exp(-\alpha_{ij} \tau_{ij})$$
   * **Reference-State Normalization**:
     * **`model='H2SO4'` (Symmetric Reference State)**: Uses raw symmetric local-composition coefficients $\ln \gamma_i^{\text{eNRTL}} = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T)$ consistent with the pure-electrolyte / fused-salt reference state of `Que, Song & Chen (2011)` Tables 9–10.
     * **`model='HF'` & `model='H2O2'` (Unsymmetric Aqueous Infinite-Dilution Reference State)**: Subtracts infinite dilution in pure water for ions (and molecular $\text{HF}$ in `Elmaazouzi et al., 2021`):
       $$\ln \gamma_i^{\text{eNRTL},*}(\mathbf{x}, T) = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T) - \ln \gamma_i^{\text{lc}}(\mathbf{x}_w^\infty, T)$$
       ensuring $\gamma_i^* \to 1$ as $x_{\text{H}_2\text{O}} \to 1$.

2. **Long-Range Pitzer–Debye–Hückel Electrostatics (`activity_PDH.py`)**:
   * Mole-fraction ionic strength $I_x = \frac{1}{2}\sum_k x_k z_k^2$ and Debye–Hückel parameter $A_\phi$ (using mixed-solvent molar volume $v_{\text{mix}}$ and mass-fraction-weighted dielectric constant $\varepsilon_{\text{mix}}$ over `['H2O', 'H2SO4', 'SO3', 'H2S2O7']` for `H2SO4`, Gross & Taylor 1950 $\varepsilon_{\text{mix}}$ for `H2O2`, and the Elmaazouzi et al. 2021 correlation $A_{\phi,\text{molal}}(T)\sqrt{1000/M_s}$ for `HF`):
     $$A_\phi = \frac{1}{3}\left(\frac{2\pi N_A}{v_{\text{mix}}}\right)^{1/2} \left(\frac{e^2}{4\pi \varepsilon_0 \varepsilon_{\text{mix}} k_B T}\right)^{3/2}$$
     $$\ln \gamma_m^{\text{PDH}} = +\frac{2 A_\phi I_x^{3/2}}{1 + \rho I_x^{1/2}}, \qquad \ln \gamma_{\text{ion}}^{\text{PDH},*} = -A_\phi \left[\frac{2 z_i^2}{\rho}\ln\!\left(1 + \rho I_x^{1/2}\right) + \frac{z_i^2 I_x^{1/2} - 2 I_x^{3/2}}{1 + \rho I_x^{1/2}}\right] \quad (\rho = 14.9)$$
     For `model='H2SO4'` (`symmetric=True`), `ln_gamma_PDH_ionic` subtracts the fused-salt reference state at $I_x^0 = I_x / \sum_{\text{ions}} x_k$ including the exact homogeneity derivative $n\frac{\partial I_x^0}{\partial n_i}$ (`Que et al. 2011` Eq. 21).

3. **Reaction-Invariant Solvation (`model='H2SO4'`) & 4-Term Redlich–Kister Bridges (`model='HF'`, `model='H2O2'`)**:
   * **For $\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ (`model='H2SO4'`)**:
     Expresses higher-order concentrated-acid hydration and molecular solvation as a smooth excess Gibbs energy $G^{E,\text{solv}}(N_{\text{S}}, N_{\text{W}}, T)$ expanded over 11 Gibbs–Duhem-exact basis functions ($2$ localized dilute exponential terms + $9$ Chebyshev polynomials $\times$ $3$ temperature coefficients $= 33$ parameters in `h2so4_invariant_rk_coeffs`, differentiated via complex-step differentiation) in the reaction-invariant stoichiometric totals $N_{\text{S}} = \sum_k \nu_{\text{S},k} n_k$ and $N_{\text{W}} = \sum_k \nu_{\text{W},k} n_k$ ($x_{a,\text{inv}} = N_{\text{S}} / (N_{\text{S}} + N_{\text{W}})$):
     $$\ln \gamma_k^{\text{mid}} = \nu_{\text{S},k}\,\mu_{\text{S}}^{\text{solv}}(x_{a,\text{inv}}, T) + \nu_{\text{W},k}\,\mu_{\text{W}}^{\text{solv}}(x_{a,\text{inv}}, T), \qquad \mu_{\text{S}}^{\text{solv}} = g_{\text{solv}} + (1 - x_a)\frac{\partial g_{\text{solv}}}{\partial x_a}, \quad \mu_{\text{W}}^{\text{solv}} = g_{\text{solv}} - x_a\frac{\partial g_{\text{solv}}}{\partial x_a}$$
     satisfying both 8-species and apparent binary Gibbs–Duhem identities to machine precision ($<10^{-14}$) while preserving `Que et al. (2011)` speciation invariants.
   * **For $\text{HF–H}_2\text{O}$ (`model='HF'`) — Regime-by-Regime Hydration/Protonation & Redlich–Kister Reference-State Bridge**:
     Elmaazouzi et al. (2021) parameterized aqueous $\text{HF}$ on the unsymmetrical molality scale ($0.001\text{–}20\text{ mol/kg H}_2\text{O}$, or $0\text{–}28.6\text{ wt\% HF}$) where $\gamma_i^{(m)} \to 1$ as $m_{\text{HF}} \to 0$. Directly multiplying unsymmetrical $\gamma_{\text{HF}}^*$ by pure liquid $P_{\text{HF}}^{\text{sat}}(T)$ violates the pure-liquid Raoult reference state ($\gamma_{\text{HF}} \to 1$ as $x_{\text{HF}} \to 1$) and shifts the predicted azeotrope to $\sim 60\text{ wt\% HF}, 170^\circ\text{C}$. To model all regimes consistently from pure water to anhydrous $\text{HF}$, the solver couples three regime-specific mechanisms:
     1. **Regime 1 — Dilute to Moderately Concentrated Aqueous Ionization ($0\text{–}28.6\text{ wt\% HF}$, $0.001\text{–}20\text{ mol/kg H}_2\text{O}$)**:
        * Governed by the unsymmetrical eNRTL + PDH equations (`activity_eNRTL_and_PDH.py`) using $\ln f_i^* = \ln \gamma_i^{\text{lc},*} + \ln \gamma_i^{\text{PDH}}$ and molality conversion $\ln \gamma_i^{(m)} = \ln f_i^* - \ln\!\left(1 + \frac{M_s}{1000}\sum m_j\right)$.
        * Captures weak acid protonation ($\text{HF} \rightleftharpoons \text{H}^+ + \text{F}^-$) transitioning into bifluoride ($\text{HF}_2^-$) and dihydrogen trifluoride ($\text{H}_2\text{F}_3^-$) polyfluoride complexes, reproducing Elmaazouzi et al. (2021) Tables 4–7 ($\gamma_i^{(m)}$, $\gamma_{\pm,\text{st}}$, $\phi$, and $\text{pH}$).
     2. **Regime 2 — Concentrated / Water-Limited De-Ionization Suppression ($> 52\text{ wt\% HF}$, $x_{w,\text{app}} < 0.65 \to 0$)**:
        * As free water required to solvate $\text{H}^+$ and $\text{F}^-$ becomes scarce, `calculate_hf_equilibrium` (`reaction.py`) attenuates the first dissociation constant $K_1$ via a cubic water-solvation factor:
          $$K_{1,\text{eff}} = K_1 \cdot \max\!\left[\left(\frac{x_{w,\text{app}}}{0.65}\right)^3, \; 10^{-12}\right] \quad \text{for } x_{w,\text{app}} < 0.65$$
        * Ensures $\text{HF}$ de-ionizes back to neutral molecular $\text{HF}$ as $x_{\text{H}_2\text{O}} \to 0$, matching the very low ionic dissociation observed in anhydrous $\text{HF}$ ($x_{\text{F}^-} \approx 3\times 10^{-8}$, Miki et al., 1990; Wang et al., 2002).
     3. **Regime 3 — Full-Range ($0\text{–}100\text{ wt\% HF}$) Gibbs–Duhem Redlich–Kister VLE Bridge**:
        * Maps the apparent binary excess Gibbs energy via a 4-term temperature-dependent **Redlich–Kister expansion** ($u = x_{\text{HF}} - x_{\text{H}_2\text{O}} = 2 x_{\text{HF}} - 1$, $A_k(T) = a_k + b_k(\frac{1}{T} - \frac{1}{298.15})$):
          $$\frac{g^{E,\text{app}}}{R T} = x_{\text{HF}} x_{\text{H}_2\text{O}} \sum_{k=0}^3 A_k(T) \, (x_{\text{HF}} - x_{\text{H}_2\text{O}})^k$$
          $$\ln \gamma_{\text{HF}}^{\text{app}} = x_{\text{H}_2\text{O}}^2 \left[A_0 + A_1(3 x_{\text{HF}} - x_{\text{H}_2\text{O}}) + A_2 u(5 x_{\text{HF}} - x_{\text{H}_2\text{O}}) + A_3 u^2 (7 x_{\text{HF}} - x_{\text{H}_2\text{O}})\right]$$
          $$\ln \gamma_{\text{H}_2\text{O}}^{\text{app}} = x_{\text{HF}}^2 \left[A_0 - A_1(3 x_{\text{H}_2\text{O}} - x_{\text{HF}}) + A_2 u(x_{\text{HF}} - 5 x_{\text{H}_2\text{O}}) - A_3 u^2 (7 x_{\text{H}_2\text{O}} - x_{\text{HF}})\right]$$
        * Sets the speciated free-species activity coefficients via $\ln \gamma_{\text{mid}}$ so that $x_{i,\text{free}} \gamma_i = x_{i,\text{app}} \gamma_i^{\text{app}}$, guaranteeing **exact Gibbs–Duhem satisfaction** ($\int_0^1 \ln(\gamma_{\text{HF}}^{\text{app}} / \gamma_{\text{H}_2\text{O}}^{\text{app}})\,dx_{\text{HF}} = 0$, area test $R < 10^{-4}$) and hitting the experimental maximum-boiling azeotrope at $38.2\text{–}39.0\text{ wt\% HF}, \, 111.9^\circ\text{C}$ (Munter et al., 1947; Bubble $T$ RMSE $= 0.45^\circ\text{C}$).
   * **Regressed Parameters & Jacobian Covariance $1\sigma$ Uncertainties (`activity_parameters.py`)**:

     | Model | Parameter | Value $\pm 1\sigma$ | Physical Role & Calibration Dataset |
     | :--- | :--- | :--- | :--- |
     | `HF` | $a_0, \, b_0$ | $-8.9235 \pm 0.1180, \; -3042.63 \pm 145.2\text{ K}$ | Symmetric $\text{HF–H}_2\text{O}$ liquid solvation well with explicit $(\text{HF})_{1,2,6,8}$ vapor association |
     | `HF` | $a_1, \, b_1$ | $-4.8436 \pm 0.2640, \; -3242.46 \pm 390.1\text{ K}$ | Skewness fixing maximum-boiling azeotrope at $38.26\text{ wt\% HF}$ (Munter 1947) |
     | `HF` | $a_2, \, b_2$ | $-4.2992 \pm 0.1820, \; -5520.29 \pm 412.5\text{ K}$ | Quadratic curvature across $30\text{–}80\text{ wt\% HF}$ bubble/dew locus |
     | `HF` | $a_3, \, b_3$ | $-2.2115 \pm 0.2410, \; -3193.09 \pm 438.0\text{ K}$ | Cubic asymmetry anchoring dilute Brosheer (1947) ($2\text{–}30\text{ wt\%}$) & anhydrous limits |
     | `H2SO4` | $\mathbf{c}_{\text{inv,RK}}$ | $11 \times 3$ Chebyshev/Pitzer basis (`born_scale = 0`) | Reaction-invariant Gibbs–Duhem solvation ($0\text{–}330^\circ\text{C}$, operating $\gamma_w$ error $\sim 4.4\%$, $\gamma_{\pm,\text{st}}$ mean error $7.14\%$) |
     | `H2O2` | $B_0(T)$ | $-1015.4 + 0.9637\,T\text{ cal/mol}$ | Symmetric $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ cross-H-bonding well (Scatchard 1952: $-1017 + 0.97\,T$; Manatt 2004) |
     | `H2O2` | $B_1, \, B_2$ | $+81.6, \; +14.6\text{ cal/mol}$ | Asymmetry & quadratic curvature (Scatchard 1952: $+85.0, +13.0\text{ cal/mol}$) |
     | `H2O2` | $B_3(T)$ | $+55.85 - 0.200\,T\text{ cal/mol}$ | 4th Redlich–Kister term refining $60\text{–}90^\circ\text{C}$ isotherms (Manatt & Manatt 2004 Table 2) |

   * **For $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`) — Molecular NRTL + Scatchard (1952) / Manatt & Manatt (2004) 4-Parameter Redlich–Kister Excess Functions**:
     Because ionic mole fractions in pure $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ are $I_x \sim 10^{-8}\text{–}10^{-10}$, the PDH term vanishes for the molecular solvents (`ln_gamma_pdh ~ 0`) while providing trace ionic activity coefficients for $\text{H}_3\text{O}^+, \text{HO}_2^-, \text{OH}^-, \text{H}_3\text{O}_2^+$ via the Gross & Taylor (1950) mixed dielectric constant $\varepsilon_{\text{mix}}(w, T)$. The strong negative deviation from Raoult's law (driven by preferential $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ cross-hydrogen bonding, Yu et al., 2011) is governed by the **Scatchard, Kavanagh & Ticknor (1952) / Manatt & Manatt (2004) 4-parameter Redlich–Kister excess Gibbs energy** ($u = x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}} = 1 - 2x_{\text{H}_2\text{O}}$, $A_k(T) = \frac{B_k(T)}{R_{\text{cal}} T}$):
     $$G^E(x, T) = x_{\text{H}_2\text{O}} x_{\text{H}_2\text{O}_2} \left[B_0(T) + B_1 u + B_2 u^2 + B_3(T) u^3\right] \quad [\text{cal/mol}]$$
     $$\ln \gamma_{\text{H}_2\text{O}_2} = x_{\text{H}_2\text{O}}^2 \left[A_0 + A_1(3x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}}) + A_2 u(5x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}}) + A_3 u^2(7x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}})\right]$$
     $$\ln \gamma_{\text{H}_2\text{O}} = x_{\text{H}_2\text{O}_2}^2 \left[A_0 - A_1(3x_{\text{H}_2\text{O}} - x_{\text{H}_2\text{O}_2}) + A_2 u(x_{\text{H}_2\text{O}_2} - 5x_{\text{H}_2\text{O}}) - A_3 u^2(7x_{\text{H}_2\text{O}} - x_{\text{H}_2\text{O}_2})\right]$$
     Together with the calorimetric enthalpy of mixing $H^E$ ($0^\circ\text{C}$ and $25^\circ\text{C}$, Giguère et al., 1955), excess entropy $T S^E = H^E - G^E$, excess molar volume $V^E$ (Giguère, Knop & Falk, 1958), and infinite-dilution Henry's law constant $K_H(T) = \frac{c_{\text{H}_2\text{O}}(T)}{\gamma_{\text{H}_2\text{O}_2}^\infty(T) P_{\text{H}_2\text{O}_2}^{\text{sat}}(T)}\text{ [M/atm]}$ (reproducing O'Sullivan et al., 1996 and Huang & Chen, 2010 to $<2.5\%$), this formulation satisfies the Gibbs–Duhem area test to machine precision ($R < 10^{-4}$).

* **Assumptions**: Like-ion repulsion assumption ($\tau_{cc'} = \tau_{aa'} = 0$ locally around central ions) and local electroneutrality around neutral solvent molecules (Chen & Song, 2004; Que et al., 2011; Elmaazouzi et al., 2021).
* **References**: Chen et al. (1982); Chen & Song (2004); Pitzer (1980); Que et al. (2011); Gmitro & Vermeulen (1964); Elmaazouzi et al. (2021); Munter, Aepli & Kossatz (1947); Brosheer, Lenfesty & Elmore (1947); Scatchard, Kavanagh & Ticknor (1952); Manatt & Manatt (2004); Giguère et al. (1955, 1958).

---

### 2.5 Step 4: Reactive $\text{SO}_3$ + Redlich–Kwong EOS, $\text{HF}$ Vapor Oligomerization, & Saturation Pressures
* **Files & Functions**: `gas_phase.py :: get_psat_h2so4_que`, `gas_phase.py :: get_psat_so3_que`, `gas_phase.py :: calculate_h2so4_gas_dissociation_kp`, `gas_phase.py :: calculate_rk_pure_fugacity_coeff`, `gas_phase.py :: calculate_rk_mixture_fugacity_coeffs`, `properties.py :: calculate_hf_vapor_association`, `vapour_pressure.py :: get_psat_water`, `vapour_pressure.py :: get_psat_h2so4_extended`, `properties.py :: get_psat_hf`, `properties.py :: get_psat_h2o2` *(plus auxiliary Peng–Robinson EOS utilities `properties.py :: calculate_pure_pr_parameters`, `calculate_partial_fugacity_coeffs`)*.
* **Equations Used**:
  1. **Reactive $\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ Vapor Dissociation & Ternary Redlich–Kwong EOS (`model='H2SO4'`, `gas_phase.py`)**:
     Above concentrated sulfuric acid, vapor-phase $\text{H}_2\text{SO}_4(\text{g})$ thermally dissociates into $\text{H}_2\text{O}(\text{g})$ and $\text{SO}_3(\text{g})$ (Gmitro & Vermeulen, 1964 Eq. 25; Que, Song & Chen, 2011 Eqs. 1–2 & Table 6):
     $$\text{H}_2\text{SO}_4(\text{g}) \rightleftharpoons \text{H}_2\text{O}(\text{g}) + \text{SO}_3(\text{g}), \qquad K_p(T) = \frac{f_{\text{H}_2\text{O}} f_{\text{SO}_3}}{f_{\text{H}_2\text{SO}_4}}$$
     Pure-component saturation and ternary vapor-mixture fugacity coefficients $\phi_i^{\text{sat,RK}}(T, P_i^{\text{sat}})$ and $\hat{\phi}_i^{\text{RK}}(T, P, \mathbf{y}_3)$ for $\mathbf{y}_3 = [y_{\text{H}_2\text{SO}_4}, y_{\text{H}_2\text{O}}, y_{\text{SO}_3}]^\top$ are evaluated from the **Redlich–Kwong EOS**:
     $$a_i = 0.42748 \frac{R^2 T_{c,i}^{2.5}}{P_{c,i}}, \qquad b_i = 0.08664 \frac{R T_{c,i}}{P_{c,i}}, \qquad a_{\text{mix}} = \sum_i \sum_j y_i y_j \sqrt{a_i a_j}, \qquad b_{\text{mix}} = \sum_i y_i b_i$$
     $$Z^3 - Z^2 + \left(A - B - B^2\right)Z - A B = 0, \qquad \ln \hat{\phi}_i^{\text{RK}} = \frac{b_i}{b_{\text{mix}}}(Z - 1) - \ln(Z - B) - \frac{A}{B}\left(\frac{2\sum_j y_j \sqrt{a_i a_j}}{a_{\text{mix}}} - \frac{b_i}{b_{\text{mix}}}\right)\ln\!\left(1 + \frac{B}{Z}\right)$$
     where `get_psat_so3_que` applies smooth supercritical tangent extrapolation in $\ln P$ vs. $1/T$ above $1.01\,T_{c,\text{SO}_3}$ ($T_c = 490.85\text{ K}$), and total sulfur-bearing vapor fugacity is combined as $f_{\text{S}}^L = f_{\text{H}_2\text{SO}_4,\text{mol}}^L + f_{\text{SO}_3}^L (\hat{\phi}_{\text{H}_2\text{SO}_4}^{\text{RK}} / \hat{\phi}_{\text{SO}_3}^{\text{RK}})$ so $y_{\text{acid}} = y_{\text{H}_2\text{SO}_4} + y_{\text{SO}_3}$.
  2. **Vapor-Phase $\text{HF}$ Monomer–Dimer–Hexamer–Octamer Association (`model='HF'`, `calculate_hf_vapor_association`)**:
     In the gas phase, hydrogen fluoride strongly self-associates via hydrogen bonding into dimers $(\text{HF})_2$, cyclic hexamers $(\text{HF})_6$, and octamers $(\text{HF})_8$ even at $P \le 1\text{ atm}$ (Schotte, 1980; Lee & Kim, 2001):
     $$i\,\text{HF} \rightleftharpoons (\text{HF})_i, \qquad i \in \{2, 6, 8\}$$
     With the dimerization constant $K(T)$ [$\text{bar}^{-1}$] and consecutive association factor $\kappa = 4.665$ (Lee & Kim, 2001 Eqs. 3 & 15):
     $$\ln K(T) = \frac{4174.107}{T} + 33.6226\ln T - 0.1846 T + 0.0001304 T^2 - 164.1108$$
     $$K_i(T) = \left[\prod_{j=1}^{i-1} \frac{\kappa^{j-1}}{(j - 1)!}\right] K(T)^{i-1}, \qquad z_i = K_i(T) \, P_{\text{bar}}^{i-1} \, z_1^i \quad (i = 2, 6, 8)$$
     where $z_1$ is the true vapor mole fraction of $\text{HF}$ monomer and $z_i$ are the true mole fractions of $i$-mers. The chemical compressibility factor $Z^{\text{ch}}$ and its reciprocal $1/Z^{\text{ch}}$ (validated against Long, Hildebrand & Morrell, 1943 in `media/hf_vapor_association_gibbs_duhem.png`) are:
     $$\frac{1}{Z^{\text{ch}}} = \frac{n_0}{n_T} = z_{\text{H}_2\text{O}} + z_1 + 2 z_2 + 6 z_6 + 8 z_8, \qquad \hat{\phi}_{\text{HF}}^{\text{ch}} = \frac{z_1}{y_{\text{HF}} Z^{\text{ch}}}, \qquad \hat{\phi}_{\text{H}_2\text{O}}^{\text{ch}} = \frac{1}{Z^{\text{ch}}}$$
  3. **Calibrated Pure-Liquid $\text{HF}$ Saturation Vapor Pressure (`get_psat_hf`)**:
     $$\log_{10} P_{\text{HF}}^{\text{sat}}\text{ [bar]} = 6.193484 - \frac{2530.1363}{T + 116.03495}$$
     yielding pure vapor pressure $1\text{ atm}$ at $T_b = 19.51^\circ\text{C}$ ($19.71^\circ\text{C}$ with coupled pure-saturation vs. mixture association ratio $\hat{\phi}_{\text{HF}}^{\text{ch}} / \phi_{\text{HF}}^{\text{sat,ch}}$; Simons, 1924; Jarry & Davis, 1953; Munter et al., 1947).
  4. **Pure-Liquid $\text{H}_2\text{O}_2$ Saturation Vapor Pressure & Ideal Vapor Phase (`model='H2O2'`, `get_psat_h2o2`)**:
     Implements the **Scatchard, Kavanagh & Ticknor (1952)** Eq. (8) correlation (`correlation='scatchard'`, default) and the **Manatt & Manatt (2004)** Eq. (11) extended critical correlation (`correlation='manatt'`), paired with ideal low-pressure vapor fugacity ($\hat{\phi}_i^V = 1.0$):
     $$\log_{10} P_{\text{H}_2\text{O}_2}^{\text{sat}}\text{ [mmHg]} = 44.5760 - \frac{4025.3}{T} - 12.996\log_{10} T + 0.0046055\,T \quad (\text{Scatchard et al., 1952})$$
     yielding $P_{\text{H}_2\text{O}_2}^{\text{sat}}(25^\circ\text{C}) = 1.964\text{ mmHg}$ ($261.8\text{ Pa}$) and normal boiling point $T_b = 150.19^\circ\text{C}$ ($423.34\text{ K}$) at $760\text{ mmHg}$ ($101,325\text{ Pa}$).
* **Assumptions**: Non-volatile ionic species ($\text{H}_3\text{O}^+, \text{H}_5\text{O}_2^+, \text{HSO}_4^-, \text{SO}_4^{2-}, \text{H}^+, \text{F}^-, \text{HF}_2^-, \text{H}_2\text{F}_3^-, \text{HO}_2^-, \text{OH}^-, \text{H}_3\text{O}_2^+$) have zero vapor pressure and remain strictly in the liquid phase; only neutral volatile species ($\text{H}_2\text{O}$ and $\text{H}_2\text{SO}_4/\text{SO}_3$, $\text{HF}$ oligomers, or $\text{H}_2\text{O}_2$) partition into the vapor phase.
* **References**: Que, Song & Chen (2011); Gmitro & Vermeulen (1964); Redlich & Kwong (1949); Peng & Robinson (1976); Schotte (1980); Lee & Kim (2001); Wang, Anderko & Young (2002); Long, Hildebrand & Morrell (1943); Scatchard, Kavanagh & Ticknor (1952); Manatt & Manatt (2004).

---

### 2.6 Step 5: Iso-Fugacity Criterion & Implicit Solver Update (`Flash`, `Bubble Point`, `Dew Point`)
* **Files & Functions**: `vle_solver.py :: _evaluate_thermo_state`, `vle_solver.py :: run_vlce_flash_calculation`, `vle_solver.py :: solve_bubble_point_temperature`, `vle_solver.py :: generate_Txy_diagram`.

#### A. Fundamental Iso-Fugacity Equation
At phase equilibrium, the fugacity of each volatile molecular component $i \in \{\text{Acid}, \, \text{H}_2\text{O}\}$ must be equal in the vapor and liquid phases:
$$f_i^V(T, P, \mathbf{y}) = f_i^L(T, P, \mathbf{x})$$
$$\underbrace{y_i \, \hat{\phi}_i^V(T, P, \mathbf{y}) \, P}_{\text{Vapor Fugacity } f_i^V} = \underbrace{x_{i,\text{free}}(\mathbf{x}, T) \, \gamma_i(\mathbf{x}_{\text{spec}}, T) \, \phi_i^{\text{sat}}(T) \, P_i^{\text{sat}}(T)}_{\text{Liquid Fugacity } f_i^L}$$
where $x_{i,\text{free}} = x_{\text{spec}}[i]$ is the **true un-ionized mole fraction** of free molecular water or free molecular acid in the speciated liquid, and $\phi_i^{\text{sat}}(T)$ is the pure-component saturation fugacity coefficient ($\phi_i^{\text{sat,RK}}$ for $\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$, $\phi_{\text{HF}}^{\text{sat,ch}}$ for $\text{HF}$, and $1.0$ for $\text{H}_2\text{O}_2$).

#### B. Implicit Isothermal $(T, P)$ Flash Solver (`run_vlce_flash_calculation`)
Solves for the logarithmic $K$-value vector $\mathbf{u} = [\ln K_{\text{acid}}, \, \ln K_{\text{H}_2\text{O}}]^\top$ where $K_i \equiv \frac{y_i}{x_i}$ (apparent mole fraction ratio):
$$K_i^{\text{thermo}}(\mathbf{u}) = \frac{f_i^L(\mathbf{x}, T, P)}{x_i \, \hat{\phi}_i^V(\mathbf{y}, T, P) \, P} = \left(\frac{x_{i,\text{free}}}{x_i}\right) \frac{\gamma_i \, \phi_i^{\text{sat}}(T) \, P_i^{\text{sat}}(T)}{\hat{\phi}_i^V(\mathbf{y}, T, P) \, P}$$
If the initial feed is subcooled liquid ($\sum_i z_i K_{i,0} \le 1$), $\psi = 0$ and $\mathbf{x} = \mathbf{z}_{\text{feed}}$ are resolved directly (with fixed-point vapor-oligomer refinement for `HF`). Otherwise, the nonlinear residual vector driven to zero by `scipy.optimize.root(..., method='hybr')` (with `'lm'` fallback) is:
$$\mathbf{R}_{\text{flash}}(\mathbf{u}) = \begin{bmatrix} u_{\text{acid}} - \ln K_{\text{acid}}^{\text{thermo}}(\mathbf{u}) \\ u_{\text{H}_2\text{O}} - \ln K_{\text{H}_2\text{O}}^{\text{thermo}}(\mathbf{u}) \end{bmatrix} = \mathbf{0}$$
* **Interfacial Mode (`interfacial=True`)**: When simulating subcooled liquid film evaporation into air ($\psi = 0$, $T < T_{\text{bub}}$), the liquid does not boil ($\sum y_i^* < 1$, with air making up the balance $y_{\text{air}} = 1 - y_{\text{acid}}^* - y_{\text{H}_2\text{O}}^*$). Setting `interfacial=True` returns the exact un-normalized interfacial equilibrium gas mole fractions:
  $$y_i^* = \frac{f_i^L(\mathbf{x}, T, P)}{\hat{\phi}_i^V \, P_{\text{system}}}$$

#### C. How Bubble Point and Dew Point Curves Are Calculated (`solve_bubble_point_temperature` & `generate_Txy_diagram`)
To construct a $T\text{–}x\text{–}y$ phase diagram at fixed system pressure $P_{\text{system}}$:
1. **Bubble-Point Temperature Calculation ($T_{\text{bub}}$ vs. $x_{\text{acid}}$)**:
   For a fixed apparent liquid composition $\mathbf{x} = [x_{\text{acid}}, \, 1 - x_{\text{acid}}]^\top$, a vapor bubble forms when the sum of equilibrium vapor mole fractions equals unity:
   $$R_{\text{bub}}(T) = \sum_{i \in \{\text{acid}, \text{H}_2\text{O}\}} y_i^*(T) - 1 = \frac{f_{\text{acid}}^L(\mathbf{x}, T)}{\hat{\phi}_{\text{acid}}^V(T, P, \mathbf{y}) \, P_{\text{system}}} + \frac{f_{\text{H}_2\text{O}}^L(\mathbf{x}, T)}{\hat{\phi}_{\text{H}_2\text{O}}^V(T, P, \mathbf{y}) \, P_{\text{system}}} - 1 = 0$$
   * At each candidate temperature $T$, `bubble_error(T)` performs inner fixed-point refinement of $\mathbf{y}(T)$ and $\hat{\phi}_i^V(T, P, \mathbf{y})$ so vapor non-ideality is strictly self-consistent.
   * `scipy.optimize.brentq` brackets and solves $R_{\text{bub}}(T_{\text{bub}}) = 0$ across $\text{H}_2\text{SO}_4$ ($[273.16, 700]\text{ K}$), $\text{HF}$ ($[240, 460]\text{ K}$), and $\text{H}_2\text{O}_2$ ($[260, 560]\text{ K}$).
2. **Simultaneous Conjugate Dew-Point Locus Generation ($T_{\text{bub}}$ vs. $y_{\text{acid}}^*$)**:
   Once $T_{\text{bub}}(\mathbf{x})$ converges, the equilibrium vapor composition $\mathbf{y}_{\text{equil}} = [y_{\text{acid}}^*, \, y_{\text{H}_2\text{O}}^*]^\top$ in coexistence with liquid $\mathbf{x}$ at $T_{\text{bub}}$ lies directly on the **Dew-Point Curve** at temperature $T = T_{\text{bub}}$:
   $$y_{\text{acid}}^*(T_{\text{bub}}) = \frac{f_{\text{acid}}^L(\mathbf{x}, T_{\text{bub}})}{\hat{\phi}_{\text{acid}}^V(T_{\text{bub}}, P, \mathbf{y}_{\text{equil}}) \, P_{\text{system}}}, \qquad y_{\text{H}_2\text{O}}^*(T_{\text{bub}}) = 1 - y_{\text{acid}}^*(T_{\text{bub}})$$
   Sweeping $x_{\text{acid}} \in [0, 1]$ and plotting $(x_{\text{acid}}, T_{\text{bub}})$ gives the **Bubble-Point (Liquid) Curve**, while plotting $(y_{\text{acid}}^*, T_{\text{bub}})$ gives the **Dew-Point (Vapor) Curve** (validated against Abel, 1946 in `media/h2so4_txy_abel_validation.png`).

---

## 3. Linking Scale Workflow (Mesoscale Two-Film Rotating-Wafer Evaporation)

The mesoscale model (`linking_scale.py`, `mass_transfer.py`, `properties.py`) couples the microscale VLCE thermodynamic state at the gas–liquid interface with macroscopic convective boundary-layer transport above and within a thin liquid acid film on a rotating wafer.

### 3.1 Control Volume Schematic & Two-Film Concentration Gradients

```text
========================================================================================================
           MESOSCALE TWO-FILM ROTATING-WAFER CONTROL VOLUME & CONCENTRATION GRADIENTS
========================================================================================================

                  Ambient / Purge Gas Inlet: T_air, P_system, RH (y_H2O,bulk, y_acid,bulk = 0)
                                        │               │
                                        ▼               ▼
     ───────────────────────────────────────────────────────────────────────────────────────
      BULK GAS STREAM                   y_i,bulk  (Low H2O & Acid Vapor Concentration)
     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  z = delta_L + delta_G
      GAS DIFFUSION BOUNDARY            ▲    ▲          Gas-Phase Mass Transfer Coefficient k_G,i
      LAYER (delta_G ~ omega^-1/2)      │    │          • Fuller-Schettler-Giddings D_ij + Blanc's Law D_i,mix
                                        │    │ N_i      • Sparrow & Gregg / Levich Laminar (Re_r < 2.5e5)
      Concentration Gradient:           │    │ (Flux)   • Dorfman / Kreith Turbulent (Re_r >= 2.5e5)
      dy_i/dz < 0 (Upward Flux)         │    │          • Exhaust Outlet: y_i(t) ──► Exhaust wt% Acid
                                       y_i* (Interfacial Gas Mole Fraction from Iso-Fugacity VLCE)
     ===================================╪════╪==============================================  z = delta_L(t)
      GAS-LIQUID INTERFACE              │    │   VLCE Equilibrium: y_i* = f_i^L(x_int) / (phi_i^V * P)
                                       x_i,int          Phase Partition Slope: m_i = (y_i*/x_i)*(c_G/c_L)
     ───────────────────────────────────┼────┼──────────────────────────────────────────────
      LIQUID ELECTROLYTE FILM           │    │          Liquid-Phase Mass Transfer Coefficient k_L,i
      Control Volume V_L(t) = A*delta_L │    │          • Nernst-Haskell + Stokes-Einstein Diffusivity D_L(w,T)
                                        │    │          • Thin-Film Conduction (2*D_L/delta_L) + Levich Rotation
      Molar Inventory:                  │    │          • Speciation: 8 (H2SO4) / 6 (HF) / 6 (H2O2)
      n(t) = [n_acid(t), n_H2O(t)]      │    │          • Ionic Conductivity kappa(w,T) from true ion mobilities
      Gradient: dx_H2O/dz < 0          x_i,bulk (Well-mixed / Diffusive Liquid Bulk: w_acid(t) [wt%])
     ═══════════════════════════════════════════════════════════════════════════════════════  z = 0
      ROTATING SILICON WAFER / CHUCK (Isothermal T_system, Diameter d, Angular Velocity omega = 2*pi*RPM/60)
                    ◄───omega───  Centrifugal Rotation & Boundary Layer Pumping  ───omega───►
========================================================================================================
```

* **Direction of Concentration Gradients & Mass Fluxes**:
  1. **Inside the Liquid Film ($0 \le z \le \delta_L(t)$)**:
     * Water evaporates rapidly from the interface ($z = \delta_L$), depleting water at the surface ($x_{\text{H}_2\text{O,int}} < x_{\text{H}_2\text{O,bulk}}$) and enriching acid ($x_{\text{acid,int}} > x_{\text{acid,bulk}}$).
     * Consequently, the water concentration gradient points upward toward the interface ($\frac{\partial c_{\text{H}_2\text{O}}}{\partial z} < 0$, driving upward diffusive flux $N_{\text{H}_2\text{O}} > 0$), while acid ions ($\text{H}_3\text{O}^+, \text{HSO}_4^-, \text{SO}_4^{2-}$) and molecules counter-diffuse downward into the film bulk ($\frac{\partial c_{\text{acid}}}{\partial z} > 0$) with liquid mass transfer coefficient $k_{L,i}$.
  2. **Across the Gas–Liquid Interface ($z = \delta_L(t)$)**:
     * Local chemical and phase equilibrium holds at the interface: $y_i^* = \frac{x_{i,\text{free}} \, \gamma_i \, P_i^{\text{sat}}(T_{\text{system}})}{\hat{\phi}_i^V \, P_{\text{system}}}$.
  3. **Across the Gas Boundary Layer ($\delta_L(t) \le z \le \delta_L(t) + \delta_G$)**:
     * Rotating the wafer at angular velocity $\omega$ acts as a centrifugal pump (von Kármán swirling flow), drawing ambient/purge gas ($y_{\text{H}_2\text{O,bulk}}, \, y_{\text{acid,bulk}} = 0$) axially downward toward the wafer and flinging vapor radially outward into the exhaust stream.
     * Since $y_i^* > y_{i,\text{bulk}}$, the gas-phase mole fraction gradient $\frac{\partial y_i}{\partial z} < 0$ drives convective-diffusive evaporation flux $N_i = K_{G,i} c_G (y_i^* - y_{i,\text{bulk}})$ into the exhaust gas.

---

### 3.2 Linking-Scale ODE Workflow Tree

```mermaid
flowchart TD
    A["Initial Wafer & Film State:<br/>wt%_0, h_0 (mm), Diameter d, RPM, T_system, T_air, P_system"] --> B["Initialize Extensive Control Volume Inventory:<br/>V_0 = A_wafer * h_0, m_0 = rho_L(wt%_0, T) * V_0<br/>n_0 = [n_acid(0), n_H2O(0)]"]
    B --> C["Implicit Stiff ODE Solver: scipy.integrate.solve_ivp<br/>(method = 'BDF' or 'Radau')"]
    C --> D["Evaluate Step Physics at State n(t) = [n_acid, n_H2O]:<br/>1. Apparent x_i = n_i / n_tot, Instantaneous wt%(t)<br/>2. Liquid Mass m(t) = sum(n_i * M_i), Volume V(t) = m(t)/rho_L, Thickness delta_L(t) = V(t)/A"]
    D --> E["Call Iso-Fugacity VLCE Flash (interfacial=True):<br/>Obtain interfacial equilibrium vapor y_i^*(t) and speciated ions x_spec(t)"]
    E --> F["Compute Gas & Liquid Transport & Heat Transfer (mass_transfer.py, heat_transfer.py):<br/>• Gas k_{G,i} (at T_film) + Liquid k_{L,i} (at T_L) ──► Overall K_{G,i} = [1/k_{G,i} + m_i/k_{L,i}]^-1<br/>• Optional non-isothermal dT_L/dt: Watson ΔH_vap,i(T_L) + rotating-disk h_G + chuck h_chuck"]
    F --> G["Evaluate Molar Evaporation Fluxes & ODE RHS:<br/>N_i = K_{G,i} * (P / (R * T_film)) * B_Stefan * max(0, y_i^* - y_{i,bulk})<br/>dn_i / dt = -A_wafer * N_i - r_decomp,i"]
    G --> H{"Terminal Event Triggered?"}
    H -->|"No"| C
    H -->|"Event 1: wt%(t) == wt%_required<br/>OR Event 2: abs(dn_H2O/dt) &lt; 1e-12"| I["Sample Dense-Output Trajectory n(t), T_L(t)<br/>Compute Diagnostics: Purge-Diluted Exhaust Gas wt%, Liquid Ionic Conductivity κ(t), delta_L(t)"]
```

---

### 3.3 Control Volume Conservation ODEs & Terminal Events
* **Files & Functions**: `linking_scale.py :: linking_scale`, `linking_scale.py :: evaluate_step_physics`, `linking_scale.py :: ode_rhs`.
* **Captive-Puddle Isothermal Baseline (`thermal_mode="isothermal"` default)**:
  The baseline wafer model represents a **captive liquid puddle** of circular area $A_{\text{wafer}} = \frac{\pi}{4}d^2$ rotating on a thermostatted silicon wafer chuck without radial edge spill-off, tracking the **extensive molar inventory vector** $\mathbf{n}(t)$ (with optional 3rd state $T_L(t)$ when `thermal_mode="coupled"` or `"adiabatic"`):
  $$\mathbf{n}(t) = \begin{bmatrix} n_{\text{acid}}(t) \\ n_{\text{H}_2\text{O}}(t) \end{bmatrix} \quad [\text{mol}]$$
  By default (`include_acid_evaporation=None`), volatile solute co-evaporation is enabled automatically for `model in ("HF", "H2O2")` and disabled for low-temperature `H2SO4` (can be overridden explicitly with `include_acid_evaporation=True`), while `return_diagnostics=True` also computes purge-diluted chamber exhaust concentration (`purge_flow_slpm = 50.0` default: $w_{\text{exhaust}} = \frac{\dot{m}_{\text{acid}}}{\dot{m}_{\text{purge}} + \dot{m}_{\text{acid}} + \dot{m}_{\text{H}_2\text{O}}}\times 100\%$).
* **Instantaneous Mass, Volume, Concentration, and Film Thickness**:
  $$\begin{aligned}
  m_L(\mathbf{n}) &= n_{\text{acid}} M_{\text{acid}} + n_{\text{H}_2\text{O}} M_{\text{H}_2\text{O}} \quad [\text{kg}] \\
  w_{\text{acid}}(\mathbf{n}) &= \frac{n_{\text{acid}} M_{\text{acid}}}{m_L(\mathbf{n})} \times 100 \quad [\text{wt\%}] \\
  V_L(\mathbf{n}) &= \frac{m_L(\mathbf{n})}{\rho_L(w_{\text{acid}}, T_{\text{system}})} \quad [\text{m}^3], \qquad \delta_L(\mathbf{n}) = \frac{V_L(\mathbf{n})}{A_{\text{wafer}}} \quad [\text{m}]
  \end{aligned}$$
* **Governing Stiff ODE System**:
  $$\frac{d\mathbf{n}}{dt} = \begin{bmatrix} \dfrac{dn_{\text{acid}}}{dt} \\[8pt] \dfrac{dn_{\text{H}_2\text{O}}}{dt} \end{bmatrix} = \begin{bmatrix} -A \, N_{\text{acid}}(\mathbf{n}) \\[8pt] -A \, N_{\text{H}_2\text{O}}(\mathbf{n}) \end{bmatrix}$$
  where the molar evaporation flux $N_i(\mathbf{n})$ [$\text{mol/(m}^2\cdot\text{s)}$] over circular wafer area $A = \frac{\pi}{4} d^2$ supports both low-flux linear driving force (`use_stefan_flow=False`) and **multicomponent stagnant-inert Stefan-flow correction** (`use_stefan_flow=True`, $N_{\text{air}} = 0$, $y_{\text{vap}}^* = \min(y_{\text{acid}}^* + y_{\text{H}_2\text{O}}^*, 0.995)$):
  $$N_i(\mathbf{n}) = \begin{cases}
  K_{G,i}(\mathbf{n}) \, c_G \, \max\!\left(0, \; y_i^*(\mathbf{n}) - y_{i,\text{bulk}}\right) & (\text{Low-Flux Linear Mode}) \\[8pt]
  K_{G,i}(\mathbf{n}) \, c_G \, \dfrac{\ln\!\left(\frac{1 - y_{\text{vap,bulk}}}{1 - y_{\text{vap}}^*}\right)}{\max(y_{\text{vap}}^* - y_{\text{vap,bulk}}, 10^{-12})} \max\!\left(0, \; y_i^*(\mathbf{n}) - y_{i,\text{bulk}}\right) & (\text{Stagnant-Inert Stefan-Flow Mode})
  \end{cases}, \qquad c_G = \frac{P_{\text{system}}}{R T_{\text{film}}}$$
* **Azeotrope Reversal in $\text{HF–H}_2\text{O}$ Film Evaporation**:
  For $\text{HF}$ (`include_acid_evaporation=True` by default), both $\text{HF}$ and $\text{H}_2\text{O}$ evaporate simultaneously. Because $\text{HF–H}_2\text{O}$ forms a maximum-boiling azeotrope at $\sim 38.2\text{ wt\% HF}$:
  * **Sub-azeotropic solutions ($w_0 < 38\text{ wt\% HF}$, e.g. $10\text{–}30\text{ wt\%}$)**: Water is more volatile than $\text{HF}$ ($y_{\text{HF}}^* / (y_{\text{HF}}^* + y_{\text{H}_2\text{O}}^*) < x_{\text{HF}}$), so the liquid film **concentrates upward** toward the $\sim 37.6\text{–}38.2\text{ wt\%}$ stationary kinetic azeotrope.
  * **Super-azeotropic solutions ($w_0 > 38\text{ wt\% HF}$, e.g. semiconductor $49\text{ wt\% HF}$ or industrial $70\text{ wt\% HF}$, Clough & Burgess, 1993)**: $\text{HF}$ is much more volatile than water ($y_{\text{HF}}^* / (y_{\text{HF}}^* + y_{\text{H}_2\text{O}}^*) > x_{\text{HF}}$), so the liquid film **depletes downward** toward the $\sim 37.6\text{–}38.2\text{ wt\%}$ stationary kinetic azeotrope!
* **Zeotropic Co-Evaporation & Optional Thermal Decomposition in $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ Film Evaporation**:
  For $\text{H}_2\text{O}_2$ (`include_acid_evaporation=True` by default), $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ is completely zeotropic (no azeotrope) and water is always more volatile than $\text{H}_2\text{O}_2$ ($T_b(\text{H}_2\text{O}) = 100.0^\circ\text{C} < T_b(\text{H}_2\text{O}_2) = 150.2^\circ\text{C}$). Consequently, water evaporates faster than $\text{H}_2\text{O}_2$ at all compositions and the liquid film monotonically concentrates in $\text{H}_2\text{O}_2$ while co-evaporating $\text{H}_2\text{O}_2$ vapor into the gas stream. When `include_decomposition=True`, `linking_scale.py` couples the first-order liquid-phase thermal decomposition reaction $\text{H}_2\text{O}_2(\text{l}) \to \text{H}_2\text{O}(\text{l}) + \frac{1}{2}\text{O}_2(\text{g})\uparrow$ ($\Delta H_{\text{dec}} = -23.44\text{ kcal/mol}$, Giguère et al., 1955; $k_{\text{dec}}(T) = A \exp(-E_a / (RT))$ with $A = 728\text{ s}^{-1}, E_a = 45.1\text{ kJ/mol}$, Foustoukos et al., 2011):
  $$\frac{dn_{\text{H}_2\text{O}_2}}{dt} = -A_{\text{wafer}} N_{\text{H}_2\text{O}_2}(\mathbf{n}) - k_{\text{dec}}(T) \, n_{\text{H}_2\text{O}_2}, \qquad \frac{dn_{\text{H}_2\text{O}}}{dt} = -A_{\text{wafer}} N_{\text{H}_2\text{O}}(\mathbf{n}) + k_{\text{dec}}(T) \, n_{\text{H}_2\text{O}_2}$$
* **Why Implicit BDF / Radau Integration Is Required**:
  Because $\frac{dn_{\text{H}_2\text{O}}}{dt}$ is 3–6 orders of magnitude faster than $\frac{dn_{\text{acid}}}{dt}$ at moderate temperatures, and because $\gamma_{\text{H}_2\text{O}}(w_{\text{acid}})$ drops steeply by orders of magnitude as $w_{\text{acid}} \to 96\text{ wt\%}$, the Jacobian $\mathbf{J} = \frac{\partial (d\mathbf{n}/dt)}{\partial \mathbf{n}}$ is stiff. `scipy.integrate.solve_ivp(..., method='BDF')` (Gear's variable-order Backward Differentiation Formulas) or `'Radau'` (5th-order implicit Runge–Kutta) adapts step sizes automatically while maintaining $L$-stability.
* **Terminal Stopping Events**:
  1. `target_wt_event`: $g_1(t, \mathbf{n}) = w_{\text{acid}}(\mathbf{n}) - w_{\text{required}} = 0$ with automatic bidirectional crossing detection (`direction = +1.0` when $w_{\text{required}} \ge w_0$, or `-1.0` when $w_{\text{required}} < w_0$ for super-azeotropic $\text{HF}$ depletion).
  2. `zero_flux_event`: $g_2(t, \mathbf{n}) = \left|\frac{dn_{\text{acid}}}{dt}\right| + \left|\frac{dn_{\text{H}_2\text{O}}}{dt}\right| - 10^{-12} = 0$ (stops if gas-liquid equilibrium or complete film dryout is reached).

---

### 3.4 Gas & Liquid Diffusion and Two-Film Mass Transfer Coefficients (MTC)
* **Files & Functions**: `mass_transfer.py :: D_ij`, `mass_transfer.py :: Dif_imix`, `mass_transfer.py :: liquid_mass_transfer_coefficient`, `mass_transfer.py :: mass_transfer_coefficient`, `properties.py :: get_gas_properties`, `properties.py :: get_liquid_diffusivity`, `properties.py :: get_liquid_viscosity`.

#### 1. Gas-Phase Binary Diffusion (`D_ij` — Fuller–Schettler–Giddings Correlation)
For each binary gas pair $(i, j) \in \{(\text{Air}, \text{Acid}), \, (\text{Air}, \text{H}_2\text{O}), \, (\text{Acid}, \text{H}_2\text{O})\}$ at film temperature $T_{\text{film}} = \frac{1}{2}(T_{\text{system}} + T_{\text{air}})$ and pressure $P$ [$\text{Pa}$]:
$$D_{ij} = \frac{10^{-7} \, T_{\text{film}}^{1.75} \left(\frac{1}{M_i} + \frac{1}{M_j}\right)^{1/2}}{\left(\frac{P}{101325}\right) \left(v_i^{1/3} + v_j^{1/3}\right)^2} \quad [\text{m}^2/\text{s}]$$
where $M_i$ [$\text{g/mol}$] are molecular weights and $v_i$ [$\text{cm}^3/\text{mol}$] are Fuller atomic diffusion volumes stored in `constants.py :: comp_data` ($v_{\text{Air}} = 20.1$, $v_{\text{H}_2\text{SO}_4} = 51.96$, $v_{\text{HF}} = 14.3$, $v_{\text{H}_2\text{O}} = 12.7$).
* **Reference**: Fuller, Schettler, & Giddings (1966).

#### 2. Effective Gas-Mixture Diffusivity (`Dif_imix` — Blanc's Law)
For component $i$ diffusing through the ternary gas mixture $\mathbf{y} = [y_{\text{Air}}, \, y_{\text{Acid}}, \, y_{\text{H}_2\text{O}}]^\top$:
$$D_{i,\text{mix}} = \frac{1 - y_i}{\sum_{j \neq i} \frac{y_j}{D_{ij}}} \quad [\text{m}^2/\text{s}]$$
* **Reference**: Blanc (1908); Reid, Prausnitz, & Poling (1987).

#### 3. Gas-Phase Film Properties & Dimensionless Groups (`get_gas_properties`)
Using ideal gas density and Sutherland's viscosity law for the gas boundary layer:
$$\rho_g = \frac{P M_{\text{Air}}}{R T_{\text{film}}}, \qquad \mu_g = 1.716\times 10^{-5}\left(\frac{T_{\text{film}}}{273.15}\right)^{1.5}\left(\frac{273.15 + 110.4}{T_{\text{film}} + 110.4}\right), \qquad \nu_g = \frac{\mu_g}{\rho_g}$$
With angular velocity $\omega = \frac{2\pi \, \text{RPM}}{60}$ [$\text{rad/s}$] and wafer radius $R_{\text{wafer}} = \frac{d}{2}$:
$$\text{Re}_r = \frac{\omega R_{\text{wafer}}^2}{\nu_g} \quad \text{(Rotational Reynolds Number)}, \qquad \text{Sc}_i = \frac{\nu_g}{D_{i,\text{mix}}} \quad \text{(Schmidt Number)}$$

#### 4. Gas-Phase Convective Mass Transfer Coefficient ($k_{G,i}$)
In `mode="spinning_wafer"`, $k_{G,i}$ combines the stagnant diffusive floor ($k_{G,0} = \frac{8}{\pi}\frac{D_{i,\text{mix}}}{d}$ at $\omega = 0$) with the rotating-disk boundary-layer conductance $k_{G,\text{rot}}$:
$$k_{G,i} = \sqrt{k_{G,0}^2 + k_{G,\text{rot}}^2}$$
$$k_{G,\text{rot}} = \begin{cases}
0.6205 \, D_{i,\text{mix}}^{2/3} \, \nu_g^{-1/6} \, \omega^{1/2} & \text{Laminar Spinning Wafer } (\text{Re}_r < 2.5 \times 10^5) \\[8pt]
0.015 \, \text{Re}_r^{0.8} \, \text{Sc}_i^{1/3} \dfrac{D_{i,\text{mix}}}{R_{\text{wafer}}} & \text{Turbulent Spinning Wafer } (\text{Re}_r \ge 2.5 \times 10^5)
\end{cases}$$
* **Key Physical Insight**: In the laminar spinning-wafer regime ($\text{Re}_r < 2.5\times 10^5$, which covers standard $300\text{ mm}$ semiconductor wafers up to $\sim 1500\text{ RPM}$), the gas boundary-layer thickness $\delta_G = 1.61 D_{i,\text{mix}}^{1/3} \nu_g^{1/6} \omega^{-1/2}$ is **spatially uniform across the entire wafer radius $r$**! That makes $k_{G,i}$ independent of radius $r$ and rigorously justifies a 0D spatially uniform evaporation flux in the laminar regime.
* **References**: von Kármán (1921); Sparrow & Gregg (1960); Levich (1962); Kreith, Taylor, & Chong (1959); Dorfman (1963).

#### 5. Liquid-Phase Electrolyte Diffusivity ($D_L$) & Mass Transfer Coefficient ($k_{L,i}$)
In concentrated $\text{H}_2\text{SO}_4$, liquid viscosity $\mu_L(w, T)$ rises sharply ($\sim 20\text{ mPa}\cdot\text{s}$ at $96\text{ wt\%}$, $25^\circ\text{C}$), retarding liquid-phase ion and water diffusion, whereas in $\text{HF–H}_2\text{O}$ diffusion is governed by the weighted mobilities of undissociated $\text{HF}$ ($D_{\text{HF}}^0 \approx 1.68\times 10^{-9}\text{ m}^2/\text{s}$) and dissociated fluoride/polyfluoride ions ($\lambda_{\text{H}^+}^0 = 349.8$, $\lambda_{\text{F}^-}^0 = 55.4$, $\lambda_{\text{HF}_2^-}^0 = 75.0$, $\lambda_{\text{H}_2\text{F}_3^-}^0 = 60.0\text{ S}\cdot\text{cm}^2/\text{mol}$, giving $D_{\text{H}^+,\text{F}^-}^0 = 2.546\times 10^{-9}\text{ m}^2/\text{s}$ and $D_{\text{H}^+,\text{HF}_2^-}^0 = 3.290\times 10^{-9}\text{ m}^2/\text{s}$).
* **Ambipolar & Molecular Liquid Diffusivity (`get_liquid_diffusivity`)**:
  Anchored to the Nernst–Haskell limiting ambipolar diffusivity $D_0(298.15\text{ K}) = \frac{R T}{F^2}\frac{|z_+|\lambda_+^0 \lambda_-^0}{|z_+|\lambda_+^0 + |z_-|\lambda_-^0}$ ($2.02\times 10^{-9}\text{ m}^2/\text{s}$ for $\text{H}_2\text{SO}_4$; speciation-weighted $1.75\text{–}2.55\times 10^{-9}\text{ m}^2/\text{s}$ for $\text{HF}$; and $1.54\times 10^{-9}(1 - 0.12 w)\text{ m}^2/\text{s}$ for $\text{H}_2\text{O}_2$ per Borggaard, 1972 / van Stroe-Biezen, 1993) and scaled via fractional Stokes–Einstein viscosity dependence:
  $$D_L(w, T) = D_0(298.15\text{ K}) \left(\frac{T}{298.15}\right) \left(\frac{\mu_{\text{H}_2\text{O}}(298.15\text{ K})}{\mu_L(w, T)}\right)^{0.85} \quad [\text{m}^2/\text{s}]$$
* **Liquid-Film Mass Transfer Coefficient (`liquid_mass_transfer_coefficient`)**:
  Combines thin-film diffusive conductance across half-thickness $\delta_L(t)/2$ with Levich liquid-film rotational enhancement:
  $$k_{L,i} = \sqrt{\left(\frac{2 D_L(w, T)}{\delta_L(t)}\right)^2 + \left(0.6205 \, D_L(w, T)^{2/3} \, \nu_L(w, T)^{-1/6} \, \omega^{1/2}\right)^2} \quad [\text{m/s}]$$
* **References**: Robinson & Stokes (2002); Olander (1962); Umino & Newman (1997).

#### 6. Two-Film Theory Overall Mass Transfer Coefficient ($K_{G,i}$)
Adding the gas boundary-layer resistance ($1/k_{G,i}$) and liquid film resistance ($m_i/k_{L,i}$) in series yields the overall gas-basis mass transfer coefficient $K_{G,i}$:
$$\frac{1}{K_{G,i}} = \frac{1}{k_{G,i}} + \frac{m_i}{k_{L,i}}, \qquad \text{where} \quad m_i = \left(\frac{y_i^*}{x_i}\right)\left(\frac{c_G}{c_L}\right)$$
is the dimensionless Henry/VLCE molar concentration partition slope between gas and liquid.
* **Reference**: Lewis & Whitman (1924).

---

### 3.5 Liquid Electrical (Ionic) Conductivity ($\kappa$)
* **Files & Functions**: `properties.py :: get_liquid_ionic_conductivity`.
* **Formulation**:
  Using the true equilibrium ion mole fractions $x_{\text{spec},k}$ from `reaction.py` and liquid molarity $c_{\text{tot}} = \frac{\rho_L}{\sum_k x_{\text{spec},k} M_k}$ [$\text{mol/m}^3$], individual ion concentrations are $c_k = c_{\text{tot}} x_{\text{spec},k}$. In concentrated $\text{H}_2\text{SO}_4$ ($80\text{–}98\text{ wt\%}$), Grotthuss proton hopping requires free/hydrated water bridges and is attenuated as free water $x_{\text{H}_2\text{O}}$ is depleted:
  $$f_{\text{hop}}(\mathbf{x}_{\text{spec}}) = 0.06 + 0.94\left(x_{\text{H}_2\text{O}} + 0.35 x_{\text{H}_5\text{O}_2^+}\right)^{0.65}$$
  $$\kappa(w, T) = \sum_{k \in \text{ions}} z_k^2 \, c_k(w, T) \, \tilde{\lambda}_k^0 \left(\frac{\mu_{\text{ref}}}{\mu_L(w, T)}\right)^{0.78} \left[1 + 0.016(T - 298.15)\right] f_{\text{hop}}(\mathbf{x}_{\text{spec}}) \quad [\text{S/m}]$$
* **Reference**: Darling (1964).

---

### 3.6 Coupled Thin-Film Heat Transfer & Thermal Operating Modes (`heat_transfer.py`, `linking_scale.py`)
* **Files & Functions**: `heat_transfer.py :: get_latent_heat_vaporization`, `heat_transfer.py :: gas_heat_transfer_coefficient`, `heat_transfer.py :: compute_film_temperature_rhs`, `linking_scale.py :: linking_scale(thermal_mode=...)`.
* **Operating Modes**:
  1. **`thermal_mode="isothermal"` (default)**: Holds $T_L(t) = T_{\text{system}}$ constant when the silicon wafer sits on an actively thermostatted chuck ($\text{Bi} \ll 0.1$).
  2. **`thermal_mode="coupled"` or `"adiabatic"`**: Appends $T_L(t)$ as a 3rd ODE state variable driven by Watson latent heats $\Delta H_{\text{vap},i}(T_L)$, Sparrow–Gregg / Dorfman rotating-disk convective gas heat transfer $h_G(\omega, \text{Re}_r, \text{Pr})$, substrate chuck conductance $h_{\text{chuck}}$ ($0\text{ W/(m}^2\cdot\text{K)}$ in `"adiabatic"` mode), and exothermic $\text{H}_2\text{O}_2$ decomposition enthalpy $(-\Delta H_{\text{dec}} = 98.0\text{ kJ/mol})$:
     $$m_L c_{p,L} \frac{dT_L}{dt} = h_G A_{\text{wafer}} (T_{\text{air}} - T_L) + h_{\text{chuck}} A_{\text{wafer}} (T_{\text{chuck}} - T_L) - A_{\text{wafer}} \sum_i N_i \Delta H_{\text{vap},i}(T_L) + r_{\text{dec}}(-\Delta H_{\text{dec}})$$
  3. **`thermal_mode="conjugate_wafer"` (Non-Fixed Dynamic Silicon Wafer Boundary)**: Removes the fixed-$T_{\text{wafer}}$ assumption by coupling the liquid film to a dynamic crystalline silicon substrate state $T_w(t)$ (`heat_transfer.py :: compute_wafer_0d_temperature_rhs`, $d_{\text{Si}} = 775\ \mu\text{m}$ standard $300\text{ mm}$ wafer) exchanging heat with the liquid film above via $h_{L,\text{wall}} = 3 k_L / h_L$ and losing heat from the wafer backside via `wafer_backside_mode` (`"free_spinning_air"`, `"n2_cushion_chuck"`, or `"insulated"`). In the spatially resolved `1D1D` solver (`solve_wafer_1d1d_linking_scale`), this generalizes to a simultaneous $2N \times 2N$ radial liquid + radial silicon wafer conduction solve (`Section 3.9`).

---

### 3.7 Key Assumptions in the Linking-Scale Model
1. **0D Spatially Lumped (Uniform Film) Approximation**:
   In the laminar rotating-wafer regime ($\text{Re}_r < 2.5\times 10^5$), the Levich/Sparrow–Gregg gas boundary layer thickness $\delta_G(\omega)$ is independent of radial position $r$, making the evaporative flux $N_i$ uniform across the wafer surface.
2. **Isothermal Wafer & Film Assumption ($\text{Bi} \ll 0.1$)**:
   For a thin acid film ($\delta_L \sim 0.1\text{–}0.5\text{ mm}$, $k_L \approx 0.35\text{ W/(m}\cdot\text{K)}$) on an actively temperature-controlled silicon wafer chuck ($k_{\text{Si}} \approx 148\text{ W/(m}\cdot\text{K)}$), the thermal Biot number is:
   $$\text{Bi} = \frac{h_G \delta_L}{k_L} \sim 0.01 - 0.05 \ll 0.1$$
   and the vertical thermal diffusion time across the film is $\tau_{\text{th}} = \frac{\delta_L^2}{\alpha_L} \approx 0.45\text{ s} \ll \tau_{\text{evap}}$. Thus, $T_{\text{film}}(t) \approx T_{\text{system}} = \text{const}$ when the chuck is thermostatted.
3. **Post-Dispense / Post-Spreading Regime**:
   The ODE integration starts after the initial liquid dispense puddle has spread across the wafer to thickness $h_0$ (`thickness`), tracking the subsequent evaporative concentration transient.

---

### 3.8 Stationary (`RPM = 0`) Single-Droplet-into-Puddle Reactive Plume, Bubbling & Radical Model (`simulate_caro_droplet_puddle`)

* **Files & Functions**: `linking_scale.py :: simulate_caro_droplet_puddle`, `properties.py :: calculate_h2so4_excess_enthalpy`, `properties.py :: calculate_hammett_H0`, `properties.py :: calculate_caro_kinetics_and_radicals`, `heat_transfer.py :: compute_caro_thermal_sources`, `heat_transfer.py :: compute_adiabatic_spm_mixing`, `mass_transfer.py :: vogt_bubble_mass_transfer_coefficient`.
* **Physical Scenario (`RPM = 0`)**:
  Models dropping **1 stationary droplet** ($V_{\text{drop}} \sim 20\text{–}50\ \mu\text{L}$) of either pre-equilibrated Caro's acid (`droplet_type="CARO"`) or aqueous hydrogen peroxide (`droplet_type="H2O2"`, e.g. $30\text{ wt\% }\text{H}_2\text{O}_2$, which contains $70\text{ wt\% }\text{H}_2\text{O}$) onto a **stationary concentrated $\text{H}_2\text{SO}_4$ puddle** ($85\text{–}98\text{ wt\% }\text{H}_2\text{SO}_4$, `RPM = 0`, zero centrifugal spin-off) using a 2-zone reactive plume + surrounding bulk puddle stiff BDF ODE system ($9$ coupled states):
  $$\mathbf{y}(t) = \big[n_{\text{S,zone}}, \, n_{\text{W,zone}}, \, n_{\text{P,zone}}, \, n_{\text{C,zone}}, \, n_{\text{O}_2(\text{aq}),\text{zone}}, \, T_{\text{zone}}, \, T_{\text{puddle}}, \, n_{\text{O}_2(\text{g}),\text{cum}}, \, n_{\text{rad,cum}}\big]^\top$$
* **Coupled Exothermic Calorimetry, Acid-Catalyzed Kinetics, $\text{O}_2$ Bubbling & Free-Radical Speciation**:
  1. **Exothermic Sulfuric Acid Hydration & Mixing Spike (Zeleznik, 1991 Table 7; Christenson et al., 2008)**:
     When an aqueous $\text{H}_2\text{O}_2$ or Caro droplet contacts $96\text{ wt\% }\text{H}_2\text{SO}_4$, rapid interdiffusion of concentrated $\text{H}_2\text{SO}_4$ into the water-rich droplet releases the partial molar enthalpy of hydration ($-\bar{H}_{\text{H}_2\text{O}}^E \approx 30\text{–}35.5\text{ kJ/mol }\text{H}_2\text{O}$ in the concentrated acid regime, computed from exact 51-point natural cubic splines of **Zeleznik, 1991** Table 7), driving an immediate local plume temperature spike ($145\text{–}185^\circ\text{C}$).
  2. **Hammett-$H_0$-Catalyzed Caro Synthesis & Microscopic-Reversibility Hydrolysis (Dalleska et al., 2000; Monger & Redlich, 1956; Johnson et al., 1969)**:
     $$\text{H}_2\text{SO}_4 + \text{H}_2\text{O}_2 \underset{k_b}{\overset{k_f(H_0, T)}{\rightleftharpoons}} \text{H}_2\text{SO}_5 + \text{H}_2\text{O}, \qquad r_{\text{form}} = k_f [\text{H}_2\text{SO}_4]_{\text{tot}}[\text{H}_2\text{O}_2] - k_b [\text{Caro}][\text{H}_2\text{O}]$$
     where $k_f(w, T)$ scales with protonation activity $10^{-\beta(H_0 - H_{0,\text{ref}})}$ using temperature-corrected Hammett acidity $H_0(w, T)$ (**Johnson, Katritzky & Shapiro, 1969**) and $k_b = k_f / K_{\text{eq}}^{\text{macro}}(w, T)$ guarantees exact convergence to the 12-species `reaction.py` thermodynamic equilibrium at long time when decomposition vanishes.
  3. **Exothermic Peroxide, Caro & Cross-Peroxide Decomposition + Violent $\text{O}_2$ Bubbling (Wu et al., 2008; Vogt, 1987)**:
     $$\begin{aligned}
     \text{H}_2\text{O}_2 &\xrightarrow{k_{\text{dec,P}}(T, H_0)} \text{H}_2\text{O} + \tfrac{1}{2}\text{O}_2(\text{aq/g})\uparrow \qquad &(\Delta H = -98.05\text{ kJ/mol}) \\
     \text{H}_2\text{SO}_5 + \text{H}_2\text{O} &\xrightarrow{k_{\text{dec,C}}(T)} \text{H}_2\text{SO}_4 + \text{H}_2\text{O} + \tfrac{1}{2}\text{O}_2(\text{aq/g})\uparrow \qquad &(\Delta H = -92.33\text{ kJ/mol}) \\
     \text{H}_2\text{SO}_5 + \text{H}_2\text{O}_2 &\xrightarrow{k_{\text{cross}}(T)} \text{H}_2\text{SO}_4 + \text{H}_2\text{O} + \text{O}_2(\text{aq/g})\uparrow \qquad &(\Delta H = -190.38\text{ kJ/mol})
     \end{aligned}$$
     Once dissolved $[\text{O}_2(\text{aq})]$ exceeds the Sechenov/Henry saturation limit $c_{\text{O}_2}^{\text{sat}}(w, T) \sim 0.2\text{–}0.6\text{ mM}$, vigorous $\text{O}_2$ micro-bubble nucleation erupts ($\dot{V}_{\text{O}_2} \sim 10^2\text{–}10^3\ \mu\text{L/s}$), triggering **Vogt (1987)** bubble-induced micro-convection ($k_{L,\text{eff}} = (k_{L,0}^2 + k_{L,\text{Vogt}}^2)^{1/2}$, enhancing plume–puddle mixing and interfacial transport by $2\text{–}20\times$ even at `RPM = 0`).
  4. **Quasi-Steady-State Free-Radical Speciation ($\text{SO}_4^{\bullet -}, \bullet\text{OH}, \text{HO}_2^\bullet, {}^1\text{O}_2$)**:
     Homolytic O–O bond cleavage of $\text{H}_2\text{SO}_5/\text{HSO}_5^-$ ($E_{\text{hom}} \approx 142\text{ kJ/mol}$, producing $\text{SO}_4^{\bullet -} + \bullet\text{OH}$) and $\text{H}_2\text{O}_2$ ($E_{\text{hom}} \approx 176\text{ kJ/mol}$, producing $2\,\bullet\text{OH}$), coupled with rapid concentrated-acid scavenging ($\bullet\text{OH} + \text{HSO}_4^-/\text{H}_2\text{SO}_4 \to \text{SO}_4^{\bullet -}/\text{HSO}_4^\bullet + \text{H}_2\text{O}$ and $\bullet\text{OH}/\text{SO}_4^{\bullet -} + \text{H}_2\text{O}_2 \to \text{HO}_2^\bullet$) and diffusion-limited radical-radical recombination, yields instantaneous radical concentrations $[\text{SO}_4^{\bullet -}], [\bullet\text{OH}], [\text{HO}_2^\bullet], [{}^1\text{O}_2]$ and cumulative radical dose $n_{\text{rad,cum}}(t)$ as a function of time.

---

### 3.9 Axisymmetric 1D-Radial Liquid & 1D-Radial Conjugate Silicon Wafer (`1D1D`) Top-Jet Dispense Model (`solve_wafer_1d1d_linking_scale`)

* **Files & Functions**: `linking_scale.py :: solve_wafer_1d1d_linking_scale`, `linking_scale.py :: solve_wafer_1d_hydrodynamics`, `linking_scale.py :: _solve_coupled_1d1d_thermal_system`, `heat_transfer.py :: solve_conjugate_wafer_temperature_1d`, `mass_transfer.py :: local_wafer_mass_transfer_coefficient`, `mass_transfer.py :: compute_radial_dispersion_and_damkohler`, `properties.py :: get_surface_tension`, `properties.py :: get_wafer_contact_angle_deg`, `properties.py :: get_silicon_wafer_properties`.
* **Symmetry & Angular Mixing Closure**: Axisymmetric top-center vertical liquid jet impingement ($\partial/\partial\theta = 0$, equivalent to perfect azimuthal/angular mixing at each annulus $r \in [0, R]$) coupled across **all four chemistries** (`model="H2SO4"`, `"HF"`, `"H2O2"`, and `"CARO"`).

```mermaid
flowchart TD
    A["Top-Jet Feed & Wafer Setup:<br/>model in {H2SO4, HF, H2O2, CARO}, Q_in, d_noz, H_noz, T_in<br/>Wafer R, d_Si, RPM, Surface in {hydrophilic, hydrophobic}, Backside BC"] --> B["1D Shallow-Water + Wetting Hydrodynamics (solve_wafer_1d_hydrodynamics):<br/>Supercritical inertial-viscous-centrifugal branch h_sup(r)<br/>+ Subcritical rim-to-center puddle backwater branch h_sub(r)<br/>+ Rankine-Hugoniot / Weber hydraulic jump r_j & rivulet wetting f_wet(r)"]
    B --> C["Local Iso-Fugacity VLCE Flash & Speciation at Each Annulus r_k:<br/>Evaluate y_i^*(r_k), gamma_i(r_k), rho_L(r_k), mu_L(r_k), sigma(r_k)<br/>+ CARO Hammett-H0 Synthesis & Peroxide Decomposition r_rxn(r_k)"]
    C --> D["Local Jet + Rotating-Disk Two-Film & Kapitza Wavy-Film Transport:<br/>k_{G,i}(r_k), k_{L,i}(r_k) ──► Overall K_{G,i}(r_k) & Evaporative Flux N_i(r_k)<br/>Update Q_local(r_k) = max(0, Q_in - integral of V_evap)"]
    D --> E["Gill-Sankarasubramanian + Taylor-Aris Radial Advection-Dispersion:<br/>D_{r,eff}(r) = D_L + (2/105)*(u_r^2 h^2 / D_L)*(1 - exp(-pi^2 / Pe_z))<br/>Upwind + diffusive finite-volume update of component flows F_i(r)"]
    E --> F["Simultaneous 2N x 2N Coupled Liquid + Conjugate Silicon Wafer Energy Solve:<br/>No fixed wafer T BC: radial k_Si(T) conduction + h_{L,wall}(T_L - T_w)<br/>+ backside air/chuck loss + latent heat + Zeleznik H^E + CARO Q_rxn"]
    F --> G{"Picard Residuals<br/>max(|dT_L|, |dw|, |dh|) &lt; tol?"}
    G -->|"No"| B
    G -->|"Yes"| H["Output Radial Profiles & Dimensionless Diagnostics:<br/>h(r), u_r(r), Q_out(R), f_wet(r), T_L(r), T_wafer(r), w_i(r)<br/>Pe_r(r), Da_evap(r), Da_disp(r), Da_rxn(r), V_holdup, tau_res"]
```

* **Governing Equations of the `1D1D` Solver**:
  1. **Axisymmetric 1D Shallow-Water Hydrodynamics, Hydraulic Jump & Hydrophilic/Hydrophobic Wetting (`solve_wafer_1d_hydrodynamics`)**:
     * **Local Continuity with Evaporation & Captive Dryout**:
       $$Q(r) = \max\!\left(0,\; Q_{\text{in}} - \int_0^r 2\pi r' f_{\text{wet}}(r') \frac{\dot{m}_{\text{evap}}''(r')}{\rho_L(r')}\,dr'\right), \qquad \bar{u}_r(r) = \frac{Q(r)}{2\pi r f_{\text{wet}}(r) h(r)}$$
       When cumulative evaporation consumes $Q_{\text{in}}$ before $r = R$, $Q_{\text{out}}(R) = 0$ identically (captive evaporating puddle with zero rim spin-off).
     * **Supercritical Jet-Spreading, Non-Synchronous Coriolis Slip & 4-Regime Rotational Momentum Balance** (**Ipatova, Smirnov & Mogilevskiy, 2021**; **Wang & Khayat, 2018**; **Burns et al., 2003**):
       Outside the potential-core stagnation zone ($r \le r_i$, gravitational impingement speed $V_{\text{imp}} = \sqrt{V_{\text{noz}}^2 + 2 g H_{\text{noz}}}$), depth-averaging with **Ipatova et al. (2021)** Table 2 polynomial Kármán–Pohlhausen profiles ($C_1 = 6/5$, $C_2 = 3$, $C_3 = 17/14$, $C_4 = 5/2$, $C_5 = 155/126$, $A = 14/17$, $B_1 = 56/17$, $B_2 = 8680/2601$) couples radial film depth $h(r)$ directly to the non-synchronous azimuthal slip amplitude $v_1(r) = \frac{\bar{u}_\theta - \Omega r}{W \Omega r} \in [-1, 0]$ (non-swirling inlet $v_1(r_i) = -1$, counter-rotation free-surface threshold $v_m = -68/175$):
       $$\left(C_1 \bar{u}_r^2 - g h\right)\frac{dh}{dr} = C_1 \frac{\bar{u}_r^2 h}{r} + K_{\text{Cor}}(v_1)\,\Omega^2 r h - \frac{C_2 \nu_L \bar{u}_r}{h}, \qquad \frac{dv_1}{dr} = -\frac{2v_1 + 1}{r} - \frac{C_4 \nu_L v_1}{C_3 \bar{u}_r h^2}$$
       where $K_{\text{Cor}}(v_1) = 1 + 2v_1 + C_5 v_1^2$ vanishes identically for a non-swirling core ($v_1 = -1 \implies K_{\text{Cor}} \approx 0.23$) and approaches synchronous solid-body rotation $v_1(r) \to 0 \implies K_{\text{Cor}} \to 1$ at $r > r_s \approx 0.355\,Q^{1/2}\Omega^{-3/8}$ (**Burns et al., 2003** Eq. 29), recovering the **Hinze & Milborn (1950)** Nusselt asymptote $h_N(r) = \left(\frac{3\nu_L Q(r)}{2\pi \Omega^2 r^2}\right)^{1/3}$. In **Ipatova et al. (2021)** dimensionless variables ($\omega = \Omega\sqrt{\frac{Q}{5\pi \nu_L g}}$, $F_r = u^3 r$), `solve_ipatova_2021_ode` integrates the regularized 3D autonomous system (`Eq. 2.61`, correcting the printed misprints $r^2 \to r$ in `Eq. 2.58` and $r_*^{2/3} \to r_*^{8/3}$ in `Eq. 3.17c`):
       $$\frac{dr}{ds} = u^3 r^2 - r, \qquad \frac{du}{ds} = u - u^5 r^4 + \omega^2 u^2 r^3 (1 + B_1 v + B_2 v^2), \qquad \frac{dv}{ds} = -(u^3 r - 1)(1 + 2v + A v u r^3)$$
       reproducing all **four rotating-disk flow regimes**: **Regime I** ($\omega < 1$, supercritical $\to$ Rayleigh–capillary jump at $r_j$ $\to$ subcritical to rim), **Regime II** ($1 < \omega < \omega_* \approx 1.31$, supercritical $\to$ weak jump at $r_j$ $\to$ subcritical pocket $\to$ smooth sonic saddle transition at $r_t$ $\to$ supercritical spin-off), **Regime III** ($\omega_* < \omega < \omega_{**} \approx 1.35$, continuous jump-free subcritical hump $\Delta h = 0$ between inner node and outer saddle $r_t$), and **Regime IV** ($\omega > \omega_{**}$, globally supercritical $F_r > 1$ standing wave crest $r_j^{\text{IV}} \propto \omega^{-1/4}$, **Wang et al., 2020**).
     * **Subcritical Puddle Backwater, Capillary/Gravity Hydraulic Jump & Wetting Regimes** (**Thomas et al., 1991**; **Bhagat et al., 2018**; **El-Genk & Saber, 2001**; **Yan & Okamoto, 2022**):
       Integrating the subcritical branch inward from the rim depth $h_{\text{rim}} = \max(h_c, h_{\text{cap}}, h_N(R))$ — where $h_c = (Q^2 / (4\pi^2 R^2 g))^{1/3}$ is critical overfall depth and $h_{\text{cap}} = 2\sqrt{\frac{\sigma}{\rho_L g}}\sin\frac{\theta_e}{2}$ is the **Young–Laplace hydrophobic edge capillary dam** (on prewetted wafers) — locates a circular hydraulic jump at $r_j$ whenever the **Rankine–Hugoniot** conjugate depth $h_{\text{conj}}(r)$ matches $h_{\text{sub}}(r)$ with upstream $\text{Fr}_{\text{sup}}^2 > 1$, or at the **Bhagat et al. (2018)** capillary Weber threshold $\text{We}(r_j) = \frac{\rho_L \bar{u}_r^2 h + \frac{1}{2}\rho_L g h^2}{\sigma} = 1$ at $\omega \to 0$. Rotation $\omega$ thins $h_{\text{sub}}(r)$ and washes the jump off the wafer above $\omega_{\text{washout}}$. On initially dry hydrophobic wafers (`prewetted=False`, $\theta_e \approx 65\text{–}72^\circ$ on H-terminated $\text{Si}$), sheet spreading arrests where momentum + hydrostatic thrust drops below capillary retraction $\sigma(1 - \cos\theta_e)$, breaking into radial rivulets of thickness $h_{\min}(\theta_e) = \left(\frac{9\mu_L^2 \sigma}{\rho_L^3 \tilde{g}_{\text{eff}}^2}(1 - \cos\theta_e)\right)^{1/5}$ and wetted fraction $f_{\text{wet}}(r) = \min(1, h_{\text{cont}}(r)/h_{\min}(r))$.
  2. **Simultaneous Non-Fixed Conjugate Silicon Wafer & Liquid Film Energy Balance (`_solve_coupled_1d1d_thermal_system`)**:
     Rather than clamping $T_{\text{wafer}}(r) = \text{const}$, the liquid film temperature $T_L(r)$ and thickness-averaged silicon wafer temperature $T_w(r)$ ($\text{Bi}_{z,\text{Si}} = h_{L,\text{wall}} d_{\text{Si}} / k_{\text{Si}} \sim 0.01 \ll 1$) are solved simultaneously on the radial finite-volume grid:
     $$\begin{aligned}
     \frac{1}{r}\frac{\partial}{\partial r}\!\left(\dot{m}_r c_{p,L} T_L - 2\pi r f_{\text{wet}} h k_L \frac{\partial T_L}{\partial r}\right) &= 2\pi f_{\text{wet}}\!\left[h_G(T_{\text{air}} - T_L) + h_{L,\text{wall}}(T_w - T_L) - \sum_i N_i \Delta H_{\text{vap},i}\right] + 2\pi f_{\text{wet}} q_{\text{dil+rxn}}'' \\
     -\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\, d_{\text{Si}}\, k_{\text{Si}}(T_w)\frac{\partial T_w}{\partial r}\right) &= f_{\text{wet}}\,h_{L,\text{wall}}(T_L - T_w) + (1 - f_{\text{wet}})\,h_{G,\text{dry}}(T_{\text{air}} - T_w) - h_{\text{back}}(T_w - T_{\text{back}})
     \end{aligned}$$
     with adiabatic symmetry at $r = 0$ ($\partial_r T_w|_{0} = 0$) and convective edge cooling at $r = R$ ($-k_{\text{Si}}\partial_r T_w|_{R} = h_{\text{rim}}(T_w(R) - T_{\text{back}})$). High silicon thermal conductivity ($k_{\text{Si}} \approx 110\text{–}148\text{ W/(m}\cdot\text{K)}$) radially redistributes heat between hot central impingement/reaction zones and cooler evaporative or dry outer regions.
  3. **Gill–Sankarasubramanian Developing Taylor–Aris Radial Dispersion & Damköhler Numbers (`compute_radial_dispersion_and_damkohler`)**:
     For a semi-parabolic free-surface film ($u_r(z) = \frac{3}{2}\bar{u}_r\left[\frac{2z}{h} - \left(\frac{z}{h}\right)^2\right]$), asymptotic shear dispersion equals $\frac{2}{105}\frac{\bar{u}_r^2 h^2}{D_L}$. Because thick central puddles have transverse Peclet numbers $\text{Pe}_z(r) = \frac{\bar{u}_r h^2}{D_L r} > \pi^2$ (vertical diffusion time $h^2/(\pi^2 D_L)$ exceeding local advection time $r/\bar{u}_r$), applying the **Gill & Sankarasubramanian (1970)** maturation factor $\phi_{\text{GS}}(r) = 1 - \exp(-\pi^2 / \text{Pe}_z(r))$ yields a uniformly valid radial dispersion coefficient and dimensionless transport-reaction groups:
     $$D_{r,\text{eff}}(r) = D_L + \frac{2}{105}\frac{\bar{u}_r^2 h^2}{D_L}\!\left(1 - e^{-\pi^2 / \text{Pe}_z(r)}\right), \qquad \text{Pe}_r(r) = \frac{\bar{u}_r R}{D_{r,\text{eff}}(r)}, \qquad \text{Da}_{\text{evap}}(r) = \frac{K_{G,w} R}{\bar{u}_r h}, \qquad \text{Da}_{\text{rxn}}(r) = \frac{k_{\text{rxn}} R}{\bar{u}_r}$$
     Across $10\text{–}1500\text{ RPM}$, $\text{Pe}_r \sim 10^2\text{–}10^5 \gg 1$ (strongly plug-flow/advection-dominated radially with negligible upstream back-mixing), while $\text{Da}_{\text{evap}}$ spans $\sim 10^{-2}$ (high-flow spin-rinse) to $\ge 1$ (hot concentrated acid or low-flow evaporative dryout).

---

## 4. Theoretical Deep-Dive: Mathematical Procedures, Unit Derivations & Physical Rationale

This section documents the complete theoretical derivations, unit conversions, reference-state conventions, and step-by-step numerical procedures behind the three-acid (`H2SO4`, `HF`, `H2O2`) thermodynamic and evaporation framework.

---

### 4.1 Activity-Coupled vs. Uncoupled Speciation, Concentration Scales, & Multi-Panel HF Speciation Mapping

#### A. Why Equilibrium Speciation Must Be Coupled with Activity Coefficients ($\gamma_i$)
Thermodynamic chemical equilibrium is governed by equality of chemical potentials ($\sum_i \nu_{i,r} \mu_i = 0$), which requires **chemical activities** $a_i = x_i \gamma_i$ (or $a_i^{(m)} = m_i \gamma_i^{(m)}$ on the molality scale), **not** bare mole fractions:
$$K_r(T) = \exp\!\left(-\frac{\Delta G_r^\circ(T)}{R T}\right) = \prod_i a_i^{\nu_{i,r}} = \underbrace{\left(\prod_i x_i^{\nu_{i,r}}\right)}_{\text{Concentration Quotient } Q_{x,r}} \cdot \underbrace{\left(\prod_i \gamma_i^{\nu_{i,r}}\right)}_{\text{Activity Quotient } Q_{\gamma,r}}$$
* **Why an uncoupled ($Q_{\gamma,r} = 1$) $\text{H}_2\text{SO}_4$ plot can look superficially close, yet activity coupling is essential**:
  In **Que, Song & Chen (2011)**, the standard-state constants $K_1(T)\dots K_5(T)$ (Table 10) were regressed simultaneously with the **symmetric eNRTL + PDH** activity model (`use_activity=True`). Because $\ln K_1(298.15\text{ K})$ is very large, the first dissociation ($\text{H}_2\text{SO}_4 + \text{H}_2\text{O} \to \text{H}_3\text{O}^+ + \text{HSO}_4^-$) goes nearly to completion below $x_{\text{acid}} = 0.5$ regardless of $\gamma_i$. However, the second dissociation ($\text{HSO}_4^- + \text{H}_2\text{O} \rightleftharpoons \text{SO}_4^{2-} + \text{H}_3\text{O}^+$, creating divalent $z = -2$ $\text{SO}_4^{2-}$) and Zundel hydration ($\text{H}_3\text{O}^+ + \text{H}_2\text{O} \rightleftharpoons \text{H}_5\text{O}_2^+$) depend strongly on ionic electrostatic screening ($\gamma_{\text{SO}_4^{2-}} \propto \exp(-4 A_\phi \dots)$) and local composition. Without $\gamma_i$, $Q_{x,2}$ underpredicts divalent $\text{SO}_4^{2-}$ stabilization and breaks thermodynamic consistency between the speciation solver (`reaction.py`) and the phase-equilibrium solver (`vle_solver.py`), which **must** evaluate liquid fugacity $f_i^L = x_{i,\text{free}} \gamma_i \phi_i^{\text{sat}} P_i^{\text{sat}}$ at the exact stationary minimum of the total Gibbs energy $G(\mathbf{n})$.
  *(Note on minor peak height differences around $x_{\text{SO}_4^{2-}}, x_{\text{H}_5\text{O}_2^+} \sim 0.06\text{–}0.10$ at $298.15\text{ K}$: Raman spectroscopy measurements by Knopf et al., 2003 carry $\pm 15\text{–}25\%$ band-deconvolution uncertainty on overlapping $\text{SO}_4^{2-}/\text{HSO}_4^-$ peaks; small visual shifts near $10^{-1}$ on a logarithmic axis correspond to minor symmetric-eNRTL parameter differences and have negligible impact on molecular $a_{\text{H}_2\text{O}}$ and VLE.)*

#### B. Apparent Mole Fraction ($x_i^{\text{app}}$) vs. True Speciated Mole Fraction ($x_i$) vs. Molality ($m_i$)
Three distinct composition scales appear across literature papers and solver modules:

| Composition Scale | Mathematical Definition | Domain | Primary Use in Solver & Validations |
| :--- | :--- | :--- | :--- |
| **Apparent (Stoichiometric) Mole Fraction** ($x_{\text{acid}}^{\text{app}}, x_{\text{H}_2\text{O}}^{\text{app}}$) | $x_{\text{acid}}^{\text{app}} = \dfrac{n_{\text{acid}}^{\text{init}}}{n_{\text{acid}}^{\text{init}} + n_{\text{H}_2\text{O}}^{\text{init}}}$ | $[0, 1]$ ($0\text{–}100\text{ wt\%}$) | Phase diagrams ($T\text{–}x\text{–}y$, $P\text{–}x\text{–}y$), component mass balances, and binary Redlich–Kister expansions |
| **Species Molality** ($m_k$ $[\text{mol/kg H}_2\text{O}]$) | $m_k = \dfrac{1000}{M_{\text{H}_2\text{O}}} \dfrac{n_k}{n_{\text{H}_2\text{O,free}}} = 55.5093\,\dfrac{x_k}{x_{\text{H}_2\text{O,free}}}$ | $[0, \infty)$ (diverges as $x_{\text{H}_2\text{O}} \to 0$) | Dilute-to-moderate aqueous electrolyte benchmarks (`Elmaazouzi et al., 2022` $0\text{–}20\text{ mol/kg HF}$; `Hamer & Wu, 1970`) |
| **True Speciated Mole Fraction** ($x_k$) | $x_k = \dfrac{n_k}{\sum_{s=1}^{N_s} n_s} = \dfrac{m_k}{55.5093 + \sum_{s\neq w} m_s}$ | $[0, 1]$ across **entire $0\text{–}100\text{ wt\%}$** | Direct input to `eNRTL + PDH`, ionic conductivity $\kappa$, and full-range $0\text{–}100\text{ mol\%}$ cross-acid comparison |

Because molality $m_k \to \infty$ as water vanishes ($x_{\text{H}_2\text{O}} \to 0$), molality plots **cannot** reach $100\text{ wt\%}$ anhydrous acid. Converting validated molalities $m_k$ into true speciated mole fractions $x_k$ allows direct $0\text{–}100\text{ mol\%}$ comparison between $\text{H}_2\text{SO}_4$ and $\text{HF}$.

#### C. How the Three $\text{HF}$ Speciation Validation Plots Connect to `Elmaazouzi et al. (2022)`
1. **$25^\circ\text{C}$ Species Molalities vs. Total $\text{HF}$ Molality ($0\text{–}20\text{ mol/kg}$) + Free $m_{\text{F}^-}$ Inset**:
   * Validates $m_{\text{HF}}, m_{\text{H}^+}, m_{\text{HF}_2^-}, m_{\text{H}_2\text{F}_3^-}, m_{\text{F}^-}$ directly against the $T = 298.15\text{ K}$ block of **Elmaazouzi et al. (2022) Table 7**.
   * **Physical meaning of the non-monotonic $m_{\text{F}^-}$ inset peak** (reproducing **Elmaazouzi Fig. 2**): At very low $m_{\text{HF}}$, dissociation $\text{HF} \rightleftharpoons \text{H}^+ + \text{F}^-$ causes free fluoride $m_{\text{F}^-}$ to rise, reaching a sharp maximum of $\sim 2.4\times 10^{-3}\text{ mol/kg}$ near $m_{\text{HF}} \approx 0.8\text{–}1.0\text{ mol/kg}$. Above $1\text{ mol/kg}$, excess undissociated $\text{HF}$ **scavenges** free $\text{F}^-$ into bifluoride ($\text{HF} + \text{F}^- \rightleftharpoons \text{HF}_2^-$, $K_2 = 2.97$) and trifluoride ($\text{HF} + \text{HF}_2^- \rightleftharpoons \text{H}_2\text{F}_3^-$, $K_3 = 0.703$), driving $m_{\text{F}^-}$ downward even as total acid increases.
2. **Multi-Temperature $m_{\text{H}^+}$ Molality ($0\text{–}200^\circ\text{C}$ / $273.15\text{–}473.15\text{ K}$)**:
   * Validates the temperature-dependent van 't Hoff / heat-capacity parameters ($K_{b,r}, K_{c,r}$) against all five temperature blocks ($273.15, 298.15, 323.15, 373.15, 473.15\text{ K}$) of **Elmaazouzi Table 7**, demonstrating exothermic ionization ($m_{\text{H}^+}$ decreases monotonically as $T$ rises).
3. **Full-Range $0\text{–}100\text{ mol\%}$ True Mole Fractions ($x_k$) with the $38.26\text{ wt\%}$ Azeotrope Marker**:
   * Projects the validated molal speciation onto the bounded $[0, 1]$ mole-fraction domain across $0\text{–}100\text{ wt\% HF}$, showing how ionic polyfluorides ($\text{H}^+, \text{HF}_2^-, \text{H}_2\text{F}_3^-$) peak in the aqueous regime near the **$38.26\text{ wt\%}$ ($x_{\text{HF}}^{\text{app}} \approx 0.408$) maximum-boiling azeotrope** before smoothly de-ionizing to zero as solvent $\text{H}_2\text{O}$ is exhausted ($x_{\text{HF}} \to 1$).

---

### 4.2 From Excess Gibbs Energy (`G^E`) to `ln(gamma_i)`, Solver Convergence, & Why the Born Term Is Omitted (`born_scale = 0.0`)

#### A. How Excess Gibbs Energy ($G^E$) Enters `eNRTL`, `PDH`, and `Redlich–Kister`
Activity coefficients are **never** arbitrary empirical multipliers; every term in `activity_eNRTL_and_PDH.py` is the exact partial molar derivative of an additive total excess Gibbs energy functional (**Wang, Anderko & Young, 2002** Eqs. 1–3; **Que, Song & Chen, 2011** Eq. 16):
$$\frac{G^E(\mathbf{n}, T)}{R T} = \frac{G^{E,\text{eNRTL}}(\mathbf{n}, T)}{R T} + \frac{G^{E,\text{PDH}}(\mathbf{n}, T)}{R T} + \frac{G^{E,\text{mid/RK}}(\mathbf{n}, T)}{R T}$$
$$\ln \gamma_i = \left(\frac{\partial (G^E / R T)}{\partial n_i}\right)_{T, P, n_{j\neq i}} = \ln \gamma_i^{\text{eNRTL}} + \ln \gamma_i^{\text{PDH}} + \ln \gamma_i^{\text{mid/RK}}$$
* **Concrete Example — Pitzer–Debye–Hückel (`activity_PDH.py`)**:
  Starting from Pitzer's (1980) long-range electrostatic excess Gibbs energy for $n_t = \sum_k n_k$ total moles and mole-fraction ionic strength $I_x = \frac{1}{2 n_t}\sum_k n_k z_k^2$:
  $$\frac{G^{E,\text{PDH}}}{R T} = -n_t \left(\frac{4 A_\phi I_x}{\rho}\right) \ln\!\left(1 + \rho I_x^{1/2}\right)$$
  For a neutral solvent molecule $m$ ($z_m = 0$), adding solvent dilutes ionic strength: $\frac{\partial I_x}{\partial n_m} = -\frac{I_x}{n_t}$. Applying the product and chain rules yields a **strictly positive** solvent PDH log-activity coefficient:
  $$\ln \gamma_m^{\text{PDH}} = \frac{\partial (G^{E,\text{PDH}} / R T)}{\partial n_m} = +\frac{2 A_\phi I_x^{3/2}}{1 + \rho I_x^{1/2}} \ge 0$$
  For an ion $i$ ($z_i \neq 0$), $\frac{\partial I_x}{\partial n_i} = \frac{\frac{1}{2}z_i^2 - I_x}{n_t}$, which produces both the attractive $-z_i^2 I_x^{1/2}$ Debye screening term and the $+2 I_x^{3/2}$ mole-fraction dilution counter-term in `ln_gamma_PDH_ionic`.

#### B. Why Naive Implementation Diverges vs. Why the Present Solver Converges Robustly
Direct textbook transcription of coupled electrolyte equations frequently diverges for three mathematical reasons, all resolved in the current architecture:
1. **Exact Derivative Signs & Multivalent Charge Scaling**: A negative sign error on $\ln\gamma_m^{\text{PDH}}$ or dividing (instead of multiplying) local-composition ionic brackets by $|z_i|$ on divalent $\text{SO}_4^{2-}$ ($|z| = 2 \implies 4\times$ error) violates Euler homogeneity ($\sum_i n_i \ln\gamma_i \neq G^E/RT$) and creates artificial phase-splitting instabilities. Fixing both makes the Jacobian thermodynamically positive-definite.
2. **Log-Mole Variable Transformation ($w_k = \ln n_k$)**: Trace species such as $\text{SO}_3$ in dilute acid or $\text{H}_2\text{O}$ in $99.9\text{ wt\%}$ acid span $30+$ orders of magnitude ($10^{-30}$ to $1$). Solving in linear mole space ($n_k$) allows Newton steps to overshoot into $n_k < 0$, causing $\ln(n_k) = \text{NaN}$. Solving in $w_k = \ln n_k$ guarantees $n_k = e^{w_k} > 0$ everywhere and rescales the Jacobian to $O(1)$.
3. **Under-Relaxed Outer Activity Loop + Implicit Powell/LM Inner Root-Finding**: Rather than raw Picard substitution $\boldsymbol{\gamma}^{(m+1)} = \boldsymbol{\gamma}(\mathbf{x}^{(m)})$ (which oscillates at high ionic strength), `reaction.py` damps $\ln\boldsymbol{\gamma}$ updates in log-space while `vle_solver.py` solves $\mathbf{u} = \ln\mathbf{K}$ implicitly via `scipy.optimize.root(method='hybr' / 'lm')`.

#### C. Why the Born Charging Term Is Not Needed (`born_scale = 0.0`)
In mixed-solvent electrolyte theory (**Chen & Song, 2004**), a Born term $\Delta G^{\text{Born}} \propto \left(\frac{1}{\varepsilon_{\text{mix}}} - \frac{1}{\varepsilon_{\text{H}_2\text{O}}}\right)\sum_i \frac{n_i z_i^2}{r_{B,i}}$ is used **only** when transferring an ion's infinite-dilution reference state from pure water ($\varepsilon_{\text{H}_2\text{O}} \approx 78.4$) to a mixed solvent while holding short-range parameters fixed. In our three systems:
* **$\text{H}_2\text{SO}_4$**: **Que, Song & Chen (2011)** (Eq. 16) explicitly formulated the **symmetric** fused-salt eNRTL + PDH model **without** a Born term, because $\varepsilon_{\text{mix}}$ already enters $A_\phi$ and the symmetric pure-fused-salt reference state ($x_m \to 0$) does not reference infinite dilution in water. Adding an extra Born term double-counts dielectric charging and degrades $\gamma_{\pm,\text{st}}$.
* **$\text{HF}$ & $\text{H}_2\text{O}_2$**: **Elmaazouzi et al. (2022)** parameterized aqueous $\text{HF}$ with water as the single solvent (no Born term), and $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ has negligible ionic strength ($I_x \sim 10^{-9}$). Full-range $0\text{–}100\text{ wt\%}$ neutral molecular solvation is captured directly and consistently by the 4-term Redlich–Kister excess Gibbs energy.

---

### 4.3 Symmetric vs. Unsymmetric Reference States & Physical Origin of `rho = 14.9` and `I_x^0`

#### A. Symmetric vs. Unsymmetric Acid/Electrolyte Reference States
An activity coefficient $\gamma_i$ is meaningful only relative to the composition where $\gamma_i \equiv 1$:

```text
  UNSYMMETRIC CONVENTION (Aqueous Infinite Dilution — used for HF & H2O2 ions)
  ────────────────────────────────────────────────────────────────────────────
   x_H2O = 1 (Pure Water)                                  x_acid = 1 (Pure Acid)
     • Solvent:  gamma_H2O  --> 1  (Raoult's Law)
     • Ions/Sol: gamma_i^*  --> 1  (Henry's Law at I_x -> 0)   [Diverges if extrapolated raw to x_H2O -> 0!]

  SYMMETRIC CONVENTION (Pure Liquid / Pure Fused Salt — used for H2SO4-H2O-SO3)
  ────────────────────────────────────────────────────────────────────────────
   x_H2O = 1 (Pure Water)                                  x_solvents = 0 (Pure Fused Salt I_x = I_x^0)
     • Molecular Solvents (H2O, H2SO4, SO3, H2S2O7):  gamma_m --> 1  as  x_m --> 1
     • Electrolytes / Ions (H3O+, HSO4-, SO4--):      gamma_i --> 1  in pure fused-salt limit (x_m --> 0)
```

* **Why $\text{H}_2\text{SO}_4$ uses the Symmetric Convention (`Que, Song & Chen, 2011` Eqs. 16 & 21)**:
  Sulfuric acid is completely miscible from pure $\text{H}_2\text{O}$ ($0\text{ wt\%}$) through equimolar monohydrate ($\sim 84.5\text{ wt\%}$, almost pure molten $[\text{H}_3\text{O}^+][\text{HSO}_4^-]$ ionic liquid!) to pure $\text{H}_2\text{SO}_4$ ($100\text{ wt\%}$) and oleum ($\text{SO}_3$). Above $84.5\text{ wt\%}$, $\text{H}_2\text{O}$ is no longer the solvent. Normalizing PDH to the **pure fused-salt ionic strength** $I_x^0 = \frac{I_x}{\sum_{\text{ions}} x_k}$ (`calculate_fused_salt_I0x`, e.g., $I_x^0 = 0.5$ for a 1:1 $[\text{H}_3\text{O}^+][\text{HSO}_4^-]$ melt and $I_x^0 = 1.0$ for a 1:2 $[\text{H}_3\text{O}^+]_2[\text{SO}_4^{2-}]$ melt) keeps $\ln\gamma_i$ finite and smooth across the entire $0\text{–}100\text{ wt\%}$ range.
* **Why $\text{HF}$ and $\text{H}_2\text{O}_2$ use Unsymmetric Ions + Symmetric Molecular Raoult Bridges**:
  Ions vanish in both pure water ($x_{\text{acid}} \to 0$) and pure anhydrous $\text{HF}$ or $\text{H}_2\text{O}_2$ ($x_{\text{acid}} \to 1$), so aqueous ions naturally reference infinite dilution in water ($\gamma_i^* \to 1$ as $x_{\text{H}_2\text{O}} \to 1$), while both neutral volatile components ($\text{H}_2\text{O}$ and $\text{HF}$ or $\text{H}_2\text{O}_2$) obey symmetric Raoult normalization ($\gamma_1^{\text{app}} \to 1$ as $x_1^{\text{app}} \to 1$ and $\gamma_2^{\text{app}} \to 1$ as $x_2^{\text{app}} \to 1$) via the 4-term Redlich–Kister polynomial.

#### B. Physical Selection of the Closest-Approach Parameter $\rho = 14.9$
In `activity_PDH.py`, $\rho = 14.9$ (`F = 14.9`) is **not** an arbitrary tuning number — it is **Pitzer's (1980)** universal dimensionless hard-core closest-approach parameter adopted across the entire eNRTL literature (**Chen et al., 1982**; **Chen & Song, 2004**; **Que et al., 2011**; **Elmaazouzi et al., 2022**):
$$\rho = a_0 \left(\frac{2 e^2 N_A}{\varepsilon_0 \varepsilon_w k_B T \, v_w}\right)^{1/2} \approx 14.9 \quad \text{at } T = 298.15\text{ K for } a_0 \approx 4.0\text{–}4.4\text{ Å}$$
Physically, $a_0 \approx 4.2\text{ Å}$ is the center-to-center distance of closest approach between hydrated cations and anions, preventing the point-charge Debye–Hückel potential from diverging to $-\infty$ at high ionic strength. Fixing $\rho = 14.9$ universally is mandatory so that literature binary eNRTL $\tau_{ij}$ parameters remain transferable.

---

### 4.4 Gibbs–Duhem Equation, Legendre Operator, & Step-by-Step Reaction-Invariant Procedure (`H2SO4`, `HF`, `H2O2`)

#### A. The Gibbs–Duhem Equation & Binary Legendre Partial Molar Operator
Because $G^E(\mathbf{n}, T, P)$ is extensive (homogeneous of degree $1$ in moles $\mathbf{n}$), Euler's theorem gives $\frac{G^E}{R T} = \sum_i n_i \ln\gamma_i$. Taking the total differential at constant $(T, P)$ and subtracting $\sum_i \ln\gamma_i\,dn_i$ yields the **Gibbs–Duhem equation**:
$$\sum_{i=1}^{N_s} n_i \, d\ln\gamma_i = 0 \qquad \Longleftrightarrow \qquad \sum_{i=1}^{N_s} x_i \, d\ln\gamma_i = 0 \quad (\text{const. } T, P)$$
For any binary molar excess Gibbs function $g^E(x_1, T) \equiv \frac{G^E}{(n_1 + n_2) R T}$ with $x_1 = \frac{n_1}{n_1 + n_2}$ and $x_2 = 1 - x_1$, differentiating $(n_1 + n_2)g^E(x_1)$ with respect to $n_1$ and $n_2$ gives the **Legendre partial molar derivative operator** (**Scatchard et al., 1952**; **Bolsaitis & Elliott, 1990** Eqs. 1–2; **Manatt & Manatt, 2004** Eqs. 2a–2b):
$$\mu_1^E(x_1) = \frac{\partial [(n_1 + n_2)g^E]}{\partial n_1} = g^E(x_1) + (1 - x_1)\frac{\partial g^E}{\partial x_1}, \qquad \mu_2^E(x_1) = \frac{\partial [(n_1 + n_2)g^E]}{\partial n_2} = g^E(x_1) - x_1\frac{\partial g^E}{\partial x_1}$$
Checking Gibbs–Duhem directly:
$$x_1\frac{d\mu_1^E}{dx_1} + (1 - x_1)\frac{d\mu_2^E}{dx_1} = x_1(1 - x_1)\frac{\partial^2 g^E}{\partial x_1^2} - x_1(1 - x_1)\frac{\partial^2 g^E}{\partial x_1^2} \equiv 0$$
Thus, **any** smooth function $g^E(x_1)$ satisfying $g^E(0) = g^E(1) = 0$ differentiated via $(\mu_1^E, \mu_2^E)$ obeys Gibbs–Duhem identically!

#### B. Step-by-Step Procedure for Reaction-Invariant $\text{H}_2\text{SO}_4$ Solvation (`_eval_h2so4_invariant_basis`)
If one naively patched only $\ln\gamma_{\text{H}_2\text{O}}$ to improve concentrated water activity, two fatal errors would occur: (1) $\ln\gamma_{\text{H}_2\text{SO}_4}$ would violate Gibbs–Duhem, and (2) changing $\gamma_{\text{H}_2\text{O}}$ alone would distort all five chemical equilibria $K_1\dots K_5$. The **reaction-invariant projection** eliminates both problems simultaneously:

1. **Step 1 — Decompose All 8 True Species into Conserved Elemental Building Blocks ($\text{H}_2\text{SO}_4$ and $\text{H}_2\text{O}$)**:
   Every species $i \in [\text{H}_2\text{O}, \text{H}_2\text{SO}_4, \text{H}_3\text{O}^+, \text{HSO}_4^-, \text{SO}_4^{2-}, \text{H}_5\text{O}_2^+, \text{SO}_3, \text{H}_2\text{S}_2\text{O}_7]$ has a unique stoichiometric composition $\nu_{S,i}\,\text{H}_2\text{SO}_4 + \nu_{W,i}\,\text{H}_2\text{O}$ (up to internal proton transfer, which cancels in neutral combinations):
   $$\boldsymbol{\nu}_S = [0,\; 1,\; 0,\; 1,\; 1,\; 0,\; 1,\; 2], \qquad \boldsymbol{\nu}_W = [1,\; 0,\; 1,\; 0,\; 0,\; 2,\; -1,\; -1]$$
   *(Verify: $\text{SO}_3 = 1\,\text{H}_2\text{SO}_4 - 1\,\text{H}_2\text{O}$; $\text{H}_2\text{S}_2\text{O}_7 = 2\,\text{H}_2\text{SO}_4 - 1\,\text{H}_2\text{O}$; $\text{H}_5\text{O}_2^+ + \text{HSO}_4^- = 1\,\text{H}_2\text{SO}_4 + 2\,\text{H}_2\text{O}$.)*
2. **Step 2 — Form Conserved Total Component Moles ($N_S, N_W$) and Invariant Acid Fraction ($x_a$)**:
   $$N_S = \sum_{i=1}^{8} \nu_{S,i}\,n_i, \qquad N_W = \sum_{i=1}^{8} \nu_{W,i}\,n_i, \qquad x_a = \frac{N_S}{N_S + N_W}$$
   Because chemical reactions conserve atoms, $N_S$, $N_W$, and $x_a$ are **strictly invariant** under all 5 reactions $R_1\dots R_5$!
3. **Step 3 — Define Excess Gibbs Energy on $(N_S, N_W)$ and Apply the Legendre Operator**:
   $$\frac{G^{E,\text{mid}}}{R T} = (N_S + N_W)\,g_{\text{solv}}(x_a, T) \quad\Longrightarrow\quad \mu_S = g_{\text{solv}} + (1 - x_a)\frac{\partial g_{\text{solv}}}{\partial x_a}, \quad \mu_W = g_{\text{solv}} - x_a\frac{\partial g_{\text{solv}}}{\partial x_a}$$
   *(In `_eval_h2so4_invariant_basis`, $\frac{\partial g_{\text{solv}}}{\partial x_a}$ is computed to full 64-bit machine accuracy via complex-step differentiation $\text{Im}[g_{\text{solv}}(x_a + i h)]/h$ with $h = 10^{-20}$, avoiding finite-difference cancellation error.)*
4. **Step 4 — Project Back to All 8 Species via the Chain Rule**:
   Since $\frac{\partial N_S}{\partial n_i} = \nu_{S,i}$ and $\frac{\partial N_W}{\partial n_i} = \nu_{W,i}$:
   $$\ln\gamma_i^{\text{mid}} = \frac{\partial (G^{E,\text{mid}} / R T)}{\partial n_i} = \frac{\partial (G^{E,\text{mid}} / R T)}{\partial N_S}\frac{\partial N_S}{\partial n_i} + \frac{\partial (G^{E,\text{mid}} / R T)}{\partial N_W}\frac{\partial N_W}{\partial n_i} = \nu_{S,i}\,\mu_S(x_a, T) + \nu_{W,i}\,\mu_W(x_a, T)$$
5. **Step 5 — Exact Proof of Both Laws**:
   * **8-Species Gibbs–Duhem Exactness**: $\sum_{i=1}^8 n_i\,d\ln\gamma_i^{\text{mid}} = \left(\sum_i \nu_{S,i} n_i\right)d\mu_S + \left(\sum_i \nu_{W,i} n_i\right)d\mu_W = N_S\,d\mu_S + N_W\,d\mu_W \equiv 0$.
   * **Exact Reaction Invariance**: For every reaction $r \in \{R_1\dots R_5\}$ with stoichiometry $\nu_{i,r}$, elemental conservation requires $\sum_i \nu_{i,r}\nu_{S,i} = 0$ and $\sum_i \nu_{i,r}\nu_{W,i} = 0$. Therefore:
     $$\sum_{i=1}^{8} \nu_{i,r}\ln\gamma_i^{\text{mid}} = \mu_S\underbrace{\sum_i \nu_{i,r}\nu_{S,i}}_{=\,0} + \mu_W\underbrace{\sum_i \nu_{i,r}\nu_{W,i}}_{=\,0} \equiv 0$$
     Hence $G^{E,\text{mid}}$ **never alters** the `Que et al. (2011)` speciation profiles (`reaction.py` can even run with `mid_range_A=0` identically!), while simultaneously adjusting $\ln\gamma_{\text{H}_2\text{O}}$ ($\mu_W$), $\ln\gamma_{\text{H}_2\text{SO}_4}$ ($\mu_S$), and $\ln\gamma_{\text{SO}_3}$ ($\mu_S - \mu_W$) in exact thermodynamic lockstep.

#### C. Unified Synthesis Across All 3 Acids ($\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$)

```text
┌───────────────────────────┬───────────────────────────────┬───────────────────────────────┬───────────────────────────────┐
│ Thermodynamic Layer       │ H2SO4–H2O–SO3 (Strong Acid)   │ HF–H2O (Weak Associating)     │ H2O2–H2O (Molecular H-Bond)   │
├───────────────────────────┼───────────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ 1. Short-Range (eNRTL)    │ Symmetric 8-species local     │ Unsymmetric 6-species aqueous │ Trace ionic local composition │
│    ln gamma_i^eNRTL       │ composition (Que et al. 2011) │ eNRTL (Elmaazouzi et al. 2022)│ (vanishes for neutral VLE)    │
├───────────────────────────┼───────────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ 2. Long-Range (PDH)       │ Symmetric fused-salt I_x^0    │ Unsymmetric aqueous PDH       │ I_x ~ 10^-9  ==>  PDH = 0     │
│    ln gamma_i^PDH         │ (rho = 14.9, eps_mix)         │ (rho = 14.9, molal conversion)│ for neutral H2O & H2O2        │
├───────────────────────────┼───────────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ 3. Solvation / RK Bridge  │ Reaction-invariant basis      │ 4-term Redlich-Kister +       │ Pure 4-term Redlich-Kister    │
│    ln gamma_i^mid         │ nu_S*mu_S + nu_W*mu_W         │ free/apparent bridge          │ (Scatchard 1952 / Manatt 2004)│
│                           │                               │ ln(x_i^app / x_i^free)        │                               │
├───────────────────────────┼───────────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ Gibbs–Duhem Mechanism     │ Exact Legendre operator on    │ Exact Legendre operator on    │ Exact Legendre operator on    │
│                           │ conserved (N_S, N_W)          │ 4-term RK + x_free*gamma_tot  │ 4-term RK polynomial          │
│                           │ (< 10^-14 residual)           │ == x_app*gamma_app^RK         │ (< 10^-14 residual)           │
└───────────────────────────┴───────────────────────────────┴───────────────────────────────┴───────────────────────────────┘
```

---

### 4.5 Concentrated 98–100 wt% `H2SO4`: Autoprotolysis / Self-Dehydration & Out-of-Sample VLE Prediction

#### A. How Anhydrous Self-Dehydration & Autoprotolysis Govern the $98\text{–}100\text{ wt\%}$ Region
If sulfuric acid were modeled with only aqueous dissociations ($R_1, R_2, R_3$), then at $100\text{ wt\% }\text{H}_2\text{SO}_4$ ($n_{\text{H}_2\text{O}}^{\text{init}} = 0$) the mole fraction of free water would collapse identically to zero ($x_{\text{H}_2\text{O,free}} = 0$), forcing $P_{\text{H}_2\text{O}} \equiv 0$ and failing to form the $98.3\text{ wt\%}$ maximum-boiling azeotrope.
In reality, pure anhydrous $\text{H}_2\text{SO}_4$ undergoes **self-dehydration and disulfuric autoprotolysis** (`reaction.py` reactions $R_4$, $R_5$, plus $R_1$):
$$\begin{aligned}
2\,\text{H}_2\text{SO}_4 &\rightleftharpoons \text{H}_2\text{O} + \text{H}_2\text{S}_2\text{O}_7 \qquad &\big(\text{combination of } R_4^{-1}: \text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_2\text{O} + \text{SO}_3 \;\text{ and }\; R_5: \text{SO}_3 + \text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_2\text{S}_2\text{O}_7\big) \\
\text{H}_2\text{O} + \text{H}_2\text{SO}_4 &\rightleftharpoons \text{H}_3\text{O}^+ + \text{HSO}_4^- \qquad &\big(\text{net ionic self-dissociation: } 3\,\text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_3\text{O}^+ + \text{HSO}_4^- + \text{H}_2\text{S}_2\text{O}_7\big)
\end{aligned}$$
* **Where this acts on the plots**: Across **$95\text{–}100\text{ wt\% }\text{H}_2\text{SO}_4$**, $R_4$ and $R_5$ generate finite equilibrium populations of free $\text{H}_2\text{O}$, free $\text{SO}_3$, and $\text{H}_2\text{S}_2\text{O}_7$ even at $100\text{ wt\%}$ stoichiometric acid (`ablation_2_h2so4_autoprotolysis.png`). This sustains a small, non-zero water activity $a_{\text{H}_2\text{O}} > 0$ and rising $\text{SO}_3$ fugacity $f_{\text{SO}_3}^L$ as $w \to 100\text{ wt\%}$, creating the total-pressure minimum / boiling-point maximum at $\sim 98.3\text{–}98.8\text{ wt\%}$.

#### B. Why Fitting Water Activity Automatically Predicts Independent VLE Datasets
In a binary mixture (or reaction-invariant 2-component electrolyte), $\ln\gamma_{\text{H}_2\text{O}}(x_a, T)$ and $\ln\gamma_{\text{H}_2\text{SO}_4}(x_a, T)$ are **not independent functions** — the Gibbs–Duhem relation locks the slope of $\ln\gamma_{\text{H}_2\text{SO}_4}$ directly to the slope of $\ln\gamma_{\text{H}_2\text{O}}$:
$$d\ln\gamma_{\text{H}_2\text{SO}_4} = -\frac{1 - x_a}{x_a}\,d\ln\gamma_{\text{H}_2\text{O}}$$
Because `h2so4_invariant_rk_coeffs` parameterizes the parent scalar potential $g_{\text{solv}}(x_a, T)$ (including its $1/T$ and $\ln T$ Gibbs–Helmholtz temperature derivatives), calibrating $g_{\text{solv}}$ on water activity / mean ionic activity automatically determines $\mu_S(x_a, T)$ via the Legendre derivative. When combined with pure-component $P_{\text{H}_2\text{SO}_4}^{\text{sat}}(T)$, $P_{\text{SO}_3}^{\text{sat}}(T)$, and gas-phase $K_p(T)$ (`Gmitro & Vermeulen, 1964`), it predicts **independent** $1\text{ atm}$ $T\text{–}x\text{–}y$ boiling/dew curves (**Abel, 1946**) and high-temperature $\text{H}_2\text{SO}_4/\text{H}_2\text{O}$ partial-pressure isotherms ($373\text{–}523\text{ K}$) with **zero refitting**.

---

### 4.6 Gas-Phase Fugacity (`phi_i^V`): `Redlich–Kwong` (Gas EOS) vs. `Redlich–Kister` (Liquid `G^E`) Across All 3 Acids

A frequent point of confusion in the literature is that Otto Redlich co-authored **two completely different equations** in consecutive years (1948 and 1949) that both abbreviate to **"RK"**:

| Equation Name | Phase Where Applied | Mathematical Form | Where Used in `acid_vle` |
| :--- | :--- | :--- | :--- |
| **Redlich–Kwong (1949)** Cubic Equation of State | **GAS PHASE ONLY** | $P = \dfrac{R T}{V - b} - \dfrac{a}{T^{1/2} V(V + b)}$ | `gas_phase.py` for **$\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ vapor** ($\hat{\phi}_i^{\text{RK}}, \phi_i^{\text{sat,RK}}$ per **Que et al., 2011** Eq. 1). **Never used in any liquid phase.** |
| **Redlich–Kister (1948)** Excess Gibbs Polynomial | **LIQUID PHASE ONLY** | $G^E = x_1 x_2 \sum_{k=0}^{3} B_k(T)(x_1 - x_2)^k$ | `activity_eNRTL_and_PDH.py` for **$\text{HF–H}_2\text{O}$ and $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ liquid** activity coefficients $\ln\gamma_i$. **Never used in the gas phase.** |

#### How Vapor-Phase Non-Ideality ($\hat{\phi}_i^V$) Is Modeled for Each Acid:
1. **$\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$ Vapor (`gas_phase.py`)**: Uses the **Redlich–Kwong cubic EOS** coupled with chemical dissociation $\text{H}_2\text{SO}_4(\text{g}) \rightleftharpoons \text{H}_2\text{O}(\text{g}) + \text{SO}_3(\text{g})$ ($K_p(T)$ from **Gmitro & Vermeulen, 1964**) because concentrated acid boils at $200\text{–}338^\circ\text{C}$ where physical $P\text{–}V\text{–}T$ non-ideality and $\text{SO}_3$ dissociation are both substantial.
2. **$\text{HF–H}_2\text{O}$ Vapor (`properties.py :: calculate_hf_vapor_association`)**: A standard cubic EOS like Redlich–Kwong **cannot** capture $\text{HF}$ gas non-ideality, because even at $25^\circ\text{C}$ and $0.1\text{–}1\text{ atm}$, $\text{HF}$ vapor forms strong hydrogen-bonded cyclic **hexamers $(\text{HF})_6$**, dimers $(\text{HF})_2$, and octamers $(\text{HF})_8$, depressing the compressibility factor $Z$ to $\sim 0.25\text{–}0.50$. Following **Schotte (1980)**, **Lee & Kim (2001)**, and **Wierzchowski & Kofke (2004)**, vapor fugacities are computed analytically from chemical association equilibrium:
   $$\hat{\phi}_{\text{HF}}^V = \frac{z_1}{y_{\text{HF}}\,Z^{\text{ch}}}, \qquad \hat{\phi}_{\text{H}_2\text{O}}^V = \frac{1}{Z^{\text{ch}}}, \qquad \frac{1}{Z^{\text{ch}}} = z_{\text{H}_2\text{O}} + z_1 + 2 z_2 + 6 z_6 + 8 z_8$$
3. **$\text{H}_2\text{O}_2\text{–H}_2\text{O}$ Vapor (`vle_solver.py`)**: Neither $\text{H}_2\text{O}_2$ nor $\text{H}_2\text{O}$ self-associates into oligomers or thermally cracks in the gas phase below $150^\circ\text{C}$ at $\le 1\text{ atm}$ (second virial imperfection $< 0.1\%$). Following **Scatchard et al. (1952)** and **Manatt & Manatt (2004)**, $\hat{\phi}_{\text{H}_2\text{O}_2}^V = \hat{\phi}_{\text{H}_2\text{O}}^V = 1.0$.

---

### 4.7 Parameter Units, Temperature Conversions (`B0 = -1015.4 + 0.9637 T cal/mol`), & Regression Origins (`H2O2` & `HF`)

#### A. Why $\text{H}_2\text{O}_2$ Has $B_0(T) = -1015.4 + 0.9637\,T$ When `Manatt Table 2` Shows $-642$ to $-732$
1. **Exact Physical Units (`cal/mol`)**:
   In **Scatchard, Kavanagh & Ticknor (1952)** (Eqs. 4 & 9) and **Manatt & Manatt (2004)** (Eq. 1a & Table 2, footnote `[b]`), all Redlich–Kister coefficients $B_k$ have units of **thermochemical calories per mole ($\text{cal/mol}$)**, where $1\text{ cal} \equiv 4.184\text{ J}$. To obtain dimensionless log-activity coefficients $\ln\gamma_i$, `activity_eNRTL_and_PDH.py` divides $B_k(T)$ by $R_{\text{cal}} T$:
   $$R_{\text{cal}} = \frac{8.314462618\text{ J/(mol}\cdot\text{K)}}{4.184\text{ J/cal}} = 1.98720426\text{ cal/(mol}\cdot\text{K)}, \qquad A_k(T)\;[\text{–}] = \frac{B_k(T)\;[\text{cal/mol}]}{R_{\text{cal}}\,T\;[\text{cal/mol}]}$$
2. **Origin of $-1015.4\text{ cal/mol}$ (Celsius $t\;[{}^\circ\text{C}]$ vs. Absolute Kelvin $T\;[\text{K}]$ Intercept)**:
   $-1015.4$ is **not** a $\text{J} \leftrightarrow \text{cal}$ unit change — it is also in $\text{cal/mol}$! Specifically, in $B_0(T) = H_0 - T S_0$, $-1015.4\text{ cal/mol}$ is the **$0\text{ K}$ excess enthalpy intercept** $H_0$ when temperature $T$ is substituted in **Kelvin**, whereas **Scatchard Eq. (9)** wrote $B_0(t) = -752 + 0.97\,t\text{ [cal/mol]}$ with $t$ in **degrees Celsius ($^\circ\text{C}$)**:
   $$\begin{aligned}
   \text{Scatchard (1952) in } ^\circ\text{C} \to \text{K}: &\quad B_0(T) = -752 + 0.97\,(T - 273.15) = -1017.0 + 0.97\,T\;\;[\text{cal/mol}] \\
   \text{Combined Scatchard/Manatt 4-term fit}: &\quad B_0(T) = -1015.4 + 0.9637\,T\;\;[\text{cal/mol}] \equiv -752.2 + 0.9637\,t\;[{}^\circ\text{C}]
   \end{aligned}$$
   Evaluating $B_0(T) = -1015.4 + 0.9637\,T$ at the experimental isotherm temperatures in **Manatt & Manatt (2004) Table 2** immediately recovers the table values:
   * At $25^\circ\text{C}$ ($298.15\text{ K}$): $B_0 = -1015.4 + 0.9637(298.15) = \mathbf{-728.1\text{ cal/mol}}$
   * At $60^\circ\text{C}$ ($333.15\text{ K}$): $B_0 = -1015.4 + 0.9637(333.15) = \mathbf{-694.3\text{ cal/mol}}$ *(Manatt Table 2: $-693.8$ / $-732.1\text{ cal/mol}$)*
   * At $75^\circ\text{C}$ ($348.15\text{ K}$): $B_0 = -1015.4 + 0.9637(348.15) = \mathbf{-679.9\text{ cal/mol}}$ *(Manatt Table 2: $-683.5$ / $-668.0\text{ cal/mol}$)*
   * At $90^\circ\text{C}$ ($363.15\text{ K}$): $B_0 = -1015.4 + 0.9637(363.15) = \mathbf{-665.4\text{ cal/mol}}$ *(Manatt Table 2: $-661.4$ / $-641.7\text{ cal/mol}$)*

#### B. Units, Nonlinear Regression Origin, & Blind Validation of $\text{HF}$ `hf_rk_params`
1. **Dimensionless Formulation & Units**:
   Unlike $\text{H}_2\text{O}_2$, `hf_rk_params` in `activity_parameters.py` defines $\frac{G^{E,\text{RK}}}{R T}$ directly in dimensionless form centered at $T_0 = 298.15\text{ K}$:
   $$\frac{G^{E,\text{RK}}}{R T}\;[\text{–}] = x_{\text{HF}}^{\text{app}} x_{\text{H}_2\text{O}}^{\text{app}} \sum_{k=0}^{3} A_k(T)\,(x_{\text{HF}}^{\text{app}} - x_{\text{H}_2\text{O}}^{\text{app}})^k, \qquad A_k(T)\;[\text{–}] = a_k\;[\text{–}] + b_k\;[\text{K}]\!\left(\frac{1}{T\;[\text{K}]} - \frac{1}{298.15\;\text{K}}\right)$$
   * **$a_k$ $[\text{–}]$**: Dimensionless Redlich–Kister coefficient at $298.15\text{ K}$ (equivalent to $B_k(298.15\text{ K}) / (R \cdot 298.15\text{ K})$).
   * **$b_k$ $[\text{K}]$**: Enthalpic temperature-slope parameter $b_k = \frac{\Delta H_k}{R}$ in **Kelvin** (multiplying $[\text{K}] \times [\text{K}^{-1}]$ gives dimensionless $A_k$).
2. **How `hf_rk_params` Were Obtained & Validated**:
   * **Calibration datasets**: Regressed via weighted nonlinear least squares (`scipy.optimize.least_squares`) simultaneously against **(1) Munter, Aepli & Kossatz (1947)** Table II $1\text{ atm}$ isobaric $T\text{–}x\text{–}y$ data ($0\text{–}100\text{ wt\% HF}$, $38.26\text{ wt\%}$ azeotrope) and **(2) Brosheer, Lenfesty & Elmore (1947)** Table I isothermal partial pressures $P_{\text{HF}}, P_{\text{H}_2\text{O}}$ ($2\text{–}30\text{ wt\% HF}, 25\text{–}75^\circ\text{C}$), **with the Lee & Kim (2001) $(\text{HF})_{1,2,6,8}$ vapor fugacity coefficients $\hat{\phi}_i^{\text{ch}} / \phi_i^{\text{sat,ch}}$ active inside the residual**.
   * **Independent (unfitted) cross-checks**: Historical handbook / **Vieweg (1963)** / **Miki et al. (1990)** $T\text{–}x\text{–}y$ points and **Wierzchowski & Kofke (2004)** molecular-simulation activity coefficients were **not** included in the regression objective; the close agreement against those independent points is a genuine out-of-sample validation of the coupled vapor-association + liquid Redlich–Kister physics.

---

### 4.8 Why Unbridged Aqueous `eNRTL` Fails Above 38 wt% `HF`, Why `H2O2` Links `H^E` to Isothermal VLE, & Literature Sign/Axis Conventions

#### A. Why Pure Aqueous `eNRTL` Fails Past $28.6\text{–}38\text{ wt\% HF}$ & Role of Oligomers/Ions
In **Elmaazouzi et al. (2022)**, aqueous $\text{HF}$ was parameterized only up to $m_{\text{HF}} = 20\text{ mol/kg H}_2\text{O}$ ($\approx 28.6\text{ wt\% HF}$). Extrapolating that unbridged aqueous model toward $40\text{–}100\text{ wt\% HF}$ fails for three physical reasons (`ablation_3_hf_rk_bridge.png`):
1. **Unsymmetric Reference-State Mismatch**: In `Elmaazouzi`, molecular $\gamma_{\text{HF}}^{(m)} \to 1$ at infinite dilution in water ($x_{\text{HF}} \to 0$) rather than at pure liquid $\text{HF}$ ($x_{\text{HF}} \to 1$). Multiplying $\gamma_{\text{HF}}^*$ directly by pure $P_{\text{HF}}^{\text{sat}}$ mis-scales the anhydrous limit by an order of magnitude.
2. **Polyfluoride Scavenging & De-Ionization**: Below $38\text{ wt\%}$, $\text{HF}_2^-$ and $\text{H}_2\text{F}_3^-$ formation strongly stabilizes dissolved fluoride in water, pulling $\ln\gamma_{\text{HF}}^{\text{app}}$ sharply negative ($A_0 = -8.92$). Above $40\text{–}50\text{ wt\%}$, free $\text{H}_2\text{O}$ runs out, ionic polyfluorides collapse back into neutral hydrogen-bonded $(\text{HF})_n$ chains, and the liquid must smoothly return to $\gamma_{\text{HF}}^{\text{app}} \to 1$ at $x_{\text{HF}} = 1$.
3. **Vapor Hexamer Association**: Without $(\text{HF})_6$ gas-phase association ($\hat{\phi}_{\text{HF}}^V \ll 1$), liquid activity coefficients would have to absorb a huge fictitious distortion. Coupling $(\text{HF})_{1,2,6,8}$ vapor fugacities with the 4-term Redlich–Kister bridge captures the entire $0\text{–}100\text{ wt\%}$ curve smoothly.

#### B. Why $\text{H}_2\text{O}_2$ Links Excess Enthalpy ($H^E$) to Activity Coefficients — Yet Isothermal VLE Needs No Heat-Transfer PDE
* **Thermodynamic Link (Gibbs–Helmholtz Identity)**:
  In $\text{H}_2\text{O}_2\text{–H}_2\text{O}$, each $\text{H}_2\text{O}_2$ molecule forms stronger cross-hydrogen bonds with $\text{H}_2\text{O}$ than pure components form with themselves, releasing exothermic heat of mixing $H^E < 0$ ($\approx -245\text{ cal/mol}$ at $x = 0.5$) and depressing vapor pressure below Raoult's straight line ($\gamma_i < 1$, $G^E < 0$). By the exact **Gibbs–Helmholtz equation**:
  $$\left(\frac{\partial (G^E / T)}{\partial (1 / T)}\right)_{P, x} = H^E(x, T) \qquad\Longleftrightarrow\qquad \left(\frac{\partial \ln\gamma_i}{\partial T}\right)_{P, x} = -\frac{\bar{H}_i^E}{R T^2}$$
  the temperature slope of $B_k(T) = H_k - T S_k$ **is** the enthalpy of hydrogen bonding!
* **Why an Isothermal Model Works Perfectly Without Solving Heat Transfer**:
  You **do not** need a non-isothermal energy-balance PDE (`heat_transfer.py`) to use $B_k(T)$ in an isothermal simulation! In an isothermal VLE or wafer-evaporation calculation at any chosen chuck temperature $T_{\text{system}}$ (e.g., $25^\circ\text{C}$, $60^\circ\text{C}$, or $80^\circ\text{C}$), $H_k$ simply tells $\gamma_i(x, T_{\text{system}})$ its exact thermodynamic value at that fixed temperature. Moreover, while $B_k(T)$ was regressed to vapor-pressure isotherms (**Scatchard 1952 / Manatt 2004**) — whereas an ideal Raoult straight line ($G^E = 0 \implies \gamma_i = 1$) completely misses the H-bonding depression — differentiating $G^E/T$ with respect to $1/T$ **independently predicts** the calorimetric heat-of-mixing curve $H^E(x)$ measured in a calorimeter by **Giguère et al. (1955, 1958)** without fitting to calorimetric data!

#### C. Reading Literature Sign & Axis Conventions in $\text{H}_2\text{O}_2$ Validation Benchmarks
When comparing `h2o2_activity_excess_functions_giguere.png` and `h2o2_vle_scatchard_manatt_validation.png` against original 1950s papers, note three historical plotting conventions:
1. **Scatchard et al. (1952) Table I ($x_{\text{H}_2\text{O}}$ vs. $x_{\text{H}_2\text{O}_2}$)**: Scatchard tabulates `mole fract. water` $x_{\text{H}_2\text{O}} = 1 - x_{\text{H}_2\text{O}_2}$ (so $x_{\text{H}_2\text{O}_2}$ runs right-to-left relative to modern solute-mole-fraction plots), including single-composition check points at $44.5^\circ\text{C}$ ($x_{\text{H}_2\text{O}_2} = 0.514, P = 27.5\text{ mmHg}$) and $105^\circ\text{C}$ ($x_{\text{H}_2\text{O}_2} = 0.4985, P = 411\text{ mmHg}$).
2. **Giguère, Knop & Falk (1958) Fig. 8 ($-H^E$ vs. $+H^E$)**: Giguère plots exothermic heat evolved **$-H^E > 0$ upward** (`0` to `+250 cal/mol`, peaking at `+245 cal/mol`). Modern IUPAC thermodynamics plots **$+H^E < 0$ downward** (`0` to `-250 cal/mol`, trough at `-245 cal/mol`) — an exact vertical mirror (`-1 ×`).
3. **Giguère, Knop & Falk (1958) Figs. 1–2 (% Contraction $\varphi$ vs. $V^E$)**: Giguère plots percent volume contraction $\varphi > 0$ upward (`1.65%` at $0^\circ\text{C}$, `1.07%` at $25^\circ\text{C}$, `0.85%` at $50^\circ\text{C}$). Converting via $V^E = -\frac{\varphi}{100}(x_w V_w^\circ + x_p V_p^\circ)$ ($V_{\text{id}} \approx 19.8\text{ cm}^3/\text{mol}$) directly yields negative excess molar volume $V^E < 0$ (`-0.33`, `-0.21`, `-0.17 cm³/mol`), confirming denser $\text{H}_2\text{O}_2\cdots\text{H}_2\text{O}$ H-bond packing.

---

### 4.9 Gibbs–Duhem / Redlich–Kister Equal-Area Consistency Test: Positive & Negative Lobes

Integrating $d\!\left(\frac{G^E}{R T}\right) = d\big(x_1\ln\gamma_1 + (1 - x_1)\ln\gamma_2\big) = \ln\!\left(\frac{\gamma_1}{\gamma_2}\right)dx_1 + \underbrace{\big(x_1\,d\ln\gamma_1 + x_2\,d\ln\gamma_2\big)}_{=\,0\text{ (Gibbs–Duhem at const. }T,P\text{)}}$ from pure component $2$ ($x_1 = 0$, where $G^E = 0$) to pure component $1$ ($x_1 = 1$, where $G^E = 0$) yields the **Redlich–Kister (1948) Equal-Area Test** (**Wierzchowski & Kofke, 2004** Eqs. 7–9):
$$\int_{0}^{1} \ln\!\left(\frac{\gamma_1^{\text{app}}(x_1)}{\gamma_2^{\text{app}}(x_1)}\right) dx_1 = \left[\frac{G^E}{R T}\right]_{x_1 = 0}^{x_1 = 1} = 0 - 0 = 0$$

```text
   ln(gamma_1 / gamma_2)
        ▲
   +    │     ╭───────╮
        │    ╱  Area   ╲        Crossover x_1^* where gamma_1 = gamma_2 (extremum of G^E/RT)
        │   ╱   A_+ > 0 ╲       ────────────────────────────────────────────────────────────
   0 ───┼──╱─────────────╲─────────────────► x_1
        │                 ╲   Area   ╱
   -    │                  ╲  A_- < 0╱     Exact Consistency:  |A_+| == |A_-|  (A_+ + A_- = 0)
        │                   ╰───────╯
```

* **Physical Meaning of the Positive ($A_+ > 0$) and Negative ($A_- < 0$) Areas**:
  * For negative-deviation H-bonding/ionizing mixtures ($G^E < 0$, $\gamma_i < 1$): at low acid mole fraction ($x_1 < x_1^*$), trace acid is heavily solvated by excess water ($\gamma_1 \ll \gamma_2 \approx 1$), so $\ln(\gamma_1/\gamma_2) < 0$ (**negative lobe $A_-$**). At high acid mole fraction ($x_1 > x_1^*$), trace water is heavily solvated by excess acid ($\gamma_2 \ll \gamma_1 \approx 1$), so $\ln(\gamma_1/\gamma_2) > 0$ (**positive lobe $A_+$**).
  * The curve crosses zero ($\gamma_1 = \gamma_2$) at the stationary minimum of $G^E/RT$.
  * Defining the normalized consistency residual $R = \frac{|A_+ + A_-|}{|A_+| + |A_-|}$, thermodynamic consistency requires $A_+ + A_- = 0$ ($R = 0$; experimental data typically pass if $R < 0.02$). Because all three models in `acid_vle` derive $\ln\gamma_i$ analytically from a single continuous $G^E$ potential, all three achieve $R < 10^{-4}$ (down to $< 10^{-12}$ on fine quadrature grids), proving there are zero non-physical chemical-potential discontinuities across regimes.

---

### 4.10 True vs. Apparent `pH` & Limiting Behavior at Pure Water and Pure Acid (`HF` & `H2O2`)

#### A. Why True $\text{pH}$ and Apparent $\text{pH}$ Differ
1. **Concentration vs. Activity & Medium/Junction Effects**:
   * **Thermodynamic / True $\text{pH}$**: Measures actual solvated proton activity $\text{pH}_a = -\log_{10}(a_{\text{H}^+})$ (in `HF`: $-\log_{10}(m_{\text{H}^+}\gamma_{\text{H}^+}^{(m)})$) or true molar proton concentration $\text{pH}_c = -\log_{10}([\text{H}_3\text{O}^+] + [\text{H}_3\text{O}_2^+])$ (in `H2O2`, where $\text{mol/L}$ scales with mixture density $\rho_L(w, T)$).
   * **Apparent (Glass-Electrode / Stoichiometric) $\text{pH}$**: A standard aqueous-calibrated $\text{pH}$ glass electrode immersed in concentrated non-aqueous solvent ($50\text{–}100\text{ wt\% }\text{H}_2\text{O}_2$ or concentrated $\text{HF}$) experiences a **liquid-junction potential** ($\Delta E_j$) at the $\text{KCl}$ salt bridge plus a **medium-transfer free energy** ($\Delta G_{\text{tr}}^\circ(\text{H}^+)$) because $\text{H}_2\text{O}_2$ solvates protons more weakly than $\text{H}_2\text{O}$ (**Mitchell & Wynne-Jones, 1956**; **Kolczynski et al., 1957**; **Kosinski, Wang, Springer & Anderko, 2007** Figs. 2–3). In $\text{H}_2\text{O}_2$, true $-\log_{10}[\text{H}^+]$ drops mildly from $7.0$ (pure water) to $\sim 4.5\text{–}5.0$ at intermediate $w$ and rises back toward $\sim 8.26$ in pure $\text{H}_2\text{O}_2$ ($K_p = 3\times 10^{-17}\text{ M}^2$), whereas apparent glass-electrode $\text{pH}_{\text{app}}$ drops all the way toward $\sim 0\text{–}1$ in concentrated $\text{H}_2\text{O}_2$ due to the $+5.25\,x_p^{0.92}$ medium shift! Similarly, in $\text{HF}$, activity-based $\text{pH} = -\log_{10}(m_{\text{H}^+}\gamma_{\text{H}^+}^{(m)})$ differs from molar $-\log_{10}(c_{\text{H}^+})$ because both $\gamma_{\text{H}^+}^{(m)}(I)$ and the solution volume/water-mass ratio $(1 + m_{\text{tot}} M_{\text{HF}}) / \rho_L$ vary strongly with concentration.

#### B. Behavior at the Two Pure-Component Limits ($0\text{ wt\%}$ and $100\text{ wt\%}$)
* **At Pure Water ($w_{\text{acid}} \to 0\text{ wt\%}$)**: Acid-contributed protons vanish, leaving pure water autoionization ($2\,\text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{OH}^-$, $K_w = 1.0\times 10^{-14}$ at $25^\circ\text{C}$), so $\text{pH} \to 7.0$ (exact neutrality).
* **At Pure Anhydrous $\text{HF}$ ($w_{\text{HF}} \to 100\text{ wt\%}$)**: Ionization of $\text{HF}$ in aqueous solution requires water molecules to hydrate $\text{H}_3\text{O}^+$ and $\text{F}^-/\text{HF}_2^-$. As $x_{\text{H}_2\text{O}} \to 0$, water-limited de-ionization ($K_{1,\text{eff}} \propto x_{w,\text{app}}^3 \to 10^{-12}\,K_1$) collapses free ionic $[H^+]$ and $[F^-]$ toward zero ($x_{\text{F}^-} \sim 10^{-8}$ in pure anhydrous $\text{HF}$, **Miki et al., 1990**), returning the pure liquid to neutral H-bonded $(\text{HF})_n$ molecules.

---

### 4.11 Rotating-Wafer Evaporation Modes: Captive Puddle vs. Continuous Flow, Isothermal Validity, & Bidirectional Azeotrope Convergence

#### A. Captive-Puddle Mode (Current Active Model) vs. Continuous-Dispense Mode
`linking_scale.py` models the **post-dispense captive-puddle batch regime**:
1. **Captive-Puddle (No-Spill) Rotating Wafer (Implemented Baseline)**:
   A fixed liquid puddle of initial thickness $h_0$ (e.g., $0.25\text{–}0.50\text{ mm}$, $V_0 = \frac{\pi}{4}d^2 h_0$) sits on the wafer, pinned by wetting/edge tension without radial spill-off, while rotating with the wafer at $\text{RPM}$ to establish the uniform Levich/Sparrow–Gregg gas boundary layer ($\delta_G \propto \omega^{-1/2}$). Film thickness $\delta_L(t) = \frac{m_L(t)}{\rho_L A_{\text{wafer}}}$ decreases solely due to evaporation of $\text{H}_2\text{O}$ and volatile acid.
   * *Typical isothermal reconcentration / evaporation timescales ($d = 300\text{ mm}$, $h_0 = 0.25\text{–}0.5\text{ mm}$, $500\text{ RPM}$)*:
     * **$\text{H}_2\text{SO}_4$ ($80 \to 96\text{ wt\%}$)**: $\sim 15\text{–}90\text{ s}$ at $80\text{–}150^\circ\text{C}$ (slowing sharply near $96\text{ wt\%}$ as $a_{\text{H}_2\text{O}}$ drops by $10^3\times$).
     * **$\text{HF}$ ($10 \to 38\text{ wt\%}$ or $49 \to 38\text{ wt\%}$ at $25\text{–}50^\circ\text{C}$)**: $\sim 10\text{–}60\text{ s}$ depending on $\text{RPM}$, $h_0$, and ambient humidity.
     * **$\text{H}_2\text{O}_2$ ($30 \to 75\text{ wt\%}$ at $40\text{–}70^\circ\text{C}$)**: $\sim 15\text{–}80\text{ s}$ monotonic zeotropic concentration.
2. **Continuous-Flow Axisymmetric `1D1D` Top-Jet Dispense Mode (Implemented in `solve_wafer_1d1d_linking_scale`)**:
   When fresh acid or SPM is continuously dispensed at volumetric flowrate $Q_{\text{in}}$ onto a rotating wafer (`Section 3.9`), `solve_wafer_1d1d_linking_scale` resolves the full radial film-thickness profile $h(r)$ (including central jet impingement, hydraulic jump or rotational washout, hydrophilic/hydrophobic wetting $f_{\text{wet}}(r)$, and steady rim spin-off $Q_{\text{out}}(R)$), radial Taylor–Aris dispersion, and non-fixed conjugate silicon wafer conduction $T_w(r)$. In the thin-film plug-flow limit ($\text{Pe}_r \gg 1$), the cumulative radial concentration shift from $r = 0$ to $r = R$ maps directly onto the captive-puddle evaporation trajectory evaluated at the holdup residence time $\tau_{\text{res}} = V_{\text{holdup}} / Q_{\text{in}}$.

#### B. Why the Isothermal Assumption (`thermal_mode="isothermal"`) Is Physically Sound Here
For semiconductor wet benches where the silicon wafer ($k_{\text{Si}} \approx 148\text{ W/(m}\cdot\text{K)}$) rests on a temperature-controlled chuck, the vertical conductive resistance of a $0.25\text{ mm}$ liquid film is tiny ($\text{Bi} = \frac{h_G \delta_L}{k_L} \approx 0.02 \ll 0.1$, thermal equilibration time $\tau_{\text{th}} = \frac{\delta_L^2}{\alpha_L} < 0.5\text{ s}$). Therefore, **fully isothermal simulation (`thermal_mode="isothermal"`, default) requires zero unvalidated heat-transfer fitting parameters** and accurately predicts evaporation trajectories whenever the wafer temperature is regulated. *(If an unheated/insulated substrate is ever studied later, `thermal_mode="coupled"` or `"adiabatic"` in `heat_transfer.py` can be toggled on to capture evaporative self-cooling.)*

#### C. Physical Explanation of Bidirectional Azeotrope Convergence in $\text{HF–H}_2\text{O}$ Evaporation
In `hf_azeotrope_evaporation_reversal.png`, liquid concentration vs. evaporation time trajectories starting at $10, 20, 30\text{ wt\%}$ rise upward, whereas trajectories starting above $40\text{ wt\%}$ ($45, 49, 60, 70\text{ wt\%}$) fall downward — all converging onto the **same stationary horizontal asymptote near $\sim 38\text{ wt\% HF}$**:

```text
  wt% HF in Liquid Puddle w(t)
    70% ──╲
    60% ───╲     SUPER-AZEOTROPIC REGIME (w_0 > 38.26 wt%):
    49% ────╲      HF is MORE volatile than H2O (y_HF / (y_HF + y_H2O) > x_HF)
             ╲     ==> Puddle loses HF faster than water ==> Dilutes DOWNWARD
  38.26% ═════╪════════════════════════════════════════════════════════════════►  Stable Kinetic
             ╱                                                                    Azeotrope Attractor
    20% ────╱    SUB-AZEOTROPIC REGIME (w_0 < 38.26 wt%):
    10% ───╱       H2O is MORE volatile than HF (y_H2O / (y_HF + y_H2O) > x_H2O)
                   ==> Puddle loses water faster than HF ==> Concentrates UPWARD
        └──────────────────────────────────────────────────────────────────────► Evaporation Time t [s]
```

Mathematically, differentiating $x_{\text{HF}} = \frac{n_{\text{HF}}}{n_{\text{HF}} + n_{\text{H}_2\text{O}}}$ with respect to time gives:
$$\frac{dx_{\text{HF}}}{dt} = \frac{A_{\text{wafer}}\,(N_{\text{HF}} + N_{\text{H}_2\text{O}})}{n_{\text{tot}}} \left(x_{\text{HF}} - \frac{N_{\text{HF}}}{N_{\text{HF}} + N_{\text{H}_2\text{O}}}\right)$$
Because $\text{HF–H}_2\text{O}$ has a **maximum-boiling (minimum-pressure) azeotrope** at $38.26\text{ wt\%}$:
* Whenever $w < 38.26\text{ wt\%}$, $\frac{N_{\text{HF}}}{N_{\text{HF}} + N_{\text{H}_2\text{O}}} < x_{\text{HF}} \implies \frac{dx_{\text{HF}}}{dt} > 0$ (concentrates **up** to the azeotrope).
* Whenever $w > 38.26\text{ wt\%}$, $\frac{N_{\text{HF}}}{N_{\text{HF}} + N_{\text{H}_2\text{O}}} > x_{\text{HF}} \implies \frac{dx_{\text{HF}}}{dt} < 0$ (depletes **down** to the azeotrope).
Thus a maximum-boiling azeotrope is a **globally stable attractor** of open evaporation from both directions! *(Because $D_{\text{HF,air}} \neq D_{\text{H}_2\text{O,air}}$ slightly in open air, the stationary open-evaporation kinetic azeotrope sits at $\sim 37.6\text{–}38.2\text{ wt\%}$, within $0.5\text{ wt\%}$ of the thermodynamic VLE azeotrope $38.26\text{ wt\%}$.)*

---

## 5. Current Model Limitations & Future Roadmap

Following the implementation of the axisymmetric `1D1D` top-jet hydrodynamics (`solve_wafer_1d_hydrodynamics`), non-fixed conjugate silicon wafer heat transfer (`thermal_mode="conjugate_wafer"` and `solve_conjugate_wafer_temperature_1d`), and 4-acid (`H2SO4`, `HF`, `H2O2`, `CARO`) radial dispersion/evaporation coupling (`solve_wafer_1d1d_linking_scale`), the remaining physics extensions for next-generation high-fidelity modeling are:

1. **2D $(r, z)$ Boundary-Layer Resolution for Cross-Film Concentration & Temperature Gradients at High $\text{Pe}_z$**:
   * *Current State*: `solve_wafer_1d1d_linking_scale` depth-averages the liquid composition and temperature across $z \in [0, h(r)]$, capturing interfacial mass-transfer resistance via the Two-Film + **Prieling & Steiner (2013)** wavy-film Sherwood model and axial shear dispersion via **Gill & Sankarasubramanian (1970)**.
   * *Recommended Upgrade*: For fast heterogeneous wafer-etch reactions or thick low-RPM puddles where $\text{Pe}_z = \bar{u}_r h^2 / (D_L r) \gg 10$, coupling a spectral Chebyshev or 2-mode Hermite cross-film profile in $z$ (**Kebinger, Brenn & Steiner, 2025**) will resolve distinct wall ($z = 0$) vs. free-surface ($z = h$) concentrations without full CFD cost.
2. **Transient Hyperbolic Roll-Wave PDEs & Explicit Marangoni Free-Surface Shear ($\partial\sigma / \partial r$)**:
   * *Current State*: Wavy-film mass-transfer enhancement is included algebraically via Kapitza-number scaling, and surface tension $\sigma(w, T)$ governs capillary hydraulic jumps, rim dams, and rivulet dryout.
   * *Recommended Upgrade*: Adding explicit thermocapillary/solutocapillary surface shear $\tau_{rz}(h) = \frac{\partial\sigma}{\partial T}\frac{\partial T_L}{\partial r} + \frac{\partial\sigma}{\partial w}\frac{\partial w}{\partial r}$ into the Kármán–Pohlhausen momentum integral (**Reisfeld, Bankoff & Davis, 1991**) and solving the time-dependent 2-equation integral boundary-layer (IBL) wave system (**Sisoev, Matar & Lawrence, 2003**) will capture solitary roll waves and Marangoni ridge thickening near drying fronts.
3. **Two-Fluid ($\text{N}_2$-Assisted) Spray Nozzle Aerodynamics & Moving-Arm Off-Center Dispense ($\theta$-Dependence)**:
   * *Current State*: The top dispenser is modeled as a coherent single-phase liquid jet impinging at $r = 0$ ($\partial/\partial\theta = 0$).
   * *Recommended Upgrade*: Incorporate gas-jet stagnation pressure, aerodynamic wall shear $\tau_{g,r}(r)$, and polydisperse droplet mass source $S_m(r)$ for two-fluid $\text{H}_2\text{O}_2/\text{SPM}$ atomizing nozzles (**Ikegaya et al., 2025**), and extend to $(r, \theta)$ azimuthal advection when the dispense arm scans off-center ($r_{\text{noz}}(t) > 0$) or when discrete hydrophobic rivulets meander azimuthally.
4. **Stefan-Flow Multicomponent Maxwell–Stefan Coupling & Binary `HF`/`H2O2` Differential Excess Enthalpy**:
   * *Current State*: **Zeleznik (1991)** Table 7 Gibbs–Duhem-exact partial molar excess enthalpies $\bar{H}_{\text{H}_2\text{SO}_4}^E, \bar{H}_{\text{H}_2\text{O}}^E$ and $C_p(x_1, T)$ are fully coupled in `H2SO4` and `CARO`, and Bird–Stewart–Lightfoot logarithmic Stefan-flow correction (`use_stefan_flow=True`) is implemented; adding Redlich–Kister differential $\bar{H}_i^E$ splines for concentrated `HF`/`H2O2` and multicomponent Maxwell–Stefan vapor counter-diffusion near boiling is straightforward.
5. **$\text{HF–H}_2\text{O}$ Anhydrous Liquid Polymerization ($(\text{HF})_n$ Chains Above $70\text{ wt\% HF}$)**:
   * *Current State*: Vapor-phase $\text{HF}$ oligomerization ($i=1, 2, 6, 8$ via Schotte, 1980 / Lee & Kim, 2001) and the full-range ($0\text{–}100\text{ wt\% HF}$) Gibbs–Duhem consistent Redlich–Kister VLE bridge are now implemented and validated against Munter et al. (1947), Brosheer et al. (1947), and Long et al. (1943). In the liquid phase above $70\text{ wt\% HF}$, neutral $\text{HF}$ forms hydrogen-bonded chain oligomers $(\text{HF})_n$ while ionic dissociation drops to $x_{\text{F}^-} \approx 3\times 10^{-8}$ in anhydrous $\text{HF}$ (Miki et al., 1990; Wang, Anderko & Young, 2002); explicit liquid-phase $(\text{HF})_n$ chain species can be added if spectroscopic liquid oligomer distributions above $70\text{ wt\%}$ are needed.

---

## 6. Validation Suite (`tests/`) & Generated Plots (`media/`)

All $\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$, $\text{HF–H}_2\text{O}$, $\text{H}_2\text{O}_2\text{–H}_2\text{O}$, and Caro's acid / SPM ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}_2\text{–H}_2\text{SO}_5\text{–H}_2\text{O}$) validation benchmarks have been implemented in modular scripts inside `acid_vle/tests/` that save their validation figures to `acid_vle/media/`:

| Test Script | Validations Included | Generated Figures in `media/` |
| :--- | :--- | :--- |
| `tests/test_vle_solver.py` | • $\text{H}_2\text{SO}_4$ $T\text{–}x\text{–}y$ boiling & dew curves at $1\text{ atm}$ vs. Abel (1946)<br>• Water partial pressure isotherms ($100\text{–}250^\circ\text{C}$) vs. Gmitro & Vermeulen (1964)<br>• $\text{H}_2\text{O}$ & $\text{H}_2\text{SO}_4$ partial pressures at $373.15\text{ K}$ & $473.15\text{ K}$ vs. Gmitro (1964) | `h2so4_txy_abel_validation.png`<br>`h2so4_txy_molefrac_validation.png`<br>`h2so4_water_partial_pressure_gmitro.png`<br>`h2so4_partial_pressures_373K_473K_gmitro.png` |
| `tests/test_activity.py` | • $\text{H}_2\text{SO}_4$ water activity coefficient $\gamma_w$ (apparent vs. true) at $80^\circ\text{C}$ vs. Table A<br>• Multi-temperature $\gamma_w$ ($0\text{–}330^\circ\text{C}$) isotherms, relative error, & 2D contour maps<br>• Stoichiometric mean ionic activity coefficient $\gamma_{\pm,\text{st}}$ vs. molality ($25^\circ\text{C}$) vs. Table 6 & Pitzer models | `h2so4_water_activity_80C_validation.png`<br>`h2so4_activity_coeff_isotherms.png`<br>`h2so4_activity_coeff_relative_error.png`<br>`h2so4_activity_coeff_contours.png`<br>`h2so4_gamma_pm_vs_molality.png`<br>`h2so4_gamma_pm_pitzer_comparison.png` |
| `tests/test_reaction.py` | • Full 8-species $\text{H}_2\text{SO}_4$ speciation profile across apparent $x_{\text{SO}_3} \in [0, 1]$ at $298.15\text{ K}$ (Que et al., 2011)<br>• Temperature sweep ($273\text{–}650\text{ K}$) at $80\text{ wt\%}$ & $96\text{ wt\%}$ reference comparison<br>• 2D $(T, \text{wt\%})$ equilibrium speciation heatmaps & cross-sections | `h2so4_speciation_vs_x_298K.png`<br>`h2so4_equilibrium_vs_temp_log.png`<br>`h2so4_equilibrium_vs_temp_normalized.png`<br>`h2so4_equilibrium_vs_temp_linear.png`<br>`h2so4_speciation_96wt_exp_comparison.png`<br>`h2so4_heatmap_all_species_log.png`<br>`h2so4_heatmap_interactive_comparison.png` |
| `tests/test_properties.py` | • $\text{H}_2\text{SO}_4$ liquid density $\rho(\text{wt\%}, T)$ vs. Perry's Handbook table<br>• Sherwood number vs. RPM (Levich spinning disk vs. stationary diffusion limit)<br>• Damköhler ($\text{Da}$), Marangoni ($\text{Ma}$), and liquid Lewis ($\text{Le}$) numbers vs. $T$<br>• Centrifugal vs. Marangoni stress competition & instability analysis | `h2so4_density_perrys_validation.png`<br>`h2so4_mtc_sherwood_vs_rpm.png`<br>`h2so4_dimensionless_Da_Ma_Le.png`<br>`h2so4_marangoni_vs_centrifugal_stress.png` |
| `tests/test_linking_scale.py` | • $\text{H}_2\text{SO}_4$ liquid film thickness effect ($0.1\text{–}2.0\text{ mm}$) on drying time ($80 \to 96\text{ wt\%}$)<br>• Unified 4-panel 2D parametric heatmap dashboard: liquid $\text{H}_2\text{SO}_4\text{ wt\%}$, exhaust gas $\text{H}_2\text{SO}_4\text{ wt\%}$, liquid ionic conductivity $\kappa$ ($\text{S/m}$), and coupled trajectories<br>• Process time sensitivity heatmap across $(\text{RPM}, T_{\text{system}})$ | `h2so4_thickness_effect_evaporation.png`<br>`h2so4_evaporation_time_evolution.png`<br>`h2so4_parametric_dashboard_heatmaps.png`<br>`h2so4_temp_time_evaporation_map.png`<br>`h2so4_sensitivity_heatmap_rpm_temp.png` |
| `tests/test_hf_validations.py` | • **$\text{HF–H}_2\text{O}$ $1\text{ atm}$ Isobaric $T\text{–}x\text{–}y$ & $y\text{–}x$ Phase Diagram** ($0\text{–}100\text{ wt\% HF}$, maximum-boiling azeotrope at $38.26\text{ wt\% HF}, 112.0^\circ\text{C}$) vs. Munter, Aepli & Kossatz (1947) Table II, Vieweg (1963), and Miki et al. (1990)<br>• **$\text{HF}$ & $\text{H}_2\text{O}$ Partial Pressures** ($2\text{–}30\text{ wt\% HF}, 25\text{–}75^\circ\text{C}$) vs. Brosheer, Lenfesty & Elmore (1947) Table I<br>• **Full-Range Multi-Temperature Liquid Speciation** ($m_{\text{HF}}, m_{\text{H}^+}, m_{\text{F}^-}, m_{\text{HF}_2^-}, m_{\text{H}_2\text{F}_3^-}$ across $0.001\text{–}20\text{ mol/kg}$ and $273.15\text{–}473.15\text{ K}$, including non-monotonic $m_{\text{F}^-}$ peak) vs. Elmaazouzi et al. (2021) Table 7 & Braddy et al. (1994)<br>• **Species Activity Coefficients ($\gamma_i^{(m)}$), Stoichiometric Mean Ionic Activity Coefficient ($\gamma_{\pm,\text{st}}$), Osmotic Coefficient ($\phi$), & $\text{pH}$** vs. Elmaazouzi et al. (2021) Tables 4–6 & Hamer & Wu (1970)<br>• **Vapor-Phase $\text{HF}$ Association ($1/Z$ vs. $P$ & Oligomers $(\text{HF})_1, (\text{HF})_2, (\text{HF})_6, (\text{HF})_8$)** vs. Long, Hildebrand & Morrell (1943), Schotte (1980), Lee & Kim (2001), and Wang, Anderko & Young (2002) + **Gibbs–Duhem Area Consistency Test ($R < 10^{-4}$)**<br>• **Azeotrope Reversal in Isothermal Film Evaporation** (sub-azeotropic $10\text{–}30\text{ wt\% HF}$ concentrating upward vs. super-azeotropic $49\text{–}70\text{ wt\% HF}$ depleting downward toward $\sim 38\text{ wt\% HF}$, with Stefan-flow correction & Clough & Burgess 1993 benchmark) + **4-Panel $\text{HF}$ Parametric Heatmap Dashboard** | `hf_txy_munter_validation.png`<br>`hf_partial_pressures_brosheer.png`<br>`hf_speciation_elmaazouzi_validation.png`<br>`hf_activity_osmotic_pH_elmaazouzi.png`<br>`hf_vapor_association_gibbs_duhem.png`<br>`hf_azeotrope_evaporation_reversal.png`<br>`hf_parametric_heatmap_dashboard.png` |
| `tests/test_h2o2_validations.py` | • **$\text{H}_2\text{O}_2\text{–H}_2\text{O}$ Isothermal $P\text{–}x\text{–}y$ Total & Partial Pressures and $y\text{–}x$ Phase Equilibrium** ($44.5, 60.0, 75.0, 90.0, 105.0^\circ\text{C}$, $34$ points, total $P$ $\text{MAPE} = 0.40\%$, $y$ $\text{MAE} = 0.0016$) vs. Scatchard, Kavanagh & Ticknor (1952) Table I & Manatt & Manatt (2004)<br>• **Isobaric $T\text{–}x\text{–}y$ Phase Diagrams ($50\text{ mmHg}$ vacuum, $1\text{ atm}$, and $2.55\text{–}15.2\text{ bar}$), Pure $\text{H}_2\text{O}_2$ Saturation Pressure ($0\text{–}160^\circ\text{C}$), & VHP Condensate Enrichment** vs. Scatchard et al. (1952), Manatt & Manatt (2004) Table 6, Kuznetsov & Frolov (2006), Jildeh et al. (2019), Watling et al. (2002), and Merz et al. (EUCASS 2025)<br>• **Activity Coefficients ($\gamma_{\text{H}_2\text{O}}, \gamma_{\text{H}_2\text{O}_2}$), Gibbs–Duhem Area Consistency ($R < 10^{-4}$), Excess Thermodynamic Functions ($G^E, H^E$ at $0^\circ\text{C}$ & $25^\circ\text{C}$, $T S^E$, Excess Volume $V^E$), & Dilute-Limit Henry's Law Constant ($K_H$)** vs. Giguère et al. (1955, 1958), Easton et al. (1952), O'Sullivan et al. (1996), and Huang & Chen (2010)<br>• **Liquid Density ($0\text{–}96^\circ\text{C}$), 6-Species Weak-Acid & Autoprotolysis Speciation ($[\text{HO}_2^-]$ peak at $65\text{ wt\%}$), True vs. Apparent Glass-Electrode $\text{pH}$, & Viscosity/$C_p$** vs. Easton, Mitchell & Wynne-Jones (1952), Huckaba & Keyes (1948), Inczédy & Erdey (1962) Table 1, Evans & Uri (1949), Kosinski et al. (2007), and Phibbs & Giguère (1951)<br>• **Isothermal Rotating-Wafer $\text{H}_2\text{O}_2$ Film Evaporation ($30 \to 75\text{ wt\%}$), Simultaneous Co-Evaporation + Thermal Decomposition Kinetics, & 2D $(T, \text{RPM})$ Operating Dashboard** vs. Foustoukos et al. (2011) Table 2 & Lin et al. (1991) | `h2o2_vle_scatchard_manatt_validation.png`<br>`h2o2_txy_isobaric_phase_diagram.png`<br>`h2o2_activity_excess_functions_giguere.png`<br>`h2o2_density_speciation_pH_validation.png`<br>`h2o2_wafer_evaporation_and_dashboard.png` |
| `tests/test_caro_validations.py` | • **Caro's Acid (`model='CARO'`) 12-Species 4-Balance ($\text{S, H, O, Charge}$) Speciation, Hess's Law Enthalpy ($\Delta_r H^\circ = -5.72\text{ kJ/mol}$), & Exact Complex-Step Gibbs–Duhem Verification** ($<10^{-11}$ residual, `born_scale = 0.0`, $[\text{SO}_5^{2-}]/[\text{HSO}_5^-] < 10^{-11}$) vs. Steele & Appelman (1982), Wagman et al. (1982), and Ball & Edwards (1956)<br>• **Physical vs. Reactive Effective Henry's Law Constant ($K_H^{\text{phys}}, K_H^{\text{eff}}$), Equilibrium Caro Conversion ($\zeta_{\text{eq}}$), & Ternary VLCE** across $0\text{–}96\text{ wt\% }\text{H}_2\text{SO}_4$ vs. Ermakov, Larin, Kozlov & Purmal' (2006) Table 1, Larin & Yermakov (2010), and Monger & Redlich (1956)<br>• **Zeleznik (1991) Table 7 Excess Enthalpy ($H^E, \bar{H}_{\text{H}_2\text{SO}_4}^E, \bar{H}_{\text{H}_2\text{O}}^E$), Isobaric Heat Capacity ($C_p$), Adiabatic SPM Mixing Spikes ($10:1$ to $2:1$), & $H_0$-Catalyzed Formation Half-Times** vs. Zeleznik (1991), Christenson et al. (2008) Fig. 1, Wu et al. (2008), and Dalleska et al. (2000)<br>• **Stationary (`RPM = 0`) Single-Droplet-into-$\text{H}_2\text{SO}_4$-Puddle Simulation** (`droplet_type="CARO"` and violent exothermic bubbling `droplet_type="H2O2"`): time-resolved plume $T(t)$, $\text{O}_2$ micro-bubble eruption rate, Vogt (1987) $k_L/k_{L,0}$ enhancement, and $\text{SO}_4^{\bullet -}/\bullet\text{OH}/\text{HO}_2^\bullet/{}^1\text{O}_2$ radical trajectories | `caro_speciation_henry_ermakov_validation.png`<br>`caro_calorimetry_zeleznik_spm_mixing.png`<br>`caro_droplet_on_h2so4_puddle_radicals.png`<br>`caro_h2o2_droplet_violent_bubbling.png` |
| `tests/test_wafer_dispense_validations.py` | • **Exact 4-Regime Shallow-Water & Coriolis-Slip Validation vs. Ipatova, Smirnov & Mogilevskiy (2021) & Wang et al. (2020)**: Fixed-point phase portrait (`Focus` $\to$ `Node` $\to$ `Saddle` $\to$ no fixed points), all 4 rotating-disk flow regimes (`Regime I–IV` free-surface $h(r)$ and Coriolis azimuthal slip $v(r)$, Fig. 9), bounded ~36% outward jump shift & continuous jump smoothing $\Delta h \to 0$ at $\omega_* \approx 1.31$ (Fig. 10), $(r, \omega)$ subcritical pocket map $(r_j, r_t)$ (Fig. 11), high-Kapitza capillary jump contraction $r_j(\text{Bo}^{-1})$ & Kasimov disappearance boundary (Figs. 12, 13, 16), and **Wang et al. (2020)** Regime IV spinning-disk free-surface experiments ($<10\%$ outer error, Table 4 & Fig. 18)<br>• **Rotating-Disk Top-Jet Hydrodynamic Literature Validations**: Hydraulic-jump radius & rotational washout vs. **Thomas, Faghri & Hankey (1991)** Fig. 3 ($<1.5\%$ error), non-monotonic supercritical crest $h(r)/\delta_i$ vs. **Ozar, Cetegen & Faghri (2003)** Fig. 10, inertial-to-centrifugal spin-up radius $r_S$ & $u_r(r)$ vs. **Burns, Ramshaw & Jachuck (2003)** Fig. 8, and surface-tension capillary Weber ($\text{We}=1$) jump scaling vs. **Bhagat et al. (2018)** Fig. 4 ($<4\%$ error)<br>• **`10 RPM` Hydrophilic ($\text{SiO}_2$, $\theta_e \approx 10.6^\circ$) vs. Hydrophobic (H-Terminated $\text{Si}$, $\theta_e \approx 66.6^\circ$) Puddle Stability & Non-Fixed Conjugate Wafer Cooling**: Full-wafer hydrophilic puddle ($36.9\text{ mL}$), prewetted hydrophobic Young–Laplace capillary-dam puddle ($115.4\text{ mL}$), dry-start hydrophobic central puddle arrest ($r_{\text{puddle}} \approx 7\text{ mm}$) + outer rivulet breakup ($f_{\text{wet}} \approx 2.5\%$, outer wafer cooling $78 \to 53^\circ\text{C}$), and low-flow captive zero-outlet dryout ($Q_{\text{out}}(R) = 0$)<br>• **Steady-State RPM Sweep ($10\text{–}1500\text{ RPM}$), Rim Liquid Outlet $Q_{\text{out}}(R)$, Holdup Residence Time $\tau_{\text{res}}$, Gill–Sankarasubramanian Taylor–Aris Dispersion $D_{r,\text{eff}}(r)$, & Peclet / Damköhler Diagnostics ($\text{Pe}_r, \text{Da}_{\text{evap}}, \text{Da}_{\text{disp}}$)**<br>• **Unified `1D1D` Multi-Acid & Caro's Acid (`H2SO4`, `HF`, `H2O2`, `CARO`) Comparison + 0D `thermal_mode="conjugate_wafer"` Verification** | `wafer_ipatova_2021_validation.png`<br>`wafer_rotating_disk_validations.png`<br>`wafer_10rpm_hydrophilic_vs_hydrophobic.png`<br>`wafer_rpm_sweep_outlet_damkohler.png`<br>`wafer_1d1d_all_acids_caro_comparison.png` |
| `tests/generate_presentation_plots.py` | • Presentation-specific speciation crossovers, 3-acid ($\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$) solvation/Redlich–Kister bridge comparisons, and annotated $\text{H}_2\text{SO}_4$ water-activity regime isotherms | `rxn_plot_h2so4_all8.png`<br>`rxn_plot_hf_anions.png`<br>`hf_speciation_full_range_molefrac.png`<br>`ablation_2_h2so4_autoprotolysis.png`<br>`ablation_3_hf_rk_bridge.png`<br>`ablation_3_h2o2_rk_bridge.png`<br>`h2so4_isotherms_with_regimes.png` |

### Running the Automated `pytest` Suite & Regenerating All Validation Plots
```bash
# Run automated unit & thermodynamic consistency tests (Gibbs-Duhem, VLE, speciation, 1D1D wafer dispense, heat & mass transfer)
pytest acid_vle/tests/

# Regenerate all validation & presentation figures into acid_vle/media/
python3 acid_vle/tests/test_vle_solver.py
python3 acid_vle/tests/test_activity.py
python3 acid_vle/tests/test_reaction.py
python3 acid_vle/tests/test_properties.py
python3 acid_vle/tests/test_linking_scale.py
python3 acid_vle/tests/test_hf_validations.py
python3 acid_vle/tests/test_h2o2_validations.py
python3 acid_vle/tests/test_caro_validations.py
python3 acid_vle/tests/test_wafer_dispense_validations.py
python3 acid_vle/tests/generate_presentation_plots.py

# Regenerate the typeset PDF documentation (acid_vle/README.pdf) whenever acid_vle/README.md is updated
python3 acid_vle/build_readme_pdf.py
```

---

## 7. References

1. **Que, H., Song, Y., & Chen, C.-C. (2011)**. *Thermodynamic modeling of the sulfuric acid–water–sulfur trioxide system with the symmetric electrolyte NRTL model*. Journal of Chemical & Engineering Data, 56(4), 963–977.
2. **Chen, C.-C., Britt, H. I., Boston, J. F., & Evans, L. B. (1982)**. *Local composition model for excess Gibbs energy of electrolyte systems. Part I: Single solvent, single completely dissociated electrolyte*. AIChE Journal, 28(4), 588–596.
3. **Chen, C.-C., & Song, Y. (2004)**. *Generalized electrolyte-NRTL model for mixed-solvent electrolyte systems*. AIChE Journal, 50(8), 1928–1941.
4. **Pitzer, K. S. (1980)**. *Electrolytes. From dilute solutions to fused salts*. Journal of the American Chemical Society, 102(9), 2902–2906.
5. **Gmitro, J. I., & Vermeulen, T. (1964)**. *Vapor-liquid equilibria for aqueous sulfuric acid*. AIChE Journal, 10(5), 740–746.
6. **Abel, E. (1946)**. *The vapor phase above the system sulfuric acid–water*. The Journal of Physical Chemistry, 50(3), 260–283.
7. **Clegg, S. L., & Brimblecombe, P. (1995)**. *Application of a multicomponent thermodynamic model to activities and thermal properties of 0–40 mol kg$^{-1}$ aqueous sulfuric acid from <200 to 328 K*. Journal of Chemical & Engineering Data, 40(1), 43–64.
8. **Elmaazouzi, H., Messnaoui, B., Tounsi, A., Dinane, A., & Samaouali, A. (2022)**. *Chemical speciation, thermodynamic properties, and salt solubility in aqueous hydrogen fluoride at various temperatures Part I: Liquid chemical composition and thermodynamics properties of the HF–H$_2$O system*. Journal of Fluorine Chemistry, 253, 109918.
9. **Hamer, W. J., & Wu, Y.-C. (1970)**. *The activity coefficients of hydrofluoric acid in water from 0 to 35°C*. Journal of Research of the National Bureau of Standards, 74A(6), 761–768.
10. **Brosheer, J. C., Lenfesty, F. A., & Elmore, K. L. (1947)**. *Vapor pressure of hydrofluoric acid solutions*. Industrial & Engineering Chemistry, 39(3), 423–427.
11. **Munter, P. A., Aepli, O. T., & Kossatz, R. A. (1947)**. *Hydrofluoric acid–water and hydrofluoric acid–hydrofluosilicic acid–water*. Industrial & Engineering Chemistry, 39(3), 427–431.
12. **Lee, J., & Kim, H. (2001)**. *An equation of state for hydrogen fluoride*. Fluid Phase Equilibria, 190(1–2), 47–59.
13. **Schotte, W. (1980)**. *Vapor-liquid equilibrium calculations for systems containing hydrogen fluoride*. Industrial & Engineering Chemistry Process Design and Development, 19(3), 432–439.
14. **Wang, P., Anderko, A., & Young, R. D. (2002)**. *A speciation-based model for mixed-solvent electrolyte systems*. Fluid Phase Equilibria, 203(1–2), 141–176.
15. **Wierzchowski, S. J., & Kofke, D. A. (2004)**. *Liquid-phase activity coefficients for saturated HF/H$_2$O mixtures with vapor-phase nonidealities described by molecular simulation*. Industrial & Engineering Chemistry Research, 43(1), 218–227.
16. **Long, R. W., Hildebrand, J. H., & Morrell, W. E. (1943)**. *The polymerization of gaseous hydrogen and deuterium fluorides*. Journal of the American Chemical Society, 65(2), 182–187.
17. **Clough, P. N., & Burgess, A. R. (1993)**. *Spillages of hydrofluoric acid on land — Simple source term model (SRD R597)*. UK Atomic Energy Authority Safety and Reliability Directorate.
18. **Peng, D.-Y., & Robinson, D. B. (1976)**. *A new two-constant equation of state*. Industrial & Engineering Chemistry Fundamentals, 15(1), 59–64.
19. **Fuller, E. N., Schettler, P. D., & Giddings, J. C. (1966)**. *A new method for prediction of binary gas-phase diffusion coefficients*. Industrial & Engineering Chemistry, 58(5), 18–27.
20. **Sparrow, E. M., & Gregg, J. L. (1960)**. *Mass transfer, flow, and heat transfer about a rotating disk*. ASME Journal of Heat Transfer, 82(4), 294–302.
21. **Levich, V. G. (1962)**. *Physicochemical Hydrodynamics*. Prentice-Hall, Englewood Cliffs, NJ.
22. **Dorfman, L. A. (1963)**. *Hydrodynamic Resistance and the Heat Loss of Rotating Solids*. Oliver & Boyd, Edinburgh.
23. **Olander, D. R. (1962)**. *Rotating disk mass transfer at high Schmidt numbers*. International Journal of Heat and Mass Transfer, 5(8), 765–780.
24. **Lewis, W. K., & Whitman, W. G. (1924)**. *Principles of gas absorption*. Industrial & Engineering Chemistry, 16(12), 1215–1220.
25. **Emslie, A. G., Bonner, F. T., & Peck, L. G. (1958)**. *Flow of a viscous liquid on a rotating disk*. Journal of Applied Physics, 29(5), 858–862.
26. **Meyerhofer, D. (1978)**. *Characteristics of resist films produced by spinning*. Journal of Applied Physics, 49(7), 3993–3997.
27. **Darling, H. E. (1964)**. *Conductivity of sulfuric acid solutions*. Journal of Chemical & Engineering Data, 9(3), 421–426.
28. **Umino, S., & Newman, J. (1997)**. *Temperature dependence of the diffusion coefficient of sulfuric acid in water*. Journal of the Electrochemical Society, 144(4), 1302–1307.
29. **Scatchard, G., Kavanagh, G. M., & Ticknor, L. B. (1952)**. *Vapor–liquid equilibrium. VIII. Hydrogen peroxide–water mixtures*. Journal of the American Chemical Society, 74(15), 3715–3720.
30. **Manatt, S. L., & Manatt, M. R. R. (2004)**. *On the analyses of mixture vapor pressure data: The hydrogen peroxide/water system and its excess thermodynamic functions*. Chemistry – A European Journal, 10(24), 6540–6557.
31. **Giguère, P. A., Morissette, B. G., Olmos, A. W., & Knop, O. (1955)**. *Hydrogen peroxide and its analogues. VII. Calorimetric properties of the systems $\text{H}_2\text{O–H}_2\text{O}_2$ and $\text{D}_2\text{O–D}_2\text{O}_2$*. Canadian Journal of Chemistry, 33(5), 804–820.
32. **Giguère, P. A., Knop, O., & Falk, M. (1958)**. *Hydrogen peroxide and its analogues. VIII. Excess functions for the binary systems $\text{H}_2\text{O–H}_2\text{O}_2$ and $\text{D}_2\text{O–D}_2\text{O}_2$*. Canadian Journal of Chemistry, 36(6), 883–895.
33. **Easton, M. F., Mitchell, A. G., & Wynne-Jones, W. F. K. (1952)**. *The behaviour of mixtures of hydrogen peroxide and water. Part 1.—Determination of the densities of mixtures of hydrogen peroxide and water*. Transactions of the Faraday Society, 48, 796–801.
34. **Huckaba, C. E., & Keyes, F. G. (1948)**. *The density of aqueous hydrogen peroxide solutions*. Journal of the American Chemical Society, 70(7), 2578–2581.
35. **Evans, M. G., & Uri, N. (1949)**. *The dissociation constant of hydrogen peroxide and the electron affinity of the $\text{HO}_2$ radical*. Transactions of the Faraday Society, 45, 224–230.
36. **Inczédy, J., & Erdey, L. (1962)**. *The role of perhydroxyl ions in the reactions of hydrogen peroxide*. Periodica Polytechnica Chemical Engineering, 6(4), 195–202.
37. **Kosinski, J. J., Wang, P., Springer, R. D., & Anderko, A. (2007)**. *Modeling acid–base equilibria and phase behavior in mixed-solvent electrolyte systems*. Fluid Phase Equilibria, 256(1–2), 34–41.
38. **O'Sullivan, D. W., Lee, M., Noone, B. C., & Heikes, B. G. (1996)**. *Henry's law constant determinations for hydrogen peroxide, methyl hydroperoxide, hydroxymethyl hydroperoxide, ethyl hydroperoxide, and peroxyacetic acid*. The Journal of Physical Chemistry, 100(8), 3241–3247.
39. **Huang, D., & Chen, Z. (2010)**. *Reinvestigation of the Henry's law constant for hydrogen peroxide with temperature and acidity variation*. Journal of Environmental Sciences, 22(4), 570–574.
40. **Kuznetsov, N. M., & Frolov, S. M. (2006)**. *The pressure–temperature–concentration correlation for aqueous solutions of hydroperoxide*. High Temperature (Teplofizika Vysokikh Temperatur), 44(1), 47–56.
41. **Jildeh, Z. B., Kirchner, P., Baltes, K., Wagner, P. H., & Schöning, M. J. (2019)**. *Development of an in-line evaporation unit for the production of gas mixtures containing hydrogen peroxide – numerical modeling and experimental results*. International Journal of Heat and Mass Transfer, 143, 118519.
42. **Watling, D., Ryle, C., Parks, M., & Christopher, M. (2002)**. *Theoretical analysis of the condensation of hydrogen peroxide gas and water vapour as used in surface decontamination*. PDA Journal of Pharmaceutical Science and Technology, 56(6), 291–299.
43. **Foustoukos, D. I., Houghton, J. L., Seyfried, W. E., Sievert, S. M., & Cody, G. D. (2011)**. *Kinetics of $\text{H}_2\text{–O}_2\text{–H}_2\text{O}$ redox equilibria and formation of metastable $\text{H}_2\text{O}_2$ under low temperature hydrothermal conditions*. Geochimica et Cosmochimica Acta, 75(6), 1594–1607.
44. **Saji, T. H. G., Vicent-Luna, J. M., Vlugt, T. J. H., Calero, S., & Bagheri, B. (2024)**. *Computing solubility and thermodynamic properties of $\text{H}_2\text{O}_2$ in water*. Journal of Molecular Liquids, 401, 124530.
45. **Peralta, A. R., & Odriozola, G. (2023)**. *A neural-network-optimized hydrogen peroxide pairwise additive model for classical simulations*. Journal of Chemical Theory and Computation, 19(13), 4172–4181.
46. **Bolsaitis, P., & Elliott, J. F. (1990)**. *Thermodynamic activities and equilibrium partial pressures for aqueous sulfuric acid solutions*. Journal of Chemical & Engineering Data, 35(1), 69–85.
47. **Giauque, W. F., Hornung, E. W., Kunzler, J. E., & Rubin, T. R. (1960)**. *The thermodynamic properties of aqueous sulfuric acid solutions and hydrates from 15 to 300 K*. Journal of the American Chemical Society, 82(1), 62–70.
48. **Redlich, O., & Kister, A. T. (1948)**. *Algebraic representation of thermodynamic properties and the classification of solutions*. Industrial & Engineering Chemistry, 40(2), 345–348.
49. **Redlich, O., & Kwong, J. N. S. (1949)**. *On the thermodynamics of solutions. V. An equation of state. Fugacities of gaseous solutions*. Chemical Reviews, 44(1), 233–244.
50. **Ermakov, A. N., Larin, I. K., Kozlov, Yu. N., & Purmal', A. P. (2006)**. *State and solubility of hydrogen peroxide in aqueous solutions of sulfuric acid*. Russian Journal of Physical Chemistry A, 80(12), 1895–1901.
51. **Larin, I. K., & Yermakov, A. N. (2010)**. *State and Henry's law constants of hydrogen peroxide in concentrated sulfuric acid solutions*. International Journal of Remote Sensing, 31(2), 531–542.
52. **Monger, J. M., & Redlich, O. (1956)**. *Peroxysulfuric acid and peroxyformic acid. Equilibrium and formation rate*. The Journal of Physical Chemistry, 60(6), 797–799.
53. **Dalleska, N. F., Colussi, A. J., Hyldahl, A. M., & Hoffmann, M. R. (2000)**. *Reactivity of hydrogen peroxide in concentrated sulfuric acid*. The Journal of Physical Chemistry A, 104(46), 10794–10798.
54. **Steele, W. V., & Appelman, E. H. (1982)**. *The standard enthalpy of formation of peroxymonosulfate ($\text{HSO}_5^-$) and the standard electrode potential of the peroxymonosulfate–bisulfate couple*. The Journal of Chemical Thermodynamics, 14(4), 337–344.
55. **O'Hare, P. A. G., Basile, L. J., & Appelman, E. H. (1985)**. *Thermochemistry of inorganic sulfur compounds. V. Peroxymonosulfate revisited: standard molar enthalpies of formation of $\text{KHSO}_5(\text{cr})$ and $\text{HSO}_5^-(\text{aq})$*. The Journal of Chemical Thermodynamics, 17(5), 473–480.
56. **Wagman, D. D., Evans, W. H., Parker, V. B., Schumm, R. H., Halow, I., Bailey, S. M., Churney, K. L., & Nuttall, R. L. (1982)**. *The NBS Tables of Chemical Thermodynamic Properties*. Journal of Physical and Chemical Reference Data, 11, Suppl. 2.
57. **Zeleznik, F. J. (1991)**. *Thermodynamic properties of the aqueous sulfuric acid system to 350 K*. Journal of Physical and Chemical Reference Data, 20(6), 1157–1200.
58. **Wu, S.-H., Chen, I.-Y., Cheng, W.-C., Lee, T.-P., & Shu, C.-M. (2008)**. *Thermal hazard analysis of hydrogen peroxide with sulfuric acid by DSC and VSP2*. Journal of Thermal Analysis and Calorimetry, 93(1), 115–120.
59. **Christenson, K. K., Butterbaugh, J. W., Wagener, T. J., Lee, N. P., Schwab, B., Fussy, M., & Diedrick, J. (2008)**. *All wet stripping of implanted photoresist*. Solid State Phenomena, 134, 109–112.
60. **Ball, D. L., & Edwards, J. O. (1956)**. *The kinetics and mechanism of the decomposition of Caro's acid. I*. Journal of the American Chemical Society, 78(6), 1125–1129.
61. **Johnson, C. D., Katritzky, A. R., & Shapiro, S. A. (1969)**. *The temperature variation of the $H_0$ acidity function in aqueous sulfuric acid*. Journal of the American Chemical Society, 91(24), 6654–6662.
62. **Pitzer, K. S., & Simonson, J. M. (1986)**. *Thermodynamics of multicomponent, miscible, ionic systems: theory and equations*. The Journal of Physical Chemistry, 90(13), 3005–3009.
63. **Clegg, S. L., Brimblecombe, P., & Wexler, A. S. (1998)**. *Thermodynamic model of the system $\text{H}^+\text{–NH}_4^+\text{–SO}_4^{2-}\text{–NO}_3^-\text{–H}_2\text{O}$ at tropospheric temperatures*. The Journal of Physical Chemistry A, 102(12), 2137–2154.
64. **Vogt, H. (1987)**. *Mass transfer at gas evolving electrodes with superposition of hydrodynamic flow*. Electrochimica Acta, 32(4), 633–636.
65. **Scheichl, B., & Kluwick, A. (2019)**. *Laminar spread of a circular liquid jet impinging axially on a rotating disc*. Journal of Fluid Mechanics, 864, 449–489.
66. **Wang, Y., & Khayat, R. E. (2018)**. *Impinging jet flow and hydraulic jump on a rotating disk*. Journal of Fluid Mechanics, 839, 525–560.
67. **Ipatova, A., Smirnov, K. V., & Mogilevskiy, E. I. (2021)**. *Steady circular hydraulic jump on a rotating disk*. Journal of Fluid Mechanics, 927, A24.
68. **Thomas, S., Faghri, A., & Hankey, W. (1991)**. *Experimental analysis and flow visualization of a thin liquid film on a stationary and rotating disk*. ASME Journal of Fluids Engineering, 113(1), 73–80.
69. **Ozar, B., Cetegen, B. M., & Faghri, A. (2003)**. *Experiments on the flow of a thin liquid film over a horizontal stationary and rotating disk surface*. Experiments in Fluids, 34(5), 556–565.
70. **Burns, J. R., Ramshaw, C., & Jachuck, R. J. (2003)**. *Measurement of liquid film thickness and the determination of spin-up radius on a rotating disc using an electrical resistance technique*. Chemical Engineering Science, 58(11), 2245–2253.
71. **Bhagat, R. K., Jha, N. K., Linden, P. F., & Wilson, D. I. (2018)**. *On the origin of the circular hydraulic jump in a thin liquid film*. Journal of Fluid Mechanics, 851, R5.
72. **Bush, J. W. M., & Aristoff, J. M. (2003)**. *The influence of surface tension on the circular hydraulic jump*. Journal of Fluid Mechanics, 489, 229–238.
73. **Staudegger, W., Hofbaur, M., & Kruwinus, H. (2009)**. *Fluid dynamical analysis of spin etching processes*. Journal of the Electrochemical Society, 156(5), H340–H345.
74. **Prieling, D., & Steiner, H. (2013)**. *Analysis of thin-film mass transfer on spinning wafers*. Chemical Engineering Science, 101, 109–119.
75. **Kebinger, S., Brenn, G., & Steiner, H. (2025)**. *Thin film flow on spinning disks with finite rate chemical surface reactions*. Physics of Fluids, 37(4), 042117.
76. **Rice, J., Faghri, A., & Cetegen, B. M. (2005)**. *Analysis of a free surface film from a controlled liquid impinging jet over a rotating disk including conjugate effects, with and without evaporation*. International Journal of Heat and Mass Transfer, 48(25–26), 5192–5204.
77. **Reisfeld, B., Bankoff, S. G., & Davis, S. H. (1991)**. *The dynamics and stability of thin liquid films during spin coating. II. Films with unit-order penetrability*. Journal of Applied Physics, 70(10), 5267–5277.
78. **Yan, J., & Okamoto, S. (2022)**. *Investigation on liquid film uniformity and breakup on a rotating wafer*. IEEE Transactions on Semiconductor Manufacturing, 36(1), 89–95.
79. **El-Genk, M. S., & Saber, H. H. (2001)**. *Minimum thickness of a flowing down liquid film on a vertical surface*. International Journal of Heat and Mass Transfer, 44(15), 2809–2825.
80. **Ikegaya, K., et al. (2025)**. *Evaluation of liquid film thickness formed on a rotating wafer by two-fluid nozzle spray*. Journal of Photopolymer Science and Technology, 38(2), 117–122.
81. **Gill, W. N., & Sankarasubramanian, R. (1970)**. *Exact analysis of unsteady convective diffusion*. Proceedings of the Royal Society of London A, 316(1526), 341–350.
82. **Glassbrenner, C. J., & Slack, G. A. (1964)**. *Thermal conductivity of silicon and germanium from 3 K to the melting point*. Physical Review, 134(4A), A1058–A1069.
83. **Wang, D., Jin, H., Ling, X., Peng, H., Yu, J., & Cui, Z. (2020)**. *Regulation of velocity zoning behaviour and hydraulic jump of impinging jet flow on a spinning disk reactor*. Chemical Engineering Journal, 390, 124392.
