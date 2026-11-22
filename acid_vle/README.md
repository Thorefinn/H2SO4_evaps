# Acid–Water Iso-Fugacity VLCE & Rotating-Wafer Film Evaporation Model (`acid_vle`)

A modular thermodynamic, chemical-speciation, and mesoscale mass-transfer simulation framework for concentrated aqueous acid and peroxide systems ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}$, $\text{HF–H}_2\text{O}$, and $\text{H}_2\text{O}_2\text{–H}_2\text{O}$). The package couples:
1. **Liquid-phase chemical equilibrium speciation** (`reaction.py`),
2. **Electrolyte-NRTL (eNRTL) + Pitzer–Debye–Hückel (PDH) + Born + multi-regime solvation & Redlich–Kister excess Gibbs energy activity coefficients** (`activity_eNRTL_and_PDH.py`, `activity_eNRTL.py`, `activity_PDH.py`),
3. **Peng–Robinson Equation of State (PR-EOS)** and **Schotte / Lee & Kim Chemical Association EOS** non-ideal vapor fugacity coefficients (`properties.py`, `vapour_pressure.py`),
4. **Implicit nonlinear iso-fugacity VLCE flash, bubble-point, and dew-point solvers** (`vle_solver.py`), and
5. **Implicit stiff ODE (BDF / Radau IIA) rotating-wafer Two-Film evaporation & thermal-decomposition solver** (`linking_scale.py`, `mass_transfer.py`).

---

## Table of Contents
1. [Summary of Recent AI Improvements (`argon` Branch)](#1-summary-of-recent-ai-improvements-argon-branch)
2. [Workflow of Solver (Thermodynamic & Iso-Fugacity VLCE Engine)](#2-workflow-of-solver-thermodynamic--iso-fugacity-vlce-engine)
   - [2.1 Solver Architecture & Workflow Tree Diagram](#21-solver-architecture--workflow-tree-diagram)
   - [2.2 Step 1: Initial Condition & Feed Conversion (`initial_condition`)](#22-step-1-initial-condition--feed-conversion-initial_condition)
   - [2.3 Step 2: Liquid Chemical Speciation (`reaction.py` — $\text{H}_2\text{SO}_4$ vs. $\text{HF}$)](#23-step-2-liquid-chemical-speciation-reactionpy--h2so4-vs-hf)
   - [2.4 Step 3: Electrolyte Activity Coefficients (`eNRTL` + `PDH` + `Born` + Solvation)](#24-step-3-electrolyte-activity-coefficients-enrtl--pdh--born--solvation)
   - [2.5 Step 4: Vapor-Phase Fugacity (`Peng-Robinson EOS`) & Saturation Pressures](#25-step-4-vapor-phase-fugacity-peng-robinson-eos--saturation-pressures)
   - [2.6 Step 5: Iso-Fugacity Criterion & Implicit Solver Update (`Flash`, `Bubble Point`, `Dew Point`)](#26-step-5-iso-fugacity-criterion--implicit-solver-update-flash-bubble-point-dew-point)
3. [Linking Scale Workflow (Mesoscale Two-Film Rotating-Wafer Evaporation)](#3-linking-scale-workflow-mesoscale-two-film-rotating-wafer-evaporation)
   - [3.1 Control Volume Schematic & Two-Film Concentration Gradients](#31-control-volume-schematic--two-film-concentration-gradients)
   - [3.2 Linking-Scale ODE Workflow Tree](#32-linking-scale-ode-workflow-tree)
   - [3.3 Control Volume Conservation ODEs & Terminal Events](#33-control-volume-conservation-odes--terminal-events)
   - [3.4 Gas & Liquid Diffusion and Two-Film Mass Transfer Coefficients (MTC)](#34-gas--liquid-diffusion-and-two-film-mass-transfer-coefficients-mtc)
   - [3.5 Liquid Electrical (Ionic) Conductivity ($\kappa$)](#35-liquid-electrical-ionic-conductivity-kappa)
   - [3.6 Key Assumptions in the Linking-Scale Model](#36-key-assumptions-in-the-linking-scale-model)
4. [Current Model Limitations & Future Roadmap](#4-current-model-limitations--future-roadmap)
5. [Validation Suite (`tests/`) & Generated Plots (`media/`)](#5-validation-suite-tests--generated-plots-media)
6. [References](#6-references)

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
  * Updated liquid fugacity calculations ($f_i^L = x_{i,\text{free}} \, \gamma_i \, P_i^{\text{sat}}(T)$) to use the **true equilibrium mole fractions of undissociated molecules** (`x_speciation[0]` for free $\text{H}_2\text{O}$ and `x_speciation[1]` for undissociated $\text{H}_2\text{SO}_4$ or $\text{HF}$) rather than stoichiometric/apparent mole fractions.
* **Aqueous Infinite-Dilution Reference Normalization & Multi-Regime Solvation/Autoprotolysis (`activity_eNRTL_and_PDH.py`)**:
  * Normalized ionic short-range eNRTL activity coefficients to the aqueous infinite-dilution reference state ($\ln \gamma_i^{\text{lc},*} = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T) - \ln \gamma_i^{\text{lc}}(\mathbf{x}_w^\infty, T)$) so $\gamma_i^* \to 1$ as $x_{\text{H}_2\text{O}} \to 1$.
  * Implemented the 4-part multi-regime hydration, ion–acid cross-interaction, molecular $\text{H}_2\text{O–H}_2\text{SO}_4$ solvation, and sulfuric acid autoprotolysis buffer in $\ln \gamma_{\text{H}_2\text{O}}^{\text{mid}}$ to eliminate divergence above $x_{\text{H}_2\text{SO}_4} > 0.5$ ($>84.5\text{ wt\%}$) up to the azeotrope ($98.3\text{ wt\%}$).
* **Consistent Non-Ideal Vapor Fugacity ($\hat{\phi}_i^V$) in $T\text{–}x\text{–}y$ Diagrams**:
  * Updated `solve_bubble_point_temperature` to refine $\mathbf{y}$ and $\hat{\phi}_i^V(T, P, \mathbf{y})$ self-consistently and return `(T_bub, y_equil)` directly to `generate_Txy_diagram`.
* **Molality-Basis Normalization & Coupled eNRTL+PDH Speciation for $\text{HF–H}_2\text{O}$ (`reaction.py`, `activity_parameters.py`, `activity_eNRTL_and_PDH.py`)**:
  * Fixed the inverted mass-action law for $K_2$ (`HF + F- <=> HF2-`: $K_2 = \frac{a_{\text{HF}_2^-}}{a_{\text{HF}} a_{\text{F}^-}}$) and $K_3$ (`HF + HF2- <=> H2F3-`: $K_3 = \frac{a_{\text{H}_2\text{F}_3^-}}{a_{\text{HF}} a_{\text{HF}_2^-}}$) in `calculate_hf_equilibrium` (`reaction.py`), which previously divided by $a_{\text{HF}_2^-}$ and $a_{\text{H}_2\text{F}_3^-}$ due to a typographical inversion in Eq. (2)–(3) of Elmaazouzi et al. (2021).
  * Fixed `tau_params_HF` in `activity_parameters.py` to populate species-level keys `('H2O', 'F-')`, `('F-', 'H2O')`, `('H2O', 'HF2-')`, `('HF2-', 'H2O')`, `('H2O', 'H2F3-')`, `('H2F3-', 'H2O')` and anion-fraction-weighted `('H2O', 'H+')`/`('H+', 'H2O')` with the exact Elmaazouzi et al. (2021) Table 2 parameters ($C_1 = \tau_0 - \tau_h/T_0, \, C_2 = \tau_h, \, C_3 = \tau_c$), and coupled $\gamma_i^{(m)}$ self-consistently inside `calculate_hf_equilibrium`, reproducing Tables 4, 5, 6, and 7 of Elmaazouzi et al. (2021) across $0.001\text{–}20\text{ mol/kg}$ and $273.15\text{–}473.15\text{ K}$ to 4 significant figures.
  * Added **Gibbs–Duhem Consistent Redlich–Kister Reference-State Bridge (`hf_rk_params`)** in `activity_eNRTL_and_PDH.py` and calibrated pure-$\text{HF}$ Antoine vapor pressure in `properties.py :: get_psat_hf` to bridge the unsymmetrical aqueous molality reference state to the full-range ($0\text{–}100\text{ wt\% HF}$) pure-liquid Raoult reference state, reproducing the **Munter, Aepli & Kossatz (1947)** $1\text{ atm}$ $T\text{–}x\text{–}y$ diagram (maximum-boiling azeotrope at $38.2\text{ wt\% HF}, \, 112.18^\circ\text{C}$) and **Brosheer, Lenfesty & Elmore (1947)** partial pressures ($2\text{–}30\text{ wt\% HF}, \, 25\text{–}75^\circ\text{C}$).
  * Implemented the **Schotte (1980) / Lee & Kim (2001)** vapor-phase $\text{HF}$ oligomerization model ($i\,\text{HF} \rightleftharpoons (\text{HF})_i, \, i = 2, 6, 8$) in `properties.py :: calculate_hf_vapor_association`, reproducing experimental $1/Z$ vs. $P$ isotherms of **Long, Hildebrand & Morrell (1943)** and vapor speciation of **Wang, Anderko & Young (2002)**.
  * Added **HF-Specific Nernst–Haskell Liquid Diffusivity** (`properties.py :: get_liquid_diffusivity`), **Stefan-Flow High-Flux Mass-Transfer Correction** (`linking_scale.py`, `use_stefan_flow=True`), and **Bidirectional Target Event Detection** in `linking_scale.py` to capture **azeotrope reversal** (sub-azeotropic $<38.2\text{ wt\% HF}$ concentrating upward vs. super-azeotropic $49\text{–}70\text{ wt\% HF}$ depleting downward toward $\sim 38\text{ wt\% HF}$).
  * Added **Jacobian Covariance Parameter Uncertainty Estimates ($\pm 1\sigma$)** in `activity_parameters.py` (`hf_rk_params` and `h2so4_mid_params`) and **Gibbs–Duhem Area Consistency Verification** ($R < 10^{-4}$).

### 1.4 Bug Fixes Across Supporting Modules
* **Unit Consistency (`properties.py`, `utils.py`, `vle_solver.py`)**: Added `MW_HF = 20.006` and `MW_H2O2 = 34.0147` ($\text{g/mol}$) and fixed `h2so4_mole_fraction` in `utils.py` to use consistent $\text{kg/mol}$ molar masses.
* **Model-Specific Liquid Density & Critical Properties**: Added `calculate_hf_density(wt_percent, temperature_kelvin)` and `calculate_h2o2_density(wt_percent, temperature_kelvin)` in `properties.py` and dynamic critical property selection via `comp_data[model]`.
* **Water Antoine Equation (`vapour_pressure.py`)**: Fixed `antoine_pressure_H2O` to use subtraction and base-10 exponentiation (`10 ** log10_P_mmHg`).

### 1.5 Full $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`) Thermodynamic, Speciation, Transport & Film Evaporation Implementation
* **Weak-Acid & Autoprotolysis 6-Species Chemical Speciation (`reaction.py`)**:
  * Implemented `calculate_h2o2_rxn_equi(T)` and `calculate_h2o2_equilibrium(...)` tracking `['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+']` across $0\text{–}100\text{ wt\% H}_2\text{O}_2$ by coupling perhydroxyl dissociation ($\text{H}_2\text{O}_2 + \text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{HO}_2^-$, $\text{p}K_a = 11.75$ at $20^\circ\text{C}$, $\Delta H^\circ = +8.2\text{ kcal/mol}$, Evans & Uri, 1949), water autoprotolysis ($2\text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{OH}^-$), and concentrated $\text{H}_2\text{O}_2$ autoprotolysis ($2\text{H}_2\text{O}_2 \rightleftharpoons \text{H}_3\text{O}_2^+ + \text{HO}_2^-$, $K_2 = 3\times 10^{-17}\text{ M}^2$, Inczédy & Erdey, 1962), reproducing Inczédy & Erdey (1962) Table 1 (including the $[\text{HO}_2^-]$ maximum of $4.2\times 10^{-6}\text{ M}$ at $65\text{ wt\% H}_2\text{O}_2$) and the true vs. apparent glass-electrode $\text{pH}$ curves of Kosinski, Wang, Springer & Anderko (2007).
* **Molecular NRTL + Scatchard (1952) / Manatt & Manatt (2004) 4-Parameter Redlich–Kister VLE & Excess Functions (`activity_parameters.py`, `activity_eNRTL_and_PDH.py`)**:
  * Implemented `tau_params_H2O2`, `h2o2_rk_params`, and `dielectric_mix_H2O2` (incorporating the Gross & Taylor, 1950 excess dielectric polarization).
  * Reproduces the **Scatchard, Kavanagh & Ticknor (1952)** Table I isothermal $P\text{–}x\text{–}y$ dataset ($44.5\text{–}105^\circ\text{C}$, total pressure $\text{MAPE} < 0.4\%$, vapor composition $\text{MAE} < 0.0015$), **Manatt & Manatt (2004)** $0\text{–}160^\circ\text{C}$ VLE tables, **Giguère et al. (1955, 1958)** calorimetric heat of mixing $H^E$ ($0^\circ\text{C}$ and $25^\circ\text{C}$), excess Gibbs energy $G^E$, excess entropy $T S^E$, excess molar volume $V^E$, and the infinite-dilution atmospheric Henry's law constant $K_H(T)$ of **O'Sullivan et al. (1996)** and **Huang & Chen (2010)**.
* **Physical & Transport Properties and Simultaneous Co-Evaporation + Thermal Decomposition (`properties.py`, `linking_scale.py`)**:
  * Added **Easton, Mitchell & Wynne-Jones (1952) / Huckaba & Keyes (1948)** temperature-dependent cubic liquid density correlation (`calculate_h2o2_density`, accurate to $<2\times 10^{-4}\text{ g/cm}^3$ across $0\text{–}96^\circ\text{C}$), **Scatchard (1952) Eq. (8) / Manatt & Manatt (2004) Eq. (11)** pure $\text{H}_2\text{O}_2$ saturation vapor pressure (`get_psat_h2o2`, $T_b = 150.2^\circ\text{C}$), **Phibbs & Giguère (1951)** liquid viscosity, **Giguère et al. (1955)** specific heat capacity, **Borggaard (1972) / van Stroe-Biezen (1993)** liquid diffusivity, and **Foustoukos et al. (2011) / Lin et al. (1991)** first-order thermal decomposition kinetics (`calculate_h2o2_decomposition_rate`) coupled into `linking_scale.py`.

---

## 2. Workflow of Solver (Thermodynamic & Iso-Fugacity VLCE Engine)

The core phase-equilibrium engine resides in `vle_solver.py` and supports both **$\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ (`model='H2SO4'`)** and **$\text{HF–H}_2\text{O}$ (`model='HF'`)** through a unified modular pipeline (`_evaluate_thermo_state`).

### 2.1 Solver Architecture & Workflow Tree Diagram

```text
====================================================================================================
                  THERMODYNAMIC & ISO-FUGACITY VLCE SOLVER WORKFLOW TREE
====================================================================================================

 [INPUT STATE]
  ├── Mass % Acid (wt%), System Temperature T [K], System Pressure P [Pa], Model ('H2SO4' or 'HF')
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
 ║  │     ├── Given trial K = exp(u), solve Rachford-Rice for psi = V/F in [0, 1]                 ║
 ║  │     └── Apparent Liquid x_i = z_i / (1 + psi*(K_i - 1)),  Trial Vapor y_i = K_i * x_i       ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 2B: LIQUID CHEMICAL SPECIATION] ──► (reaction.py)                                  ║
 ║  │     ├── IF model == 'H2SO4': (rxn_equi & calculate_sulfuric_equilibrium)                    ║
 ║  │     │    ├── 5 Equilibria: K_1..K_5(T) via ln K_r = A_r + B_r/T                             ║
 ║  │     │    ├── Solve 8x8 nonlinear system in log-mole space (w_k = ln n_k) via root('hybr')   ║
 ║  │     │    └── Outputs 8 true species mole fractions x_spec:                                  ║
 ║  │     │         [H2O, H2SO4, H3O+, HSO4-, SO4--, H5O2+, SO3, H2S2O7]                          ║
 ║  │     │                                                                                       ║
 ║  │     └── IF model == 'HF': (calculate_hf_rxn_equi & calculate_hf_equilibrium)                ║
 ║  │          ├── Scale (x_HF, x_H2O) to 1 kg H2O molality basis (m_H2O = 55.5093 mol/kg)        ║
 ║  │          ├── 3 Equilibria: K_1..K_3(T) (dimer/trimer polyfluoride formation)                ║
 ║  │          ├── Solve 5x5 molality system via root('lm') and rescale to mole fractions         ║
 ║  │          └── Outputs 6 true species mole fractions x_spec:                                  ║
 ║  │               [H2O, HF, H+, F-, HF2-, H2F3-]                                                ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 3: ELECTROLYTE ACTIVITY COEFFICIENTS] ──► (activity_eNRTL_and_PDH.py)              ║
 ║  │     ├── Liquid Density rho_L(wt%, T) & Mixed Dielectric Constant epsilon_mix(x_spec, T)     ║
 ║  │     ├── Short-Range Local Composition: ln gamma_i^eNRTL  (activity_eNRTL.py)                ║
 ║  │     │    └── Normalized to infinite-dilution in pure water for ions: ln gamma_i^(lc,*)      ║
 ║  │     ├── Long-Range Electrostatics: ln gamma_i^PDH + ln gamma_i^Born  (activity_PDH.py)      ║
 ║  │     ├── Multi-Regime Hydration, Ion-Acid & Autoprotolysis Correction: ln gamma_i^mid        ║
 ║  │     └── Combine: gamma_i = exp(ln gamma_i^eNRTL + ln gamma_i^PDH + ln gamma_i^Born + mid)   ║
 ║  │                                                                                             ║
 ║  ├──► [STEP 4: LIQUID & VAPOR FUGACITIES] ──► (properties.py & vapour_pressure.py)             ║
 ║  │     ├── Pure Saturation Pressures P_i^sat(T):                                               ║
 ║  │     │    ├── H2O: IAPWS / Extended Antoine (get_psat_water)                                 ║
 ║  │     │    ├── H2SO4: Extended Thermodynamic Correlation (get_psat_h2so4_extended)            ║
 ║  │     │    └── HF: Pure HF Antoine Equation (get_psat_hf)                                     ║
 ║  │     ├── True Liquid Fugacity (using FREE un-ionized mole fraction x_{i,free} = x_spec[i]):  ║
 ║  │     │    └── f_i^L = x_{i,free} * gamma_i * P_i^sat(T)                                      ║
 ║  │     └── Non-Ideal Vapor Fugacity Coefficient via Peng-Robinson EOS:                         ║
 ║  │          └── phi_i^V(T, P, y)  ──►  f_i^V = y_i * phi_i^V * P                               ║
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
    A["Input State: wt% Acid, T, P, model ('H2SO4' or 'HF')"] --> B["Step 1: initial_condition (vle_solver.py)<br/>Stoichiometric feed z_i, Wilson K_i^0, initial Rachford-Rice psi_0"]
    B --> C{"Solver Mode?"}
    C -->|Isothermal Flash| D["Trial u = ln K<br/>Rachford-Rice Phase Split (psi)<br/>x_i = z_i / (1 + psi*(K_i - 1)), y_i = K_i*x_i"]
    C -->|Bubble / Dew Point| E["Fixed Apparent Liquid x_i<br/>Trial Temperature T_bub & Vapor y_i"]
    D --> F{"Step 2: Chemical Speciation<br/>(reaction.py)"}
    E --> F
    F -->|model == 'H2SO4'| G["5 Reactions (K1..K5)<br/>8 Species in ln(n_k) space:<br/>H2O, H2SO4, H3O+, HSO4-, SO4--, H5O2+, SO3, H2S2O7"]
    F -->|model == 'HF'| H["3 Reactions (K1..K3) on 55.51 m molality scale<br/>6 Species:<br/>H2O, HF, H+, F-, HF2-, H2F3-"]
    G --> I["Step 3: Electrolyte Activity Coefficients<br/>(activity_eNRTL_and_PDH.py)<br/>ln γ_i = ln γ_i^eNRTL + ln γ_i^PDH + ln γ_i^Born + ln γ_i^mid"]
    H --> I
    I --> J["Step 4: Iso-Fugacity Evaluation (_evaluate_thermo_state)<br/>Liquid: f_i^L = x_{i,free} * γ_i * P_i^sat(T)<br/>Vapor: f_i^V = y_i * φ_i^V(T,P,y) * P (Peng-Robinson EOS)"]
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

### 2.3 Step 2: Liquid Chemical Speciation (`reaction.py` — $\text{H}_2\text{SO}_4$ vs. $\text{HF}$)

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
  where $\ln K_r(T) = A_r + \frac{B_r}{T}$ (with suppression factor $\alpha_{\text{supp}}$ on $K_1$).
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
  Solved implicitly using `scipy.optimize.root(..., method='hybr')`.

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

---

### 2.4 Step 3: Electrolyte Activity Coefficients (`eNRTL` + `PDH` + `Born` + Solvation)
* **Files & Functions**: `activity_eNRTL_and_PDH.py :: eNRTL_activity_coefficients` $\to$ `activity_eNRTL.py :: calculate_enrtl_ln_gamma`, `activity_PDH.py :: pdh_ln_gamma`, `activity_PDH.py :: born_ln_gamma`.
* **Excess Gibbs Energy Decomposition**:
  $$\ln \gamma_i = \ln \gamma_i^{\text{eNRTL},*} + \ln \gamma_i^{\text{PDH}} + \ln \gamma_i^{\text{Born}} + \ln \gamma_i^{\text{mid}}$$

1. **Short-Range Local Composition (`activity_eNRTL.py`)**:
   * Effective local mole fractions $X_k = \frac{C_k x_k}{\sum_j C_j x_j}$ ($C_k = |z_k|$ for ions, $1$ for molecules).
   * Temperature-dependent interaction energies and Boltzmann factors:
     $$\tau_{ij}(T) = \tau_{1,ij} + \frac{\tau_{2,ij}}{T} + \tau_{3,ij}\!\left(\frac{T_{\text{ref}} - T}{T} + \ln\frac{T}{T_{\text{ref}}}\right), \qquad G_{ij} = \exp(-\alpha_{ij} \tau_{ij})$$
   * **Aqueous Infinite-Dilution Normalization for Ions**:
     $$\ln \gamma_i^{\text{eNRTL},*}(\mathbf{x}, T) = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T) - \ln \gamma_i^{\text{lc}}(\mathbf{x}_w^\infty, T) \qquad \forall i \in \text{ions}$$
     ensuring $\gamma_i^* \to 1$ as $x_{\text{H}_2\text{O}} \to 1$.

2. **Long-Range Pitzer–Debye–Hückel Electrostatics (`activity_PDH.py`)**:
   * Mole-fraction ionic strength $I_x = \frac{1}{2}\sum_k x_k z_k^2$ and Debye–Hückel parameter $A_\phi$:
     $$A_\phi = \frac{1}{3}\left(\frac{2\pi N_A}{v_{\text{mix}}}\right)^{1/2} \left(\frac{e^2}{4\pi \varepsilon_0 \varepsilon_{\text{mix}} k_B T}\right)^{3/2}$$
     $$\ln \gamma_m^{\text{PDH}} = -\frac{2 A_\phi I_x^{3/2}}{1 + \rho I_x^{1/2}}, \qquad \ln \gamma_{\text{ion}}^{\text{PDH}} = -A_\phi z_i^2 \left[\frac{I_x^{1/2}}{1 + \rho I_x^{1/2}} + \frac{2}{\rho}\ln\!\left(1 + \rho I_x^{1/2}\right)\right] \quad (\rho = 14.9)$$

3. **Born Charging Correction (`activity_PDH.py`)**:
   Accounts for the transfer of ions of Born radius $r_i$ from pure water permittivity $\varepsilon_w$ to mixed-solvent permittivity $\varepsilon_{\text{mix}}$:
   $$\ln \gamma_i^{\text{Born}} = \frac{e^2 z_i^2}{8\pi \varepsilon_0 k_B T r_i}\left(\frac{1}{\varepsilon_{\text{mix}}} - \frac{1}{\varepsilon_w}\right)$$

4. **Multi-Regime Hydration, Ion–Acid & Autoprotolysis Correction (`model='H2SO4'`) & Redlich–Kister Reference-State Bridge (`model='HF'`)**:
   * **For $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ (`model='H2SO4'`)**:
     Bridges the transition across the $1:1$ stoichiometric equivalence point ($x_{\text{H}_2\text{SO}_4} = 0.5$, or $84.48\text{ wt\%}$) where $I_x$ peaks and declines while molecular $x_{\text{H}_2\text{SO}_4}$ rises toward $1$, and buffers free water near the azeotrope ($x_a \to 1$) via sulfuric acid autoprotolysis ($2\text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_3\text{O}^+ + \text{HSO}_4^- + \text{SO}_3/\text{H}_2\text{S}_2\text{O}_7$):
     $$\begin{aligned}
     \ln \gamma_{\text{H}_2\text{O}}^{\text{mid}} &= \underbrace{\left(c_{I,0} + c_{I,T}\Delta\frac{1}{T}\right) I_x \, d(w)}_{\text{Ion-hydration }(x_a < 0.5)} + \underbrace{\left(c_{Ia,0} + c_{Ia,T}\Delta\frac{1}{T}\right) I_x \, x_{\text{H}_2\text{SO}_4}}_{\text{Ion–acid cross-term }(0.5 \le x_a \le 0.85)} \\
     &\quad + \underbrace{\left(c_{a,0} + c_{a,T}\Delta\frac{1}{T}\right) x_{\text{H}_2\text{SO}_4}^3}_{\text{Molecular }\text{H}_2\text{O–H}_2\text{SO}_4\text{ solvation }(x_a > 0.7)} + \underbrace{\ln\!\left[1 + \left(\frac{x_{\text{auto}} \, x_{\text{H}_2\text{SO}_4}^2}{x_{w,\text{unbuffered}}}\right)^2\right]}_{\text{Autoprotolysis buffer }(x_a \to 1)}
     \end{aligned}$$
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
     | `HF` | $a_0, \, b_0$ | $-7.4744 \pm 0.1302, \; -2319.08 \pm 179.8\text{ K}$ | Symmetric $\text{HF–H}_2\text{O}$ solvation well (Munter 1947; Brosheer 1947) |
     | `HF` | $a_1, \, b_1$ | $-2.6571 \pm 0.3113, \; -1325.11 \pm 486.0\text{ K}$ | Skewness fixing maximum-boiling azeotrope at $38.26\text{ wt\% HF}$ |
     | `HF` | $a_2, \, b_2$ | $-1.3916 \pm 0.1355, \; -2538.86 \pm 426.6\text{ K}$ | Quadratic curvature across $30\text{–}80\text{ wt\% HF}$ bubble/dew locus |
     | `HF` | $a_3, \, b_3$ | $-0.9027 \pm 0.2761, \; -2335.28 \pm 447.1\text{ K}$ | Cubic asymmetry anchoring dilute ($2\text{–}10\text{ wt\%}$) & anhydrous limits |
     | `H2SO4` | $c_{I,0}, \, c_{I,T}$ | $+2.7472 \pm 0.0412, \; +807.96 \pm 18.45\text{ K}$ | Ion-hydration regime ($x_a < 0.5$, Gmitro & Vermeulen 1964) |
     | `H2SO4` | $c_{Ia,0}, \, c_{Ia,T}$ | $+10.3518 \pm 0.1850, \; +8048.63 \pm 142.3\text{ K}$ | Ion–molecular acid cross-interaction ($0.5 \le x_a \le 0.85$) |
     | `H2SO4` | $c_{a,0}, \, c_{a,T}$ | $-2.3390 \pm 0.0520, \; -1466.76 \pm 38.90\text{ K}$ | Molecular $\text{H}_2\text{O–H}_2\text{SO}_4$ solvation ($x_a > 0.7$) |
     | `H2SO4` | $x_{\text{auto}}$ | $0.02147 \pm 0.00085$ | Autoprotolysis free-water buffer near $98.3\text{ wt\%}$ azeotrope |
     | `H2O2` | $B_0(T)$ | $-1015.4 + 0.9637\,T\text{ cal/mol}$ | Symmetric $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ cross-H-bonding well (Scatchard 1952: $-1017 + 0.97\,T$; Manatt 2004) |
     | `H2O2` | $B_1, \, B_2$ | $+81.6, \; +14.6\text{ cal/mol}$ | Asymmetry & quadratic curvature (Scatchard 1952: $+85.0, +13.0\text{ cal/mol}$) |
     | `H2O2` | $B_3(T)$ | $+55.85 - 0.200\,T\text{ cal/mol}$ | 4th Redlich–Kister term refining $60\text{–}90^\circ\text{C}$ isotherms (Manatt & Manatt 2004 Table 2) |

   * **For $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ (`model='H2O2'`) — Molecular NRTL + Scatchard (1952) / Manatt & Manatt (2004) 4-Parameter Redlich–Kister Excess Functions**:
     Because ionic mole fractions in pure $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ are $I_x \sim 10^{-8}\text{–}10^{-10}$, the PDH and Born terms vanish for the molecular solvents (`ln_gamma_pdh ~ 0`, `ln_gamma_born ~ 0`) while providing trace ionic activity coefficients for $\text{H}_3\text{O}^+, \text{HO}_2^-, \text{OH}^-, \text{H}_3\text{O}_2^+$ via the Gross & Taylor (1950) mixed dielectric constant $\varepsilon_{\text{mix}}(w, T)$. The strong negative deviation from Raoult's law (driven by preferential $\text{H}_2\text{O}_2\text{–H}_2\text{O}$ cross-hydrogen bonding, Yu et al., 2011) is governed by the **Scatchard, Kavanagh & Ticknor (1952) / Manatt & Manatt (2004) 4-parameter Redlich–Kister excess Gibbs energy** ($u = x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}} = 1 - 2x_{\text{H}_2\text{O}}$, $A_k(T) = \frac{B_k(T)}{R_{\text{cal}} T}$):
     $$G^E(x, T) = x_{\text{H}_2\text{O}} x_{\text{H}_2\text{O}_2} \left[B_0(T) + B_1 u + B_2 u^2 + B_3(T) u^3\right] \quad [\text{cal/mol}]$$
     $$\ln \gamma_{\text{H}_2\text{O}_2} = x_{\text{H}_2\text{O}}^2 \left[A_0 + A_1(3x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}}) + A_2 u(5x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}}) + A_3 u^2(7x_{\text{H}_2\text{O}_2} - x_{\text{H}_2\text{O}})\right]$$
     $$\ln \gamma_{\text{H}_2\text{O}} = x_{\text{H}_2\text{O}_2}^2 \left[A_0 - A_1(3x_{\text{H}_2\text{O}} - x_{\text{H}_2\text{O}_2}) + A_2 u(x_{\text{H}_2\text{O}_2} - 5x_{\text{H}_2\text{O}}) - A_3 u^2(7x_{\text{H}_2\text{O}} - x_{\text{H}_2\text{O}_2})\right]$$
     Together with the calorimetric enthalpy of mixing $H^E$ ($0^\circ\text{C}$ and $25^\circ\text{C}$, Giguère et al., 1955), excess entropy $T S^E = H^E - G^E$, excess molar volume $V^E$ (Giguère, Knop & Falk, 1958), and infinite-dilution Henry's law constant $K_H(T) = \frac{c_{\text{H}_2\text{O}}(T)}{\gamma_{\text{H}_2\text{O}_2}^\infty(T) P_{\text{H}_2\text{O}_2}^{\text{sat}}(T)}\text{ [M/atm]}$ (reproducing O'Sullivan et al., 1996 and Huang & Chen, 2010 to $<2.5\%$), this formulation satisfies the Gibbs–Duhem area test to machine precision ($R < 10^{-4}$).

* **Assumptions**: Like-ion repulsion assumption ($\tau_{cc'} = \tau_{aa'} = 0$ locally around central ions) and local electroneutrality around neutral solvent molecules (Chen & Song, 2004; Que et al., 2011; Elmaazouzi et al., 2021).
* **References**: Chen et al. (1982); Chen & Song (2004); Pitzer (1980); Que et al. (2011); Gmitro & Vermeulen (1964); Elmaazouzi et al. (2021); Munter, Aepli & Kossatz (1947); Brosheer, Lenfesty & Elmore (1947); Scatchard, Kavanagh & Ticknor (1952); Manatt & Manatt (2004); Giguère et al. (1955, 1958).

---

### 2.5 Step 4: Vapor-Phase Fugacity (`Peng-Robinson EOS`), HF Vapor Oligomerization (`Schotte / Lee & Kim EOS`), & Saturation Pressures
* **Files & Functions**: `properties.py :: calculate_pure_pr_parameters`, `properties.py :: calculate_partial_fugacity_coeffs`, `properties.py :: calculate_hf_vapor_association`, `vapour_pressure.py :: get_psat_water`, `vapour_pressure.py :: get_psat_h2so4_extended`, `properties.py :: get_psat_hf`.
* **Equations Used**:
  1. **Peng–Robinson EOS Parameters (`model='H2SO4'`)**:
     $$m_i = 0.37464 + 1.54226\omega_i - 0.26992\omega_i^2, \qquad \alpha_i(T) = \left[1 + m_i\!\left(1 - \sqrt{T / T_{c,i}}\right)\right]^2$$
     $$a_i(T) = 0.45724 \frac{R^2 T_{c,i}^2}{P_{c,i}} \alpha_i(T), \qquad b_i = 0.07780 \frac{R T_{c,i}}{P_{c,i}}$$
  2. **Van der Waals Mixing Rules & Partial Fugacity Coefficient ($\hat{\phi}_i^V$)**:
     $$a_{\text{mix}} = \sum_i \sum_j y_i y_j \sqrt{a_i a_j}(1 - k_{ij}), \qquad b_{\text{mix}} = \sum_i y_i b_i, \qquad A = \frac{a_{\text{mix}} P}{R^2 T^2}, \qquad B = \frac{b_{\text{mix}} P}{R T}$$
     $$Z^3 - (1 - B)Z^2 + (A - 2B - 3B^2)Z - (AB - B^2 - B^3) = 0$$
     $$\ln \hat{\phi}_i^V = \frac{b_i}{b_{\text{mix}}}(Z - 1) - \ln(Z - B) - \frac{A}{2\sqrt{2}B}\left(\frac{2\sum_j y_j a_{ij}}{a_{\text{mix}}} - \frac{b_i}{b_{\text{mix}}}\right)\ln\!\left[\frac{Z + (1 + \sqrt{2})B}{Z + (1 - \sqrt{2})B}\right]$$
  3. **Vapor-Phase $\text{HF}$ Monomer–Dimer–Hexamer–Octamer Association (`calculate_hf_vapor_association`)**:
     In the gas phase, hydrogen fluoride strongly self-associates via hydrogen bonding into dimers $(\text{HF})_2$, cyclic hexamers $(\text{HF})_6$, and octamers $(\text{HF})_8$ even at $P \le 1\text{ atm}$ (Schotte, 1980; Lee & Kim, 2001):
     $$i\,\text{HF} \rightleftharpoons (\text{HF})_i, \qquad i \in \{2, 6, 8\}$$
     With the dimerization constant $K(T)$ [$\text{bar}^{-1}$] and consecutive association factor $\kappa = 4.665$ (Lee & Kim, 2001 Eqs. 3 & 15):
     $$\ln K(T) = \frac{4174.107}{T} + 33.6226\ln T - 0.1846 T + 0.0001304 T^2 - 164.1108$$
     $$K_i(T) = \left[\prod_{j=1}^{i-1} \frac{\kappa^{j-1}}{(j - 1)!}\right] K(T)^{i-1}, \qquad z_i = K_i(T) \, P_{\text{bar}}^{i-1} \, z_1^i \quad (i = 2, 6, 8)$$
     where $z_1$ is the true vapor mole fraction of $\text{HF}$ monomer and $z_i$ are the true mole fractions of $i$-mers. The chemical compressibility factor $Z^{\text{ch}}$ and its reciprocal $1/Z^{\text{ch}}$ (validated against Long, Hildebrand & Morrell, 1943 in `media/hf_vapor_association_gibbs_duhem.png`) are:
     $$\frac{1}{Z^{\text{ch}}} = \frac{n_0}{n_T} = z_{\text{H}_2\text{O}} + z_1 + 2 z_2 + 6 z_6 + 8 z_8, \qquad \hat{\phi}_{\text{HF}}^{\text{ch}} = \frac{z_1}{y_{\text{HF}} Z^{\text{ch}}}, \qquad \hat{\phi}_{\text{H}_2\text{O}}^{\text{ch}} = \frac{1}{Z^{\text{ch}}}$$
  4. **Calibrated Pure-Liquid $\text{HF}$ Saturation Vapor Pressure (`get_psat_hf`)**:
     $$\log_{10} P_{\text{HF}}^{\text{sat}}\text{ [bar]} = 6.193484 - \frac{2530.1363}{T + 116.03495}$$
     yielding the exact normal boiling point $T_b = 19.51^\circ\text{C}$ ($292.66\text{ K}$) at $101,325\text{ Pa}$ (Simons, 1924; Jarry & Davis, 1953; Munter et al., 1947).
  5. **Pure-Liquid $\text{H}_2\text{O}_2$ Saturation Vapor Pressure (`get_psat_h2o2`)**:
     Implements the **Scatchard, Kavanagh & Ticknor (1952)** Eq. (8) correlation (`correlation='scatchard'`, default) and the **Manatt & Manatt (2004)** Eq. (11) extended critical correlation (`correlation='manatt'`):
     $$\log_{10} P_{\text{H}_2\text{O}_2}^{\text{sat}}\text{ [mmHg]} = 44.5760 - \frac{4025.3}{T} - 12.996\log_{10} T + 0.0046055\,T \quad (\text{Scatchard et al., 1952})$$
     yielding $P_{\text{H}_2\text{O}_2}^{\text{sat}}(25^\circ\text{C}) = 1.964\text{ mmHg}$ ($261.8\text{ Pa}$) and normal boiling point $T_b = 150.2^\circ\text{C}$ ($423.35\text{ K}$) at $760\text{ mmHg}$ ($101,325\text{ Pa}$).
* **Assumptions**: Non-volatile ionic species ($\text{H}_3\text{O}^+, \text{HSO}_4^-, \text{SO}_4^{2-}, \text{F}^-, \text{HF}_2^-, \text{H}_2\text{F}_3^-$) have zero vapor pressure and remain strictly in the liquid phase; only neutral volatile species ($\text{H}_2\text{O}$ and $\text{H}_2\text{SO}_4$ or $\text{HF}$ oligomers) partition into the vapor phase.
* **References**: Peng & Robinson (1976); Schotte (1980); Lee & Kim (2001); Wang, Anderko & Young (2002); Long, Hildebrand & Morrell (1943); Wierzchowski & Kofke (2004).

---

### 2.6 Step 5: Iso-Fugacity Criterion & Implicit Solver Update (`Flash`, `Bubble Point`, `Dew Point`)
* **Files & Functions**: `vle_solver.py :: _evaluate_thermo_state`, `vle_solver.py :: run_vlce_flash_calculation`, `vle_solver.py :: solve_bubble_point_temperature`, `vle_solver.py :: generate_Txy_diagram`.

#### A. Fundamental Iso-Fugacity Equation
At phase equilibrium, the fugacity of each volatile molecular species $i \in \{\text{Acid}, \, \text{H}_2\text{O}\}$ must be equal in the vapor and liquid phases:
$$f_i^V(T, P, \mathbf{y}) = f_i^L(T, P, \mathbf{x})$$
$$\underbrace{y_i \, \hat{\phi}_i^V(T, P, \mathbf{y}) \, P}_{\text{Vapor Fugacity } f_i^V} = \underbrace{x_{i,\text{free}}(\mathbf{x}, T) \, \gamma_i(\mathbf{x}_{\text{spec}}, T) \, P_i^{\text{sat}}(T)}_{\text{Liquid Fugacity } f_i^L}$$
where $x_{i,\text{free}} = x_{\text{spec}}[i]$ is the **true un-ionized mole fraction** of free molecular water or free molecular acid in the speciated liquid.

#### B. Implicit Isothermal $(T, P)$ Flash Solver (`run_vlce_flash_calculation`)
Solves for the logarithmic $K$-value vector $\mathbf{u} = [\ln K_{\text{acid}}, \, \ln K_{\text{H}_2\text{O}}]^\top$ where $K_i \equiv \frac{y_i}{x_i}$ (apparent mole fraction ratio):
$$K_i^{\text{thermo}}(\mathbf{u}) = \frac{f_i^L(\mathbf{x}, T, P)}{x_i \, \hat{\phi}_i^V(\mathbf{y}, T, P) \, P} = \left(\frac{x_{i,\text{free}}}{x_i}\right) \frac{\gamma_i P_i^{\text{sat}}(T)}{\hat{\phi}_i^V(\mathbf{y}, T, P) \, P}$$
The nonlinear residual vector driven to zero by `scipy.optimize.root(..., method='hybr')` (with `'lm'` fallback) is:
$$\mathbf{R}_{\text{flash}}(\mathbf{u}) = \begin{bmatrix} u_{\text{acid}} - \ln K_{\text{acid}}^{\text{thermo}}(\mathbf{u}) \\ u_{\text{H}_2\text{O}} - \ln K_{\text{H}_2\text{O}}^{\text{thermo}}(\mathbf{u}) \end{bmatrix} = \mathbf{0}$$
* **Interfacial Mode (`interfacial=True`)**: When simulating subcooled liquid film evaporation into air ($\psi = 0$, $T < T_{\text{bub}}$), the liquid does not boil ($\sum y_i^* < 1$, with air making up the balance $y_{\text{air}} = 1 - y_{\text{acid}}^* - y_{\text{H}_2\text{O}}^*$). Setting `interfacial=True` returns the exact un-normalized interfacial equilibrium gas mole fractions:
  $$y_i^* = \frac{f_i^L(\mathbf{x}, T, P)}{\hat{\phi}_i^V \, P_{\text{system}}}$$

#### C. How Bubble Point and Dew Point Curves Are Calculated (`solve_bubble_point_temperature` & `generate_Txy_diagram`)
To construct a $T\text{–}x\text{–}y$ phase diagram at fixed system pressure $P_{\text{system}}$:
1. **Bubble-Point Temperature Calculation ($T_{\text{bub}}$ vs. $x_{\text{acid}}$)**:
   For a fixed apparent liquid composition $\mathbf{x} = [x_{\text{acid}}, \, 1 - x_{\text{acid}}]^\top$, a vapor bubble forms when the sum of equilibrium vapor mole fractions equals unity:
   $$R_{\text{bub}}(T) = \sum_{i \in \{\text{acid}, \text{H}_2\text{O}\}} y_i^*(T) - 1 = \frac{x_{\text{acid,free}}(T) \, \gamma_{\text{acid}}(T) \, P_{\text{acid}}^{\text{sat}}(T)}{\hat{\phi}_{\text{acid}}^V(T, P, \mathbf{y}) \, P_{\text{system}}} + \frac{x_{\text{H}_2\text{O,free}}(T) \, \gamma_{\text{H}_2\text{O}}(T) \, P_{\text{H}_2\text{O}}^{\text{sat}}(T)}{\hat{\phi}_{\text{H}_2\text{O}}^V(T, P, \mathbf{y}) \, P_{\text{system}}} - 1 = 0$$
   * At each candidate temperature $T$, `bubble_error(T)` performs a 3-step inner fixed-point refinement of $\mathbf{y}(T)$ and $\hat{\phi}_i^V(T, P, \mathbf{y})$ so vapor non-ideality is strictly self-consistent.
   * `scipy.optimize.brentq` brackets and solves $R_{\text{bub}}(T_{\text{bub}}) = 0$ over $T \in [273.16\text{ K}, 700\text{ K}]$ for $\text{H}_2\text{SO}_4$ (or $[240\text{ K}, 460\text{ K}]$ for $\text{HF}$).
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
      Molar Inventory:                  │    │          • Chemical Speciation: 8 species (H2SO4) / 6 species (HF)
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
    E --> F["Compute Gas & Liquid Transport (mass_transfer.py):<br/>• Gas k_{G,i}: Fuller-Schettler-Giddings D_ij + Blanc D_mix + Spinning-Wafer Sh(Re_r, Sc)<br/>• Liquid k_{L,i}: Nernst-Haskell D_L(w,T) + Thin-Film & Levich boundary layer<br/>• Two-Film Overall K_{G,i} = [1/k_{G,i} + m_i/k_{L,i}]^-1"]
    F --> G["Evaluate Molar Evaporation Fluxes & ODE RHS:<br/>N_i = K_{G,i} * (P / (R * T_air)) * max(0, y_i^* - y_{i,bulk})<br/>dn_i / dt = -A_wafer * N_i"]
    G --> H{"Terminal Event Triggered?"}
    H -->|No| C
    H -->|Event 1: wt%(t) == wt%_required<br/>OR Event 2: |dn_H2O/dt| < 1e-12| I["Sample Dense-Output Trajectory n(t)<br/>Compute Diagnostics: Exhaust Gas wt%, Liquid Ionic Conductivity κ(t), delta_L(t)"]
```

---

### 3.3 Control Volume Conservation ODEs & Terminal Events
* **Files & Functions**: `linking_scale.py :: linking_scale`, `linking_scale.py :: evaluate_step_physics`, `linking_scale.py :: ode_rhs`.
* **Control Volume State Vector**:
  The control volume is the entire liquid film on the wafer of surface area $A_{\text{wafer}}$. Rather than integratingintensive concentrations with a fixed volume, the solver tracks the **extensive molar inventory vector** $\mathbf{n}(t)$:
  $$\mathbf{n}(t) = \begin{bmatrix} n_{\text{acid}}(t) \\ n_{\text{H}_2\text{O}}(t) \end{bmatrix} \quad [\text{mol}]$$
* **Instantaneous Mass, Volume, Concentration, and Film Thickness**:
  $$\begin{aligned}
  m_L(\mathbf{n}) &= n_{\text{acid}} M_{\text{acid}} + n_{\text{H}_2\text{O}} M_{\text{H}_2\text{O}} \quad [\text{kg}] \\
  w_{\text{acid}}(\mathbf{n}) &= \frac{n_{\text{acid}} M_{\text{acid}}}{m_L(\mathbf{n})} \times 100 \quad [\text{wt\%}] \\
  V_L(\mathbf{n}) &= \frac{m_L(\mathbf{n})}{\rho_L(w_{\text{acid}}, T_{\text{system}})} \quad [\text{m}^3], \qquad \delta_L(\mathbf{n}) = \frac{V_L(\mathbf{n})}{A_{\text{wafer}}} \quad [\text{m}]
  \end{aligned}$$
* **Governing Stiff ODE System**:
  $$\frac{d\mathbf{n}}{dt} = \begin{bmatrix} \dfrac{dn_{\text{acid}}}{dt} \\[8pt] \dfrac{dn_{\text{H}_2\text{O}}}{dt} \end{bmatrix} = \begin{bmatrix} -A \, N_{\text{acid}}(\mathbf{n}) \\[8pt] -A \, N_{\text{H}_2\text{O}}(\mathbf{n}) \end{bmatrix}$$
  where the molar evaporation flux $N_i(\mathbf{n})$ [$\text{mol/(m}^2\cdot\text{s)}$] supports both low-flux linear driving force (`use_stefan_flow=False`) and the **Stefan-flow high-flux logarithmic correction** (`use_stefan_flow=True`, Bird, Stewart & Lightfoot, 2002):
  $$N_i(\mathbf{n}) = \begin{cases}
  K_{G,i}(\mathbf{n}) \, c_G \, \max\!\left(0, \; y_i^*(\mathbf{n}) - y_{i,\text{bulk}}\right) & (\text{Low-Flux Linear Mode}) \\[8pt]
  K_{G,i}(\mathbf{n}) \, c_G \, \max\!\left(0, \; \ln\dfrac{1 - y_{i,\text{bulk}}}{1 - \min(y_i^*(\mathbf{n}), 0.995)}\right) & (\text{Stefan-Flow High-Flux Mode})
  \end{cases}, \qquad c_G = \frac{P_{\text{system}}}{R T_{\text{air}}}$$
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
* **Ambipolar Electrolyte Diffusivity (`get_liquid_diffusivity`)**:
  Anchored to the Nernst–Haskell limiting ambipolar diffusivity $D_0(298.15\text{ K}) = \frac{R T}{F^2}\frac{|z_+|\lambda_+^0 \lambda_-^0}{|z_+|\lambda_+^0 + |z_-|\lambda_-^0}$ ($2.02\times 10^{-9}\text{ m}^2/\text{s}$ for $\text{H}_2\text{SO}_4$; speciation-weighted $1.75\text{–}2.55\times 10^{-9}\text{ m}^2/\text{s}$ for $\text{HF}$) and scaled via fractional Stokes–Einstein viscosity dependence:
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

### 3.6 Key Assumptions in the Linking-Scale Model
1. **0D Spatially Lumped (Uniform Film) Approximation**:
   In the laminar rotating-wafer regime ($\text{Re}_r < 2.5\times 10^5$), the Levich/Sparrow–Gregg gas boundary layer thickness $\delta_G(\omega)$ is independent of radial position $r$, making the evaporative flux $N_i$ uniform across the wafer surface.
2. **Isothermal Wafer & Film Assumption ($\text{Bi} \ll 0.1$)**:
   For a thin acid film ($\delta_L \sim 0.1\text{–}0.5\text{ mm}$, $k_L \approx 0.35\text{ W/(m}\cdot\text{K)}$) on an actively temperature-controlled silicon wafer chuck ($k_{\text{Si}} \approx 148\text{ W/(m}\cdot\text{K)}$), the thermal Biot number is:
   $$\text{Bi} = \frac{h_G \delta_L}{k_L} \sim 0.01 - 0.05 \ll 0.1$$
   and the vertical thermal diffusion time across the film is $\tau_{\text{th}} = \frac{\delta_L^2}{\alpha_L} \approx 0.45\text{ s} \ll \tau_{\text{evap}}$. Thus, $T_{\text{film}}(t) \approx T_{\text{system}} = \text{const}$ when the chuck is thermostatted.
3. **Post-Dispense / Post-Spreading Regime**:
   The ODE integration starts after the initial liquid dispense puddle has spread across the wafer to thickness $h_0$ (`thickness`), tracking the subsequent evaporative concentration transient.

---

## 4. Current Model Limitations & Future Roadmap

To guide ongoing research and future model extensions, the current limitations of the framework are summarized below:

1. **No Radial Hydrodynamic Film Drainage (Emslie–Bonner–Peck Spin-Off) Coupled in `linking_scale.py` Yet**:
   * *Current State*: `linking_scale.py` updates film thickness $\delta_L(t)$ solely from evaporative mass loss ($\delta_L(t) = \frac{m_L(t)}{\rho_L A_{\text{wafer}}}$). It does not yet subtract radial centrifugal liquid spin-off over the wafer edge ($\left.\frac{d\delta_L}{dt}\right|_{\text{spin}} = -\frac{2 \rho_L \omega^2 \delta_L^3}{3 \mu_L}$) or continuous top-center nozzle dispensing flowrate $Q_{\text{dispense}}(t)$.
   * *When It Matters*: At high $\text{RPM}$ ($> 500\text{ RPM}$) and large initial film thicknesses ($\delta_L > 0.2\text{ mm}$), centrifugal drainage thins the film faster than evaporation during the first few seconds (Meyerhofer, 1978).
2. **Isothermal Film Assumption (No Coupled Energy Balance ODE in `linking_scale.py`)**:
   * *Current State*: `linking_scale.py` holds $T_{\text{system}}$ constant during evaporation. While valid for a heated/thermostatted silicon chuck ($\text{Bi} \ll 0.1$), an **unheated (adiabatic) spin chuck** or a cold dispense onto a hot wafer experiences evaporative cooling ($-\Delta H_{\text{vap,H}_2\text{O}} N_{\text{H}_2\text{O}}$) and differential heat of dilution ($\Delta H_{\text{mix}}$).
   * *Next Step*: Couple the standalone `heat_transfer.py` module into a 3rd ODE for $\frac{dT_{\text{film}}}{dt}$ when simulating non-thermostatted chucks.
3. **0D Lumped Geometry vs. 1D Radial Variations ($r$-Dependence)**:
   * *Current State*: During continuous center dispensing or in the turbulent outer-rim regime ($\text{Re}_r \ge 2.5\times 10^5$), film thickness $\delta_L(r, t)$, radial velocity $u_r(r, z)$, and local mass transfer coefficient $k_G(r)$ vary with radius $r$, and Marangoni surface-tension gradients ($\frac{\partial \sigma}{\partial r} = \frac{\partial \sigma}{\partial w}\frac{\partial w}{\partial r} + \frac{\partial \sigma}{\partial T}\frac{\partial T}{\partial r}$) can drive radial rim ridges.
4. **Stefan-Flow High-Flux Correction (`use_stefan_flow` Option)**:
   * *Current State*: `linking_scale.py` now supports both the linear low-flux driving force (`use_stefan_flow=False`, default for backwards-compatibility) and the logarithmic Bird–Stewart–Lightfoot Stefan-flow high-flux factor $\ln\!\left(\frac{1 - y_{i,\text{bulk}}}{1 - y_i^*}\right)$ (`use_stefan_flow=True`). Multicomponent Maxwell–Stefan counter-diffusion coupling between simultaneous high-flux $\text{HF}$ and $\text{H}_2\text{O}$ vapor streams can be added for boiling-regime conditions.
5. **$\text{HF–H}_2\text{O}$ Anhydrous Liquid Polymerization ($(\text{HF})_n$ Chains Above $70\text{ wt\% HF}$)**:
   * *Current State*: Vapor-phase $\text{HF}$ oligomerization ($i=1, 2, 6, 8$ via Schotte, 1980 / Lee & Kim, 2001) and the full-range ($0\text{–}100\text{ wt\% HF}$) Gibbs–Duhem consistent Redlich–Kister VLE bridge are now implemented and validated against Munter et al. (1947), Brosheer et al. (1947), and Long et al. (1943). In the liquid phase above $70\text{ wt\% HF}$, neutral $\text{HF}$ forms hydrogen-bonded chain oligomers $(\text{HF})_n$ while ionic dissociation drops to $x_{\text{F}^-} \approx 3\times 10^{-8}$ in anhydrous $\text{HF}$ (Miki et al., 1990; Wang, Anderko & Young, 2002); explicit liquid-phase $(\text{HF})_n$ chain species can be added if spectroscopic liquid oligomer distributions above $70\text{ wt\%}$ are needed.

---

## 5. Validation Suite (`tests/`) & Generated Plots (`media/`)

All $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ and $\text{HF–H}_2\text{O}$ validation benchmarks have been implemented in modular scripts inside `acid_vle/tests/` that save their validation figures to `acid_vle/media/`:

| Test Script | Validations Included | Generated Figures in `media/` |
| :--- | :--- | :--- |
| `tests/test_vle_solver.py` | • $\text{H}_2\text{SO}_4$ $T\text{–}x\text{–}y$ boiling & dew curves at $1\text{ atm}$ vs. Abel (1946)<br>• Water partial pressure isotherms ($100\text{–}250^\circ\text{C}$) vs. Gmitro & Vermeulen (1964)<br>• $\text{H}_2\text{O}$ & $\text{H}_2\text{SO}_4$ partial pressures at $373.15\text{ K}$ & $473.15\text{ K}$ vs. Gmitro (1964) | `h2so4_txy_abel_validation.png`<br>`h2so4_txy_molefrac_validation.png`<br>`h2so4_water_partial_pressure_gmitro.png`<br>`h2so4_partial_pressures_373K_473K_gmitro.png` |
| `tests/test_activity.py` | • $\text{H}_2\text{SO}_4$ water activity coefficient $\gamma_w$ (apparent vs. true) at $80^\circ\text{C}$ vs. Table A<br>• Multi-temperature $\gamma_w$ ($0\text{–}330^\circ\text{C}$) isotherms, relative error, & 2D contour maps<br>• Stoichiometric mean ionic activity coefficient $\gamma_{\pm,\text{st}}$ vs. molality ($25^\circ\text{C}$) vs. Table 6 & Pitzer models | `h2so4_water_activity_80C_validation.png`<br>`h2so4_activity_coeff_isotherms.png`<br>`h2so4_activity_coeff_relative_error.png`<br>`h2so4_activity_coeff_contours.png`<br>`h2so4_gamma_pm_vs_molality.png`<br>`h2so4_gamma_pm_pitzer_comparison.png` |
| `tests/test_reaction.py` | • Full 8-species $\text{H}_2\text{SO}_4$ speciation profile across apparent $x_{\text{SO}_3} \in [0, 1]$ at $298.15\text{ K}$ (Que et al., 2011)<br>• Temperature sweep ($273\text{–}650\text{ K}$) at $80\text{ wt\%}$ & $96\text{ wt\%}$ reference comparison<br>• 2D $(T, \text{wt\%})$ equilibrium speciation heatmaps & cross-sections | `h2so4_speciation_vs_x_298K.png`<br>`h2so4_speciation_coupled_activity_298K.png`<br>`h2so4_equilibrium_vs_temp_log.png`<br>`h2so4_equilibrium_vs_temp_normalized.png`<br>`h2so4_equilibrium_vs_temp_linear.png`<br>`h2so4_speciation_96wt_exp_comparison.png`<br>`h2so4_heatmap_all_species_log.png`<br>`h2so4_heatmap_interactive_comparison.png` |
| `tests/test_properties.py` | • $\text{H}_2\text{SO}_4$ liquid density $\rho(\text{wt\%}, T)$ vs. Perry's Handbook table<br>• Sherwood number vs. RPM (Levich spinning disk vs. stationary diffusion limit)<br>• Damköhler ($\text{Da}$), Marangoni ($\text{Ma}$), and liquid Lewis ($\text{Le}$) numbers vs. $T$<br>• Centrifugal vs. Marangoni stress competition & instability analysis | `h2so4_density_perrys_validation.png`<br>`h2so4_mtc_sherwood_vs_rpm.png`<br>`h2so4_dimensionless_Da_Ma_Le.png`<br>`h2so4_marangoni_vs_centrifugal_stress.png` |
| `tests/test_linking_scale.py` | • $\text{H}_2\text{SO}_4$ liquid film thickness effect ($0.1\text{–}2.0\text{ mm}$) on drying time ($80 \to 96\text{ wt\%}$)<br>• Unified 4-panel 2D parametric heatmap dashboard: liquid $\text{H}_2\text{SO}_4\text{ wt\%}$, exhaust gas $\text{H}_2\text{SO}_4\text{ wt\%}$, liquid ionic conductivity $\kappa$ ($\text{S/m}$), and coupled trajectories<br>• Process time sensitivity heatmap across $(\text{RPM}, T_{\text{system}})$ | `h2so4_thickness_effect_evaporation.png`<br>`h2so4_evaporation_time_evolution.png`<br>`h2so4_parametric_dashboard_heatmaps.png`<br>`h2so4_temp_time_evaporation_map.png`<br>`h2so4_sensitivity_heatmap_rpm_temp.png` |
| `tests/test_hf_validations.py` | • **$\text{HF–H}_2\text{O}$ $1\text{ atm}$ Isobaric $T\text{–}x\text{–}y$ & $y\text{–}x$ Phase Diagram** ($0\text{–}100\text{ wt\% HF}$, maximum-boiling azeotrope at $38.26\text{ wt\% HF}, 112.0^\circ\text{C}$) vs. Munter, Aepli & Kossatz (1947) Table II, Vieweg (1963), and Miki et al. (1990)<br>• **$\text{HF}$ & $\text{H}_2\text{O}$ Partial Pressures** ($2\text{–}30\text{ wt\% HF}, 25\text{–}75^\circ\text{C}$) vs. Brosheer, Lenfesty & Elmore (1947) Table I<br>• **Full-Range Multi-Temperature Liquid Speciation** ($m_{\text{HF}}, m_{\text{H}^+}, m_{\text{F}^-}, m_{\text{HF}_2^-}, m_{\text{H}_2\text{F}_3^-}$ across $0.001\text{–}20\text{ mol/kg}$ and $273.15\text{–}473.15\text{ K}$, including non-monotonic $m_{\text{F}^-}$ peak) vs. Elmaazouzi et al. (2021) Table 7 & Braddy et al. (1994)<br>• **Species Activity Coefficients ($\gamma_i^{(m)}$), Stoichiometric Mean Ionic Activity Coefficient ($\gamma_{\pm,\text{st}}$), Osmotic Coefficient ($\phi$), & $\text{pH}$** vs. Elmaazouzi et al. (2021) Tables 4–6 & Hamer & Wu (1970)<br>• **Vapor-Phase $\text{HF}$ Association ($1/Z$ vs. $P$ & Oligomers $(\text{HF})_1, (\text{HF})_2, (\text{HF})_6, (\text{HF})_8$)** vs. Long, Hildebrand & Morrell (1943), Schotte (1980), Lee & Kim (2001), and Wang, Anderko & Young (2002) + **Gibbs–Duhem Area Consistency Test ($R < 10^{-4}$)**<br>• **Azeotrope Reversal in Isothermal Film Evaporation** (sub-azeotropic $10\text{–}30\text{ wt\% HF}$ concentrating upward vs. super-azeotropic $49\text{–}70\text{ wt\% HF}$ depleting downward toward $\sim 38\text{ wt\% HF}$, with Stefan-flow correction & Clough & Burgess 1993 benchmark) + **4-Panel $\text{HF}$ Parametric Heatmap Dashboard** | `hf_txy_munter_validation.png`<br>`hf_partial_pressures_brosheer.png`<br>`hf_speciation_elmaazouzi_validation.png`<br>`hf_activity_osmotic_pH_elmaazouzi.png`<br>`hf_vapor_association_gibbs_duhem.png`<br>`hf_azeotrope_evaporation_reversal.png`<br>`hf_parametric_heatmap_dashboard.png` |
| `tests/test_h2o2_validations.py` | • **$\text{H}_2\text{O}_2\text{–H}_2\text{O}$ Isothermal $P\text{–}x\text{–}y$ Total & Partial Pressures and $y\text{–}x$ Phase Equilibrium** ($44.5, 60.0, 75.0, 90.0, 105.0^\circ\text{C}$, $55$ points, total $P$ $\text{MAPE} = 0.25\%$, $y$ $\text{MAE} = 0.0010$) vs. Scatchard, Kavanagh & Ticknor (1952) Table I & Manatt & Manatt (2004)<br>• **Isobaric $T\text{–}x\text{–}y$ Phase Diagrams ($50\text{ mmHg}$ vacuum, $1\text{ atm}$, and $2.55\text{–}15.2\text{ bar}$), Pure $\text{H}_2\text{O}_2$ Saturation Pressure ($0\text{–}160^\circ\text{C}$), & VHP Condensate Enrichment** vs. Scatchard et al. (1952), Manatt & Manatt (2004) Table 6, Kuznetsov & Frolov (2006), Jildeh et al. (2019), Watling et al. (2002), and Merz et al. (EUCASS 2025)<br>• **Activity Coefficients ($\gamma_{\text{H}_2\text{O}}, \gamma_{\text{H}_2\text{O}_2}$), Gibbs–Duhem Area Consistency ($R < 10^{-4}$), Excess Thermodynamic Functions ($G^E, H^E$ at $0^\circ\text{C}$ & $25^\circ\text{C}$, $T S^E$, Excess Volume $V^E$), & Dilute-Limit Henry's Law Constant ($K_H$)** vs. Giguère et al. (1955, 1958), O'Sullivan et al. (1996), and Huang & Chen (2010)<br>• **Liquid Density ($0\text{–}96^\circ\text{C}$), 6-Species Weak-Acid & Autoprotolysis Speciation ($[\text{HO}_2^-]$ peak at $65\text{ wt\%}$), True vs. Apparent Glass-Electrode $\text{pH}$, & Viscosity/$C_p$** vs. Easton, Mitchell & Wynne-Jones (1952), Huckaba & Keyes (1948), Inczédy & Erdey (1962) Table 1, Evans & Uri (1949), Kosinski et al. (2007), and Phibbs & Giguère (1951)<br>• **Isothermal Rotating-Wafer $\text{H}_2\text{O}_2$ Film Evaporation ($30 \to 75\text{ wt\%}$), Simultaneous Co-Evaporation + Thermal Decomposition Kinetics, & 2D $(T, \text{RPM})$ Operating Dashboard** vs. Foustoukos et al. (2011) Table 2 & Lin et al. (1991) | `h2o2_vle_scatchard_manatt_validation.png`<br>`h2o2_txy_isobaric_phase_diagram.png`<br>`h2o2_activity_excess_functions_giguere.png`<br>`h2o2_density_speciation_pH_validation.png`<br>`h2o2_wafer_evaporation_and_dashboard.png` |

---

## 6. References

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
