# Acid-Water Iso-Fugacity VLCE & Film Evaporation Model (`acid_vle`)

A thermodynamic and mass-transfer simulation package for concentrated aqueous acid systems ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ and $\text{HF–H}_2\text{O}$). The model couples **liquid-phase chemical speciation**, **Electrolyte-NRTL (eNRTL) + Pitzer-Debye-Hückel (PDH) + Born activity coefficients**, **Peng-Robinson Equation of State (PR-EOS)** vapor-phase fugacity coefficients, an **implicit nonlinear iso-fugacity flash/bubble-point solver**, and an **implicit stiff ODE (BDF / Radau IIA) film evaporation solver**.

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
  * Added true speciated **liquid electrical (ionic) conductivity** $\kappa(w, T)$ (`get_liquid_ionic_conductivity` in `properties.py`) using viscosity-corrected Nernst–Einstein ionic mobilities for $\text{H}_3\text{O}^+$, $\text{H}_5\text{O}_2^+$, $\text{HSO}_4^-$, and $\text{SO}_4^{2-}$ (or $\text{H}^+$, $\text{F}^-$, $\text{HF}_2^-$, $\text{H}_2\text{F}_3^-$ for $\text{HF}$).
  * Refactored `comp_data` in `constants.py` into a modular acid registry (`MW`, `mol_weight`, `dif_vol`, `Tc`, `Pc`, `omega`) so new acids can be added without modifying solver logic.
  * Removed broken 3D projection calls (`projection="3d"`) in `tests/test_linking_scale.py` and added a unified 4-panel 2D parametric heatmap dashboard (`media/h2so4_parametric_dashboard_heatmaps.png`) covering liquid acid $\text{wt\%}$, exhaust gas acid $\text{wt\%}$, and liquid ionic conductivity $\kappa$ ($\text{S/m}$) across $(\text{Time}, \text{Temperature})$.

### 1.2 Implicit Nonlinear Iso-Fugacity VLCE Flash Solver (`vle_solver.py`)
* **Replaced Heuristic $K$-Value Relaxation with Implicit Root Finding (`scipy.optimize.root`)**:
  * Removed the manual fixed-point substitution loop and ad-hoc step-damping (`alpha = 1.0, 0.5, 0.25`) in `run_vlce_flash_calculation`.
  * Formulated the coupled iso-fugacity condition ($f_i^V = f_i^L$) and Rachford-Rice phase-split equation in logarithmic $K$-space ($\mathbf{u} = \ln \mathbf{K}$), solved implicitly via Powell's hybrid method (`'hybr'`) with Levenberg-Marquardt (`'lm'`) fallback.

### 1.3 Thermodynamic & Iso-Fugacity Model Corrections (`vle_solver.py`, `reaction.py`)
* **True Free-Species Mole Fractions in Liquid Fugacity**:
  * Updated liquid fugacity calculations ($f_i^L = x_{i,\text{free}} \, \gamma_i \, P_i^{\text{sat}}(T)$) to use the **true equilibrium mole fractions of undissociated molecules** (`x_speciation[0]` for free $\text{H}_2\text{O}$ and `x_speciation[1]` for undissociated $\text{H}_2\text{SO}_4$ or $\text{HF}$) rather than stoichiometric/apparent mole fractions.
* **Consistent Non-Ideal Vapor Fugacity ($\hat{\phi}_i^V$) in $T\text{–}x\text{–}y$ Diagrams**:
  * Updated `solve_bubble_point_temperature` to refine $\mathbf{y}$ and $\hat{\phi}_i^V(T, P, \mathbf{y})$ self-consistently and return `(T_bub, y_equil)` directly to `generate_Txy_diagram`, removing the duplicate ideal-gas ($\hat{\phi}_i^V = 1$) vapor composition recalculation.
* **Molality-Basis Normalization for $\text{HF–H}_2\text{O}$ Speciation (`reaction.py`)**:
  * `calculate_hf_equilibrium` now automatically scales arbitrary input mole ratios $(n_{\text{HF}}, n_{\text{H}_2\text{O}})$ to the molality reference scale ($m_{\text{H}_2\text{O,ref}} = \frac{1000}{18.015} \approx 55.5093\text{ mol/kg H}_2\text{O}$) required by the temperature-dependent equilibrium constants $K_1, K_2, K_3$ (Elmaazouzi et al., 2021), and scales the converged species amounts back to the input basis.
  * Added support for optional non-ideal activity-coefficient coupling (`gamma_array`) in both `calculate_sulfuric_equilibrium` and `calculate_hf_equilibrium`.

### 1.4 Bug Fixes Across Supporting Modules
* **Unit Consistency (`properties.py`, `utils.py`, `vle_solver.py`)**:
  * Added `MW_HF = 20.006` ($\text{g/mol}$) to `properties.py` so `solve_bubble_point_temperature` and `generate_Txy_diagram` no longer mix `mol_weight_hf` in $\text{kg/mol}$ (`0.020006`) with `MW_H2O` in $\text{g/mol}$ (`18.015`).
  * Fixed `h2so4_mole_fraction` in `utils.py` to use consistent $\text{kg/mol}$ molar masses (`mol_weight_h2so4`, `mol_weight_hf`, `mol_weight_h2o`) when computing absolute moles from mass in $\text{kg}$.
* **Model-Specific Liquid Density & Critical Properties (`properties.py`, `activity_eNRTL_and_PDH.py`, `vle_solver.py`)**:
  * Added `calculate_hf_density(wt_percent, temperature_kelvin)` in `properties.py` and updated `eNRTL_activity_coefficients` to use it when `model='HF'`.
  * Updated `initial_condition` and `run_vlce_flash_calculation` to dynamically select critical parameters (`Tc`, `Pc`, `omega`) from `comp_data[model]`.
  * Fixed the undefined `V_F_guess` `NameError` fallback in `run_vlce_flash_calculation`.
* **Mass Transfer & Diffusion Correlations (`mass_transfer.py`, `constants.py`)**:
  * Defined Fuller-Schettler-Giddings diffusion volumes `dif_vol = np.array([20.1, 51.96, 12.7])` for $[\text{Air}, \text{H}_2\text{SO}_4, \text{H}_2\text{O}]$ in `constants.py`.
  * Fixed `dif_vol[2]` indexing for water in `D_ij` and replaced bitwise XOR (`^`) with exponentiation (`**`) in the turbulent spinning-disk Sherwood correlation.
* **Water Antoine Equation (`vapour_pressure.py`)**:
  * Fixed `antoine_pressure_H2O` to use subtraction (`8.14019 - 1810.94 / (T_C + 244.485)`) and base-10 exponentiation (`10 ** log10_P_mmHg`).
* **Import Resolution (`linking_scale.py`)**:
  * Fixed imports of `water_mole_fraction` and `h2so4_mole_fraction` to import from `utils` instead of `properties`.

---

## 2. Mathematical Formulations

### 2.1 Iso-Fugacity Phase Equilibrium Criterion

At vapor-liquid-chemical equilibrium (VLCE), each volatile molecular component $i \in \{\text{Acid}, \, \text{H}_2\text{O}\}$ must have equal fugacity in the vapor ($V$) and liquid ($L$) phases:

$$f_i^V(T, P, \mathbf{y}) = f_i^L(T, P, \mathbf{x})$$

* **Vapor-Phase Fugacity**:
  $$f_i^V(T, P, \mathbf{y}) = y_i \, \hat{\phi}_i^V(T, P, \mathbf{y}) \, P$$
  where $y_i$ is the vapor mole fraction and $\hat{\phi}_i^V$ is the partial fugacity coefficient computed from the **Peng-Robinson Equation of State (PR-EOS)**.

* **Liquid-Phase Fugacity**:
  $$f_i^L(T, P, \mathbf{x}) = x_{i,\text{free}}(\mathbf{x}, T) \, \gamma_i(\mathbf{x}_{\text{spec}}, T) \, P_i^{\text{sat}}(T)$$
  where:
  * $x_{i,\text{free}}$ is the **true equilibrium mole fraction of free undissociated molecular species $i$** in the liquid mixture after chemical speciation,
  * $\gamma_i$ is the asymmetric mole-fraction activity coefficient of molecular species $i$ from the **eNRTL + PDH + Born** electrolyte model,
  * $P_i^{\text{sat}}(T)$ is the pure-component saturation vapor pressure at temperature $T$.

---

### 2.2 Liquid-Phase Chemical Speciation (`reaction.py`)

#### A. Sulfuric Acid–Water System ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}$)
The liquid phase contains $N_s = 8$ species:
$$\mathcal{S}_{\text{H}_2\text{SO}_4} = \{\text{H}_2\text{O}, \, \text{H}_2\text{SO}_4, \, \text{H}_3\text{O}^+, \, \text{HSO}_4^-, \, \text{SO}_4^{2-}, \, \text{H}_5\text{O}_2^+, \, \text{SO}_3, \, \text{H}_2\text{S}_2\text{O}_7\}$$

governed by 5 independent chemical equilibria:
1. $\text{H}_2\text{SO}_4 + \text{H}_2\text{O} \rightleftharpoons \text{HSO}_4^- + \text{H}_3\text{O}^+ \qquad (K_1)$
2. $\text{HSO}_4^- + \text{H}_2\text{O} \rightleftharpoons \text{SO}_4^{2-} + \text{H}_3\text{O}^+ \qquad (K_2)$
3. $\text{H}_3\text{O}^+ + \text{H}_2\text{O} \rightleftharpoons \text{H}_5\text{O}_2^+ \qquad (K_3)$
4. $\text{SO}_3 + \text{H}_2\text{O} \rightleftharpoons \text{H}_2\text{SO}_4 \qquad (K_4)$
5. $\text{SO}_3 + \text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_2\text{S}_2\text{O}_7 \qquad (K_5)$

with temperature-dependent equilibrium constants $\ln K_r(T) = A_r + \frac{B_r}{T}$ (with suppression factor $\alpha_{\text{supp}}$ on $K_1$). Defining logarithmic species mole numbers $w_k = \ln n_k$ and mole fractions $x_k = \frac{n_k}{\sum_j n_j}$, the 8-dimensional nonlinear system solved by `root` is:

$$\begin{aligned}
\ln a_{\text{HSO}_4^-} + \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{H}_2\text{SO}_4} - \ln a_{\text{H}_2\text{O}} - \ln K_1 &= 0 \\
\ln a_{\text{SO}_4^{2-}} + \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{HSO}_4^-} - \ln a_{\text{H}_2\text{O}} - \ln K_2 &= 0 \\
\ln a_{\text{H}_5\text{O}_2^+} - \ln a_{\text{H}_3\text{O}^+} - \ln a_{\text{H}_2\text{O}} - \ln K_3 &= 0 \\
\ln a_{\text{H}_2\text{SO}_4} - \ln a_{\text{SO}_3} - \ln a_{\text{H}_2\text{O}} - \ln K_4 &= 0 \\
\ln a_{\text{H}_2\text{S}_2\text{O}_7} - \ln a_{\text{SO}_3} - \ln a_{\text{H}_2\text{SO}_4} - \ln K_5 &= 0 \\
\left(n_{\text{H}_2\text{SO}_4} + n_{\text{HSO}_4^-} + n_{\text{SO}_4^{2-}} + n_{\text{SO}_3} + 2 n_{\text{H}_2\text{S}_2\text{O}_7}\right) - n_{\text{S}}^{\text{init}} &= 0 \\
\left(2 n_{\text{H}_2\text{O}} + 2 n_{\text{H}_2\text{SO}_4} + 3 n_{\text{H}_3\text{O}^+} + n_{\text{HSO}_4^-} + 5 n_{\text{H}_5\text{O}_2^+} + 2 n_{\text{H}_2\text{S}_2\text{O}_7}\right) - n_{\text{H}}^{\text{init}} &= 0 \\
\left(n_{\text{H}_3\text{O}^+} + n_{\text{H}_5\text{O}_2^+}\right) - \left(n_{\text{HSO}_4^-} + 2 n_{\text{SO}_4^{2-}}\right) &= 0
\end{aligned}$$

where $a_k = x_k \gamma_k$.

#### B. Hydrogen Fluoride–Water System ($\text{HF–H}_2\text{O}$)
The liquid phase contains $N_s = 6$ species (Elmaazouzi et al., 2021):
$$\mathcal{S}_{\text{HF}} = \{\text{H}_2\text{O}, \, \text{HF}, \, \text{H}^+, \, \text{F}^-, \, \text{HF}_2^-, \, \text{H}_2\text{F}_3^-\}$$

governed by 3 molality-scale chemical equilibria ($T_0 = 298.15\text{ K}$):
1. $\text{HF} \rightleftharpoons \text{H}^+ + \text{F}^- \qquad (K_1)$
2. $\text{HF} + \text{F}^- \rightleftharpoons \text{HF}_2^- \qquad (K_2)$
3. $\text{HF} + \text{HF}_2^- \rightleftharpoons \text{H}_2\text{F}_3^- \qquad (K_3)$

$$\ln K_r(T) = \ln K_r(T_0) + K_{b,r}\!\left(\frac{1}{T} - \frac{1}{T_0}\right) + K_{c,r}\!\left(\ln\frac{T}{T_0} + \frac{T_0}{T} - 1\right)$$

Given arbitrary feed mole amounts $(n_{\text{HF}}^{\text{init}}, n_{\text{H}_2\text{O}}^{\text{init}})$, the initial HF molality is scaled to $1\text{ kg}$ of water ($m_{\text{H}_2\text{O}}^{\text{ref}} = \frac{1000}{18.015} = 55.5093\text{ mol/kg}$):
$$m_{\text{HF}}^{\text{init}} = n_{\text{HF}}^{\text{init}} \frac{m_{\text{H}_2\text{O}}^{\text{ref}}}{n_{\text{H}_2\text{O}}^{\text{init}}}$$
and solved for $\mathbf{m} = [m_{\text{HF}}, \, m_{\text{H}^+}, \, m_{\text{F}^-}, \, m_{\text{HF}_2^-}, \, m_{\text{H}_2\text{F}_3^-}]^\top$ subject to fluorine conservation and electroneutrality:
$$\begin{aligned}
m_{\text{HF}} + m_{\text{F}^-} + 2 m_{\text{HF}_2^-} + 3 m_{\text{H}_2\text{F}_3^-} &= m_{\text{HF}}^{\text{init}} \\
m_{\text{H}^+} - \left(m_{\text{F}^-} + m_{\text{HF}_2^-} + m_{\text{H}_2\text{F}_3^-}\right) &= 0
\end{aligned}$$

---

### 2.3 Electrolyte Activity Coefficient Model (`activity_eNRTL_and_PDH.py`, `activity_eNRTL.py`, `activity_PDH.py`)

The total liquid-phase activity coefficient for species $i$ combines short-range local composition (eNRTL), long-range electrostatic Pitzer-Debye-Hückel (PDH), Born solvation, and middle-range ionic interaction terms:

$$\ln \gamma_i = \ln \gamma_i^{\text{eNRTL}} + \ln \gamma_i^{\text{PDH}} + \ln \gamma_i^{\text{Born}} + \ln \gamma_i^{\text{mid}}$$

1. **Short-Range Local Composition ($\ln \gamma_i^{\text{eNRTL}}$)**:
   Uses charge-weighted effective mole fractions $X_k = \frac{C_k x_k}{\sum_j C_j x_j}$ ($C_k = |z_k|$ for ions, $1$ for molecules), binary interaction parameters $\tau_{ij}(T) = \tau_{1,ij} + \frac{\tau_{2,ij}}{T} + \tau_{3,ij}\!\left(\frac{T_{\text{ref}} - T}{T} + \ln\frac{T}{T_{\text{ref}}}\right)$, and Boltzmann factors $G_{ij} = \exp(-\alpha_{ij} \tau_{ij})$.
2. **Long-Range Pitzer-Debye-Hückel ($\ln \gamma_i^{\text{PDH}}$)**:
   With mole-fraction ionic strength $I_x = \frac{1}{2}\sum_k x_k z_k^2$ and Debye-Hückel parameter $A_\phi$:
   $$A_\phi = \frac{1}{3}\left(\frac{2\pi N_A}{v_{\text{mix}}}\right)^{1/2} \left(\frac{e^2}{4\pi \varepsilon_0 \varepsilon_{\text{mix}} k_B T}\right)^{3/2}$$
   $$\ln \gamma_m^{\text{PDH}} = -\frac{2 A_\phi I_x^{3/2}}{1 + \rho I_x^{1/2}}, \qquad \ln \gamma_{\text{ion}}^{\text{PDH}} = -A_\phi z_i^2 \left[\frac{I_x^{1/2}}{1 + \rho I_x^{1/2}} + \frac{2}{\rho}\ln\!\left(1 + \rho I_x^{1/2}\right)\right]$$
   where $\rho = 14.9$.
3. **Born & Multi-Regime Solvation / Autoprotolysis Corrections (`activity_eNRTL_and_PDH.py`)**:
   * **Aqueous Infinite-Dilution Reference Normalization for Ions**:
     In the raw local-composition eNRTL equations, ionic partial molar excess Gibbs energies do not vanish as $x_{\text{H}_2\text{O}} \to 1$ ($\ln \gamma_{\text{H}_3\text{O}^+}^{\text{lc},\infty} = \ln \gamma_{\text{HSO}_4^-}^{\text{lc},\infty} = -6.508$ at $298.15\text{ K}$). Subtracting the pure-water infinite-dilution reference state:
     $$\ln \gamma_i^{\text{lc},*} = \ln \gamma_i^{\text{lc}}(\mathbf{x}, T) - \ln \gamma_i^{\text{lc}}(\mathbf{x}_w^\infty, T) \qquad \forall i \in \text{ions}$$
     ensures $\gamma_i^* \to 1$ as $x_{\text{H}_2\text{O}} \to 1$, consistent with the Pitzer-Debye-Hückel reference state and the rational-to-molal conversion $\gamma_\pm^{(m)} = \left(\gamma_{\text{H}_3\text{O}^+}^* \gamma_{\text{HSO}_4^-}^* \gamma_{\text{SO}_4^{2-}}^*\right)^{1/3} x_{\text{H}_2\text{O}}$.
   * **Why Water Activity Diverged Above $x_{\text{H}_2\text{SO}_4} = 0.5$ ($>84.5\text{ wt\%}$) & Mathematical Resolution**:
     At $x_a = 0.5$ ($1:1$ molar ratio of $\text{H}_2\text{SO}_4 : \text{H}_2\text{O}$, or $84.48\text{ wt\%}$), the liquid crosses the stoichiometric equivalence point of $\text{H}_2\text{SO}_4 + \text{H}_2\text{O} \rightleftharpoons \text{H}_3\text{O}^+ + \text{HSO}_4^-$. Below $x_a = 0.5$, water is the solvent ($x_{\text{H}_2\text{SO}_4,\text{true}} \approx 0$) and mole-fraction ionic strength $I_x$ increases from $0$ to $0.45$. Above $x_a = 0.5$, stoichiometric water is depleted, so ions reassociate into molecular $\text{H}_2\text{SO}_4$ ($x_{\text{H}_2\text{SO}_4,\text{true}} \approx 2x_a - 1 \to 1$) while $I_x \to 0$. A single middle-range correction proportional only to $I_x$ collapses to zero as $x_a \to 1$, and because `('H2O', 'H2SO4')` binary parameters were zero in Table 9, $\ln \gamma_{\text{H}_2\text{O}}^{\text{lc}} \to 0$ ($\gamma_{\text{H}_2\text{O},\text{true}} \to 1$) as $x_a \to 1$. Furthermore, near the azeotrope ($x_a \in [0.94, 0.99]$), unbuffered speciation gives $x_{\text{H}_2\text{O},\text{true}} \propto (1 - x_a)^2$, causing $\gamma_{w,\text{app}} = \gamma_{w,\text{true}} \frac{x_{w,\text{true}}}{1 - x_a} \propto (1 - x_a) \to 0$ unless sulfuric acid autoprotolysis ($2\text{H}_2\text{SO}_4 \rightleftharpoons \text{H}_3\text{O}^+ + \text{HSO}_4^- + \text{SO}_3/\text{H}_2\text{S}_2\text{O}_7$) is accounted for.
   * **Multi-Regime Solvation & Autoprotolysis Formulation**:
     $$d(w) = \frac{1}{1 + \exp[-0.2(w - 40.0)]}, \qquad \Delta\frac{1}{T} = \frac{1}{T} - \frac{1}{298.15}$$
     $$\begin{aligned}
     \ln \gamma_{\text{H}_2\text{O}}^{\text{mid}} &= \underbrace{\left(c_{I,0} + c_{I,T}\Delta\frac{1}{T}\right) I_x \, d(w)}_{\text{Ion-hydration middle range }(x_a < 0.5)} + \underbrace{\left(c_{Ia,0} + c_{Ia,T}\Delta\frac{1}{T}\right) I_x \, x_{\text{H}_2\text{SO}_4}}_{\text{Ion–acid cross-interaction }(0.5 \le x_a \le 0.85)} \\
     &\quad + \underbrace{\left(c_{a,0} + c_{a,T}\Delta\frac{1}{T}\right) x_{\text{H}_2\text{SO}_4}^3}_{\text{Molecular }\text{H}_2\text{O–H}_2\text{SO}_4\text{ solvation }(x_a > 0.7)} + \underbrace{\ln\!\left[1 + \left(\frac{x_{\text{auto}} \, x_{\text{H}_2\text{SO}_4}^2}{x_{w,\text{unbuffered}}}\right)^2\right]}_{\text{Autoprotolysis buffer near azeotrope }(x_a \to 1)}
     \end{aligned}$$
     where $x_{w,\text{unbuffered}} = \max\!\left(0.5(1 - x_{\text{H}_2\text{SO}_4}), \, 10^{-6}\right)$ and the 7 parameters were regressed via Nelder-Mead minimization of the MSE against experimental $\ln \gamma_w$ data ($x_a \in [0.05, 0.99]$, $T \in [25^\circ\text{C}, 250^\circ\text{C}]$):
     * $c_{I,0} = 2.7472$, $c_{I,T} = 807.96\text{ K}$
     * $c_{Ia,0} = 10.3518$, $c_{Ia,T} = 8048.63\text{ K}$
     * $c_{a,0} = -2.3390$, $c_{a,T} = -1466.76\text{ K}$
     * $x_{\text{auto}} = 0.02147$ (intrinsic self-dissociation buffer near anhydrous $\text{H}_2\text{SO}_4$)

---

### 2.4 Vapor-Phase Peng-Robinson Equation of State (`properties.py`)

For pure component $i$ with critical properties $(T_{c,i}, P_{c,i}, \omega_i)$:
$$m_i = 0.37464 + 1.54226\omega_i - 0.26992\omega_i^2, \qquad \alpha_i(T) = \left[1 + m_i\!\left(1 - \sqrt{T / T_{c,i}}\right)\right]^2$$
$$a_i(T) = 0.45724 \frac{R^2 T_{c,i}^2}{P_{c,i}} \alpha_i(T), \qquad b_i = 0.07780 \frac{R T_{c,i}}{P_{c,i}}$$

Using van der Waals one-fluid mixing rules with binary interaction parameter $k_{ij}$:
$$a_{\text{mix}} = \sum_i \sum_j y_i y_j \sqrt{a_i a_j}(1 - k_{ij}), \qquad b_{\text{mix}} = \sum_i y_i b_i$$
$$A = \frac{a_{\text{mix}} P}{R^2 T^2}, \qquad B = \frac{b_{\text{mix}} P}{R T}$$

The vapor compressibility factor $Z$ is the largest real root of:
$$Z^3 - (1 - B)Z^2 + (A - 2B - 3B^2)Z - (AB - B^2 - B^3) = 0$$
and the partial fugacity coefficient $\hat{\phi}_i^V$ is:
$$\ln \hat{\phi}_i^V = \frac{b_i}{b_{\text{mix}}}(Z - 1) - \ln(Z - B) - \frac{A}{2\sqrt{2}B}\left(\frac{2\sum_j y_j a_{ij}}{a_{\text{mix}}} - \frac{b_i}{b_{\text{mix}}}\right)\ln\!\left[\frac{Z + (1 + \sqrt{2})B}{Z + (1 - \sqrt{2})B}\right]$$

---

### 2.5 Implicit Nonlinear VLCE Flash Formulation (`vle_solver.py`)

Given overall feed mole fractions $\mathbf{z} = [z_{\text{acid}}, z_{\text{H}_2\text{O}}]^\top$ at $(T, P)$, the solver seeks the logarithmic equilibrium ratios $\mathbf{u} = [\ln K_{\text{acid}}, \, \ln K_{\text{H}_2\text{O}}]^\top$:

1. Recover $\mathbf{K} = \exp(\mathbf{u})$ and solve the **Rachford-Rice equation** for the vapor phase fraction $\psi = V / F \in [0, 1]$:
   $$\sum_{i=1}^{2} \frac{z_i (K_i - 1)}{1 + \psi (K_i - 1)} = 0$$
2. Compute apparent liquid and vapor mole fractions:
   $$x_i = \frac{z_i}{1 + \psi (K_i - 1)}, \qquad y_i = K_i x_i$$
3. Evaluate liquid fugacities $f_i^L(\mathbf{x}, T, P)$ and vapor fugacity coefficients $\hat{\phi}_i^V(\mathbf{y}, T, P)$ to obtain the thermodynamic $K$-values:
   $$K_i^{\text{thermo}}(\mathbf{u}) = \frac{f_i^L(\mathbf{x}, T, P)}{x_i \, \hat{\phi}_i^V(\mathbf{y}, T, P) \, P} = \left(\frac{x_{i,\text{free}}}{x_i}\right) \frac{\gamma_i P_i^{\text{sat}}(T)}{\hat{\phi}_i^V(\mathbf{y}, T, P) \, P}$$
4. Solve the implicit nonlinear residual system $\mathbf{R}(\mathbf{u}) = \mathbf{0}$ using `scipy.optimize.root`:
   $$\mathbf{R}(\mathbf{u}) = \mathbf{u} - \ln \mathbf{K}^{\text{thermo}}(\mathbf{u}) = \mathbf{0} \iff f_i^V = f_i^L$$

---

### 2.6 Implicit BDF / Radau Film Evaporation & Two-Film Mass Transfer (`linking_scale.py`, `mass_transfer.py`, `properties.py`)

For a liquid film of interfacial area $A$ with molar inventory $\mathbf{n}(t) = [n_{\text{acid}}(t), \, n_{\text{H}_2\text{O}}(t)]^\top$, the instantaneous acid weight percentage and liquid film thickness $\delta_L(t)$ are:

$$w_{\text{acid}}(\mathbf{n}) = \frac{n_{\text{acid}} M_{\text{acid}}}{n_{\text{acid}} M_{\text{acid}} + n_{\text{H}_2\text{O}} M_{\text{H}_2\text{O}}} \times 100, \qquad \delta_L(\mathbf{n}) = \frac{n_{\text{acid}} M_{\text{acid}} + n_{\text{H}_2\text{O}} M_{\text{H}_2\text{O}}}{\rho_L(w_{\text{acid}}, T) \, A_{\text{wafer}}}$$

#### A. Gas-Phase Mass Transfer Coefficient ($k_{G,i}$)
Binary gas-phase diffusivities $D_{ij}$ ($\text{m}^2/\text{s}$) are calculated from the **Fuller–Schettler–Giddings** correlation:
$$D_{ij} = \frac{10^{-7} \, T^{1.75} \left(\frac{1}{M_i} + \frac{1}{M_j}\right)^{1/2}}{(P / 101325) \left(v_i^{1/3} + v_j^{1/3}\right)^2}$$
and combined via **Blanc's law** for mixture diffusivity $D_{i,\text{mix}}$:
$$D_{i,\text{mix}} = \frac{1 - y_i}{\sum_{j \neq i} \frac{y_j}{D_{ij}}}$$

Using the true gas film density $\rho_g = \frac{P M_{\text{air}}}{R T_{\text{film}}}$ and Sutherland dynamic viscosity $\mu_g(T_{\text{film}})$ ($\nu_g = \mu_g / \rho_g$), with rotational Reynolds number $\text{Re}_r = \frac{\omega R_{\text{wafer}}^2}{\nu_g}$ and Schmidt number $\text{Sc}_i = \frac{\nu_g}{D_{i,\text{mix}}}$, the rotating-wafer gas-phase mass transfer coefficient (`mode="spinning_wafer"`) is:
$$k_{G,i} = \sqrt{k_{G,0}^2 + k_{G,\text{rot}}^2}, \qquad k_{G,0} = \frac{8}{\pi}\frac{D_{i,\text{mix}}}{d}$$
$$k_{G,\text{rot}} = \begin{cases}
0.6205 \, D_{i,\text{mix}}^{2/3} \, \nu_g^{-1/6} \, \omega^{1/2} & \text{laminar spinning wafer } (\text{Re}_r < 2.5 \times 10^5, \text{ Sparrow \& Gregg / Levich}) \\[8pt]
0.015 \, \text{Re}_r^{0.8} \, \text{Sc}_i^{1/3} \dfrac{D_{i,\text{mix}}}{R_{\text{wafer}}} & \text{turbulent spinning wafer } (\text{Re}_r \ge 2.5 \times 10^5, \text{ Dorfman / Kreith})
\end{cases}$$

#### B. Liquid-Phase Electrolyte Mass Transfer ($k_{L,i}$) & Two-Film Coupling ($K_{G,i}$)
In concentrated $\text{H}_2\text{SO}_4$, liquid viscosity increases by an order of magnitude ($\mu_L \sim 10\text{–}25\text{ mPa}\cdot\text{s}$), reducing liquid-phase ambipolar/molecular diffusivity $D_L(w, T)$ (modeled via Nernst–Haskell limiting ionic diffusivity $D_0(298\text{ K}) = 2.02\times 10^{-9}\text{ m}^2/\text{s}$ and Stokes–Einstein scaling):
$$D_L(w, T) = D_0(298\text{ K}) \left(\frac{T}{298.15}\right) \left(\frac{\mu_{\text{H}_2\text{O}}(298\text{ K})}{\mu_L(w, T)}\right)^{0.85}$$
The liquid-side mass transfer coefficient $k_{L,i}$ combines thin-film conduction across $\delta_L(t)/2$ with Levich liquid-film rotation:
$$k_{L,i} = \sqrt{\left(\frac{2 D_L}{\delta_L(t)}\right)^2 + \left(0.6205 \, D_L^{2/3} \, \nu_L^{-1/6} \, \omega^{1/2}\right)^2}$$
Coupling gas and liquid resistances via **Two-Film Theory** yields the overall gas-side mass transfer coefficient $K_{G,i}$:
$$\frac{1}{K_{G,i}} = \frac{1}{k_{G,i}} + \frac{m_i}{k_{L,i}}, \qquad m_i = \left(\frac{y_i^*}{x_i}\right)\left(\frac{c_G}{c_L}\right)$$
where $m_i$ is the dimensionless interfacial partition slope.

#### C. Liquid Electrical (Ionic) Conductivity ($\kappa$)
The electrical conductivity $\kappa(w, T)$ ($\text{S/m}$) of the evaporating acid film is computed directly from the true equilibrium ion concentrations $c_k = c_{\text{tot}} \, x_{\text{spec},k}$ ($\text{mol/m}^3$) and Walden viscosity-corrected molar ionic conductivities $\lambda_k(w, T)$:
$$\kappa(w, T) = \sum_{k \in \text{ions}} z_k^2 \, c_k(w, T) \, \tilde{\lambda}_k^0 \left(\frac{\mu_{\text{ref}}}{\mu_L(w, T)}\right)^{0.72} \left[1 + 0.015(T - 298.15)\right]$$
This captures the classic non-monotonic conductivity behavior of $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ (peaking near $30\text{ wt\%}$ due to high $\text{H}_3\text{O}^+$ Grotthuss mobility, decreasing between $80 \to 96\text{ wt\%}$ as viscosity rises and free water is depleted).

#### D. Stiff ODE System & Isothermal Film Justification
The molar evaporation flux of component $i$ from the liquid interface into the bulk gas is:
$$N_i(\mathbf{n}) = K_{G,i} \frac{P_{\text{system}}}{R T_{\text{air}}} \max\!\left(0, \; y_i^*(\mathbf{n}) - y_{i,\text{bulk}}\right)$$
where $y_i^*(\mathbf{n}) = \frac{f_i^L(\mathbf{n}, T_{\text{system}}, P_{\text{system}})}{\hat{\phi}_i^V P_{\text{system}}}$ is the interfacial equilibrium gas mole fraction. The resulting stiff ODE system:
$$\frac{d\mathbf{n}}{dt} = \begin{bmatrix} -A \, N_{\text{acid}}(\mathbf{n}) \\ -A \, N_{\text{H}_2\text{O}}(\mathbf{n}) \end{bmatrix}$$
is integrated implicitly using `method='BDF'` or `method='Radau'`.

> **Note on the Isothermal Film Assumption on a Rotating Silicon Wafer**:
> For a thin liquid film ($\delta_L \sim 0.05\text{–}0.5\text{ mm}$) on a temperature-controlled rotating silicon chuck ($k_{\text{Si}} \approx 148\text{ W/(m}\cdot\text{K)}$, $k_L \approx 0.35\text{ W/(m}\cdot\text{K)}$, convective gas $h_G \sim 10\text{–}40\text{ W/(m}\cdot\text{K)}$), the thermal **Biot number** across the liquid film is:
> $$\text{Bi} = \frac{h_{\text{eff}} \, \delta_L}{k_L} \sim 0.01 - 0.05 \ll 0.1$$
> and the cross-film thermal diffusion timescale is $\tau_{\text{th}} = \frac{\delta_L^2}{\alpha_L} \approx \frac{(2.5\times 10^{-4})^2}{1.4\times 10^{-7}} \approx 0.45\text{ s}$ (compared to evaporation timescales of minutes). Therefore, when the wafer chuck is actively heated/thermostatted, the **0D isothermal model is an excellent physical approximation**. A standalone `heat_transfer.py` module is provided for future non-isothermal/adiabatic chuck extensions.

---

## 3. Validation Suite (`tests/`) & Generated Plots (`media/`)

All $\text{H}_2\text{SO}_4\text{–H}_2\text{O}$ validation benchmarks from `h2so4_vle.ipynb` have been refactored into modular scripts inside `acid_vle/tests/` that save their validation figures to `acid_vle/media/`:

| Test Script | Validations Included | Generated Figures in `media/` |
| :--- | :--- | :--- |
| `tests/test_vle_solver.py` | • $T\text{–}x\text{–}y$ boiling & dew curves at $1\text{ atm}$ vs. Abel (1946)<br>• Water partial pressure isotherms ($100\text{–}250^\circ\text{C}$) vs. Gmitro & Vermeulen (1964)<br>• $\text{H}_2\text{O}$ & $\text{H}_2\text{SO}_4$ partial pressures at $373.15\text{ K}$ & $473.15\text{ K}$ vs. Gmitro (1964) | `h2so4_txy_abel_validation.png`<br>`h2so4_txy_molefrac_validation.png`<br>`h2so4_water_partial_pressure_gmitro.png`<br>`h2so4_partial_pressures_373K_473K_gmitro.png` |
| `tests/test_activity.py` | • Water activity coefficient $\gamma_w$ (apparent vs. true) at $80^\circ\text{C}$ vs. Table A<br>• Multi-temperature $\gamma_w$ ($0\text{–}330^\circ\text{C}$) isotherms, relative error, & 2D contour maps<br>• Stoichiometric mean ionic activity coefficient $\gamma_{\pm,\text{st}}$ vs. molality ($25^\circ\text{C}$) vs. Table 6 & Pitzer models | `h2so4_water_activity_80C_validation.png`<br>`h2so4_activity_coeff_isotherms.png`<br>`h2so4_activity_coeff_relative_error.png`<br>`h2so4_activity_coeff_contours.png`<br>`h2so4_gamma_pm_vs_molality.png`<br>`h2so4_gamma_pm_pitzer_comparison.png` |
| `tests/test_reaction.py` | • Full 8-species speciation profile across apparent $x_{\text{SO}_3} \in [0, 1]$ at $298.15\text{ K}$ (Que et al., 2011)<br>• Temperature sweep ($273\text{–}650\text{ K}$) at $80\text{ wt\%}$ & $96\text{ wt\%}$ reference comparison<br>• 2D $(T, \text{wt\%})$ equilibrium speciation heatmaps & cross-sections | `h2so4_speciation_vs_x_298K.png`<br>`h2so4_speciation_coupled_activity_298K.png`<br>`h2so4_equilibrium_vs_temp_log.png`<br>`h2so4_equilibrium_vs_temp_normalized.png`<br>`h2so4_equilibrium_vs_temp_linear.png`<br>`h2so4_speciation_96wt_exp_comparison.png`<br>`h2so4_heatmap_all_species_log.png`<br>`h2so4_heatmap_interactive_comparison.png` |
| `tests/test_properties.py` | • Liquid density $\rho(\text{wt\%}, T)$ vs. Perry's Handbook table<br>• Sherwood number vs. RPM (Levich spinning disk vs. stationary diffusion limit)<br>• Damköhler ($\text{Da}$), Marangoni ($\text{Ma}$), and liquid Lewis ($\text{Le}$) numbers vs. $T$<br>• Centrifugal vs. Marangoni stress competition & instability analysis | `h2so4_density_perrys_validation.png`<br>`h2so4_mtc_sherwood_vs_rpm.png`<br>`h2so4_dimensionless_Da_Ma_Le.png`<br>`h2so4_marangoni_vs_centrifugal_stress.png` |
| `tests/test_linking_scale.py` | • Liquid film thickness effect ($0.1\text{–}2.0\text{ mm}$) on drying time ($80 \to 96\text{ wt\%}$)<br>• Unified 4-panel 2D parametric heatmap dashboard: liquid $\text{H}_2\text{SO}_4\text{ wt\%}$, exhaust gas $\text{H}_2\text{SO}_4\text{ wt\%}$, liquid ionic conductivity $\kappa$ ($\text{S/m}$), and coupled trajectories<br>• Process time sensitivity heatmap across $(\text{RPM}, T_{\text{system}})$ | `h2so4_thickness_effect_evaporation.png`<br>`h2so4_evaporation_time_evolution.png`<br>`h2so4_parametric_dashboard_heatmaps.png`<br>`h2so4_temp_time_evaporation_map.png`<br>`h2so4_sensitivity_heatmap_rpm_temp.png` |

