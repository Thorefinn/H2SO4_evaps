# Acid–Water Iso-Fugacity VLCE & Rotating-Wafer Film Evaporation (`H2SO4_evaps`)

Comprehensive thermodynamic, chemical-speciation, and mesoscale thin-film evaporation solver for aqueous semiconductor wet-cleaning chemistries:
- **Sulfuric Acid–Water–Sulfur Trioxide ($\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$)** (`model="H2SO4"`)
- **Hydrofluoric Acid–Water ($\text{HF–H}_2\text{O}$)** (`model="HF"`)
- **Hydrogen Peroxide–Water ($\text{H}_2\text{O}_2\text{–H}_2\text{O}$)** (`model="H2O2"`)
- **Caro's Acid / Sulfuric–Peroxide Mixture ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}_2\text{–H}_2\text{SO}_5\text{–H}_2\text{O}$)** (`model="CARO"`)

Full mathematical derivations, solver workflow diagrams, equations, validation benchmarks, and references are documented in [`acid_vle/README.md`](./acid_vle/README.md) and its synchronized typeset PDF [`acid_vle/README.pdf`](./acid_vle/README.pdf) (regenerated via `python3 acid_vle/build_readme_pdf.py`).

---

## Repository Structure

- [`acid_vle/`](./acid_vle/) — Core VLCE, speciation, 3-term liquid excess Gibbs energy (`eNRTL + PDH + Solvation/RK`, `born_scale = 0.0`), gas-phase dissociation/association, heat/mass transfer, axisymmetric `1D1D` rotating-wafer top-jet dispense + non-fixed conjugate silicon wafer solver, and captive-puddle / stationary droplet–puddle reaction-transport solver:
  - [`acid_vle/reaction.py`](./acid_vle/reaction.py) — Self-consistent liquid speciation ($\text{H}_2\text{SO}_4$ 8-species, $\text{HF}$ 6-species, $\text{H}_2\text{O}_2$ 6-species, and $\text{CARO}$ 12-species with 4-element $\text{S, H, O, Charge}$ conservation).
  - [`acid_vle/activity_eNRTL.py`](./acid_vle/activity_eNRTL.py), [`acid_vle/activity_PDH.py`](./acid_vle/activity_PDH.py), [`acid_vle/activity_eNRTL_and_PDH.py`](./acid_vle/activity_eNRTL_and_PDH.py) — Gibbs–Duhem-exact eNRTL, mole-fraction Pitzer–Debye–Hückel (with symmetric fused-salt reference for $\text{H}_2\text{SO}_4$ & $\text{CARO}$ per Que, Song & Chen, 2011 and unsymmetric aqueous infinite-dilution reference for $\text{HF}$ & $\text{H}_2\text{O}_2$), and reaction-invariant / 4-term Redlich–Kister excess Gibbs energy models (`born_scale = 0.0`).
  - [`acid_vle/gas_phase.py`](./acid_vle/gas_phase.py), [`acid_vle/vapour_pressure.py`](./acid_vle/vapour_pressure.py), [`acid_vle/properties.py`](./acid_vle/properties.py) — Gas-phase $\text{H}_2\text{SO}_4(\text{g}) \rightleftharpoons \text{H}_2\text{O}(\text{g}) + \text{SO}_3(\text{g})$ thermal dissociation with ternary Redlich–Kwong EOS fugacities, Schotte / Lee & Kim $(\text{HF})_{1,2,6,8}$ vapor oligomerization, Zeleznik (1991) Table 7 Gibbs–Duhem excess enthalpies & $C_p$, multi-acid surface tension $\sigma(w, T)$, crystalline silicon wafer properties $k_{\text{Si}}(T), c_{p,\text{Si}}(T)$, hydrophilic/hydrophobic contact angles $\theta_e$, Hammett acidity $H_0(w, T)$, and radical/kinetic properties.
  - [`acid_vle/vle_solver.py`](./acid_vle/vle_solver.py) — Implicit iso-fugacity VLCE flash, bubble-point, reactive ternary Caro VLCE (`evaluate_caro_vle_state`), and $T\text{–}x\text{–}y$ phase diagram engine.
  - [`acid_vle/linking_scale.py`](./acid_vle/linking_scale.py), [`acid_vle/mass_transfer.py`](./acid_vle/mass_transfer.py), [`acid_vle/heat_transfer.py`](./acid_vle/heat_transfer.py) — Axisymmetric `1D1D` top-jet rotating-wafer hydrodynamic + non-synchronous Coriolis-slip 4-regime hydraulic-jump (`solve_ipatova_2021_ode`, `solve_wafer_1d_hydrodynamics`, `solve_wafer_1d1d_linking_scale`) + non-fixed conjugate silicon wafer + Gill–Sankarasubramanian Taylor–Aris dispersion solver across `H2SO4`, `HF`, `H2O2`, and `CARO`, 0D captive-puddle Two-Film evaporation (`linking_scale`, including `thermal_mode="conjugate_wafer"`), exothermic SPM calorimetry, Vogt (1987) $\text{O}_2$ micro-bubble mass-transfer enhancement, and stationary (`RPM = 0`) single-droplet-into-$\text{H}_2\text{SO}_4$-puddle simulation (`simulate_caro_droplet_puddle`).
  - [`acid_vle/tests/`](./acid_vle/tests/) & [`acid_vle/media/`](./acid_vle/media/) — Automated `pytest` validation suite and 56 publication-quality validation & parametric plots.
- [`books/`](./books/) — Primary literature reference library for $\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$, [`books/Caros Acid/`](./books/Caros%20Acid/) (36 SPM / peroxymonosulfate papers), and [`books/Liquid_dispense_on_wafer/`](./books/Liquid_dispense_on_wafer/) (rotating-wafer jet impingement, hydraulic jump, wetting, and conjugate heat/mass transfer papers).
- [`presentations/H2SO4_Evaporation.pptx`](./presentations/H2SO4_Evaporation.pptx) — Technical deck covering equations, architecture, multi-acid validations, and rotating-wafer evaporation results.

## Running the Validation Suite

```bash
python3 -m pytest acid_vle/tests/ -v
```


