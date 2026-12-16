# Acid–Water Iso-Fugacity VLCE & Rotating-Wafer Film Evaporation (`H2SO4_evaps`)

Comprehensive thermodynamic, chemical-speciation, and mesoscale thin-film evaporation solver for aqueous semiconductor wet-cleaning chemistries:
- **Sulfuric Acid–Water–Sulfur Trioxide ($\text{H}_2\text{SO}_4\text{–H}_2\text{O–SO}_3$)** (`model="H2SO4"`)
- **Hydrofluoric Acid–Water ($\text{HF–H}_2\text{O}$)** (`model="HF"`)
- **Hydrogen Peroxide–Water ($\text{H}_2\text{O}_2\text{–H}_2\text{O}$)** (`model="H2O2"`)
- **Caro's Acid / Sulfuric–Peroxide Mixture ($\text{H}_2\text{SO}_4\text{–H}_2\text{O}_2\text{–H}_2\text{SO}_5\text{–H}_2\text{O}$)** (`model="CARO"`)

Full mathematical derivations, solver workflow diagrams, equations, validation benchmarks, and references are documented in [`acid_vle/README.md`](./acid_vle/README.md) and its synchronized typeset PDF [`acid_vle/README.pdf`](./acid_vle/README.pdf) (regenerated via `python3 acid_vle/build_readme_pdf.py`).

---

## Repository Structure (`thermoModelCpp` Branch)

- [`acid_vle/`](./acid_vle/) — Dual-backend thermodynamic/speciation/VLCE package + mesoscale rotating-wafer & droplet–puddle simulation framework:
  - [`acid_vle/thermo/cpp/`](./acid_vle/thermo/cpp/) — Standalone OpenFOAM-ready C++17 thermodynamic, speciation, VLCE & property backend (`libacid_vle_core.so`, zero Python dependencies) + `pybind11` scalar and OpenMP batch extension (`acid_vle_cpp`) + SHA-256 single-source parameter codegen (`tools/sync_params_to_cpp.py`) and benchmark suite (`tools/benchmark_cpp_vs_python.py`). Delivers **84x–374x** single-call speedup, **63.4x** `1D1D` Caro wafer speedup, and **1,596x–4,409x** OpenMP speedup on $10^6$-cell CFD meshes with $< 10^{-8}$ numerical parity (see Section 0 of [`acid_vle/README.md`](./acid_vle/README.md)).
  - [`acid_vle/thermo/python/src/`](./acid_vle/thermo/python/src/) — Reference & parameter-authoritative Python backend modules:
    - [`reaction.py`](./acid_vle/thermo/python/src/reaction.py) — Self-consistent liquid speciation ($\text{H}_2\text{SO}_4$ 8-species, $\text{HF}$ 6-species, $\text{H}_2\text{O}_2$ 6-species, and $\text{CARO}$ 12-species with 4-element $\text{S, H, O, Charge}$ conservation).
    - [`activity_eNRTL.py`](./acid_vle/thermo/python/src/activity_eNRTL.py), [`activity_PDH.py`](./acid_vle/thermo/python/src/activity_PDH.py), [`activity_eNRTL_and_PDH.py`](./acid_vle/thermo/python/src/activity_eNRTL_and_PDH.py) — Gibbs–Duhem-exact eNRTL, mole-fraction Pitzer–Debye–Hückel (with symmetric fused-salt reference for $\text{H}_2\text{SO}_4$ & $\text{CARO}$ per Que, Song & Chen, 2011 and unsymmetric aqueous infinite-dilution reference for $\text{HF}$ & $\text{H}_2\text{O}_2$), and reaction-invariant / 4-term Redlich–Kister excess Gibbs energy models (`born_scale = 0.0`).
    - [`gas_phase.py`](./acid_vle/thermo/python/src/gas_phase.py), [`vapour_pressure.py`](./acid_vle/thermo/python/src/vapour_pressure.py), [`properties.py`](./acid_vle/thermo/python/src/properties.py), [`constants.py`](./acid_vle/thermo/python/src/constants.py), [`activity_parameters.py`](./acid_vle/thermo/python/src/activity_parameters.py), [`utils.py`](./acid_vle/thermo/python/src/utils.py) — Gas-phase $\text{H}_2\text{SO}_4(\text{g}) \rightleftharpoons \text{H}_2\text{O}(\text{g}) + \text{SO}_3(\text{g})$ thermal dissociation with ternary Redlich–Kwong EOS fugacities, Schotte / Lee & Kim $(\text{HF})_{1,2,6,8}$ vapor oligomerization, Zeleznik (1991) Table 7 Gibbs–Duhem excess enthalpies & $C_p$, multi-acid surface tension $\sigma(w, T)$, crystalline silicon wafer properties $k_{\text{Si}}(T), c_{p,\text{Si}}(T)$, hydrophilic/hydrophobic contact angles $\theta_e$, Hammett acidity $H_0(w, T)$, and radical/kinetic properties.
    - [`vle_solver.py`](./acid_vle/thermo/python/src/vle_solver.py) — Implicit iso-fugacity VLCE flash, bubble-point, reactive ternary Caro VLCE (`evaluate_caro_vle_state`), and $T\text{–}x\text{–}y$ phase diagram engine.
  - [`acid_vle/linking_scale.py`](./acid_vle/linking_scale.py), [`acid_vle/mass_transfer.py`](./acid_vle/mass_transfer.py), [`acid_vle/heat_transfer.py`](./acid_vle/heat_transfer.py) — Mesoscale frontend: axisymmetric `1D1D` top-jet rotating-wafer hydrodynamic + non-synchronous Coriolis-slip 4-regime hydraulic-jump (`solve_ipatova_2021_ode`, `solve_wafer_1d_hydrodynamics`, `solve_wafer_1d1d_linking_scale`) + non-fixed conjugate silicon wafer + Gill–Sankarasubramanian Taylor–Aris dispersion solver across `H2SO4`, `HF`, `H2O2`, and `CARO`, 0D captive-puddle Two-Film evaporation (`linking_scale`, including `thermal_mode="conjugate_wafer"`), exothermic SPM calorimetry, Vogt (1987) $\text{O}_2$ micro-bubble mass-transfer enhancement, and stationary (`RPM = 0`) single-droplet-into-$\text{H}_2\text{SO}_4$-puddle simulation (`simulate_caro_droplet_puddle`).
  - [`acid_vle/tests/`](./acid_vle/tests/) & [`acid_vle/media/`](./acid_vle/media/) — Automated `pytest` validation suite and 56 publication-quality validation & parametric plots.
- [`books/`](./books/) — Primary literature reference library for $\text{H}_2\text{SO}_4$, $\text{HF}$, $\text{H}_2\text{O}_2$, [`books/Caros Acid/`](./books/Caros%20Acid/) (36 SPM / peroxymonosulfate papers), and [`books/Liquid_dispense_on_wafer/`](./books/Liquid_dispense_on_wafer/) (rotating-wafer jet impingement, hydraulic jump, wetting, and conjugate heat/mass transfer papers).
- [`presentations/H2SO4_Evaporation.pptx`](./presentations/H2SO4_Evaporation.pptx) — Technical deck covering equations, architecture, multi-acid validations, and rotating-wafer evaporation results.

## Building C++17 Backend & Running the Validation / Benchmark Suites

```bash
# Sync Python parameters -> C++17 constexpr headers and build Release targets
python3 acid_vle/thermo/cpp/tools/sync_params_to_cpp.py
cmake -S acid_vle/thermo/cpp -B acid_vle/thermo/cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build acid_vle/thermo/cpp/build -j

# Run full validation + Python-vs-C++ parity test suite (29 tests)
python3 -m pytest acid_vle/tests/ -v

# Run 1-run latency & 10^3-10^6 CFD-mesh throughput benchmarks
python3 acid_vle/thermo/cpp/tools/benchmark_cpp_vs_python.py
```


