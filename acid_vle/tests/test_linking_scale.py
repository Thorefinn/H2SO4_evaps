import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Ensure parent package directory (acid_vle) is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
THERMO_PY_SRC = os.path.join(PARENT_DIR, "thermo", "python", "src")
for _p in (THERMO_PY_SRC, PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MEDIA_DIR = os.path.join(PARENT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

from linking_scale import linking_scale


# ==============================================================================
# 1. Effect of Liquid Film Thickness on Processing Time (80 -> 96 wt% H2SO4)
#    (From h2so4_vle.ipynb Cell 82)
# ==============================================================================
def validate_thickness_effect():
    print("\n--- [1/3] Running Liquid Film Thickness Effect on Drying Time ---")
    thicknesses_mm = [0.1, 0.25, 0.5, 1.0, 2.0]
    rpm_fixed = 10.0
    results_thick_min = []

    for th_mm in thicknesses_mm:
        th_m = th_mm / 1000.0
        _, _, t_sec, _ = linking_scale(
            mass_percentage_H2SO4=80.0,
            T_system=443.15,
            P_system=101325.0,
            diameter=0.3,
            mass_frac_required=96.0,
            dt=0.5,
            rpm=rpm_fixed,
            model="H2SO4",
            solver_method="BDF",
            thickness=th_m,
            max_time=1e6,
        )
        results_thick_min.append(t_sec / 60.0)
        print(f"  Thickness {th_mm:.2f} mm -> Time: {t_sec / 60.0:.2f} min")

    plt.figure(figsize=(8.5, 6))
    plt.plot(thicknesses_mm, results_thick_min, "o-", color="darkorange", linewidth=2, markersize=7)
    plt.xlabel("Liquid Film Thickness (mm)", fontsize=12)
    plt.ylabel("Time to Reach 96 wt% (min)", fontsize=12)
    plt.title(f"Effect of Film Thickness on Drying Time (80 -> 96 wt% H₂SO₄, {rpm_fixed:.0f} RPM)", fontsize=13)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_thickness_effect_evaporation.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


# ==============================================================================
# 2. Multi-Temperature Evaporation Time Evolution & Unified 4-Panel Heatmap Dashboard
#    (Liquid wt%, Exhaust Air wt%, Liquid Ionic Conductivity, and Trajectories)
# ==============================================================================
def validate_multi_temperature_evaporation():
    print("\n--- [2/3] Running Multi-Temperature Evaporation & Unified Heatmap Dashboard (80 -> 96 wt%) ---")
    T_system_list = np.linspace(413.15, 513.15, 9)  # 140°C to 240°C
    dt = 0.5
    results = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    cmap = plt.cm.viridis
    norm = plt.Normalize(min(T_system_list), max(T_system_list))

    for T_sys in T_system_list:
        x_h2o, x_acid, t_final, wt_plot, diag = linking_scale(
            mass_percentage_H2SO4=80.0,
            T_system=T_sys,
            P_system=101325.0,
            diameter=0.3,
            mass_frac_required=96.0,
            dt=dt,
            rpm=10.0,
            model="H2SO4",
            solver_method="BDF",
            return_diagnostics=True,
        )
        results.append((x_h2o, x_acid, t_final, wt_plot, diag))
        t_axis = diag["time_s"]
        col = cmap(norm(T_sys))
        ax1.plot(t_axis, x_h2o, color=col, lw=2, label=f"T={T_sys:.0f} K")
        ax2.plot(t_axis, wt_plot, color=col, lw=2, label=f"T={T_sys:.0f} K")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax2, label="Temperature (K)")

    t_window = min(max(res[2] for res in results), 900.0)
    ax1.set_xlim(0, t_window)
    ax1.set_xlabel("Time (s)", fontsize=12)
    ax1.set_ylabel("Liquid Mole Fraction H₂O", fontsize=12)
    ax1.set_title("Time Evolution of Liquid H₂O Mole Fraction", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_xlim(0, t_window)
    ax2.set_xlabel("Time (s)", fontsize=12)
    ax2.set_ylabel("H₂SO₄ Concentration (wt%)", fontsize=12)
    ax2.set_title("Time Evolution of Acid Weight % (80 -> 96 wt%)", fontsize=13)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_evol = os.path.join(MEDIA_DIR, "h2so4_evaporation_time_evolution.png")
    plt.savefig(out_evol, dpi=300)
    plt.close()
    print(f"  Saved: {out_evol}")

    # Build 2D Regular Grid over active evaporation window for Heatmaps
    time_grid = np.linspace(0.0, t_window, 200)
    n_T = len(T_system_list)
    n_t = len(time_grid)

    liq_wt_grid = np.zeros((n_T, n_t))
    exhaust_wt_grid = np.zeros((n_T, n_t))
    cond_grid = np.zeros((n_T, n_t))

    for i, res in enumerate(results):
        _, _, total_time, wt_plot, diag = res
        t_local = diag["time_s"]
        # After reaching 96 wt% at t = total_time, hold steady at final state for contour grid
        liq_wt_grid[i, :] = np.interp(time_grid, t_local, diag["liquid_wt_pct"])
        exhaust_wt_grid[i, :] = np.interp(time_grid, t_local, diag["exhaust_air_wt_pct"])
        cond_grid[i, :] = np.interp(time_grid, t_local, diag["ionic_conductivity_S_m"])

    Time_mesh, T_mesh_C = np.meshgrid(time_grid, T_system_list - 273.15)

    # ==========================================================================
    # UNIFIED 4-PANEL PARAMETRIC HEATMAP DASHBOARD (All in One Single Plot)
    # ==========================================================================
    fig_dash, axes = plt.subplots(2, 2, figsize=(16, 12))
    ax_liq, ax_exh, ax_cond, ax_curves = axes.flatten()

    # Panel 1: Liquid wt% H2SO4 Heatmap
    cf1 = ax_liq.contourf(Time_mesh, T_mesh_C, liq_wt_grid, levels=25, cmap="viridis")
    cs1 = ax_liq.contour(Time_mesh, T_mesh_C, liq_wt_grid, levels=[82, 86, 90, 94, 95.9], colors="white", linewidths=1.0, alpha=0.7)
    ax_liq.clabel(cs1, inline=True, fontsize=8, fmt="%.1f wt%%")
    cbar1 = fig_dash.colorbar(cf1, ax=ax_liq)
    cbar1.set_label("Liquid H₂SO₄ (wt%)", fontsize=10)
    ax_liq.set_xlabel("Time (s)", fontsize=11)
    ax_liq.set_ylabel("Wafer Temperature (°C)", fontsize=11)
    ax_liq.set_title("(a) Liquid Film H₂SO₄ Concentration (wt%) Heatmap", fontsize=12, fontweight="bold")
    ax_liq.grid(True, linestyle="--", alpha=0.3)

    # Panel 2: Exhaust Air / Vapor wt% H2SO4 Heatmap (Log Scale)
    exh_safe = np.maximum(exhaust_wt_grid, 1e-6)
    cf2 = ax_exh.pcolormesh(
        Time_mesh,
        T_mesh_C,
        exh_safe,
        shading="auto",
        cmap="magma",
        norm=LogNorm(vmin=np.min(exh_safe), vmax=np.max(exh_safe)),
    )
    cbar2 = fig_dash.colorbar(cf2, ax=ax_exh)
    cbar2.set_label("Exhaust Gas H₂SO₄ (wt%)", fontsize=10)
    ax_exh.set_xlabel("Time (s)", fontsize=11)
    ax_exh.set_ylabel("Wafer Temperature (°C)", fontsize=11)
    ax_exh.set_title("(b) Exhaust Gas H₂SO₄ Concentration (wt%) Heatmap", fontsize=12, fontweight="bold")
    ax_exh.grid(True, linestyle="--", alpha=0.3)

    # Panel 3: Liquid Electrical (Ionic) Conductivity Heatmap [S/m]
    cf3 = ax_cond.contourf(Time_mesh, T_mesh_C, cond_grid, levels=25, cmap="plasma")
    cs3 = ax_cond.contour(Time_mesh, T_mesh_C, cond_grid, levels=6, colors="white", linewidths=0.9, alpha=0.65)
    ax_cond.clabel(cs3, inline=True, fontsize=8, fmt="%.1f S/m")
    cbar3 = fig_dash.colorbar(cf3, ax=ax_cond)
    cbar3.set_label("Liquid Ionic Conductivity κ (S/m)", fontsize=10)
    ax_cond.set_xlabel("Time (s)", fontsize=11)
    ax_cond.set_ylabel("Wafer Temperature (°C)", fontsize=11)
    ax_cond.set_title("(c) Liquid Electrical Conductivity κ (S/m) Heatmap", fontsize=12, fontweight="bold")
    ax_cond.grid(True, linestyle="--", alpha=0.3)

    # Panel 4: Parametric Trajectories of Liquid wt% and Conductivity at Selected Temperatures
    ax_curves_twin = ax_curves.twinx()
    sel_indices = [0, len(T_system_list) // 2, len(T_system_list) - 1]
    sel_colors = ["tab:blue", "tab:green", "tab:red"]
    for s_idx, s_col in zip(sel_indices, sel_colors):
        T_C_val = T_system_list[s_idx] - 273.15
        diag_s = results[s_idx][4]
        ax_curves.plot(
            diag_s["time_s"],
            diag_s["liquid_wt_pct"],
            "-",
            color=s_col,
            lw=2.2,
            label=f"wt% @ {T_C_val:.0f}°C",
        )
        ax_curves_twin.plot(
            diag_s["time_s"],
            diag_s["ionic_conductivity_S_m"],
            "--",
            color=s_col,
            lw=1.8,
            alpha=0.85,
            label=f"κ @ {T_C_val:.0f}°C",
        )

    ax_curves.set_xlim(0, t_window)
    ax_curves.set_xlabel("Time (s)", fontsize=11)
    ax_curves.set_ylabel("Liquid H₂SO₄ (wt%) [Solid Lines]", fontsize=11)
    ax_curves_twin.set_ylabel("Ionic Conductivity κ (S/m) [Dashed Lines]", fontsize=11)
    ax_curves.set_title("(d) Coupled Concentration & Conductivity Evolution", fontsize=12, fontweight="bold")
    lines1, labels1 = ax_curves.get_legend_handles_labels()
    lines2, labels2 = ax_curves_twin.get_legend_handles_labels()
    ax_curves.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5, ncol=2)
    ax_curves.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(
        "0D Isothermal Rotating Wafer Evaporation Study: Liquid wt%, Exhaust Gas wt%, and Ionic Conductivity",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_dash = os.path.join(MEDIA_DIR, "h2so4_parametric_dashboard_heatmaps.png")
    plt.savefig(out_dash, dpi=300)
    plt.close()
    print(f"  Saved: {out_dash}")

    # Also save standalone 2D contour map (replacing old 3D projection plot)
    plt.figure(figsize=(10, 6))
    cf_map = plt.contourf(Time_mesh, T_mesh_C + 273.15, liq_wt_grid, levels=25, cmap="viridis")
    cbar_m = plt.colorbar(cf_map)
    cbar_m.set_label("Mass % H₂SO₄")
    plt.xlabel("Time [s]", fontsize=12)
    plt.ylabel("Temperature [K]", fontsize=12)
    plt.title("Evaporation Map: Time vs. Temperature vs. Liquid wt% H₂SO₄ (80 -> 96 wt%)", fontsize=13)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_map = os.path.join(MEDIA_DIR, "h2so4_temp_time_evaporation_map.png")
    plt.savefig(out_map, dpi=300)
    plt.close()
    print(f"  Saved: {out_map}")


# ==============================================================================
# 3. Process Time Sensitivity Map across (RPM, Temperature)
#    (From h2so4_vle.ipynb Cells 109-111)
# ==============================================================================
def validate_sensitivity_heatmap():
    print("\n--- [3/3] Running Process Time Sensitivity Map (RPM vs. Temperature) ---")
    rpms = np.linspace(10.0, 500.0, 6)
    temps = np.linspace(413.15, 513.15, 5)
    results_grid = np.zeros((len(rpms), len(temps)))

    for i, r in enumerate(rpms):
        for j, t in enumerate(temps):
            _, _, process_time, _ = linking_scale(
                mass_percentage_H2SO4=80.0,
                T_system=t,
                P_system=101325.0,
                diameter=0.3,
                mass_frac_required=96.0,
                dt=5.0,
                rpm=r,
                model="H2SO4",
                solver_method="BDF",
            )
            results_grid[i, j] = process_time

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(results_grid, cmap="viridis_r", aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(temps)))
    ax.set_yticks(np.arange(len(rpms)))
    ax.set_xticklabels([f"{t:.1f} K\n({t - 273.15:.0f}°C)" for t in temps])
    ax.set_yticklabels([f"{r:.0f}" for r in rpms])

    for i in range(len(rpms)):
        for j in range(len(temps)):
            ax.text(
                j,
                i,
                f"{results_grid[i, j]:.1f}s",
                ha="center",
                va="center",
                color="white" if results_grid[i, j] > np.mean(results_grid) else "black",
                fontsize=9,
                fontweight="bold",
            )

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Process Time (s)")
    ax.set_xlabel("Temperature", fontsize=12)
    ax.set_ylabel("Rotational Speed (RPM)", fontsize=12)
    ax.set_title("Process Time (s) Sensitivity Map (80 -> 96 wt% H₂SO₄)", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_sensitivity_heatmap_rpm_temp.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


def test_wafer_geometry_and_coupled_thermal_evaporation():
    """Pytest: Verify exact circular wafer area scaling (pi*d^2/4), diameter scaling, and evaporative cooling."""
    from utils import h2so4_mole_fraction

    s_300 = h2so4_mole_fraction(80.0, 298.15, thickness=0.00025, model="H2SO4", diameter=0.30)
    s_150 = h2so4_mole_fraction(80.0, 298.15, thickness=0.00025, model="H2SO4", diameter=0.15)
    assert np.isclose(s_300["volume_m3"], 0.25 * np.pi * (0.30 ** 2) * 0.00025, rtol=1e-9)
    assert np.isclose(s_300["moles_H2SO4"] / s_150["moles_H2SO4"], 4.0, rtol=1e-9)

    _, _, t_iso, _, _ = linking_scale(
        80.0, 443.15, 101325.0, 0.30, 96.0, 5.0, 100.0, model="H2SO4", thermal_mode="isothermal", return_diagnostics=True
    )
    _, _, t_cpl, _, diag_cpl = linking_scale(
        80.0, 443.15, 101325.0, 0.30, 96.0, 5.0, 100.0, model="H2SO4", thermal_mode="coupled", h_chuck=300.0, return_diagnostics=True
    )
    assert t_cpl > t_iso, "Evaporative cooling must lengthen drying time relative to isothermal clamping"
    assert np.min(diag_cpl["liquid_temp_K"]) < 443.15 - 0.5, "Coupled thermal film must exhibit evaporative cooling"


if __name__ == "__main__":
    validate_thickness_effect()
    validate_multi_temperature_evaporation()
    validate_sensitivity_heatmap()
