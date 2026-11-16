import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# Ensure parent package directory (acid_vle) is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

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
            dt=2.0,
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
# 2. Multi-Temperature Evaporation Time Evolution, 3D Surface & Temp-Time Map
#    (From h2so4_vle.ipynb Cells 98, 100, 103, 104, 105)
# ==============================================================================
def validate_multi_temperature_evaporation():
    print("\n--- [2/3] Running Multi-Temperature Evaporation Time Evolution (80 -> 96 wt%) ---")
    T_system_list = np.linspace(413.15, 523.15, 7)
    dt = 2.0
    results = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    cmap = plt.cm.viridis
    norm = plt.Normalize(min(T_system_list), max(T_system_list))

    for T_sys in T_system_list:
        x_h2o, x_acid, t_final, wt_plot = linking_scale(
            mass_percentage_H2SO4=80.0,
            T_system=T_sys,
            P_system=101325.0,
            diameter=0.3,
            mass_frac_required=96.0,
            dt=dt,
            rpm=10.0,
            model="H2SO4",
            solver_method="BDF",
        )
        results.append((x_h2o, x_acid, t_final, wt_plot))
        t_axis = np.linspace(0.0, t_final, len(x_h2o))
        col = cmap(norm(T_sys))
        ax1.plot(t_axis, x_h2o, color=col, lw=2, label=f"T={T_sys:.0f} K")
        ax2.plot(t_axis, wt_plot, color=col, lw=2, label=f"T={T_sys:.0f} K")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax2, label="Temperature (K)")

    ax1.set_xlabel("Time (s)", fontsize=12)
    ax1.set_ylabel("Liquid Mole Fraction H₂O", fontsize=12)
    ax1.set_title("Time Evolution of Liquid H₂O Mole Fraction", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_xlabel("Time (s)", fontsize=12)
    ax2.set_ylabel("H₂SO₄ Concentration (wt%)", fontsize=12)
    ax2.set_title("Time Evolution of Acid Weight % (80 -> 96 wt%)", fontsize=13)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_evol = os.path.join(MEDIA_DIR, "h2so4_evaporation_time_evolution.png")
    plt.savefig(out_evol, dpi=300)
    plt.close()
    print(f"  Saved: {out_evol}")

    # Plot 2B: 3D Surface of (Time, Temperature, Mass % H2SO4) (Cells 103 & 104)
    time_grid = np.linspace(0.0, max(res[2] for res in results), 100)
    mass_grid = np.zeros((len(T_system_list), len(time_grid)))
    for i, res in enumerate(results):
        _, _, total_time, wt_plot = res
        t_local = np.linspace(0.0, total_time, len(wt_plot))
        mass_grid[i, :] = np.interp(time_grid, t_local, wt_plot)

    T_mesh, Time_mesh = np.meshgrid(T_system_list, time_grid)
    fig3d = plt.figure(figsize=(10, 7))
    ax3d = fig3d.add_subplot(111, projection="3d")
    surf = ax3d.plot_surface(Time_mesh, T_mesh, mass_grid.T, cmap=cm.viridis, edgecolor="none", alpha=0.9)
    fig3d.colorbar(surf, ax=ax3d, shrink=0.6, label="Mass % H₂SO₄")
    ax3d.set_xlabel("Time [s]")
    ax3d.set_ylabel("Temperature [K]")
    ax3d.set_zlabel("Mass % H₂SO₄")
    ax3d.set_title("3D Evaporation Surface: Time vs. Temperature vs. wt% H₂SO₄")
    plt.tight_layout()
    out_3d = os.path.join(MEDIA_DIR, "h2so4_evaporation_3d_surface.png")
    plt.savefig(out_3d, dpi=300)
    plt.close()
    print(f"  Saved: {out_3d}")

    # Plot 2C: 2D Scatter/Color Map of Evaporation Trajectories (Cell 105)
    plt.figure(figsize=(10, 6))
    for idx, T_sys in enumerate(T_system_list):
        _, _, total_time, wt_plot = results[idx]
        t_axis = np.linspace(0.0, total_time, len(wt_plot))
        temp_axis = np.full_like(t_axis, T_sys)
        sc = plt.scatter(t_axis, temp_axis, c=wt_plot, cmap="viridis", s=18, vmin=80.0, vmax=96.0)

    cbar = plt.colorbar(sc)
    cbar.set_label("Mass % H₂SO₄")
    plt.xlabel("Time [s]", fontsize=12)
    plt.ylabel("Temperature [K]", fontsize=12)
    plt.title("Evaporation Trajectories of H₂O from H₂SO₄ Solution (80 -> 96 wt%)", fontsize=13)
    plt.grid(True, linestyle="--", alpha=0.5)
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
    rpms = np.linspace(1.0, 200.0, 6)
    temps = np.linspace(413.15, 533.15, 5)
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
    ax.set_xticklabels([f"{t:.1f}" for t in temps])
    ax.set_yticklabels([f"{r:.1f}" for r in rpms])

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
    ax.set_xlabel("Temperature (K)", fontsize=12)
    ax.set_ylabel("Rotational Speed (RPM)", fontsize=12)
    ax.set_title("Process Time (s) Sensitivity Map (80 -> 96 wt% H₂SO₄)", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(MEDIA_DIR, "h2so4_sensitivity_heatmap_rpm_temp.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    validate_thickness_effect()
    validate_multi_temperature_evaporation()
    validate_sensitivity_heatmap()
