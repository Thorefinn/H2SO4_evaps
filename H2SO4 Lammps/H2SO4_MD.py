import os
import sys
import subprocess
from make_h2SO4_system import build_system
from auto_fixer import apply_geometric_mixing

# =====================================================================
# DIRECTORY FIX: Force Python to work in the exact folder this script is in!
# =====================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
# =====================================================================

def run_lammps_job(script_filename, cores=10):
    """Runs a specific LAMMPS script via MPI."""
    print(f"\n>>> Launching {script_filename} on {cores} cores...")
    try:
        subprocess.run(["mpirun", "-np", str(cores), "lmp", "-in", script_filename], check=True)
        print(f"✅ {script_filename} completed successfully!")
    except FileNotFoundError:
        print("Error: Could not find 'mpirun' or 'lmp'.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"❌ LAMMPS crashed during {script_filename} with error code {e.returncode}.")
        sys.exit(1)

def generate_phase_script(phase_name, temp, input_cmd, output_restart, core_logic):
    """Generates a modular LAMMPS script for a specific phase."""
    
    # This header is strictly required before ANY data or restart is read
    base_script = f"""
# =========================================================================
# LAMMPS Phase: {phase_name}
# =========================================================================
units           real
atom_style      full
boundary        p p p

pair_style      lj/cut/coul/long/soft 1 0.5 10.0 14.0 14.0
bond_style      harmonic
angle_style     harmonic
dihedral_style  opls
improper_style  cvff

# Load the geometry (either from system.data OR a restart file)
{input_cmd}

# Re-apply force field parameters
pair_coeff      * * 0.0 1.0 1.0
include         system.in.settings

# Re-define groups (Restarts remember these, but redefining is safe)
group           target_mol molecule 1
group           solvent subtract all target_mol
"""
    
    # Add the specific physics for this phase
    base_script += core_logic
    
    # Save the checkpoint for the next phase!
    base_script += f"\nwrite_restart   {output_restart}\n"
    
    # Create the file
    filename = f"in.{phase_name}"
    with open(filename, 'w') as f:
        f.write(base_script)
    
    return filename


if __name__ == "__main__":
    # =====================================================================
    # MASTER SETTINGS
    # =====================================================================
    TEMPERATURE = 400.0
    NUM_H2SO4   = 50
    NUM_H2O     = 20
    NUM_SO3     = 10
    BOX_SIZE    = 20.0
    CORES       = 10
    
    # =====================================================================
    # 🎛️ CONTROL PANEL - Set True to run, False to skip!
    # =====================================================================
    BUILD_SYSTEM = False      # Run Packmol/Moltemplate to build system.data
    RUN_PHASE_1  = True      # Run NPT Equilibration
    RUN_PHASE_2  = True      # Run NVT Viscosity
    RUN_PHASE_3  = True       # Run FEP Short-Range (vdW)
    RUN_PHASE_4  = True       # Run FEP Long-Range (Electrostatics)
    # =====================================================================
    
    print(f"Working directory set to: {SCRIPT_DIR}")

    # ---------------------------------------------------------
    # BUILD SYSTEM
    # ---------------------------------------------------------
    if BUILD_SYSTEM:
        build_system(NUM_H2SO4, NUM_H2O, NUM_SO3, box_size=BOX_SIZE)
        apply_geometric_mixing()
        
    # ---------------------------------------------------------
    # PHASE 1: Minimization + NPT
    # ---------------------------------------------------------
    if RUN_PHASE_1:
        logic_1 = f"""
kspace_style    pppm 1.0e-4
log             log.1_npt_equilibration.txt
print           "Starting Energy Minimization..."
minimize        1.0e-4 1.0e-6 5000 50000

print           "Starting NVE/limit relaxation..."
velocity        all create 50.0 87287 loop geom
fix             fxRelax all nve/limit 0.05
thermo          1000
thermo_style    custom step temp press vol density pe
run             10000
unfix           fxRelax

print           "Starting NPT Equilibration at {TEMPERATURE} K..."
reset_timestep  0
velocity        all scale {TEMPERATURE}
neighbor        2.0 bin
neigh_modify    delay 0 every 1 check yes

fix             fxNPT all npt temp {TEMPERATURE} {TEMPERATURE} 100.0 iso 1.0 1.0 1000.0
run             50000
unfix           fxNPT
"""
        script_file = generate_phase_script("1_npt", TEMPERATURE, "read_data system.data", "restart.1_npt", logic_1)
        run_lammps_job(script_file, CORES)

    # ---------------------------------------------------------
    # PHASE 2: NVT + Viscosity
    # ---------------------------------------------------------
    if RUN_PHASE_2:
        logic_2 = f"""
kspace_style    pppm 1.0e-4
log             log.2_nvt_production.txt
print           "Starting NVT Production..."
fix             fxNVT all nvt temp {TEMPERATURE} {TEMPERATURE} 100.0
variable        pxy equal pxy
variable        pxz equal pxz
variable        pyz equal pyz
fix             fxGK all ave/correlate 10 1000 10000 v_pxy v_pxz v_pyz type auto file GK_visc.dat ave running
thermo          1000
thermo_style    custom step temp press vol density pe
run             50000
unfix           fxGK
unfix           fxNVT
"""
        script_file = generate_phase_script("2_nvt", TEMPERATURE, "read_restart restart.1_npt", "restart.2_nvt", logic_2)
        run_lammps_job(script_file, CORES)

    # ---------------------------------------------------------
    # PHASE 3: FEP Short-Range (vdW)
    # ---------------------------------------------------------
    if RUN_PHASE_3:
        logic_3 = f"""
kspace_style    pppm 1.0e-4
log             log.3_fep_SR.txt
print           "Starting FEP Short-Range..."
fix             fxNVT all nvt temp {TEMPERATURE} {TEMPERATURE} 100.0

variable        dT equal 5000       
variable        n_windows equal 11   
variable        dlambda equal 1.0/10.0

set             group target_mol charge 0.0
fix             fAdaptSR all adapt/fep 1 pair lj/cut/coul/long/soft lambda * * v_lambda_SR
compute         cFepSR all fep {TEMPERATURE} pair lj/cut/coul/long/soft lambda * * v_lambda_SR

thermo          1000
thermo_style    custom step temp press vol density pe

label           loop_SR
variable        w loop ${{n_windows}}
    variable    lambda_SR equal (v_w-1)*v_dlambda
    run         1000
    fix         fOutSR all ave/time 1 1 500 c_cFepSR[1] c_cFepSR[2] file fep_SR_window_${{w}}.dat
    run         ${{dT}}
    unfix       fOutSR
next            w
jump            SELF loop_SR
unfix           fxNVT
"""
        script_file = generate_phase_script("3_fep_sr", TEMPERATURE, "read_restart restart.2_nvt", "restart.3_fep_sr", logic_3)
        run_lammps_job(script_file, CORES)

    # ---------------------------------------------------------
    # PHASE 4: FEP Long-Range (Electrostatics)
    # ---------------------------------------------------------
    if RUN_PHASE_4:
        logic_4 = f"""
kspace_style    pppm 1.0e-4
log             log.4_fep_LR.txt
print           "Starting FEP Long-Range..."
fix             fxNVT all nvt temp {TEMPERATURE} {TEMPERATURE} 100.0

variable        dT equal 5000       
variable        n_windows equal 11   
variable        dlambda equal 1.0/10.0

fix             fAdaptLR all adapt/fep 1 atom charge * v_lambda_LR
compute         cFepLR all fep {TEMPERATURE} atom charge target_mol v_lambda_LR

thermo          1000
thermo_style    custom step temp press vol density pe

label           loop_LR
variable        w2 loop ${{n_windows}}
    variable    lambda_LR equal (v_w2-1)*v_dlambda
    run         1000
    fix         fOutLR all ave/time 1 1 500 c_cFepLR[1] c_cFepLR[2] file fep_LR_window_${{w2}}.dat
    run         ${{dT}}
    unfix       fOutLR
next            w2
jump            SELF loop_LR
unfix           fxNVT
"""
        script_file = generate_phase_script("4_fep_lr", TEMPERATURE, "read_restart restart.3_fep_sr", "restart.4_fep_lr", logic_4)
        run_lammps_job(script_file, CORES)

    print("\n🎉 ALL REQUESTED LAMMPS JOBS HAVE FINISHED!")