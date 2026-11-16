import matplotlib.pyplot as plt
import glob
import math

def plot_density(logfile="log.1_npt_equilibration.txt"):
    """Reads the NPT log file and plots Density over time."""
    steps = []
    densities = []
    
    try:
        with open(logfile, 'r') as f:
            lines = f.readlines()
            
        in_thermo = False
        for line in lines:
            if "Step Temp Press Volume Density PotEng" in line:
                in_thermo = True
                continue
            if in_thermo and line.startswith("Loop time"):
                in_thermo = False
                
            if in_thermo:
                tokens = line.split()
                if len(tokens) == 6 and tokens[0].isdigit():
                    steps.append(int(tokens[0]))
                    densities.append(float(tokens[4]))
                    
        if steps:
            plt.figure(figsize=(8, 5))
            plt.plot(steps, densities, color='blue', linewidth=2)
            plt.title('System Density during NPT Equilibration')
            plt.xlabel('Timestep')
            plt.ylabel('Density (g/cm³)')
            plt.grid(True)
            plt.savefig('density_equilibration.png')
            print("Saved density plot to 'density_equilibration.png'")
        else:
            print("Could not find thermo data in NPT log.")
            
    except FileNotFoundError:
        print(f"File {logfile} not found. Did you run the LAMMPS simulation with the 'log' command?")

def plot_fep_convergence(temp=400.0):
    """Calculates and plots the cumulative Free Energy change across lambda windows."""
    kB = 0.0019872041
    kT = kB * temp
    
    windows = []
    cumulative_dG = []
    current_dG = 0.0
    
    # Process Short-Range
    files = glob.glob("fep_SR_window_*.dat")
    files.sort(key=lambda x: int(x.split('_window_')[1].split('.dat')[0]))
    
    for w, filepath in enumerate(files):
        with open(filepath, 'r') as f:
            last_line = f.readlines()[-1].strip()
            if not last_line.startswith('#'):
                exp_avg = float(last_line.split()[1])
                if exp_avg > 0:
                    current_dG += (-kT * math.log(exp_avg))
        windows.append(f"SR-{w}")
        cumulative_dG.append(current_dG)
        
    if cumulative_dG:
        plt.figure(figsize=(10, 5))
        plt.plot(windows, cumulative_dG, marker='o', color='red', linestyle='-', linewidth=2)
        plt.title('Cumulative Solvation Free Energy (Short-Range)')
        plt.xlabel('FEP Window')
        plt.ylabel('$\Delta G$ (kcal/mol)')
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('fep_convergence.png')
        print("Saved FEP convergence plot to 'fep_convergence.png'")

if __name__ == "__main__":
    print("Generating validation plots...")
    plot_density()
    plot_fep_convergence(temp=400.0)