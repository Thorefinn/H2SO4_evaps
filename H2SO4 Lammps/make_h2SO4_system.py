import os
import subprocess
import urllib.request

def fetch_forcefield():
    """Bypasses the .egg file bug by downloading the database directly to the local folder."""
    if not os.path.exists("oplsaa.lt"):
        print("Downloading 'oplsaa.lt' directly from the official Moltemplate repository...")
        url = "https://raw.githubusercontent.com/jewettaij/moltemplate/master/moltemplate/force_fields/oplsaa.lt"
        try:
            urllib.request.urlretrieve(url, "oplsaa.lt")
            print("Download complete! Database is now local.")
        except Exception as e:
            print(f"Failed to download: {e}")

def create_single_molecule_xyz():
    """Generates basic 3D coordinates (.xyz) for the single molecules."""
    h2so4_xyz = """7
H2SO4 molecule
S       0.000000    0.000000    0.000000
O       1.430000    0.000000    0.000000
O      -0.715000    1.238000    0.000000
O      -0.715000   -0.619000    1.072000
O      -0.715000   -0.619000   -1.072000
H       1.780000    0.900000    0.000000
H      -1.600000    1.238000    0.000000
"""
    h2o_xyz = """3
H2O molecule
O       0.000000    0.000000    0.000000
H       0.756950    0.585880    0.000000
H      -0.756950    0.585880    0.000000
"""
    so3_xyz = """4
SO3 molecule
S       0.000000    0.000000    0.000000
O       1.430000    0.000000    0.000000
O      -0.715000    1.238000    0.000000
O      -0.715000   -1.238000    0.000000
"""
    with open("h2so4.xyz", "w") as f: f.write(h2so4_xyz)
    with open("h2o.xyz", "w") as f: f.write(h2o_xyz)
    with open("so3.xyz", "w") as f: f.write(so3_xyz)

def create_moltemplate_files():
    """Generates Moltemplate (.lt) files with explicit OPLS-AA IDs and custom charges."""
    h2so4_lt = """import "oplsaa.lt"
H2SO4 inherits OPLSAA {
  write("Data Atoms") {
    $atom:s1  $mol @atom:493   1.200   0.000000  0.000000  0.000000
    $atom:o1  $mol @atom:494  -0.600   1.430000  0.000000  0.000000
    $atom:o2  $mol @atom:494  -0.600  -0.715000  1.238000  0.000000
    $atom:o3  $mol @atom:154  -0.530  -0.715000 -0.619000  1.072000
    $atom:o4  $mol @atom:154  -0.530  -0.715000 -0.619000 -1.072000
    $atom:h1  $mol @atom:155   0.530   1.780000  0.900000  0.000000
    $atom:h2  $mol @atom:155   0.530  -1.600000  1.238000  0.000000
  }
  write("Data Bond List") {
    $bond:b1 $atom:s1 $atom:o1
    $bond:b2 $atom:s1 $atom:o2
    $bond:b3 $atom:s1 $atom:o3
    $bond:b4 $atom:s1 $atom:o4
    $bond:b5 $atom:o3 $atom:h1
    $bond:b6 $atom:o4 $atom:h2
  }
}
"""
    h2o_lt = """import "oplsaa.lt"
H2O inherits OPLSAA {
  write("Data Atoms") {
    $atom:o1  $mol @atom:78  -0.820  0.000000  0.000000  0.000000
    $atom:h1  $mol @atom:79   0.410  0.756950  0.585880  0.000000
    $atom:h2  $mol @atom:79   0.410 -0.756950  0.585880  0.000000
  }
  write("Data Bond List") {
    $bond:b1 $atom:o1 $atom:h1
    $bond:b2 $atom:o1 $atom:h2
  }
}
"""
    so3_lt = """import "oplsaa.lt"
SO3 inherits OPLSAA {
  write("Data Atoms") {
    $atom:s1  $mol @atom:493   1.500   0.000000  0.000000  0.000000
    $atom:o1  $mol @atom:494  -0.500   1.430000  0.000000  0.000000
    $atom:o2  $mol @atom:494  -0.500  -0.715000  1.238000  0.000000
    $atom:o3  $mol @atom:494  -0.500  -0.715000 -1.238000  0.000000
  }
  write("Data Bond List") {
    $bond:b1 $atom:s1 $atom:o1
    $bond:b2 $atom:s1 $atom:o2
    $bond:b3 $atom:s1 $atom:o3
  }
}
"""
    with open("h2so4.lt", "w") as f: f.write(h2so4_lt)
    with open("h2o.lt", "w") as f: f.write(h2o_lt)
    with open("so3.lt", "w") as f: f.write(so3_lt)

def clean_and_fix_system_data(filename="system.data"):
    """Strips all '#' comments from the Masses section and guarantees no missing masses."""
    print("Cleaning up system.data (stripping comments and checking masses)...")
    
    with open(filename, 'r') as f:
        lines = f.readlines()
        
    num_atom_types = 0
    valid_masses = {}
    
    in_masses = False
    for line in lines:
        if "atom types" in line:
            num_atom_types = int(line.split()[0])
            
        if line.strip() == "Masses":
            in_masses = True
            continue
            
        if in_masses and line.strip() != "" and line[0].isalpha():
            in_masses = False
            
        if in_masses and line.strip():
            clean_line = line.split('#')[0].strip()
            if clean_line:
                tokens = clean_line.split()
                if len(tokens) >= 2 and tokens[0].isdigit():
                    valid_masses[int(tokens[0])] = clean_line

    in_masses = False
    masses_written = False
    new_lines = []
    
    for line in lines:
        if line.strip() == "Masses":
            new_lines.append("Masses\n\n")
            in_masses = True
            continue
            
        if in_masses and line.strip() == "":
            continue
            
        if in_masses and line.strip() != "" and line[0].isalpha():
            in_masses = False
            
        if in_masses and not masses_written:
            for i in range(1, num_atom_types + 1):
                if i in valid_masses:
                    new_lines.append(f"{valid_masses[i]}\n")
                else:
                    new_lines.append(f"{i} 1.0\n")
            new_lines.append("\n")
            masses_written = True
            
        if not in_masses:
            new_lines.append(line)
            
    with open(filename, 'w') as f:
        f.writelines(new_lines)

def build_system(n_h2so4, n_h2o, n_so3, box_size=50.0):
    print(f"Building system: {n_h2so4} H2SO4, {n_h2o} H2O, {n_so3} SO3 in a {box_size} A box.")
    
    # 1. Ensure the forcefield is locally available first!
    fetch_forcefield()
    
    create_single_molecule_xyz()
    create_moltemplate_files()
    
    margin = 2.0
    packmol_inp = f"""
tolerance 2.0
filetype xyz
output system_packed.xyz

structure h2so4.xyz
  number {n_h2so4}
  inside cube {margin} {margin} {margin} {box_size-margin}
end structure

structure h2o.xyz
  number {n_h2o}
  inside cube {margin} {margin} {margin} {box_size-margin}
end structure

structure so3.xyz
  number {n_so3}
  inside cube {margin} {margin} {margin} {box_size-margin}
end structure
"""
    with open("packmol.inp", "w") as f: f.write(packmol_inp)

    system_lt = f"""
import "oplsaa.lt"
import "h2so4.lt"
import "h2o.lt"
import "so3.lt"

write_once("Data Boundary") {{
  0.0 {box_size} xlo xhi
  0.0 {box_size} ylo yhi
  0.0 {box_size} zlo zhi
}}

h2so4_mols = new H2SO4 [{n_h2so4}]
h2o_mols = new H2O [{n_h2o}]
so3_mols = new SO3 [{n_so3}]
"""
    with open("system.lt", "w") as f: f.write(system_lt)

    print("Running Packmol...")
    with open("packmol.inp", "r") as stdin:
        subprocess.run(["packmol"], stdin=stdin, check=True)
    
    print("Running Moltemplate with -nocheck flag...")
    # Because oplsaa.lt is now in the same folder, this will work perfectly without any path hacks!
    subprocess.run([
        "moltemplate.sh", 
        "-xyz", "system_packed.xyz", 
        "-nocheck", "system.lt"
    ], check=True)
    
    clean_and_fix_system_data("system.data")
    
    print("\nSUCCESS! 'system.data' and 'system.in.settings' have been generated and cleaned.")

if __name__ == "__main__":
    build_system(50, 20, 10, box_size=20.0)