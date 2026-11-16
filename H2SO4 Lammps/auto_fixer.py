import math
import os

def apply_geometric_mixing():
    # Make sure this is your exact absolute path!
    filename = "system.in.settings"
    
    print("Reading OPLS-AA diagonal terms to generate explicit FEP cross-terms...")
    
    with open(filename, 'r') as f:
        lines = f.readlines()
        
    coeffs = {}
    new_lines = []
    
    # Pass 1: Grab the diagonal terms and fix the 0.0 sigmas
    for line in lines:
        if line.strip().startswith("pair_coeff"):
            parts = line.split('#')[0].strip().split()
            if len(parts) >= 5:
                i = int(parts[1])
                j = int(parts[2])
                eps = float(parts[3])
                sig = float(parts[4])
                
                # FEP zero-sigma math fix
                if sig == 0.0: 
                    sig = 1.0
                    
                if i == j:
                    coeffs[i] = (eps, sig)
                    
                # Rewrite the line safely with lambda = 1.0
                new_lines.append(f"pair_coeff {i} {j} {eps:.6f} {sig:.6f} 1.0\n")
        else:
            new_lines.append(line)
            
    # Pass 2: Calculate and append all the missing cross-terms!
    new_lines.append("\n# --- EXPLICIT CROSS TERMS FOR FEP SOFT-CORE ---\n")
    types = sorted(list(coeffs.keys()))
    
    cross_count = 0
    for i in range(len(types)):
        for j in range(i + 1, len(types)):
            t1 = types[i]
            t2 = types[j]
            eps1, sig1 = coeffs[t1]
            eps2, sig2 = coeffs[t2]
            
            # OPLS-AA Geometric Mixing Rule
            eps_ij = math.sqrt(eps1 * eps2)
            sig_ij = math.sqrt(sig1 * sig2)
            
            new_lines.append(f"pair_coeff {t1} {t2} {eps_ij:.6f} {sig_ij:.6f} 1.0\n")
            cross_count += 1
            
    with open(filename, 'w') as f:
        f.writelines(new_lines)
        
    print(f"SUCCESS: Mapped {len(types)} active atom types and generated {cross_count} explicit cross-interactions!")

if __name__ == "__main__":
    apply_geometric_mixing()