import numpy as np
from constants import mol_weight_air, mol_weight_h2so4, mol_weight_h2o, dif_vol
from utils import water_mole_fraction, reynolds_number_radial, scmidt_number

def D_ij(T,P):                                              # Calculation of diffusion coefficients for the diffusion pairs

    Dij = np.empty(3)
    M_mass_g=np.multiply(np.array([mol_weight_air, mol_weight_h2so4, mol_weight_h2o]),1000)
    # Interaction of Air and H2SO4
    Dij[0] = ((1e-3*(T**1.75))*(((1/M_mass_g[0])+ (1/M_mass_g[1]))**(1/2)))/(P*1e-5*(((dif_vol[0]**(1/3))+(dif_vol[1]**(1/3)))**2))
    # Interaction of Air and H2O
    Dij[1] = ((1e-3*(T**1.75))*(((1/M_mass_g[0])+ (1/M_mass_g[2]))**(1/2)))/(P*1e-5*(((dif_vol[0]**(1/3))+(dif_vol[1]**(1/3)))**2))
    
    # Interaction of H2SO4 and H2O
    Dij[2] = ((1e-3*(T**1.75))*(((1/M_mass_g[1])+ (1/M_mass_g[2]))**(1/2)))/(P*1e-5*(((dif_vol[1]**(1/3))+(dif_vol[1]**(1/3)))**2))

    return Dij


def Dif_imix(y,T,P_tot):                                     # Calculation of mixture diffusion coefficient

    Dij=np.empty(3)

    # Placing the calculated functional value to this array for molecular diffusion of i in j
    Dij=np.multiply(D_ij(T,P_tot),1e-4) #1e-4 for cm2 to m2, unit is m2/s
    # y is the mole fraction of component in gas mixture
    D_imix=np.empty(3)
    # Air in mixture
    D_imix[0] = (1 - y[0]) / (y[1]/Dij[0] + y[2]/Dij[1])
    
    # H2SO4 in mixture
    D_imix[1] = (1 - y[1]) / (y[0]/Dij[0] + y[2]/Dij[2])
    
    # H2O in mixture
    D_imix[2] = (1 - y[2]) / (y[0]/Dij[1] + y[1]/Dij[2])
    

    return D_imix



# Mass transfer coefficient for turbulent spinning disk
def mass_transfer_coefficient(density , rpm , diameter , viscosity , T_air, P_air, mode = "lam disk"):

    # calculate the diffussion in the gasses
    y_H2O, y_air = water_mole_fraction(T_air, RH=0.01, P_total=P_air)

    y_H2SO4 = 0.0  # extra component

    y = np.array([ y_air, y_H2SO4, y_H2O])  # [H2SO4, air, H2O]

    d_i_gas = Dif_imix( y,T_air,P_air)[2] # last component is H2O from the D_ij function 
    # print("diffusivity", Dif_imix( y,T_air,P_air))
    
    # TODO: chech the correlation from perrys on reference turbulent 55, 138 p 241
    # laminar is 138.p240 101.p60 138.p240 perrys 
    if mode == "Turb spin":
        # def reynolds_number_radial(density , rpm , diameter , viscosity): # Diameter here is the charecteristic length
        N_rayneolds = reynolds_number_radial(density , rpm , diameter , viscosity)
        N_schmidt = scmidt_number(viscosity , density , d_i_gas)

        k_mtc =  (5.6 * (N_rayneolds^1.1) * (N_schmidt^(1/3))) * d_i_gas / diameter  # also see this paper for laminar and turbulent regions: https://doi.org/10.1016/j.ijheatmasstransfer.2016.08.076

    elif mode == "lam disk":
        k_mtc = (8/ np.pi) *(d_i_gas / diameter)  # perrys hand book laminar stationary disk

    return k_mtc
