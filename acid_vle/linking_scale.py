import numpy as np
from properties import R, MW_H2SO4, MW_H2O
from vle_solver import run_vlce_flash_calculation
from mass_transfer import mass_transfer_coefficient
from properties import water_mole_fraction, h2so4_mole_fraction
from constants import T_air, P, mol_weight_h2o, mol_weight_h2so4

def linking_scale(mass_percentage_H2SO4, T_system, P_system, diameter, mass_frac_required, dt, rpm):

    """
    Conceptual framework for a Linking scale for the thermodynamic and the Masstransfer.

    Assumptions: Isothermal, Film theory(gas phase equilibrium in the interfacial film), Steady state and no accumulationa nd flat profile in the interfacial film. 
    
    Args:
        mass_percentage_H2SO4 : Initial mass fraction of H2SO4.
        T_system (float): System temperature in K.
        P_system (float): System pressure in Pa.
        diameter (float): equivalent diameter of the rectangular disk to a circle. 
        mass_frac_required: required mass  
        
    Returns:
        tuple: Equilibrium compositions (x, y) and phase split (V/F).
    """

    x_liquid_H2O_plot = []
    x_liquid_H2SO4_plot = []
    time = 0
    mass_percentage_plot = []
    
    area = np.pi * diameter**2


    while mass_percentage_H2SO4  < mass_frac_required:
        # Calculate the VLE for the global mass percentage

        sol_equi = run_vlce_flash_calculation(mass_percentage_H2SO4, T_system, P_system)

        gas_mole_frac_H2SO4 = sol_equi[1][0]
        gas_mole_frac_H2O = sol_equi[1][1]
        density = sol_equi[2]
        # print("density",  density, mass_percentage_H2SO4)

        # calculate the mass transfer coefficient 
        # TODO: impliment the proper MTC for the spinning wafer
        # def mass_transfer_coefficient(density , rpm , diameter , viscosity ,  T_air, P_air, mode = "lam disk"):

        mtc_H2O = mass_transfer_coefficient(density , rpm , diameter , 1, T_system, P_system)#, mode = "Turb spin") 
        mtc_H2SO4 = mass_transfer_coefficient(density , rpm , diameter , 1, T_system, P_system)#, mode = "Turb spin")
        # print("MTC",mtc_H2O) 
        

        # calculate the gas water composition which is less than the liquid composition needed for chemical potential and mass transfer from liq to gas
        gas_bulk_mole_frac_H2O = water_mole_fraction(T_air)[0]
        gass_bulk_mole_frac_H2SO4 = 0.0
        
        # calculate if the mole fraction of liquid is greater than the gas
        if gas_bulk_mole_frac_H2O > gas_mole_frac_H2O:
            print("chemical potential not possible for amss transfer to gas from liquid")
            
        else:

            # print("gas equilibrium mole frac", gas_mole_frac_H2O, gas_mole_frac_H2SO4)
            # print("gas mole frac bulk", gas_bulk_mole_frac_H2O, gass_bulk_mole_frac_H2SO4)
            mole_flux_H2O =   mtc_H2O * P_system/(R * T_air) * (gas_mole_frac_H2O-  gas_bulk_mole_frac_H2O )
            mole_flux_H2SO4 =   mtc_H2SO4 * P_system/(R * T_air) * ( gas_mole_frac_H2SO4 - gass_bulk_mole_frac_H2SO4 )

            # Update the new mole faction in the liquid phase
            x_glob_old = h2so4_mole_fraction(mass_percentage_H2SO4, T_system)
            mole_frac_glob_old_H2SO4 = x_glob_old["mole_fraction_H2SO4"]
            # mole_frac_glob_old_H2O = mole_frac_glob_old["mole_fraction_H2O"]

            n_glob_old_H2SO4 = x_glob_old["moles_H2SO4"]
            n_glob_old_H2O = x_glob_old["moles_H2O"]

            

            # mole_update_H2SO4 =  n_glob_old_H2SO4 - (area * mole_flux_H2SO4 * dt)
            mole_update_H2SO4 = n_glob_old_H2SO4
            mole_update_H2O =  n_glob_old_H2O - (area * mole_flux_H2O * dt)

            mole_frac_update_H2SO4 =  mole_update_H2SO4 / (mole_update_H2SO4 + mole_update_H2O)
            mole_frac_update_H2O =  mole_update_H2O / (mole_update_H2SO4 + mole_update_H2O)
            # for the plotting of the H2O with time
            x_liquid_H2O_plot.append(mole_frac_update_H2O)
            x_liquid_H2SO4_plot.append(mole_frac_update_H2SO4)
            time += dt
            # print("time", time)
            # print("mole_frac_update_H2SO4, mole_frac_update_H2O", mole_frac_update_H2SO4, mole_frac_update_H2O)
            # Final mass of the H2O and H2SO4
            mass_h2so4 = mole_update_H2SO4 * mol_weight_h2so4
            mass_h2o = mole_update_H2O * mol_weight_h2o

            mass_percentage_H2SO4 = (mass_h2so4 / (mass_h2so4 + mass_h2o)) * 100
            print("Mass percentage = ", mass_percentage_H2SO4)
            mass_percentage_plot.append(mass_percentage_H2SO4)


    return x_liquid_H2O_plot, x_liquid_H2SO4_plot, time, mass_percentage_plot

