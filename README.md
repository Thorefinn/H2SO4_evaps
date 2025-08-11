# H2SO4_evaps

File is devided into the initial Kinetics parameter equations like the heat transfer coefficient and mass transfer coefficient heat capacity etc. 

The model is devided into 2 scale.
### The Micro scale:
The reaction equilibrium among all the gas phase component and the liquid phase dissociated component is calculated using data regression parameters. 
The gives the equilibrium concentration in the liquid phase and gas phase for 'HSO4-', 'SO4--', 'H2O', 'H3O+', 'SO3', 'H5O2+'. This gives the moles of component that will be present based on the initial concentration of H2SO4 and H2O.

Note: 
- There are 8 components and 5 equilibrium constant that gives us 5 equation and 8 variables. We add a mass balance for H and S and a charge balance to complete the degree of freedoms. 
- Adding all these equationa nd using root finding algorithm has convergenc eissue due to selection of proper initial values.
- Hence, the initial mass and charge ablance is used to give us initial concentration of H2SO4, H2O and K3O+ with slight dissociation considered. 


The Thermodynamics part is devided into two section. 

- The gas phase fugacity is calculated using the Peng robinson equation.
- The Liquid phase fugacity is calculated using the activity coefficient model.
- The short scale interaction is calculated using the
