# H2SO4_evaps

File is devided into the initial Kinetics parameter equations like the heat transfer coefficient and mass transfer coefficient heat capacity etc. 

The model is devided into 2 scale.
### The Micro scale:
The reaction equilibrium among all the gas phase component and the liquid phase dissociated component is calculated using data regression parameters. 
The gives the equilibrium concentration in the liquid phase and gas phase for 'HSO4-', 'SO4--', 'H2O', 'H3O+', 'SO3', 'H5O2+'. This gives the moles of component that will be present based on the initial concentration of H2SO4 and H2O.

Note: 
- There are 8 components and 5 equilibrium constant that gives us 5 equation and 8 variables. We add a mass balance for H and S and a charge balance to complete the degree of freedoms. 
- Adding all these equationa nd using root finding algorithm has convergenc eissue due to selection of proper initial values.
- Hence, the initial mass and charge ablance is used to give us initial concentration of H2SO4, H2O and K3O+ with slight dissociation considered. And then these concentration is used to calculate the reaining component concentration from the reaction equilibrium.

Python library like the "pyequion2" is the 2nd best approach to use for this model but some charges are not present and using the thermodynamics equilibrium model from this library gives different ion concentrations. 

## Thermodynamics

The Thermodynamics part is devided into two section. 

The gas phase and the liquid phase from Huiling et al. 


### Gas phase 
- The gas phase fugacity is calculated using the Peng robinson equation.
- redlich kowng equation could also be used.

Python library of pyequion2 or thermopack could be used but using hard coded equation to calculate the equation of state pressure form the mixture and the activity is used. 

### Liquid Phase
  
- The Liquid phase fugacity is calculated using the activity coefficient model.
- This is divided into a short scale interaction using the eNRTL model. The activity for the components curently is in the order of magnitude 10-1.


- The long scale interaction is calculated using the pitzer-debye huckle model for eelctrolytes. The activity curenty is in the oder of magnitude of infinity which is unrealistic and need to look into some error or bugs in the code.
- The python library pyequion2 gives activity in the order of magnitude of 10-1. But has a different ions compared to the paper.

