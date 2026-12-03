"""Root re-export of acid_vle.gas_phase for backwards-compatible top-level imports."""
from acid_vle.gas_phase import (  # noqa: F401
    RK_PARAMS,
    get_psat_h2so4_que,
    get_psat_so3_que,
    calculate_h2so4_gas_dissociation_kp,
    calculate_rk_pure_fugacity_coeff,
    calculate_rk_mixture_fugacity_coeffs,
)
