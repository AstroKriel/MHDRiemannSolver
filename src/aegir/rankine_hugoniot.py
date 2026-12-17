## { MODULE

##
## === DEPENDENCIES
##

## local
from aegir import mhd_state

##
## === JUMP-CONDITION RESIDUAL
##


def compute_jump_residual(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    downstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    shock_speed: float,
) -> mhd_state.ConservedVector:
    """
    Residual of the Rankine-Hugoniot jump conditions across a discontinuity moving
    at `shock_speed`: `flux - shock_speed * conserved_vector` must be continuous
    across any valid discontinuity (shock, contact, or rotational); zero means
    `upstream_primitive_state` and `downstream_primitive_state` are consistent jump states for that `shock_speed`.
    """
    upstream_conserved_vector = mhd_state.compute_conserved_vector(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    downstream_conserved_vector = mhd_state.compute_conserved_vector(
        primitive_state=downstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    upstream_flux = mhd_state.compute_flux(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    downstream_flux = mhd_state.compute_flux(
        primitive_state=downstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    upstream_term = upstream_flux - shock_speed * upstream_conserved_vector
    downstream_term = downstream_flux - shock_speed * downstream_conserved_vector
    return upstream_term - downstream_term


## } MODULE
