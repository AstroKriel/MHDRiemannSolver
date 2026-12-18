## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## local
from aegir import mhd_state, riemann_types

##
## === RYU & JONES (1995)
##


def build_ryu_jones_2a_problem() -> riemann_types.RiemannProblem:
    """Return the shock tube of Ryu & Jones (1995), ApJ 442, 228, Figure 2a."""
    sqrt_four_pi = math.sqrt(4.0 * math.pi)
    return riemann_types.RiemannProblem(
        left_primitive_state=mhd_state.PrimitiveState(
            density=1.08,
            velocity_normal=1.2,
            velocity_transverse_1=0.01,
            velocity_transverse_2=0.5,
            magnetic_field_transverse_1=3.6 / sqrt_four_pi,
            magnetic_field_transverse_2=2.0 / sqrt_four_pi,
            pressure=0.95,
        ),
        right_primitive_state=mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=4.0 / sqrt_four_pi,
            magnetic_field_transverse_2=2.0 / sqrt_four_pi,
            pressure=1.0,
        ),
        magnetic_field_normal=2.0 / sqrt_four_pi,
        gamma=5.0 / 3.0,
    )


##
## === BRIO & WU (1988)
##


def build_brio_wu_problem() -> riemann_types.RiemannProblem:
    """
    Return the coplanar shock tube of Brio & Wu (1988), J. Comput. Phys. 75, 400, whose transverse field
    reverses across the discontinuity.
    """
    return riemann_types.RiemannProblem(
        left_primitive_state=mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=1.0,
            magnetic_field_transverse_2=0.0,
            pressure=1.0,
        ),
        right_primitive_state=mhd_state.PrimitiveState(
            density=0.125,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=-1.0,
            magnetic_field_transverse_2=0.0,
            pressure=0.1,
        ),
        magnetic_field_normal=0.75,
        gamma=2.0,
    )


## } MODULE
