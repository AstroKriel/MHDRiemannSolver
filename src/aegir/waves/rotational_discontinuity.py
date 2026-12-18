## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## third-party
import numpy

## local
from aegir import mhd_state

##
## === ROTATIONAL (ALFVEN) DISCONTINUITY
##


def rotate_transverse_field(
    *,
    magnetic_field_transverse_1: float,
    magnetic_field_transverse_2: float,
    angle: float,
) -> tuple[float, float]:
    """Rotate the transverse field by `angle` radians."""
    cos_angle = numpy.cos(angle)
    sin_angle = numpy.sin(angle)
    return (
        float(magnetic_field_transverse_1 * cos_angle - magnetic_field_transverse_2 * sin_angle),
        float(magnetic_field_transverse_1 * sin_angle + magnetic_field_transverse_2 * cos_angle),
    )


def apply_rotation(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    angle: float,
    wave_direction: mhd_state.WaveDirections,
) -> mhd_state.PrimitiveState:
    """
    Rotate the transverse field of `upstream_primitive_state` by `angle` radians across a rotational
    discontinuity moving along `v_0 - c_alfven` or `v_0 + c_alfven`, as `wave_direction` sets; density,
    pressure and normal velocity carry over.
    """
    velocity_jump_sign = -wave_direction.sign * math.copysign(1.0, magnetic_field_normal)
    new_magnetic_field_transverse_1, new_magnetic_field_transverse_2 = rotate_transverse_field(
        magnetic_field_transverse_1=upstream_primitive_state.magnetic_field_transverse_1,
        magnetic_field_transverse_2=upstream_primitive_state.magnetic_field_transverse_2,
        angle=angle,
    )
    delta_magnetic_field_transverse_1 = (
        new_magnetic_field_transverse_1 - upstream_primitive_state.magnetic_field_transverse_1
    )
    delta_magnetic_field_transverse_2 = (
        new_magnetic_field_transverse_2 - upstream_primitive_state.magnetic_field_transverse_2
    )
    inverse_sqrt_density = 1.0 / numpy.sqrt(upstream_primitive_state.density)
    velocity_transverse_1_downstream = (
        upstream_primitive_state.velocity_transverse_1 +
        velocity_jump_sign * delta_magnetic_field_transverse_1 * inverse_sqrt_density
    )
    velocity_transverse_2_downstream = (
        upstream_primitive_state.velocity_transverse_2 +
        velocity_jump_sign * delta_magnetic_field_transverse_2 * inverse_sqrt_density
    )
    return mhd_state.PrimitiveState(
        density=upstream_primitive_state.density,
        velocity_normal=upstream_primitive_state.velocity_normal,
        velocity_transverse_1=velocity_transverse_1_downstream,
        velocity_transverse_2=velocity_transverse_2_downstream,
        magnetic_field_transverse_1=new_magnetic_field_transverse_1,
        magnetic_field_transverse_2=new_magnetic_field_transverse_2,
        pressure=upstream_primitive_state.pressure,
    )


## } MODULE
