## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import (
    Any,
    ClassVar,
    TypeAlias,
)

## third-party
import numpy
from numpy.typing import NDArray
from scipy.integrate import solve_ivp as scipy_solve_ivp

## local
from aegir import mhd_state

##
## === CONSTANTS
##

_RAREFACTION_RELATIVE_TOLERANCE: float = 1e-10
_RAREFACTION_ABSOLUTE_TOLERANCE: float = 1e-12

##
## === TYPE ALIASES
##

PrimitiveVector: TypeAlias = NDArray[Any]
_CurveVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _TerminalEvent:
    """A `solve_ivp` event that stops the integration where `compute_value` crosses zero."""

    compute_value: Callable[[_CurveVector], float]
    terminal: ClassVar[bool] = True

    def __call__(
        self,
        _curve_length: float,
        curve_vector: _CurveVector,
    ) -> float:
        return self.compute_value(curve_vector)


##
## === EIGENVECTORS
##


def compute_transverse_direction(
    *,
    primitive_state: mhd_state.PrimitiveState,
) -> tuple[float, float]:
    """
    Return the unit direction of the transverse field of `primitive_state`; where the field vanishes every
    direction gives valid fast and slow eigenvectors, so a fixed one is returned.
    """
    magnitude = primitive_state.magnetic_field_transverse_magnitude
    if magnitude == 0.0:
        return (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    else:
        return (
            primitive_state.magnetic_field_transverse_1 / magnitude,
            primitive_state.magnetic_field_transverse_2 / magnitude,
        )


def compute_primitive_eigenvector(
    *,
    primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    wave_family: mhd_state.WaveFamilies,
    wave_speed_sign: float,
    transverse_direction: tuple[float, float],
) -> PrimitiveVector:
    """
    Return the right eigenvector of the `v_0 + c_fast` or `v_0 + c_slow` characteristic (signed by
    `wave_speed_sign`), ordered `(rho, v_0, v_1, v_2, b_1, b_2, p)`, in the normalisation of Roe & Balsara
    (1996), SIAM J. Appl. Math. 56, 57, which stays finite where `c_fast` or `c_slow` meets `c_alfven`.
    """
    density = primitive_state.density
    sound_speed = mhd_state.compute_sound_speed(
        primitive_state=primitive_state,
        gamma=gamma,
    )
    magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    c_fast = magnetosonic_speeds.c_fast
    c_slow = magnetosonic_speeds.c_slow
    c_fast_squared = c_fast**2
    c_slow_squared = c_slow**2
    speed_gap_squared = c_fast_squared - c_slow_squared
    if speed_gap_squared > 0.0:
        alpha_fast = math.sqrt(max(sound_speed**2 - c_slow_squared, 0.0) / speed_gap_squared)
        alpha_slow = math.sqrt(max(c_fast_squared - sound_speed**2, 0.0) / speed_gap_squared)
    else:
        alpha_fast = 1.0 / math.sqrt(2.0)
        alpha_slow = 1.0 / math.sqrt(2.0)
    normal_field_sign = math.copysign(1.0, magnetic_field_normal)
    if wave_family == mhd_state.WaveFamilies.Fast:
        amplitude = alpha_fast
        characteristic_speed = c_fast
        transverse_velocity_scale = -wave_speed_sign * alpha_slow * c_slow * normal_field_sign
        transverse_field_scale = alpha_slow * math.sqrt(density) * sound_speed
    else:
        amplitude = alpha_slow
        characteristic_speed = c_slow
        transverse_velocity_scale = wave_speed_sign * alpha_fast * c_fast * normal_field_sign
        transverse_field_scale = -alpha_fast * math.sqrt(density) * sound_speed
    direction_1, direction_2 = transverse_direction
    return numpy.array(
        [
            density * amplitude,
            wave_speed_sign * amplitude * characteristic_speed,
            transverse_velocity_scale * direction_1,
            transverse_velocity_scale * direction_2,
            transverse_field_scale * direction_1,
            transverse_field_scale * direction_2,
            density * amplitude * sound_speed**2,
        ],
    )


##
## === RAREFACTION SOLVE
##


def _build_primitive_state(
    *,
    curve_vector: _CurveVector,
    entropy_constant: float,
    gamma: float,
) -> mhd_state.PrimitiveState:
    """Return the state at `curve_vector`, ordered `(v_0, v_1, v_2, b_1, b_2, p)`, with isentropic density."""
    pressure = curve_vector[5]
    return mhd_state.PrimitiveState(
        density=(pressure / entropy_constant)**(1.0 / gamma),
        velocity_normal=curve_vector[0],
        velocity_transverse_1=curve_vector[1],
        velocity_transverse_2=curve_vector[2],
        magnetic_field_transverse_1=curve_vector[3],
        magnetic_field_transverse_2=curve_vector[4],
        pressure=pressure,
    )


def _compute_curve_tangent(
    *,
    curve_vector: _CurveVector,
    entropy_constant: float,
    magnetic_field_normal: float,
    gamma: float,
    wave_family: mhd_state.WaveFamilies,
    wave_speed_sign: float,
    transverse_direction: tuple[float, float],
    pressure_orientation: float,
) -> _CurveVector:
    """
    Return the tangent of the `wave_family` integral curve at `curve_vector`, pointed so pressure moves with
    `pressure_orientation`, and scaled to unit length in the plane of pressure and transverse field strength;
    the step stays finite when either one stops changing along the curve.
    """
    primitive_state = _build_primitive_state(
        curve_vector=curve_vector,
        entropy_constant=entropy_constant,
        gamma=gamma,
    )
    eigenvector = compute_primitive_eigenvector(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        wave_family=wave_family,
        wave_speed_sign=wave_speed_sign,
        transverse_direction=transverse_direction,
    )
    direction_1, direction_2 = transverse_direction
    field_strength_component = eigenvector[4] * direction_1 + eigenvector[5] * direction_2
    plane_length = math.hypot(eigenvector[6], field_strength_component)
    return pressure_orientation * eigenvector[1:] / plane_length


def solve_rarefaction(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_speed_sign: float,
) -> mhd_state.PrimitiveState:
    """
    Integrate along the fast/slow integral curve from `upstream_primitive_state` until the pressure reaches
    `pressure_downstream`; density follows the upstream entropy algebraically, since the wave is isentropic.

    Raises `ValueError` if the transverse field vanishes first: a fast rarefaction can lower the pressure only
    to a floor, where its transverse field reaches zero.

    Parameters
    ---
    - `wave_speed_sign`:
        `+1.0` for the `v_0 + c_fast` or `v_0 + c_slow` branch; `-1.0` for `v_0 - c_fast` or `v_0 - c_slow`.
    """
    entropy_constant = upstream_primitive_state.pressure / upstream_primitive_state.density**gamma
    transverse_direction = compute_transverse_direction(primitive_state=upstream_primitive_state)
    pressure_orientation = math.copysign(1.0, pressure_downstream - upstream_primitive_state.pressure)

    def compute_curve_tangent_from_vector(
        _curve_length: float,
        curve_vector: _CurveVector,
    ) -> _CurveVector:
        return _compute_curve_tangent(
            curve_vector=curve_vector,
            entropy_constant=entropy_constant,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            wave_family=wave_family,
            wave_speed_sign=wave_speed_sign,
            transverse_direction=transverse_direction,
            pressure_orientation=pressure_orientation,
        )

    def compute_pressure_gap(
        curve_vector: _CurveVector,
    ) -> float:
        return float(curve_vector[5] - pressure_downstream)

    def compute_field_strength(
        curve_vector: _CurveVector,
    ) -> float:
        direction_1, direction_2 = transverse_direction
        return float(curve_vector[3] * direction_1 + curve_vector[4] * direction_2)

    curve_events = [_TerminalEvent(compute_value=compute_pressure_gap)]
    if upstream_primitive_state.magnetic_field_transverse_magnitude > 0.0:
        curve_events.append(_TerminalEvent(compute_value=compute_field_strength))
    initial_vector = numpy.array(
        [
            upstream_primitive_state.velocity_normal,
            upstream_primitive_state.velocity_transverse_1,
            upstream_primitive_state.velocity_transverse_2,
            upstream_primitive_state.magnetic_field_transverse_1,
            upstream_primitive_state.magnetic_field_transverse_2,
            upstream_primitive_state.pressure,
        ],
    )
    rarefaction_ode_solution = scipy_solve_ivp(
        fun=compute_curve_tangent_from_vector,
        t_span=(0.0, numpy.inf),
        y0=initial_vector,
        method="RK45",
        events=curve_events,
        rtol=_RAREFACTION_RELATIVE_TOLERANCE,
        atol=_RAREFACTION_ABSOLUTE_TOLERANCE,
    )
    if not rarefaction_ode_solution.success:
        scipy_message = rarefaction_ode_solution.message.rstrip(".")
        raise RuntimeError(f"rarefaction ode integration failed: {scipy_message}.")
    final_curve_vector = rarefaction_ode_solution.y[:, -1]
    if (len(curve_events) > 1) and (rarefaction_ode_solution.t_events[1].size > 0):
        raise ValueError(
            f"`pressure_downstream` must lie within reach of a {wave_family.value} rarefaction from "
            f"`upstream_primitive_state`; got {pressure_downstream}, while the transverse field vanishes at "
            f"pressure {final_curve_vector[5]}.",
        )
    return mhd_state.PrimitiveState(
        density=(pressure_downstream / entropy_constant)**(1.0 / gamma),
        velocity_normal=final_curve_vector[0],
        velocity_transverse_1=final_curve_vector[1],
        velocity_transverse_2=final_curve_vector[2],
        magnetic_field_transverse_1=final_curve_vector[3],
        magnetic_field_transverse_2=final_curve_vector[4],
        pressure=pressure_downstream,
    )


## } MODULE
