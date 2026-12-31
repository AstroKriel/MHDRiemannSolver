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
from scipy.optimize import root_scalar as scipy_root_scalar

## local
from aegir import mhd_state

##
## === CONSTANTS
##

## the loosest absolute tolerance that still holds near-zero components to `SOLUTION_RELATIVE_TOLERANCE`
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


@dataclass(frozen=True)
class _RarefactionCurve:
    """One integrated rarefaction curve, from its upstream state at `curve_length = 0` to its end pressure."""

    interpolate_curve_vector: Callable[[float], _CurveVector]
    curve_length: float
    final_curve_vector: _CurveVector
    entropy_constant: float
    gamma: float

    def build_primitive_state(
        self,
        *,
        curve_length: float,
    ) -> mhd_state.PrimitiveState:
        """Return the state at `curve_length` along the curve."""
        return _build_primitive_state(
            curve_vector=self.interpolate_curve_vector(curve_length),
            entropy_constant=self.entropy_constant,
            gamma=self.gamma,
        )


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
    wave_direction: mhd_state.WaveDirections,
    transverse_direction: tuple[float, float],
) -> PrimitiveVector:
    """
    Return the right eigenvector of the `wave_family` characteristic moving in `wave_direction`, ordered
    `(rho, v_0, v_1, v_2, b_1, b_2, p)`, in the normalisation of Roe & Balsara (1996), SIAM J. Appl. Math.
    56, 57, which stays finite where `c_fast` or `c_slow` meets `c_alfven`.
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
    fast_slow_squared_difference = c_fast_squared - c_slow_squared
    if fast_slow_squared_difference > 0.0:
        alpha_fast = math.sqrt(max(sound_speed**2 - c_slow_squared, 0.0) / fast_slow_squared_difference)
        alpha_slow = math.sqrt(max(c_fast_squared - sound_speed**2, 0.0) / fast_slow_squared_difference)
    else:
        ## where `c_fast == c_slow` every split of the weights gives valid eigenvectors (so an even one)
        alpha_fast = 1.0 / math.sqrt(2.0)
        alpha_slow = 1.0 / math.sqrt(2.0)
    normal_field_sign = math.copysign(1.0, magnetic_field_normal)
    if wave_family == mhd_state.WaveFamilies.Fast:
        amplitude = alpha_fast
        characteristic_speed = c_fast
        transverse_velocity_scale = -wave_direction.sign * alpha_slow * c_slow * normal_field_sign
        transverse_field_scale = alpha_slow * math.sqrt(density) * sound_speed
    else:
        amplitude = alpha_slow
        characteristic_speed = c_slow
        transverse_velocity_scale = wave_direction.sign * alpha_fast * c_fast * normal_field_sign
        transverse_field_scale = -alpha_fast * math.sqrt(density) * sound_speed
    direction_1, direction_2 = transverse_direction
    return numpy.array(
        [
            density * amplitude,
            wave_direction.sign * amplitude * characteristic_speed,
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
    wave_direction: mhd_state.WaveDirections,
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
        wave_direction=wave_direction,
        transverse_direction=transverse_direction,
    )
    direction_1, direction_2 = transverse_direction
    field_strength_component = eigenvector[4] * direction_1 + eigenvector[5] * direction_2
    plane_length = math.hypot(eigenvector[6], field_strength_component)
    return pressure_orientation * eigenvector[1:] / plane_length


def _integrate_rarefaction_curve(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> _RarefactionCurve:
    """
    Integrate along the `wave_family` integral curve from `upstream_primitive_state` until the pressure
    reaches `pressure_downstream`, keeping the interpolant; raises `ValueError` if the transverse field
    vanishes first.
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
            wave_direction=wave_direction,
            transverse_direction=transverse_direction,
            pressure_orientation=pressure_orientation,
        )

    def compute_pressure_residual(
        curve_vector: _CurveVector,
    ) -> float:
        return float(curve_vector[5] - pressure_downstream)

    def compute_field_strength(
        curve_vector: _CurveVector,
    ) -> float:
        direction_1, direction_2 = transverse_direction
        return float(curve_vector[3] * direction_1 + curve_vector[4] * direction_2)

    curve_events = [_TerminalEvent(compute_value=compute_pressure_residual)]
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
    ## `DOP853` needs fewer steps than `RK45` at tight tolerances
    rarefaction_ode_solution = scipy_solve_ivp(
        fun=compute_curve_tangent_from_vector,
        t_span=(0.0, numpy.inf),
        y0=initial_vector,
        method="DOP853",
        dense_output=True,
        events=curve_events,
        rtol=mhd_state.SOLUTION_RELATIVE_TOLERANCE,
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
    return _RarefactionCurve(
        interpolate_curve_vector=rarefaction_ode_solution.sol,
        curve_length=float(rarefaction_ode_solution.t[-1]),
        final_curve_vector=final_curve_vector,
        entropy_constant=entropy_constant,
        gamma=gamma,
    )


def solve_rarefaction(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> mhd_state.PrimitiveState:
    """
    Integrate along the fast/slow integral curve from `upstream_primitive_state` until the pressure reaches
    `pressure_downstream`; density follows the upstream entropy algebraically, since the wave is isentropic.

    Raises `ValueError` if the transverse field vanishes first: a fast rarefaction can lower the pressure only
    to a floor, where its transverse field reaches zero.
    """
    rarefaction_curve = _integrate_rarefaction_curve(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        pressure_downstream=pressure_downstream,
        wave_family=wave_family,
        wave_direction=wave_direction,
    )
    final_curve_vector = rarefaction_curve.final_curve_vector
    return mhd_state.PrimitiveState(
        density=(pressure_downstream / rarefaction_curve.entropy_constant)**(1.0 / gamma),
        velocity_normal=final_curve_vector[0],
        velocity_transverse_1=final_curve_vector[1],
        velocity_transverse_2=final_curve_vector[2],
        magnetic_field_transverse_1=final_curve_vector[3],
        magnetic_field_transverse_2=final_curve_vector[4],
        pressure=pressure_downstream,
    )


def _compute_speed_residual(
    *,
    rarefaction_curve: _RarefactionCurve,
    curve_length: float,
    self_similar_speed: float,
    magnetic_field_normal: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> float:
    """Return the `wave_family` characteristic speed at `curve_length` minus `self_similar_speed`."""
    primitive_state = rarefaction_curve.build_primitive_state(curve_length=curve_length)
    magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=rarefaction_curve.gamma,
    )
    characteristic_speed = (
        primitive_state.velocity_normal +
        wave_direction.sign * magnetosonic_speeds.get_speed(wave_family=wave_family)
    )
    return characteristic_speed - self_similar_speed


def _find_matching_curve_length(
    *,
    rarefaction_curve: _RarefactionCurve,
    self_similar_speed: float,
    magnetic_field_normal: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> float:
    """
    Return the curve length where the characteristic speed equals `self_similar_speed`, or the nearer end
    of the curve when the speed lies outside the fan.
    """

    def compute_speed_residual_at(
        curve_length: float,
    ) -> float:
        return _compute_speed_residual(
            rarefaction_curve=rarefaction_curve,
            curve_length=curve_length,
            self_similar_speed=self_similar_speed,
            magnetic_field_normal=magnetic_field_normal,
            wave_family=wave_family,
            wave_direction=wave_direction,
        )

    start_speed_residual = compute_speed_residual_at(0.0)
    end_speed_residual = compute_speed_residual_at(rarefaction_curve.curve_length)
    if start_speed_residual * end_speed_residual <= 0.0:
        speed_match_root = scipy_root_scalar(
            compute_speed_residual_at,
            method="brentq",
            bracket=(0.0, rarefaction_curve.curve_length),
        )
        return float(speed_match_root.root)
    elif abs(start_speed_residual) < abs(end_speed_residual):
        return 0.0
    else:
        return rarefaction_curve.curve_length


def sample_rarefaction(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
    self_similar_speeds: NDArray[Any],
) -> list[mhd_state.PrimitiveState]:
    """
    Return the state inside the rarefaction fan at each speed `x / t` in `self_similar_speeds`: the point on
    the integral curve where the `wave_family` characteristic speed equals it. Speeds outside the fan return
    the nearer of its edge states.
    """
    rarefaction_curve = _integrate_rarefaction_curve(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        pressure_downstream=pressure_downstream,
        wave_family=wave_family,
        wave_direction=wave_direction,
    )
    sampled_primitive_states: list[mhd_state.PrimitiveState] = []
    for self_similar_speed in self_similar_speeds:
        curve_length = _find_matching_curve_length(
            rarefaction_curve=rarefaction_curve,
            self_similar_speed=float(self_similar_speed),
            magnetic_field_normal=magnetic_field_normal,
            wave_family=wave_family,
            wave_direction=wave_direction,
        )
        sampled_primitive_states.append(rarefaction_curve.build_primitive_state(curve_length=curve_length))
    return sampled_primitive_states


## } MODULE
