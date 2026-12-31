## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import (
    Any,
    Self,
    TypeAlias,
)

## third-party
import numpy

from numpy.typing import NDArray
from scipy.optimize import root as scipy_root

## personal (remote)
from heimdall import layer_errors

## local
from aegir import (
    mhd_state,
    riemann_types,
)
from aegir.waves import (
    rarefaction,
    rotational_discontinuity,
    shock,
)

##
## === TYPE ALIASES
##

_ParamVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _SolvedWave:
    """
    One solved wave with the states either side of it: the wave moves into
    `upstream_primitive_state` and leaves `downstream_primitive_state` behind.
    """

    wave_propagation: riemann_types.WavePropagation
    upstream_primitive_state: mhd_state.PrimitiveState
    downstream_primitive_state: mhd_state.PrimitiveState


@dataclass(frozen=True)
class _SolvedFan:
    """
    The 6 solved waves of the fan, each side solved outward from its given state;
    the contact lies between the two slow waves.
    """

    left_fast_solved_wave: _SolvedWave
    left_rotation_discontinuity_solved_wave: _SolvedWave
    left_slow_solved_wave: _SolvedWave
    right_slow_solved_wave: _SolvedWave
    right_rotation_discontinuity_solved_wave: _SolvedWave
    right_fast_solved_wave: _SolvedWave


@dataclass(frozen=True)
class RiemannParams:
    """The 5 free parameters root-found to pin down the fan."""

    left_fast_wave_downstream_pressure: float
    left_rotation_angle: float
    pressure_star: float
    right_rotation_angle: float
    right_fast_wave_downstream_pressure: float

    @classmethod
    def from_param_vector(
        cls,
        *,
        param_vector: _ParamVector,
    ) -> Self:
        """Unpack `param_vector`, whose pressures are stored as logarithms."""
        return cls(
            left_fast_wave_downstream_pressure=float(numpy.exp(param_vector[0])),
            left_rotation_angle=param_vector[1],
            pressure_star=float(numpy.exp(param_vector[2])),
            right_rotation_angle=param_vector[3],
            right_fast_wave_downstream_pressure=float(numpy.exp(param_vector[4])),
        )


##
## === WAVE DISPATCH
##


def _solve_wave(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> _SolvedWave:
    """
    Solve one fast/slow wave, dispatching to a shock or a rarefaction by the
    sign of `pressure_downstream - upstream_primitive_state.pressure`.
    """
    upstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    c_upstream = upstream_magnetosonic_speeds.get_speed(wave_family=wave_family)
    if pressure_downstream > upstream_primitive_state.pressure:
        shock_solution = shock.solve_shock(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            pressure_downstream=pressure_downstream,
            wave_family=wave_family,
            wave_direction=wave_direction,
        )
        return _SolvedWave(
            wave_propagation=riemann_types.WavePropagation(
                wave_type=riemann_types.WaveTypes.Shock,
                head_speed=shock_solution.shock_speed,
                tail_speed=shock_solution.shock_speed,
            ),
            upstream_primitive_state=upstream_primitive_state,
            downstream_primitive_state=shock_solution.downstream_primitive_state,
        )
    else:
        downstream_primitive_state = rarefaction.solve_rarefaction(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            pressure_downstream=pressure_downstream,
            wave_family=wave_family,
            wave_direction=wave_direction,
        )
        downstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=downstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )
        c_downstream = downstream_magnetosonic_speeds.get_speed(wave_family=wave_family)
        head_speed = upstream_primitive_state.velocity_normal + wave_direction.sign * c_upstream
        tail_speed = downstream_primitive_state.velocity_normal + wave_direction.sign * c_downstream
        return _SolvedWave(
            wave_propagation=riemann_types.WavePropagation(
                wave_type=riemann_types.WaveTypes.Rarefaction,
                head_speed=min(head_speed, tail_speed),
                tail_speed=max(head_speed, tail_speed),
            ),
            upstream_primitive_state=upstream_primitive_state,
            downstream_primitive_state=downstream_primitive_state,
        )


def _solve_rotation_discontinuity(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    angle: float,
    wave_direction: mhd_state.WaveDirections,
) -> _SolvedWave:
    """Solve the (sharp) rotational discontinuity that rotates `upstream_primitive_state` by `angle`."""
    c_alfven = mhd_state.compute_alfven_speed(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
    )
    speed = upstream_primitive_state.velocity_normal + wave_direction.sign * c_alfven
    downstream_primitive_state = rotational_discontinuity.apply_rotation(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        angle=angle,
        wave_direction=wave_direction,
    )
    return _SolvedWave(
        wave_propagation=riemann_types.WavePropagation(
            wave_type=riemann_types.WaveTypes.RotationalDiscontinuity,
            head_speed=speed,
            tail_speed=speed,
        ),
        upstream_primitive_state=upstream_primitive_state,
        downstream_primitive_state=downstream_primitive_state,
    )


##
## === COUPLED SOLVE
##


def _compute_param_vector(
    *,
    riemann_params: RiemannParams,
) -> _ParamVector:
    """
    Return `riemann_params` flattened to the vector `scipy.optimize.root` operates on. Each pressure is stored
    as its logarithm so the root-find cannot step to a non-positive pressure.
    """
    return numpy.array(
        [
            numpy.log(riemann_params.left_fast_wave_downstream_pressure),
            riemann_params.left_rotation_angle,
            numpy.log(riemann_params.pressure_star),
            riemann_params.right_rotation_angle,
            numpy.log(riemann_params.right_fast_wave_downstream_pressure),
        ],
    )


def build_initial_guess(
    *,
    riemann_problem: riemann_types.RiemannProblem,
) -> RiemannParams:
    """Return the starting point of the root-find over the 5 fan parameters."""
    left_pressure = riemann_problem.left_primitive_state.pressure
    right_pressure = riemann_problem.right_primitive_state.pressure
    ## start from the weakest fan (the root-find is not sensitive to the guess)
    initial_guess = RiemannParams(
        left_fast_wave_downstream_pressure=left_pressure,
        left_rotation_angle=0.0,
        pressure_star=0.5 * (left_pressure + right_pressure),
        right_rotation_angle=0.0,
        right_fast_wave_downstream_pressure=right_pressure,
    )
    return initial_guess


def _build_solved_fan(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: RiemannParams,
) -> _SolvedFan:
    """Solve all 6 waves for one candidate `riemann_params`, left and right, out to the contact."""
    left_fast_solved_wave = _solve_wave(
        upstream_primitive_state=riemann_problem.left_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
        pressure_downstream=riemann_params.left_fast_wave_downstream_pressure,
        wave_family=mhd_state.WaveFamilies.Fast,
        wave_direction=mhd_state.WaveDirections.Left,
    )
    left_rotation_discontinuity_solved_wave = _solve_rotation_discontinuity(
        upstream_primitive_state=left_fast_solved_wave.downstream_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        angle=riemann_params.left_rotation_angle,
        wave_direction=mhd_state.WaveDirections.Left,
    )
    left_slow_solved_wave = _solve_wave(
        upstream_primitive_state=left_rotation_discontinuity_solved_wave.downstream_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
        pressure_downstream=riemann_params.pressure_star,
        wave_family=mhd_state.WaveFamilies.Slow,
        wave_direction=mhd_state.WaveDirections.Left,
    )
    right_fast_solved_wave = _solve_wave(
        upstream_primitive_state=riemann_problem.right_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
        pressure_downstream=riemann_params.right_fast_wave_downstream_pressure,
        wave_family=mhd_state.WaveFamilies.Fast,
        wave_direction=mhd_state.WaveDirections.Right,
    )
    right_rotation_discontinuity_solved_wave = _solve_rotation_discontinuity(
        upstream_primitive_state=right_fast_solved_wave.downstream_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        angle=riemann_params.right_rotation_angle,
        wave_direction=mhd_state.WaveDirections.Right,
    )
    right_slow_solved_wave = _solve_wave(
        upstream_primitive_state=right_rotation_discontinuity_solved_wave.downstream_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
        pressure_downstream=riemann_params.pressure_star,
        wave_family=mhd_state.WaveFamilies.Slow,
        wave_direction=mhd_state.WaveDirections.Right,
    )
    return _SolvedFan(
        left_fast_solved_wave=left_fast_solved_wave,
        left_rotation_discontinuity_solved_wave=left_rotation_discontinuity_solved_wave,
        left_slow_solved_wave=left_slow_solved_wave,
        right_slow_solved_wave=right_slow_solved_wave,
        right_rotation_discontinuity_solved_wave=right_rotation_discontinuity_solved_wave,
        right_fast_solved_wave=right_fast_solved_wave,
    )


def _compute_contact_residual(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: RiemannParams,
) -> NDArray[Any]:
    """
    Return the velocity and transverse-field jumps at the contact; zero when both fan halves agree. Pressure
    matches by construction (both slow waves end at `pressure_star`), and density may jump.
    """
    solved_fan = _build_solved_fan(
        riemann_problem=riemann_problem,
        riemann_params=riemann_params,
    )
    left_contact_primitive_state = solved_fan.left_slow_solved_wave.downstream_primitive_state
    right_contact_primitive_state = solved_fan.right_slow_solved_wave.downstream_primitive_state
    velocity_normal_residual = (
        left_contact_primitive_state.velocity_normal - right_contact_primitive_state.velocity_normal
    )
    velocity_transverse_1_residual = (
        left_contact_primitive_state.velocity_transverse_1 -
        right_contact_primitive_state.velocity_transverse_1
    )
    velocity_transverse_2_residual = (
        left_contact_primitive_state.velocity_transverse_2 -
        right_contact_primitive_state.velocity_transverse_2
    )
    magnetic_field_transverse_1_residual = (
        left_contact_primitive_state.magnetic_field_transverse_1 -
        right_contact_primitive_state.magnetic_field_transverse_1
    )
    magnetic_field_transverse_2_residual = (
        left_contact_primitive_state.magnetic_field_transverse_2 -
        right_contact_primitive_state.magnetic_field_transverse_2
    )
    return numpy.array(
        [
            velocity_normal_residual,
            velocity_transverse_1_residual,
            velocity_transverse_2_residual,
            magnetic_field_transverse_1_residual,
            magnetic_field_transverse_2_residual,
        ],
    )


def _build_riemann_solution(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    solved_fan: _SolvedFan,
) -> riemann_types.RiemannSolution:
    """
    Return `solved_fan` as the public `RiemannSolution`: left waves keep their downstream state,
    right waves their upstream state, so each `Wave` holds the state to its right.
    """
    contact_speed = solved_fan.left_slow_solved_wave.downstream_primitive_state.velocity_normal
    return riemann_types.RiemannSolution(
        riemann_problem=riemann_problem,
        left_fast_wave=riemann_types.Wave(
            wave_propagation=solved_fan.left_fast_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_fast_solved_wave.downstream_primitive_state,
        ),
        left_rotation_discontinuity=riemann_types.Wave(
            wave_propagation=solved_fan.left_rotation_discontinuity_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_rotation_discontinuity_solved_wave.downstream_primitive_state,
        ),
        left_slow_wave=riemann_types.Wave(
            wave_propagation=solved_fan.left_slow_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_slow_solved_wave.downstream_primitive_state,
        ),
        contact=riemann_types.Wave(
            wave_propagation=riemann_types.WavePropagation(
                wave_type=riemann_types.WaveTypes.Contact,
                head_speed=contact_speed,
                tail_speed=contact_speed,
            ),
            primitive_state=solved_fan.right_slow_solved_wave.downstream_primitive_state,
        ),
        right_slow_wave=riemann_types.Wave(
            wave_propagation=solved_fan.right_slow_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_slow_solved_wave.upstream_primitive_state,
        ),
        right_rotation_discontinuity=riemann_types.Wave(
            wave_propagation=solved_fan.right_rotation_discontinuity_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_rotation_discontinuity_solved_wave.upstream_primitive_state,
        ),
        right_fast_wave=riemann_types.Wave(
            wave_propagation=solved_fan.right_fast_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_fast_solved_wave.upstream_primitive_state,
        ),
    )


def build_riemann_solution_from_params(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: RiemannParams,
) -> riemann_types.RiemannSolution:
    solved_fan = _build_solved_fan(
        riemann_problem=riemann_problem,
        riemann_params=riemann_params,
    )
    riemann_solution = _build_riemann_solution(
        riemann_problem=riemann_problem,
        solved_fan=solved_fan,
    )
    return riemann_solution


def _ensure_physical_fan(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: RiemannParams,
) -> None:
    """Raise `RuntimeError` when `riemann_params` give overlapping waves or unphysical shocks."""
    try:
        build_riemann_solution_from_params(
            riemann_problem=riemann_problem,
            riemann_params=riemann_params,
        )
    except ValueError as error:
        raise RuntimeError(
            layer_errors.add_context(
                context="riemann-problem root-find converged to an unphysical fan.",
                caused_by=error,
            ),
        ) from error


def solve_from_initial_guess(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    initial_guess: RiemannParams,
) -> RiemannParams:
    """Root-find the 5 fan parameters from `initial_guess`; raise `RuntimeError` for an unphysical fan."""

    def compute_contact_residual_from_vector(
        param_vector: _ParamVector,
    ) -> NDArray[Any]:
        return _compute_contact_residual(
            riemann_problem=riemann_problem,
            riemann_params=RiemannParams.from_param_vector(param_vector=param_vector),
        )

    try:
        ## `hybr` is efficient (it reuses its Jacobian between steps); `xtol` sets the accuracy
        contact_residual_root = scipy_root(
            fun=compute_contact_residual_from_vector,
            x0=_compute_param_vector(riemann_params=initial_guess),
            method="hybr",
            options={"xtol": mhd_state.SOLUTION_RELATIVE_TOLERANCE},
        )
    except ValueError as error:
        raise RuntimeError(
            layer_errors.add_context(
                context="riemann-problem root-find tried a pressure no rarefaction or slow shock reaches.",
                caused_by=error,
            ),
        ) from error
    if not contact_residual_root.success:
        ## scipy breaks its longer messages over several lines
        scipy_message = " ".join(contact_residual_root.message.split()).rstrip(".")
        raise RuntimeError(f"riemann-problem root-find did not converge: {scipy_message}.")
    riemann_params = RiemannParams.from_param_vector(param_vector=contact_residual_root.x)
    _ensure_physical_fan(
        riemann_problem=riemann_problem,
        riemann_params=riemann_params,
    )
    return riemann_params


## } MODULE
