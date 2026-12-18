## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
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

## local
from aegir import (
    mhd_state,
    riemann_types,
    validate_inputs,
)
from aegir.waves import (
    rarefaction,
    rotational_discontinuity,
    shock,
)

##
## === CONSTANTS
##

_INITIAL_FAST_WAVE_PRESSURE_RATIO: float = 1.2
_NUM_INTERMEDIATE_PROBLEMS: int = 9

##
## === TYPE ALIASES
##

_ParamsVector: TypeAlias = NDArray[Any]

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
class _RiemannParams:
    """The 5 free parameters root-found to pin down the fan."""

    left_fast_wave_downstream_pressure: float
    left_rotation_angle: float
    pressure_star: float
    right_rotation_angle: float
    right_fast_wave_downstream_pressure: float

    @classmethod
    def from_params_vector(
        cls,
        *,
        params_vector: _ParamsVector,
    ) -> Self:
        """Unpack `params_vector`, whose pressures are stored as logarithms."""
        return cls(
            left_fast_wave_downstream_pressure=float(numpy.exp(params_vector[0])),
            left_rotation_angle=params_vector[1],
            pressure_star=float(numpy.exp(params_vector[2])),
            right_rotation_angle=params_vector[3],
            right_fast_wave_downstream_pressure=float(numpy.exp(params_vector[4])),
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


def _compute_params_vector(
    *,
    riemann_params: _RiemannParams,
) -> _ParamsVector:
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


def _build_initial_guess(
    *,
    riemann_problem: riemann_types.RiemannProblem,
) -> _RiemannParams:
    """Return the starting point of the root-find over the 5 fan parameters."""
    left_pressure = riemann_problem.left_primitive_state.pressure
    right_pressure = riemann_problem.right_primitive_state.pressure
    return _RiemannParams(
        left_fast_wave_downstream_pressure=left_pressure * _INITIAL_FAST_WAVE_PRESSURE_RATIO,
        left_rotation_angle=0.0,
        pressure_star=0.5 * (left_pressure + right_pressure),
        right_rotation_angle=0.0,
        right_fast_wave_downstream_pressure=right_pressure * _INITIAL_FAST_WAVE_PRESSURE_RATIO,
    )


def _build_solved_fan(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: _RiemannParams,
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
    riemann_params: _RiemannParams,
) -> NDArray[Any]:
    """Return the velocity and transverse-field jumps at the contact; zero when both fan halves agree."""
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


def _build_riemann_solution_from_params(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_params: _RiemannParams,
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
    riemann_params: _RiemannParams,
) -> None:
    """Raise `RuntimeError` when `riemann_params` give overlapping waves or unphysical shocks."""
    try:
        _build_riemann_solution_from_params(
            riemann_problem=riemann_problem,
            riemann_params=riemann_params,
        )
    except ValueError as error:
        raise RuntimeError("riemann-problem root-find converged to an unphysical fan.") from error


def _solve_from_initial_guess(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    initial_guess: _RiemannParams,
) -> _RiemannParams:
    """Root-find the 5 fan parameters from `initial_guess`; raise `RuntimeError` for an unphysical fan."""

    def compute_contact_residual_from_vector(
        params_vector: _ParamsVector,
    ) -> NDArray[Any]:
        return _compute_contact_residual(
            riemann_problem=riemann_problem,
            riemann_params=_RiemannParams.from_params_vector(params_vector=params_vector),
        )

    try:
        contact_residual_root = scipy_root(
            fun=compute_contact_residual_from_vector,
            x0=_compute_params_vector(riemann_params=initial_guess),
            method="hybr",
            options={"xtol": mhd_state.SOLUTION_RELATIVE_TOLERANCE},
        )
    except ValueError as error:
        raise RuntimeError(
            "riemann-problem root-find tried a pressure no rarefaction or slow shock reaches.",
        ) from error
    if not contact_residual_root.success:
        scipy_message = contact_residual_root.message.rstrip(".")
        raise RuntimeError(f"riemann-problem root-find did not converge: {scipy_message}.")
    riemann_params = _RiemannParams.from_params_vector(params_vector=contact_residual_root.x)
    _ensure_physical_fan(
        riemann_problem=riemann_problem,
        riemann_params=riemann_params,
    )
    return riemann_params


def _compute_weighted_average(
    *,
    left_value: float,
    right_value: float,
    right_weight: float,
) -> float:
    weighted_average = left_value + right_weight * (right_value - left_value)
    return weighted_average


def _build_intermediate_problem(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    right_weight: float,
) -> riemann_types.RiemannProblem:
    """
    Return `riemann_problem` with its right state replaced by a weighted average of the left and right states,
    `right_weight` on the right one: density, pressure and velocities directly, the transverse field by
    magnitude and angle so it turns rather than passing through zero.
    """
    left_primitive_state = riemann_problem.left_primitive_state
    right_primitive_state = riemann_problem.right_primitive_state
    left_field_magnitude = math.hypot(
        left_primitive_state.magnetic_field_transverse_1,
        left_primitive_state.magnetic_field_transverse_2,
    )
    right_field_magnitude = math.hypot(
        right_primitive_state.magnetic_field_transverse_1,
        right_primitive_state.magnetic_field_transverse_2,
    )
    left_field_phase = math.atan2(
        left_primitive_state.magnetic_field_transverse_2,
        left_primitive_state.magnetic_field_transverse_1,
    )
    right_field_phase = math.atan2(
        right_primitive_state.magnetic_field_transverse_2,
        right_primitive_state.magnetic_field_transverse_1,
    )
    field_turn_angle = math.remainder(right_field_phase - left_field_phase, 2.0 * math.pi)
    intermediate_field_magnitude = _compute_weighted_average(
        left_value=left_field_magnitude,
        right_value=right_field_magnitude,
        right_weight=right_weight,
    )
    intermediate_field_phase = left_field_phase + right_weight * field_turn_angle
    intermediate_right_primitive_state = mhd_state.PrimitiveState(
        density=_compute_weighted_average(
            left_value=left_primitive_state.density,
            right_value=right_primitive_state.density,
            right_weight=right_weight,
        ),
        velocity_normal=_compute_weighted_average(
            left_value=left_primitive_state.velocity_normal,
            right_value=right_primitive_state.velocity_normal,
            right_weight=right_weight,
        ),
        velocity_transverse_1=_compute_weighted_average(
            left_value=left_primitive_state.velocity_transverse_1,
            right_value=right_primitive_state.velocity_transverse_1,
            right_weight=right_weight,
        ),
        velocity_transverse_2=_compute_weighted_average(
            left_value=left_primitive_state.velocity_transverse_2,
            right_value=right_primitive_state.velocity_transverse_2,
            right_weight=right_weight,
        ),
        magnetic_field_transverse_1=intermediate_field_magnitude * math.cos(intermediate_field_phase),
        magnetic_field_transverse_2=intermediate_field_magnitude * math.sin(intermediate_field_phase),
        pressure=_compute_weighted_average(
            left_value=left_primitive_state.pressure,
            right_value=right_primitive_state.pressure,
            right_weight=right_weight,
        ),
    )
    intermediate_problem = riemann_types.RiemannProblem(
        left_primitive_state=left_primitive_state,
        right_primitive_state=intermediate_right_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    return intermediate_problem


def _solve_via_intermediate_problems(
    *,
    riemann_problem: riemann_types.RiemannProblem,
) -> _RiemannParams:
    """
    Solve `riemann_problem` by numerical continuation: solve `_NUM_INTERMEDIATE_PROBLEMS` problems whose right
    state moves over from the left one, then `riemann_problem` itself, each seeded with the answer before.
    """
    num_problems = _NUM_INTERMEDIATE_PROBLEMS + 1
    intermediate_problems = [
        _build_intermediate_problem(
            riemann_problem=riemann_problem,
            right_weight=_problem_index / num_problems,
        ) for _problem_index in range(1, num_problems)
    ]
    ordered_riemann_problems = [*intermediate_problems, riemann_problem]
    riemann_params = _build_initial_guess(riemann_problem=intermediate_problems[0])
    for problem_index, ordered_riemann_problem in enumerate(ordered_riemann_problems, start=1):
        try:
            riemann_params = _solve_from_initial_guess(
                riemann_problem=ordered_riemann_problem,
                initial_guess=riemann_params,
            )
        except RuntimeError as error:
            raise RuntimeError(
                "riemann-problem solve via intermediate problems failed at problem "
                f"{problem_index} of {num_problems}.",
            ) from error
    return riemann_params


def solve_riemann_problem(
    *,
    riemann_problem: riemann_types.RiemannProblem,
) -> riemann_types.RiemannSolution:
    """
    Solve the 7-wave 1D ideal-MHD Riemann problem by root-finding the 5 parameters that pin down the fan;
    each fast and slow wave becomes a shock or a rarefaction as the solve finds, not by assumption. When the
    root-find from the default guess fails, the solve goes via intermediate problems instead.
    """
    initial_guess = _build_initial_guess(riemann_problem=riemann_problem)
    try:
        riemann_params = _solve_from_initial_guess(
            riemann_problem=riemann_problem,
            initial_guess=initial_guess,
        )
    except RuntimeError:
        riemann_params = _solve_via_intermediate_problems(riemann_problem=riemann_problem)
    riemann_solution = _build_riemann_solution_from_params(
        riemann_problem=riemann_problem,
        riemann_params=riemann_params,
    )
    return riemann_solution


##
## === SNAPSHOT EVALUATION
##


def _sample_rarefaction_fans(
    *,
    riemann_solution: riemann_types.RiemannSolution,
    self_similar_speeds: NDArray[Any],
) -> dict[int, mhd_state.PrimitiveState]:
    """
    Return the state at each index of `self_similar_speeds` that falls inside a rarefaction fan, integrating
    each fan once.
    """
    fan_primitive_states: dict[int, mhd_state.PrimitiveState] = {}
    for magnetosonic_wave in riemann_solution.list_magnetosonic_waves():
        wave_propagation = magnetosonic_wave.wave.wave_propagation
        fan_indices = numpy.flatnonzero(
            (self_similar_speeds >= wave_propagation.head_speed) &
            (self_similar_speeds < wave_propagation.tail_speed),
        )
        if (wave_propagation.wave_type == riemann_types.WaveTypes.Rarefaction) and (fan_indices.size > 0):
            sampled_primitive_states = rarefaction.sample_rarefaction(
                upstream_primitive_state=magnetosonic_wave.upstream_primitive_state,
                magnetic_field_normal=riemann_solution.riemann_problem.magnetic_field_normal,
                gamma=riemann_solution.riemann_problem.gamma,
                pressure_downstream=magnetosonic_wave.downstream_primitive_state.pressure,
                wave_family=magnetosonic_wave.wave_family,
                wave_direction=magnetosonic_wave.wave_direction,
                self_similar_speeds=self_similar_speeds[fan_indices],
            )
            fan_primitive_states.update(
                zip(
                    fan_indices.tolist(),
                    sampled_primitive_states,
                ),
            )
    return fan_primitive_states


def sample_snapshot(
    *,
    riemann_solution: riemann_types.RiemannSolution,
    positions: NDArray[Any],
    time: float,
    discontinuity_position: float = 0.0,
) -> list[mhd_state.PrimitiveState]:
    """
    Sample `riemann_solution` at each position in `positions` at `time`, with
    the initial discontinuity at `discontinuity_position`.
    """
    validate_inputs.ensure_all_finite(
        values=positions,
        param_name="positions",
    )
    validate_inputs.ensure_greater_than(
        param=time,
        lower_bound=0.0,
        param_name="time",
    )
    validate_inputs.ensure_finite(
        param=discontinuity_position,
        param_name="discontinuity_position",
    )
    self_similar_speeds = (positions - discontinuity_position) / time
    fan_primitive_states = _sample_rarefaction_fans(
        riemann_solution=riemann_solution,
        self_similar_speeds=self_similar_speeds,
    )
    waves = [wave for _, wave in riemann_solution.list_named_waves()]
    snapshot: list[mhd_state.PrimitiveState] = []
    for position_index, self_similar_speed in enumerate(self_similar_speeds):
        if position_index in fan_primitive_states:
            snapshot.append(fan_primitive_states[position_index])
        else:
            primitive_state = riemann_solution.riemann_problem.left_primitive_state
            for wave in waves:
                if self_similar_speed < wave.wave_propagation.head_speed:
                    break
                primitive_state = wave.primitive_state
            snapshot.append(primitive_state)
    return snapshot


## } MODULE
