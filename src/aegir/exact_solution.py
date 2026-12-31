## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import layer_errors

## local
from aegir import (
    _solve_fan,
    mhd_state,
    riemann_types,
    validate_inputs,
)
from aegir.waves import rarefaction

##
## === CONSTANTS
##

## 9 intermediate problems are enough (each costs a root-find, and more rarely help)
_NUM_INTERMEDIATE_PROBLEMS: int = 9

##
## === RIEMANN SOLVE
##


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
) -> _solve_fan.RiemannParams:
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
    riemann_params = _solve_fan.build_initial_guess(riemann_problem=intermediate_problems[0])
    for problem_index, ordered_riemann_problem in enumerate(ordered_riemann_problems, start=1):
        try:
            riemann_params = _solve_fan.solve_from_initial_guess(
                riemann_problem=ordered_riemann_problem,
                initial_guess=riemann_params,
            )
        except RuntimeError as error:
            raise RuntimeError(
                layer_errors.add_context(
                    context=(
                        "riemann-problem solve via intermediate problems failed at problem "
                        f"{problem_index} of {num_problems}."
                    ),
                    caused_by=error,
                ),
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
    initial_guess = _solve_fan.build_initial_guess(riemann_problem=riemann_problem)
    try:
        riemann_params = _solve_fan.solve_from_initial_guess(
            riemann_problem=riemann_problem,
            initial_guess=initial_guess,
        )
    except RuntimeError:
        riemann_params = _solve_via_intermediate_problems(riemann_problem=riemann_problem)
    riemann_solution = _solve_fan.build_riemann_solution_from_params(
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
            (self_similar_speeds >= wave_propagation.head_speed)
            & (self_similar_speeds < wave_propagation.tail_speed),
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
