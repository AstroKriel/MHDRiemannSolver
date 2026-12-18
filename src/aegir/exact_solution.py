## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
from dataclasses import dataclass
from enum import Enum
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
    rotational_discontinuity,
    solve_rarefaction,
    solve_shock,
    validate_inputs,
)

##
## === CONSTANTS
##

_INITIAL_FAST_WAVE_PRESSURE_RATIO: float = 1.2

##
## === TYPE ALIASES
##

_ParamsVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


class WaveTypes(str, Enum):
    Shock = "shock"
    Rarefaction = "rarefaction"
    RotationalDiscontinuity = "rotational_discontinuity"
    Contact = "contact"


@dataclass(frozen=True)
class WavePropagation:
    """
    Propagation speed of one wave in the fan.

    Fields
    ---
    - `wave_type`:
        What the wave is. A fast or slow wave is a `Shock` or a `Rarefaction`; the
        Alfven waves are each a `RotationalDiscontinuity`, and the middle wave is the
        `Contact`. Only a `Rarefaction` spans `[head_speed, tail_speed]`; the rest are
        sharp, with `head_speed == tail_speed`.

    - `head_speed`, `tail_speed`:
        Propagation speed(s) of the wave; equal unless it is a `Rarefaction`.
    """

    wave_type: WaveTypes
    head_speed: float
    tail_speed: float


@dataclass(frozen=True)
class Wave:
    """One wave of the fan, paired with the constant state to its right."""

    wave_propagation: WavePropagation
    primitive_state: mhd_state.PrimitiveState


@dataclass(frozen=True)
class _SolvedWave:
    """
    One solved wave with the states either side of it: the wave moves into
    `upstream_primitive_state` and leaves `downstream_primitive_state` behind.
    """

    wave_propagation: WavePropagation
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
class _MagnetosonicWave:
    """One fast or slow wave of a `RiemannSolution`, with the states either side of it."""

    wave_name: str
    wave: Wave
    wave_family: mhd_state.WaveFamilies
    wave_direction: mhd_state.WaveDirections
    upstream_primitive_state: mhd_state.PrimitiveState
    downstream_primitive_state: mhd_state.PrimitiveState


@dataclass(frozen=True)
class RiemannProblem:
    """
    The constant states either side of the initial discontinuity, with the
    normal field and adiabatic index that the whole fan shares.
    """

    left_primitive_state: mhd_state.PrimitiveState
    right_primitive_state: mhd_state.PrimitiveState
    magnetic_field_normal: float
    gamma: float

    def __post_init__(
        self,
    ) -> None:
        _ensure_valid_primitive_state(
            primitive_state=self.left_primitive_state,
            param_name="left_primitive_state",
        )
        _ensure_valid_primitive_state(
            primitive_state=self.right_primitive_state,
            param_name="right_primitive_state",
        )
        validate_inputs.ensure_finite(
            param=self.magnetic_field_normal,
            param_name="magnetic_field_normal",
        )
        validate_inputs.ensure_greater_than(
            param=self.gamma,
            lower_bound=1.0,
            param_name="gamma",
        )
        _ensure_supported_fan(riemann_problem=self)


@dataclass(frozen=True)
class RiemannSolution:
    """
    The fully-resolved 1D ideal-MHD Riemann fan.

    Fields
    ---
    - `riemann_problem`:
        The problem this fan solves.

    - `left_fast_wave`, `left_rotation_discontinuity`, `left_slow_wave`,
      `contact`, `right_slow_wave`, `right_rotation_discontinuity`,
      `right_fast_wave`:
        The 7 waves, left to right; each pairs a `WavePropagation` with the
        constant state immediately to its right (`right_fast_wave.primitive_state` is
        the given right state).
    """

    riemann_problem: RiemannProblem
    left_fast_wave: Wave
    left_rotation_discontinuity: Wave
    left_slow_wave: Wave
    contact: Wave
    right_slow_wave: Wave
    right_rotation_discontinuity: Wave
    right_fast_wave: Wave

    def __post_init__(
        self,
    ) -> None:
        _ensure_ordered_waves(riemann_solution=self)
        _ensure_shocks_are_physical(riemann_solution=self)

    def list_named_waves(
        self,
    ) -> list[tuple[str, Wave]]:
        """Return the 7 waves left to right, each with its field name."""
        return [
            ("left_fast_wave", self.left_fast_wave),
            ("left_rotation_discontinuity", self.left_rotation_discontinuity),
            ("left_slow_wave", self.left_slow_wave),
            ("contact", self.contact),
            ("right_slow_wave", self.right_slow_wave),
            ("right_rotation_discontinuity", self.right_rotation_discontinuity),
            ("right_fast_wave", self.right_fast_wave),
        ]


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
## === VALIDATION
##


def _ensure_valid_primitive_state(
    *,
    primitive_state: mhd_state.PrimitiveState,
    param_name: str,
) -> None:
    for state_field in dataclasses.fields(primitive_state):
        validate_inputs.ensure_finite(
            param=getattr(primitive_state, state_field.name),
            param_name=f"{param_name}.{state_field.name}",
        )
    validate_inputs.ensure_greater_than(
        param=primitive_state.density,
        lower_bound=0.0,
        param_name=f"{param_name}.density",
    )
    validate_inputs.ensure_greater_than(
        param=primitive_state.pressure,
        lower_bound=0.0,
        param_name=f"{param_name}.pressure",
    )


def _ensure_supported_fan(
    *,
    riemann_problem: RiemannProblem,
) -> None:
    """Raise `NotImplementedError` for a zero normal field or coplanar transverse fields."""
    if riemann_problem.magnetic_field_normal == 0.0:
        raise NotImplementedError(
            "`magnetic_field_normal` must be nonzero; a zero normal field is not yet supported.",
        )
    left_primitive_state = riemann_problem.left_primitive_state
    right_primitive_state = riemann_problem.right_primitive_state
    transverse_field_cross_product = (
        left_primitive_state.magnetic_field_transverse_1 * right_primitive_state.magnetic_field_transverse_2 -
        left_primitive_state.magnetic_field_transverse_2 * right_primitive_state.magnetic_field_transverse_1
    )
    if transverse_field_cross_product == 0.0:
        raise NotImplementedError(
            "left and right transverse fields must not be coplanar; coplanar problems are not yet supported.",
        )


def _ensure_ordered_waves(
    *,
    riemann_solution: RiemannSolution,
) -> None:
    """Raise `ValueError` unless each wave has `head_speed <= tail_speed` and ends before the next begins."""
    named_waves = riemann_solution.list_named_waves()
    max_wave_speed = max(
        max(
            abs(wave.wave_propagation.head_speed),
            abs(wave.wave_propagation.tail_speed),
        ) for _, wave in named_waves
    )
    speed_tolerance = mhd_state.SPEED_COMPARISON_TOLERANCE * max_wave_speed
    for wave_name, wave in named_waves:
        if wave.wave_propagation.head_speed > wave.wave_propagation.tail_speed + speed_tolerance:
            raise ValueError(
                f"`{wave_name}` must have `head_speed <= tail_speed`; got {wave.wave_propagation.head_speed} "
                f"and {wave.wave_propagation.tail_speed}.",
            )
    for (left_wave_name, left_wave), (right_wave_name, right_wave) in zip(named_waves[:-1], named_waves[1:]):
        left_tail_speed = left_wave.wave_propagation.tail_speed
        right_head_speed = right_wave.wave_propagation.head_speed
        if left_tail_speed > right_head_speed + speed_tolerance:
            raise ValueError(
                f"`{left_wave_name}` must end before `{right_wave_name}` begins; got tail speed "
                f"{left_tail_speed} and head speed {right_head_speed}.",
            )


def _build_magnetosonic_wave(
    *,
    wave_name: str,
    wave: Wave,
    left_primitive_state: mhd_state.PrimitiveState,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> _MagnetosonicWave:
    """Pair `wave` with the state it moves into and the state it leaves behind."""
    if wave_direction == mhd_state.WaveDirections.Left:
        upstream_primitive_state = left_primitive_state
        downstream_primitive_state = wave.primitive_state
    else:
        upstream_primitive_state = wave.primitive_state
        downstream_primitive_state = left_primitive_state
    return _MagnetosonicWave(
        wave_name=wave_name,
        wave=wave,
        wave_family=wave_family,
        wave_direction=wave_direction,
        upstream_primitive_state=upstream_primitive_state,
        downstream_primitive_state=downstream_primitive_state,
    )


def _list_magnetosonic_waves(
    *,
    riemann_solution: RiemannSolution,
) -> list[_MagnetosonicWave]:
    """Return the 4 fast and slow waves of `riemann_solution`, left to right."""
    return [
        _build_magnetosonic_wave(
            wave_name="left_fast_wave",
            wave=riemann_solution.left_fast_wave,
            left_primitive_state=riemann_solution.riemann_problem.left_primitive_state,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Left,
        ),
        _build_magnetosonic_wave(
            wave_name="left_slow_wave",
            wave=riemann_solution.left_slow_wave,
            left_primitive_state=riemann_solution.left_rotation_discontinuity.primitive_state,
            wave_family=mhd_state.WaveFamilies.Slow,
            wave_direction=mhd_state.WaveDirections.Left,
        ),
        _build_magnetosonic_wave(
            wave_name="right_slow_wave",
            wave=riemann_solution.right_slow_wave,
            left_primitive_state=riemann_solution.contact.primitive_state,
            wave_family=mhd_state.WaveFamilies.Slow,
            wave_direction=mhd_state.WaveDirections.Right,
        ),
        _build_magnetosonic_wave(
            wave_name="right_fast_wave",
            wave=riemann_solution.right_fast_wave,
            left_primitive_state=riemann_solution.right_rotation_discontinuity.primitive_state,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Right,
        ),
    ]


def _ensure_shocks_are_physical(
    *,
    riemann_solution: RiemannSolution,
) -> None:
    """Raise `ValueError` if a fast or slow shock of `riemann_solution` is not physical."""
    for magnetosonic_wave in _list_magnetosonic_waves(riemann_solution=riemann_solution):
        wave_propagation = magnetosonic_wave.wave.wave_propagation
        if wave_propagation.wave_type == WaveTypes.Shock:
            solve_shock.ensure_shock_is_physical(
                upstream_primitive_state=magnetosonic_wave.upstream_primitive_state,
                shock_solution=solve_shock.ShockSolution(
                    downstream_primitive_state=magnetosonic_wave.downstream_primitive_state,
                    shock_speed=wave_propagation.head_speed,
                ),
                magnetic_field_normal=riemann_solution.riemann_problem.magnetic_field_normal,
                gamma=riemann_solution.riemann_problem.gamma,
                wave_family=magnetosonic_wave.wave_family,
                param_name=magnetosonic_wave.wave_name,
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
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            pressure_downstream=pressure_downstream,
            wave_family=wave_family,
            wave_direction=wave_direction,
        )
        return _SolvedWave(
            wave_propagation=WavePropagation(
                wave_type=WaveTypes.Shock,
                head_speed=shock_solution.shock_speed,
                tail_speed=shock_solution.shock_speed,
            ),
            upstream_primitive_state=upstream_primitive_state,
            downstream_primitive_state=shock_solution.downstream_primitive_state,
        )
    else:
        downstream_primitive_state = solve_rarefaction.solve_rarefaction(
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
            wave_propagation=WavePropagation(
                wave_type=WaveTypes.Rarefaction,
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
        wave_propagation=WavePropagation(
            wave_type=WaveTypes.RotationalDiscontinuity,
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
    riemann_problem: RiemannProblem,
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
    riemann_problem: RiemannProblem,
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
    riemann_problem: RiemannProblem,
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
    riemann_problem: RiemannProblem,
    solved_fan: _SolvedFan,
) -> RiemannSolution:
    """
    Return `solved_fan` as the public `RiemannSolution`: left waves keep their downstream state,
    right waves their upstream state, so each `Wave` holds the state to its right.
    """
    contact_speed = solved_fan.left_slow_solved_wave.downstream_primitive_state.velocity_normal
    return RiemannSolution(
        riemann_problem=riemann_problem,
        left_fast_wave=Wave(
            wave_propagation=solved_fan.left_fast_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_fast_solved_wave.downstream_primitive_state,
        ),
        left_rotation_discontinuity=Wave(
            wave_propagation=solved_fan.left_rotation_discontinuity_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_rotation_discontinuity_solved_wave.downstream_primitive_state,
        ),
        left_slow_wave=Wave(
            wave_propagation=solved_fan.left_slow_solved_wave.wave_propagation,
            primitive_state=solved_fan.left_slow_solved_wave.downstream_primitive_state,
        ),
        contact=Wave(
            wave_propagation=WavePropagation(
                wave_type=WaveTypes.Contact,
                head_speed=contact_speed,
                tail_speed=contact_speed,
            ),
            primitive_state=solved_fan.right_slow_solved_wave.downstream_primitive_state,
        ),
        right_slow_wave=Wave(
            wave_propagation=solved_fan.right_slow_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_slow_solved_wave.upstream_primitive_state,
        ),
        right_rotation_discontinuity=Wave(
            wave_propagation=solved_fan.right_rotation_discontinuity_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_rotation_discontinuity_solved_wave.upstream_primitive_state,
        ),
        right_fast_wave=Wave(
            wave_propagation=solved_fan.right_fast_solved_wave.wave_propagation,
            primitive_state=solved_fan.right_fast_solved_wave.upstream_primitive_state,
        ),
    )


def solve_riemann_problem(
    *,
    riemann_problem: RiemannProblem,
) -> RiemannSolution:
    """
    Solve the 7-wave 1D ideal-MHD Riemann problem by root-finding the 5 parameters that pin down the fan;
    each fast and slow wave becomes a shock or a rarefaction as the solve finds, not by assumption.
    """
    initial_guess = _build_initial_guess(riemann_problem=riemann_problem)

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
    solved_fan = _build_solved_fan(
        riemann_problem=riemann_problem,
        riemann_params=_RiemannParams.from_params_vector(params_vector=contact_residual_root.x),
    )
    try:
        return _build_riemann_solution(
            riemann_problem=riemann_problem,
            solved_fan=solved_fan,
        )
    except ValueError as error:
        raise RuntimeError("riemann-problem root-find converged to an unphysical fan.") from error


##
## === SNAPSHOT EVALUATION
##


def _sample_rarefaction_fans(
    *,
    riemann_solution: RiemannSolution,
    self_similar_speeds: NDArray[Any],
) -> dict[int, mhd_state.PrimitiveState]:
    """
    Return the state at each index of `self_similar_speeds` that falls inside a rarefaction fan, integrating
    each fan once.
    """
    fan_primitive_states: dict[int, mhd_state.PrimitiveState] = {}
    for magnetosonic_wave in _list_magnetosonic_waves(riemann_solution=riemann_solution):
        wave_propagation = magnetosonic_wave.wave.wave_propagation
        fan_indices = numpy.flatnonzero(
            (self_similar_speeds >= wave_propagation.head_speed) &
            (self_similar_speeds < wave_propagation.tail_speed),
        )
        if (wave_propagation.wave_type == WaveTypes.Rarefaction) and (fan_indices.size > 0):
            sampled_primitive_states = solve_rarefaction.sample_rarefaction(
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
    riemann_solution: RiemannSolution,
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
