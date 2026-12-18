## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
from dataclasses import dataclass
from enum import Enum

## local
from aegir import (
    mhd_state,
    validate_inputs,
)
from aegir.waves import shock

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
class MagnetosonicWave:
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

    def list_magnetosonic_waves(
        self,
    ) -> list[MagnetosonicWave]:
        """Return the 4 fast and slow waves left to right, each with the states either side of it."""
        return [
            _build_magnetosonic_wave(
                wave_name="left_fast_wave",
                wave=self.left_fast_wave,
                left_primitive_state=self.riemann_problem.left_primitive_state,
                wave_family=mhd_state.WaveFamilies.Fast,
                wave_direction=mhd_state.WaveDirections.Left,
            ),
            _build_magnetosonic_wave(
                wave_name="left_slow_wave",
                wave=self.left_slow_wave,
                left_primitive_state=self.left_rotation_discontinuity.primitive_state,
                wave_family=mhd_state.WaveFamilies.Slow,
                wave_direction=mhd_state.WaveDirections.Left,
            ),
            _build_magnetosonic_wave(
                wave_name="right_slow_wave",
                wave=self.right_slow_wave,
                left_primitive_state=self.contact.primitive_state,
                wave_family=mhd_state.WaveFamilies.Slow,
                wave_direction=mhd_state.WaveDirections.Right,
            ),
            _build_magnetosonic_wave(
                wave_name="right_fast_wave",
                wave=self.right_fast_wave,
                left_primitive_state=self.right_rotation_discontinuity.primitive_state,
                wave_family=mhd_state.WaveFamilies.Fast,
                wave_direction=mhd_state.WaveDirections.Right,
            ),
        ]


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
) -> MagnetosonicWave:
    """Pair `wave` with the state it moves into and the state it leaves behind."""
    if wave_direction == mhd_state.WaveDirections.Left:
        upstream_primitive_state = left_primitive_state
        downstream_primitive_state = wave.primitive_state
    else:
        upstream_primitive_state = wave.primitive_state
        downstream_primitive_state = left_primitive_state
    return MagnetosonicWave(
        wave_name=wave_name,
        wave=wave,
        wave_family=wave_family,
        wave_direction=wave_direction,
        upstream_primitive_state=upstream_primitive_state,
        downstream_primitive_state=downstream_primitive_state,
    )


def _ensure_shocks_are_physical(
    *,
    riemann_solution: RiemannSolution,
) -> None:
    """Raise `ValueError` if a fast or slow shock of `riemann_solution` is not physical."""
    for magnetosonic_wave in riemann_solution.list_magnetosonic_waves():
        wave_propagation = magnetosonic_wave.wave.wave_propagation
        if wave_propagation.wave_type == WaveTypes.Shock:
            shock.ensure_shock_is_physical(
                upstream_primitive_state=magnetosonic_wave.upstream_primitive_state,
                shock_solution=shock.ShockSolution(
                    downstream_primitive_state=magnetosonic_wave.downstream_primitive_state,
                    shock_speed=wave_propagation.head_speed,
                ),
                magnetic_field_normal=riemann_solution.riemann_problem.magnetic_field_normal,
                gamma=riemann_solution.riemann_problem.gamma,
                wave_family=magnetosonic_wave.wave_family,
                param_name=magnetosonic_wave.wave_name,
            )


## } MODULE
