## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from dataclasses import dataclass

## third-party
from scipy.optimize import root_scalar as scipy_root_scalar

## local
from aegir import mhd_state

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ShockSolution:
    """The state behind a shock and the speed the shock moves at."""

    downstream_primitive_state: mhd_state.PrimitiveState
    shock_speed: float


##
## === DOWNSTREAM STATE FROM A RELATIVE SPEED
##


def _compute_energy_jump_residual(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    relative_speed: float,
    compression_ratio: float,
) -> float:
    """
    Return a quantity proportional to the energy jump residual of the shock with compression ratio
    `r = rho_d / rho_u` that the upstream flow enters at normal speed `w`, once the mass, momentum and
    induction jumps are substituted and the trivial root `r = 1` is divided out. It is a cubic in `r`; at
    `r = 1` it equals `-2 (w^2 - c_alfven^2) (w^2 - c_fast^2) (w^2 - c_slow^2)`, which is negative for every
    `w` a fast or slow shock admits.
    """
    relative_speed_squared = relative_speed**2
    alfven_speed_squared = magnetic_field_normal**2 / upstream_primitive_state.density
    transverse_alfven_speed_squared = (
        upstream_primitive_state.magnetic_field_transverse_magnitude**2 / upstream_primitive_state.density
    )
    sound_speed_squared = gamma * upstream_primitive_state.pressure / upstream_primitive_state.density
    total_alfven_speed_squared = alfven_speed_squared + transverse_alfven_speed_squared
    cubic_coefficient = (
        2.0 * sound_speed_squared * alfven_speed_squared**2 +
        (gamma - 1.0) * alfven_speed_squared * relative_speed_squared * total_alfven_speed_squared
    )
    quadratic_coefficient = -(
        (gamma + 1.0) * alfven_speed_squared * relative_speed_squared * total_alfven_speed_squared +
        4.0 * alfven_speed_squared * sound_speed_squared * relative_speed_squared + 2.0 *
        (gamma - 1.0) * alfven_speed_squared * relative_speed_squared**2 +
        (gamma - 2.0) * transverse_alfven_speed_squared * relative_speed_squared**2
    )
    linear_coefficient = (
        2.0 * (gamma + 1.0) * alfven_speed_squared * relative_speed_squared**2 +
        gamma * transverse_alfven_speed_squared * relative_speed_squared**2 +
        2.0 * sound_speed_squared * relative_speed_squared**2 + (gamma - 1.0) * relative_speed_squared**3
    )
    constant_coefficient = -(gamma + 1.0) * relative_speed_squared**3
    return (
        (
            (cubic_coefficient * compression_ratio + quadratic_coefficient) * compression_ratio +
            linear_coefficient
        ) * compression_ratio + constant_coefficient
    )


def _compute_compression_ratio(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    relative_speed: float,
) -> float:
    """
    Return the compression ratio `rho_d / rho_u` of the shock that the upstream flow enters at
    `relative_speed`, or `1` when `relative_speed` is too slow to compress the flow. Without an upstream
    transverse field the cubic of `_compute_energy_jump_residual` reduces to `(c_alfven^2 r - w^2)^2` times
    the hydrodynamic relation, whose root is returned directly.
    """
    max_compression_ratio = (gamma + 1.0) / (gamma - 1.0)
    relative_speed_squared = relative_speed**2
    alfven_speed_squared = magnetic_field_normal**2 / upstream_primitive_state.density
    sound_speed_squared = gamma * upstream_primitive_state.pressure / upstream_primitive_state.density
    if upstream_primitive_state.magnetic_field_transverse_magnitude == 0.0:
        hydrodynamic_compression_ratio = (
            (gamma + 1.0) * relative_speed_squared /
            (2.0 * sound_speed_squared + (gamma - 1.0) * relative_speed_squared)
        )
        return max(1.0, hydrodynamic_compression_ratio)

    def compute_energy_jump_residual_at(
        compression_ratio: float,
    ) -> float:
        return _compute_energy_jump_residual(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            relative_speed=relative_speed,
            compression_ratio=compression_ratio,
        )

    upper_compression_ratio = max_compression_ratio
    if (alfven_speed_squared > 0.0) and (relative_speed_squared > alfven_speed_squared):
        upper_compression_ratio = min(max_compression_ratio, relative_speed_squared / alfven_speed_squared)
    if compute_energy_jump_residual_at(1.0) >= 0.0:
        return 1.0
    else:
        compression_root = scipy_root_scalar(
            compute_energy_jump_residual_at,
            method="brentq",
            bracket=(1.0, upper_compression_ratio),
        )
        return float(compression_root.root)


def _build_shock_solution(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    relative_speed: float,
) -> ShockSolution:
    """
    Return the shock that the upstream flow enters at the signed normal speed `relative_speed`: positive
    when `upstream_primitive_state` is the left state of the wave, negative when it is the right.
    """
    compression_ratio = _compute_compression_ratio(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        relative_speed=relative_speed,
    )
    relative_speed_squared = relative_speed**2
    alfven_speed_squared = magnetic_field_normal**2 / upstream_primitive_state.density
    field_ratio = (relative_speed_squared - alfven_speed_squared
                   ) / (relative_speed_squared / compression_ratio - alfven_speed_squared)
    density_downstream = compression_ratio * upstream_primitive_state.density
    mass_flux = upstream_primitive_state.density * relative_speed
    pressure_downstream = (
        upstream_primitive_state.pressure + upstream_primitive_state.density * relative_speed_squared *
        (1.0 - 1.0 / compression_ratio) +
        0.5 * upstream_primitive_state.magnetic_field_transverse_magnitude**2 * (1.0 - field_ratio**2)
    )
    magnetic_field_transverse_1_downstream = (
        upstream_primitive_state.magnetic_field_transverse_1 * field_ratio
    )
    magnetic_field_transverse_2_downstream = (
        upstream_primitive_state.magnetic_field_transverse_2 * field_ratio
    )
    velocity_transverse_1_downstream = (
        upstream_primitive_state.velocity_transverse_1 + magnetic_field_normal *
        (magnetic_field_transverse_1_downstream - upstream_primitive_state.magnetic_field_transverse_1) /
        mass_flux
    )
    velocity_transverse_2_downstream = (
        upstream_primitive_state.velocity_transverse_2 + magnetic_field_normal *
        (magnetic_field_transverse_2_downstream - upstream_primitive_state.magnetic_field_transverse_2) /
        mass_flux
    )
    shock_speed = upstream_primitive_state.velocity_normal - relative_speed
    velocity_normal_downstream = shock_speed + relative_speed / compression_ratio
    downstream_primitive_state = mhd_state.PrimitiveState(
        density=density_downstream,
        velocity_normal=velocity_normal_downstream,
        velocity_transverse_1=velocity_transverse_1_downstream,
        velocity_transverse_2=velocity_transverse_2_downstream,
        magnetic_field_transverse_1=magnetic_field_transverse_1_downstream,
        magnetic_field_transverse_2=magnetic_field_transverse_2_downstream,
        pressure=pressure_downstream,
    )
    return ShockSolution(
        downstream_primitive_state=downstream_primitive_state,
        shock_speed=shock_speed,
    )


##
## === SHOCK SOLVE
##


def _bracket_relative_speed(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    compute_downstream_pressure_at: Callable[[float], float],
) -> tuple[float, float]:
    """
    Return the relative normal speeds that bracket the `wave_family` shock reaching `pressure_downstream`.
    Fast shocks start at `c_fast`, and the upper speed doubles until it overshoots `pressure_downstream`;
    slow shocks lie between `c_slow` and `c_alfven`, so `ValueError` is raised when `pressure_downstream`
    lies beyond the slow shock entered at `c_alfven`.
    """
    upstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    if wave_family == mhd_state.WaveFamilies.Fast:
        min_relative_speed = upstream_magnetosonic_speeds.c_fast
        ## downstream pressure rises with speed (so doubling soon overshoots and brackets the root)
        max_relative_speed = 2.0 * min_relative_speed
        while compute_downstream_pressure_at(max_relative_speed) < pressure_downstream:
            max_relative_speed = 2.0 * max_relative_speed
        return min_relative_speed, max_relative_speed
    else:
        upstream_c_alfven = mhd_state.compute_alfven_speed(
            primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
        )
        min_relative_speed = upstream_magnetosonic_speeds.c_slow
        ## just below `c_alfven` (at it, round-off can leave no compression and `field_ratio` divides by zero)
        max_relative_speed = upstream_c_alfven * (1.0 - mhd_state.SPEED_COMPARISON_TOLERANCE)
        max_pressure_downstream = compute_downstream_pressure_at(max_relative_speed)
        if max_pressure_downstream < pressure_downstream:
            raise ValueError(
                f"`pressure_downstream` must lie within reach of a slow shock from "
                f"`upstream_primitive_state`; got {pressure_downstream}, while the slow shock entered at "
                f"`c_alfven` reaches {max_pressure_downstream}.",
            )
        return min_relative_speed, max_relative_speed


def solve_shock(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_direction: mhd_state.WaveDirections,
) -> ShockSolution:
    """
    Solve the MHD shock jump conditions for the state behind the `wave_family` shock moving `wave_direction`
    that raises the pressure to `pressure_downstream`; root-finds the normal speed at which the upstream flow
    enters the shock.
    """
    relative_speed_sign = -wave_direction.sign

    def compute_downstream_pressure_at(
        relative_speed_magnitude: float,
    ) -> float:
        shock_solution = _build_shock_solution(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            relative_speed=relative_speed_sign * relative_speed_magnitude,
        )
        return shock_solution.downstream_primitive_state.pressure

    def compute_pressure_residual_at(
        relative_speed_magnitude: float,
    ) -> float:
        return compute_downstream_pressure_at(relative_speed_magnitude) - pressure_downstream

    relative_speed_bracket = _bracket_relative_speed(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        pressure_downstream=pressure_downstream,
        wave_family=wave_family,
        compute_downstream_pressure_at=compute_downstream_pressure_at,
    )
    relative_speed_root = scipy_root_scalar(
        compute_pressure_residual_at,
        method="brentq",
        bracket=relative_speed_bracket,
    )
    return _build_shock_solution(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        relative_speed=relative_speed_sign * float(relative_speed_root.root),
    )


##
## === PHYSICAL SHOCK CHECK
##


def ensure_shock_is_physical(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    shock_solution: ShockSolution,
    magnetic_field_normal: float,
    gamma: float,
    wave_family: mhd_state.WaveFamilies,
    param_name: str,
) -> None:
    """
    Raise `ValueError` unless the flow through `shock_solution` crosses the `wave_family` speed and no other,
    for normal speeds `w` relative to the shock: a fast shock takes `w` from above `c_fast` to below it while
    staying above `c_alfven`; a slow shock takes `w` from above `c_slow` to below it while staying below
    `c_alfven`.
    """
    downstream_primitive_state = shock_solution.downstream_primitive_state
    upstream_relative_speed = abs(upstream_primitive_state.velocity_normal - shock_solution.shock_speed)
    downstream_relative_speed = abs(downstream_primitive_state.velocity_normal - shock_solution.shock_speed)
    upstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    downstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=downstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    upstream_c_alfven = mhd_state.compute_alfven_speed(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
    )
    downstream_c_alfven = mhd_state.compute_alfven_speed(
        primitive_state=downstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
    )
    speed_tolerance = mhd_state.SPEED_COMPARISON_TOLERANCE * upstream_magnetosonic_speeds.c_fast
    if wave_family == mhd_state.WaveFamilies.Fast:
        ordered_speeds = [
            (upstream_magnetosonic_speeds.c_fast, upstream_relative_speed),
            (downstream_c_alfven, downstream_relative_speed),
            (downstream_relative_speed, downstream_magnetosonic_speeds.c_fast),
        ]
    else:
        ordered_speeds = [
            (upstream_magnetosonic_speeds.c_slow, upstream_relative_speed),
            (upstream_relative_speed, upstream_c_alfven),
            (downstream_relative_speed, downstream_magnetosonic_speeds.c_slow),
        ]
    for lower_speed, upper_speed in ordered_speeds:
        if lower_speed > upper_speed + speed_tolerance:
            raise ValueError(
                f"`{param_name}` must be a physical {wave_family.value} shock; got relative normal speeds "
                f"{upstream_relative_speed} upstream and {downstream_relative_speed} downstream.",
            )


## } MODULE
