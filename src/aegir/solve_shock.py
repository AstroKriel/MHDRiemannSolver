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

## local
from aegir import mhd_state, rankine_hugoniot

##
## === TYPE ALIASES
##

_ShockParamsVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _ShockParams:
    """The 2 free parameters root-found to satisfy the shock jump conditions."""

    mass_flux: float
    density_downstream: float

    @classmethod
    def from_params_vector(
        cls,
        *,
        params_vector: _ShockParamsVector,
    ) -> Self:
        return cls(
            mass_flux=params_vector[0],
            density_downstream=params_vector[1],
        )


@dataclass(frozen=True)
class ShockSolution:
    """The state behind a shock and the speed the shock moves at."""

    downstream_primitive_state: mhd_state.PrimitiveState
    shock_speed: float


##
## === DOWNSTREAM STATE FROM A MASS FLUX
##


def _build_candidate_shock_solution(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    mass_flux: float,
    density_downstream: float,
    pressure_downstream: float,
) -> ShockSolution:
    """
    Return the shock that `mass_flux` and `density_downstream` imply; the transverse jumps hold exactly,
    while normal momentum and energy are left to the root-find in `solve_shock`.
    """
    field_ratio = (mass_flux**2 / upstream_primitive_state.density -
                   magnetic_field_normal**2) / (mass_flux**2 / density_downstream - magnetic_field_normal**2)
    magnetic_field_transverse_1_downstream = upstream_primitive_state.magnetic_field_transverse_1 * field_ratio
    magnetic_field_transverse_2_downstream = upstream_primitive_state.magnetic_field_transverse_2 * field_ratio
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
    normal_speed_upstream = mass_flux / upstream_primitive_state.density
    normal_speed_downstream = mass_flux / density_downstream
    shock_speed = upstream_primitive_state.velocity_normal - normal_speed_upstream
    velocity_normal_downstream = shock_speed + normal_speed_downstream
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


def _compute_params_vector(
    *,
    shock_params: _ShockParams,
) -> _ShockParamsVector:
    """Return `shock_params` flattened to the vector `scipy.optimize.root` operates on."""
    return numpy.array([
        shock_params.mass_flux,
        shock_params.density_downstream,
    ])


def _compute_shock_jump_residual(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    shock_params: _ShockParams,
) -> NDArray[Any]:
    """Return the normal-momentum and energy jump residuals of the shock that `shock_params` implies."""
    candidate_shock_solution = _build_candidate_shock_solution(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        mass_flux=shock_params.mass_flux,
        density_downstream=shock_params.density_downstream,
        pressure_downstream=pressure_downstream,
    )
    jump_residual = rankine_hugoniot.compute_jump_residual(
        upstream_primitive_state=upstream_primitive_state,
        downstream_primitive_state=candidate_shock_solution.downstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        shock_speed=candidate_shock_solution.shock_speed,
    )
    return numpy.array([jump_residual[1], jump_residual[6]])


def solve_shock(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    initial_relative_speed_guess: float,
) -> ShockSolution:
    """
    Solve the MHD shock jump conditions for the downstream state; root-finds the mass flux and downstream
    density that conserve normal momentum and energy.

    Parameters
    ---
    - `initial_relative_speed_guess`:
        Upstream normal speed relative to the shock; `+c_fast` or `+c_slow` when `upstream_primitive_state`
        is the left state of the wave, `-c_fast` or `-c_slow` when it is the right; the sign picks the shock
        branch.
    """
    initial_mass_flux = upstream_primitive_state.density * initial_relative_speed_guess
    initial_density_downstream = upstream_primitive_state.density * (
        pressure_downstream / upstream_primitive_state.pressure
    )**(1.0 / gamma)
    initial_guess = _ShockParams(
        mass_flux=initial_mass_flux,
        density_downstream=initial_density_downstream,
    )

    def compute_shock_jump_residual_from_vector(
        params_vector: _ShockParamsVector,
    ) -> NDArray[Any]:
        return _compute_shock_jump_residual(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            pressure_downstream=pressure_downstream,
            shock_params=_ShockParams.from_params_vector(params_vector=params_vector),
        )

    shock_jump_root = scipy_root(
        fun=compute_shock_jump_residual_from_vector,
        x0=_compute_params_vector(shock_params=initial_guess),
        method="hybr",
    )
    if not shock_jump_root.success:
        scipy_message = shock_jump_root.message.rstrip(".")
        raise RuntimeError(f"shock jump-condition root-find did not converge: {scipy_message}.")
    shock_params = _ShockParams.from_params_vector(params_vector=shock_jump_root.x)
    return _build_candidate_shock_solution(
        upstream_primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        mass_flux=shock_params.mass_flux,
        density_downstream=shock_params.density_downstream,
        pressure_downstream=pressure_downstream,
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
