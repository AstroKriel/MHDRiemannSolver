## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from typing import Any, TypeAlias

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from aegir import (
    mhd_state,
    riemann_types,
    validate_inputs,
)

##
## === CONSTANTS
##

## a safe margin below the stability limit of 1 (accuracy barely changes below it)
_COURANT_NUMBER: float = 0.5
## absorbs round-off in evenly spaced positions from `numpy.linspace`
_SPACING_RELATIVE_TOLERANCE: float = 1e-9

##
## === TYPE ALIASES
##

## the 7 fields of one cell or face, in `mhd_state.PrimitiveState` or `mhd_state.ConservedVector` order
_CellFields: TypeAlias = tuple[float, float, float, float, float, float, float]

##
## === VALIDATION
##


def _ensure_even_cell_centers(
    *,
    positions: NDArray[Any],
) -> None:
    validate_inputs.ensure_all_finite(
        values=positions,
        param_name="positions",
    )
    if (positions.ndim != 1) or (positions.size < 2):
        raise ValueError("`positions` must be a 1D array of at least two cell centers.")
    spacings = numpy.diff(positions)
    spacings_are_even = numpy.allclose(
        spacings,
        spacings[0],
        rtol=_SPACING_RELATIVE_TOLERANCE,
        atol=0.0,
    )
    if (spacings[0] <= 0.0) or (not spacings_are_even):
        raise ValueError("`positions` must be evenly spaced and increasing.")


##
## === PER-CELL PHYSICS
##
## These restate the `mhd_state` formulas on `_CellFields`, a form numba compiles.
##


@numba.njit
def _compute_fast_speed(
    primitive_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> float:
    density = primitive_fields[0]
    magnetic_field_transverse_1 = primitive_fields[4]
    magnetic_field_transverse_2 = primitive_fields[5]
    pressure = primitive_fields[6]
    c_sound_squared = gamma * pressure / density
    c_alfven_squared = (
        magnetic_field_normal**2 + magnetic_field_transverse_1**2 + magnetic_field_transverse_2**2
    ) / density
    c_alfven_normal_squared = magnetic_field_normal**2 / density
    discriminant = (c_sound_squared + c_alfven_squared)**2 - 4.0 * c_sound_squared * c_alfven_normal_squared
    discriminant_sqrt = math.sqrt(
        max(
            discriminant,
            0.0,
        ),
    )
    c_fast = math.sqrt(0.5 * (c_sound_squared + c_alfven_squared + discriminant_sqrt))
    return c_fast


@numba.njit
def _compute_total_energy(
    primitive_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> float:
    density = primitive_fields[0]
    velocity_normal = primitive_fields[1]
    velocity_transverse_1 = primitive_fields[2]
    velocity_transverse_2 = primitive_fields[3]
    magnetic_field_transverse_1 = primitive_fields[4]
    magnetic_field_transverse_2 = primitive_fields[5]
    pressure = primitive_fields[6]
    kinetic_energy = 0.5 * density * (
        velocity_normal**2 + velocity_transverse_1**2 + velocity_transverse_2**2
    )
    magnetic_energy = 0.5 * (
        magnetic_field_normal**2 + magnetic_field_transverse_1**2 + magnetic_field_transverse_2**2
    )
    internal_energy = pressure / (gamma - 1.0)
    total_energy = internal_energy + kinetic_energy + magnetic_energy
    return total_energy


@numba.njit
def _compute_conserved_fields(
    primitive_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    density = primitive_fields[0]
    momentum_0 = density * primitive_fields[1]
    momentum_1 = density * primitive_fields[2]
    momentum_2 = density * primitive_fields[3]
    magnetic_field_transverse_1 = primitive_fields[4]
    magnetic_field_transverse_2 = primitive_fields[5]
    total_energy = _compute_total_energy(
        primitive_fields=primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    return (
        density,
        momentum_0,
        momentum_1,
        momentum_2,
        magnetic_field_transverse_1,
        magnetic_field_transverse_2,
        total_energy,
    )


@numba.njit
def _compute_primitive_fields(
    conserved_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    density = conserved_fields[0]
    velocity_normal = conserved_fields[1] / density
    velocity_transverse_1 = conserved_fields[2] / density
    velocity_transverse_2 = conserved_fields[3] / density
    magnetic_field_transverse_1 = conserved_fields[4]
    magnetic_field_transverse_2 = conserved_fields[5]
    kinetic_energy = 0.5 * density * (
        velocity_normal**2 + velocity_transverse_1**2 + velocity_transverse_2**2
    )
    magnetic_energy = 0.5 * (
        magnetic_field_normal**2 + magnetic_field_transverse_1**2 + magnetic_field_transverse_2**2
    )
    pressure = (conserved_fields[6] - kinetic_energy - magnetic_energy) * (gamma - 1.0)
    return (
        density,
        velocity_normal,
        velocity_transverse_1,
        velocity_transverse_2,
        magnetic_field_transverse_1,
        magnetic_field_transverse_2,
        pressure,
    )


@numba.njit
def _compute_flux_fields(
    primitive_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    density = primitive_fields[0]
    velocity_normal = primitive_fields[1]
    velocity_transverse_1 = primitive_fields[2]
    velocity_transverse_2 = primitive_fields[3]
    magnetic_field_transverse_1 = primitive_fields[4]
    magnetic_field_transverse_2 = primitive_fields[5]
    total_pressure = primitive_fields[6] + 0.5 * (
        magnetic_field_normal**2 + magnetic_field_transverse_1**2 + magnetic_field_transverse_2**2
    )
    total_energy = _compute_total_energy(
        primitive_fields=primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    total_energy_flux = velocity_normal * (total_energy + total_pressure) - magnetic_field_normal * (
        velocity_normal * magnetic_field_normal + velocity_transverse_1 * magnetic_field_transverse_1 +
        velocity_transverse_2 * magnetic_field_transverse_2
    )
    mass_flux = density * velocity_normal
    momentum_0_flux = density * velocity_normal**2 + total_pressure - magnetic_field_normal**2
    momentum_1_flux = (
        density * velocity_normal * velocity_transverse_1 -
        magnetic_field_normal * magnetic_field_transverse_1
    )
    momentum_2_flux = (
        density * velocity_normal * velocity_transverse_2 -
        magnetic_field_normal * magnetic_field_transverse_2
    )
    magnetic_field_transverse_1_flux = (
        velocity_normal * magnetic_field_transverse_1 - velocity_transverse_1 * magnetic_field_normal
    )
    magnetic_field_transverse_2_flux = (
        velocity_normal * magnetic_field_transverse_2 - velocity_transverse_2 * magnetic_field_normal
    )
    return (
        mass_flux,
        momentum_0_flux,
        momentum_1_flux,
        momentum_2_flux,
        magnetic_field_transverse_1_flux,
        magnetic_field_transverse_2_flux,
        total_energy_flux,
    )


##
## === FACE STATES AND HLL FLUX
##


@numba.njit
def _limit_slope(
    backward_difference: float,
    forward_difference: float,
) -> float:
    """Return the minmod of two one-sided differences: the smaller when they agree in sign, else zero."""
    if backward_difference * forward_difference > 0.0:
        smaller_difference = min(abs(backward_difference), abs(forward_difference))
        limited_slope = math.copysign(smaller_difference, backward_difference)
        return limited_slope
    else:
        return 0.0


@numba.njit
def _reconstruct_face_value(
    previous_fields: _CellFields,
    center_fields: _CellFields,
    next_fields: _CellFields,
    field_index: int,
    face_side: float,
) -> float:
    """Return the limited linear value of field `field_index` at face `face_side` (-0.5 left, +0.5 right)."""
    previous_value = previous_fields[field_index]
    center_value = center_fields[field_index]
    next_value = next_fields[field_index]
    limited_slope = _limit_slope(
        backward_difference=center_value - previous_value,
        forward_difference=next_value - center_value,
    )
    face_value = center_value + face_side * limited_slope
    return face_value


@numba.njit
def _reconstruct_face_fields(
    previous_fields: _CellFields,
    center_fields: _CellFields,
    next_fields: _CellFields,
    face_side: float,
) -> _CellFields:
    """Return the limited linear primitive state at face `face_side` (-0.5 left, +0.5 right) of the center."""
    face_density = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=0,
        face_side=face_side,
    )
    face_velocity_normal = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=1,
        face_side=face_side,
    )
    face_velocity_transverse_1 = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=2,
        face_side=face_side,
    )
    face_velocity_transverse_2 = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=3,
        face_side=face_side,
    )
    face_magnetic_field_transverse_1 = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=4,
        face_side=face_side,
    )
    face_magnetic_field_transverse_2 = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=5,
        face_side=face_side,
    )
    face_pressure = _reconstruct_face_value(
        previous_fields=previous_fields,
        center_fields=center_fields,
        next_fields=next_fields,
        field_index=6,
        face_side=face_side,
    )
    return (
        face_density,
        face_velocity_normal,
        face_velocity_transverse_1,
        face_velocity_transverse_2,
        face_magnetic_field_transverse_1,
        face_magnetic_field_transverse_2,
        face_pressure,
    )


@numba.njit
def _combine_hll_field(
    left_flux: _CellFields,
    right_flux: _CellFields,
    left_conserved: _CellFields,
    right_conserved: _CellFields,
    field_index: int,
    slowest_speed: float,
    fastest_speed: float,
) -> float:
    hll_flux = (
        fastest_speed * left_flux[field_index] - slowest_speed * right_flux[field_index] +
        slowest_speed * fastest_speed * (right_conserved[field_index] - left_conserved[field_index])
    ) / (fastest_speed - slowest_speed)
    return hll_flux


@numba.njit
def _compute_hll_flux_fields(
    left_primitive_fields: _CellFields,
    right_primitive_fields: _CellFields,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    """Return the HLL flux through one face, bounding the fan by the fast speeds on either side."""
    left_conserved = _compute_conserved_fields(
        primitive_fields=left_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    right_conserved = _compute_conserved_fields(
        primitive_fields=right_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    left_flux = _compute_flux_fields(
        primitive_fields=left_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    right_flux = _compute_flux_fields(
        primitive_fields=right_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    left_c_fast = _compute_fast_speed(
        primitive_fields=left_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    right_c_fast = _compute_fast_speed(
        primitive_fields=right_primitive_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    slowest_speed = min(
        left_primitive_fields[1] - left_c_fast,
        right_primitive_fields[1] - right_c_fast,
        0.0,
    )
    fastest_speed = max(
        left_primitive_fields[1] + left_c_fast,
        right_primitive_fields[1] + right_c_fast,
        0.0,
    )
    mass_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=0,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    momentum_0_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=1,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    momentum_1_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=2,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    momentum_2_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=3,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    magnetic_field_transverse_1_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=4,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    magnetic_field_transverse_2_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=5,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    total_energy_flux = _combine_hll_field(
        left_flux=left_flux,
        right_flux=right_flux,
        left_conserved=left_conserved,
        right_conserved=right_conserved,
        field_index=6,
        slowest_speed=slowest_speed,
        fastest_speed=fastest_speed,
    )
    return (
        mass_flux,
        momentum_0_flux,
        momentum_1_flux,
        momentum_2_flux,
        magnetic_field_transverse_1_flux,
        magnetic_field_transverse_2_flux,
        total_energy_flux,
    )


##
## === GRID KERNELS
##
## Grids are `(num_cells, 7)` arrays of conserved fields; each row is one cell.
##


@numba.njit
def _read_primitive_fields(
    conserved_cells: NDArray[Any],
    cell_index: int | numpy.int64,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    """Return the primitive fields of cell `cell_index`; past an edge, read the edge cell (outflow)."""
    clamped_index = min(max(cell_index, 0), conserved_cells.shape[0] - 1)
    conserved_fields = (
        conserved_cells[clamped_index, 0],
        conserved_cells[clamped_index, 1],
        conserved_cells[clamped_index, 2],
        conserved_cells[clamped_index, 3],
        conserved_cells[clamped_index, 4],
        conserved_cells[clamped_index, 5],
        conserved_cells[clamped_index, 6],
    )
    primitive_fields = _compute_primitive_fields(
        conserved_fields=conserved_fields,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    return primitive_fields


@numba.njit
def _compute_cell_rate(
    conserved_cells: NDArray[Any],
    cell_index: int | numpy.int64,
    cell_width: float,
    magnetic_field_normal: float,
    gamma: float,
) -> _CellFields:
    """Return the rate of change of cell `cell_index` from the HLL fluxes through its left and right faces."""
    far_left_fields = _read_primitive_fields(
        conserved_cells=conserved_cells,
        cell_index=cell_index - 2,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    left_fields = _read_primitive_fields(
        conserved_cells=conserved_cells,
        cell_index=cell_index - 1,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    center_fields = _read_primitive_fields(
        conserved_cells=conserved_cells,
        cell_index=cell_index,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    right_fields = _read_primitive_fields(
        conserved_cells=conserved_cells,
        cell_index=cell_index + 1,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    far_right_fields = _read_primitive_fields(
        conserved_cells=conserved_cells,
        cell_index=cell_index + 2,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    left_face_fields_from_left_cell = _reconstruct_face_fields(
        previous_fields=far_left_fields,
        center_fields=left_fields,
        next_fields=center_fields,
        face_side=0.5,
    )
    left_face_fields_from_center_cell = _reconstruct_face_fields(
        previous_fields=left_fields,
        center_fields=center_fields,
        next_fields=right_fields,
        face_side=-0.5,
    )
    right_face_fields_from_center_cell = _reconstruct_face_fields(
        previous_fields=left_fields,
        center_fields=center_fields,
        next_fields=right_fields,
        face_side=0.5,
    )
    right_face_fields_from_right_cell = _reconstruct_face_fields(
        previous_fields=center_fields,
        center_fields=right_fields,
        next_fields=far_right_fields,
        face_side=-0.5,
    )
    left_face_flux = _compute_hll_flux_fields(
        left_primitive_fields=left_face_fields_from_left_cell,
        right_primitive_fields=left_face_fields_from_center_cell,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    right_face_flux = _compute_hll_flux_fields(
        left_primitive_fields=right_face_fields_from_center_cell,
        right_primitive_fields=right_face_fields_from_right_cell,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    density_rate = -(right_face_flux[0] - left_face_flux[0]) / cell_width
    momentum_0_rate = -(right_face_flux[1] - left_face_flux[1]) / cell_width
    momentum_1_rate = -(right_face_flux[2] - left_face_flux[2]) / cell_width
    momentum_2_rate = -(right_face_flux[3] - left_face_flux[3]) / cell_width
    magnetic_field_transverse_1_rate = -(right_face_flux[4] - left_face_flux[4]) / cell_width
    magnetic_field_transverse_2_rate = -(right_face_flux[5] - left_face_flux[5]) / cell_width
    total_energy_rate = -(right_face_flux[6] - left_face_flux[6]) / cell_width
    return (
        density_rate,
        momentum_0_rate,
        momentum_1_rate,
        momentum_2_rate,
        magnetic_field_transverse_1_rate,
        magnetic_field_transverse_2_rate,
        total_energy_rate,
    )


@numba.njit(parallel=True)
def _advance_stage(
    source_cells: NDArray[Any],
    base_cells: NDArray[Any],
    base_weight: float,
    time_step: float,
    cell_width: float,
    magnetic_field_normal: float,
    gamma: float,
    advanced_cells: NDArray[Any],
) -> None:
    """
    Fill `advanced_cells` with `base_weight * base + (1 - base_weight) * (source + time_step * rate(source))`,
    one Runge-Kutta stage.
    """
    num_cells = source_cells.shape[0]
    num_fields = source_cells.shape[1]
    for parallel_index in numba.prange(num_cells):
        cell_index = numpy.int64(parallel_index)
        cell_rate = _compute_cell_rate(
            conserved_cells=source_cells,
            cell_index=cell_index,
            cell_width=cell_width,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )
        for field_index in range(num_fields):
            stepped_value = source_cells[cell_index, field_index] + time_step * cell_rate[field_index]
            advanced_value = (
                base_weight * base_cells[cell_index, field_index] + (1.0 - base_weight) * stepped_value
            )
            advanced_cells[cell_index, field_index] = advanced_value


@numba.njit
def _measure_cells(
    conserved_cells: NDArray[Any],
    magnetic_field_normal: float,
    gamma: float,
) -> tuple[float, bool]:
    """Return the fastest signal speed `|v_0| + c_fast`, and whether all densities and pressures are > 0."""
    fastest_signal_speed = 0.0
    cells_are_physical = True
    for cell_index in range(conserved_cells.shape[0]):
        primitive_fields = _read_primitive_fields(
            conserved_cells=conserved_cells,
            cell_index=cell_index,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )
        density = primitive_fields[0]
        velocity_normal = primitive_fields[1]
        pressure = primitive_fields[6]
        cell_is_physical = (density > 0.0) and (pressure > 0.0)
        cells_are_physical = cells_are_physical and cell_is_physical
        if cell_is_physical:
            c_fast = _compute_fast_speed(
                primitive_fields=primitive_fields,
                magnetic_field_normal=magnetic_field_normal,
                gamma=gamma,
            )
            signal_speed = abs(velocity_normal) + c_fast
            fastest_signal_speed = max(fastest_signal_speed, signal_speed)
    return fastest_signal_speed, cells_are_physical


##
## === TIME UPDATE
##


def _build_initial_conserved_cells(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    positions: NDArray[Any],
    discontinuity_position: float,
) -> NDArray[Any]:
    left_conserved_vector = mhd_state.compute_conserved_vector(
        primitive_state=riemann_problem.left_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    right_conserved_vector = mhd_state.compute_conserved_vector(
        primitive_state=riemann_problem.right_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    cell_is_left = positions < discontinuity_position
    initial_conserved_cells = numpy.where(
        cell_is_left[:, numpy.newaxis],
        left_conserved_vector,
        right_conserved_vector,
    )
    return initial_conserved_cells


def evolve_snapshot(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    positions: NDArray[Any],
    time: float,
    discontinuity_position: float = 0.0,
) -> list[mhd_state.PrimitiveState]:
    """
    Evolve `riemann_problem` to `time` on cells centred at `positions`, with outflow boundaries.

    A second-order finite-volume scheme: minmod-limited linear primitive states (van Leer 1979,
    J. Comput. Phys. 32, 101), the HLL flux (Harten, Lax & van Leer 1983, SIAM Rev. 25, 35) with
    fast-speed bounds (Davis 1988, SIAM J. Sci. Stat. Comput. 9, 445), and two-stage strong
    stability preserving Runge-Kutta in time (Shu & Osher 1988, J. Comput. Phys. 77, 439).
    """
    _ensure_even_cell_centers(positions=positions)
    validate_inputs.ensure_greater_than(
        param=time,
        lower_bound=0.0,
        param_name="time",
    )
    validate_inputs.ensure_finite(
        param=discontinuity_position,
        param_name="discontinuity_position",
    )
    magnetic_field_normal = riemann_problem.magnetic_field_normal
    gamma = riemann_problem.gamma
    cell_width = float(positions[1] - positions[0])
    conserved_cells = _build_initial_conserved_cells(
        riemann_problem=riemann_problem,
        positions=positions,
        discontinuity_position=discontinuity_position,
    )
    stage_cells = numpy.empty_like(conserved_cells)
    advanced_cells = numpy.empty_like(conserved_cells)
    current_time = 0.0
    while current_time < time:
        fastest_signal_speed, cells_are_physical = _measure_cells(
            conserved_cells=conserved_cells,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )
        if not cells_are_physical:
            raise RuntimeError(
                f"finite-volume update produced a non-positive density or pressure by time {current_time}.",
            )
        time_step = min(
            _COURANT_NUMBER * cell_width / fastest_signal_speed,
            time - current_time,
        )
        _advance_stage(
            source_cells=conserved_cells,
            base_cells=conserved_cells,
            base_weight=0.0,
            time_step=time_step,
            cell_width=cell_width,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            advanced_cells=stage_cells,
        )
        _advance_stage(
            source_cells=stage_cells,
            base_cells=conserved_cells,
            base_weight=0.5,
            time_step=time_step,
            cell_width=cell_width,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            advanced_cells=advanced_cells,
        )
        conserved_cells, advanced_cells = advanced_cells, conserved_cells
        current_time += time_step
    _, cells_are_physical = _measure_cells(
        conserved_cells=conserved_cells,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    if not cells_are_physical:
        raise RuntimeError(
            f"finite-volume update produced a non-positive density or pressure by time {current_time}.",
        )
    snapshot = [
        mhd_state.compute_primitive_state(
            conserved_vector=conserved_cells[_cell_index],
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        ) for _cell_index in range(positions.size)
    ]
    return snapshot


## } MODULE
