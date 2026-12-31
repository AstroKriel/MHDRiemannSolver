## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from aegir import (
    exact_solution,
    finite_volume_solution,
    mhd_state,
    reference_problems,
)

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_DISCONTINUITY_POSITION = 0.35
_CONVERGENCE_TIME = 0.2
_COARSE_NUM_CELLS = 128
_FINE_NUM_CELLS = 256
_FINE_DENSITY_ERROR_CEILING = 1e-2
_DOUBLING_ERROR_RATIO_CEILING = 0.7
_CONSERVATION_TIME = 0.1
_CONSERVATION_RELATIVE_TOLERANCE = 1e-12
_FORMULA_RELATIVE_TOLERANCE = 1e-14
_FORMULA_DECIMAL_PLACES = 14

##
## === HELPERS
##


def _build_cell_centers(
    *,
    num_cells: int,
) -> NDArray[Any]:
    cell_centers = (0.5 + numpy.arange(num_cells)) / num_cells
    return cell_centers


def _compute_density_error(
    *,
    num_cells: int,
) -> float:
    positions = _build_cell_centers(num_cells=num_cells)
    numerical_snapshot = finite_volume_solution.evolve_snapshot(
        riemann_problem=_RYU_JONES_2A_PROBLEM,
        positions=positions,
        time=_CONVERGENCE_TIME,
        discontinuity_position=_DISCONTINUITY_POSITION,
    )
    exact_snapshot = exact_solution.sample_snapshot(
        riemann_solution=exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM),
        positions=positions,
        time=_CONVERGENCE_TIME,
        discontinuity_position=_DISCONTINUITY_POSITION,
    )
    numerical_density = numpy.array([_state.density for _state in numerical_snapshot])
    exact_density = numpy.array([_state.density for _state in exact_snapshot])
    density_error = float(numpy.mean(numpy.abs(numerical_density - exact_density)))
    return density_error


def _compute_domain_totals(
    *,
    snapshot: list[mhd_state.PrimitiveState],
    cell_width: float,
) -> NDArray[Any]:
    conserved_vectors = [
        mhd_state.compute_conserved_vector(
            primitive_state=_state,
            magnetic_field_normal=_RYU_JONES_2A_PROBLEM.magnetic_field_normal,
            gamma=_RYU_JONES_2A_PROBLEM.gamma,
        ) for _state in snapshot
    ]
    domain_totals = cell_width * numpy.sum(conserved_vectors, axis=0)
    return domain_totals


##
## === TEST SUITE
##


class TestCellPhysics_MatchesMhdState(unittest.TestCase):

    def test_each_restated_formula_matches_mhd_state(
        self,
    ) -> None:
        magnetic_field_normal = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
        gamma = _RYU_JONES_2A_PROBLEM.gamma
        primitive_states = {
            "left": _RYU_JONES_2A_PROBLEM.left_primitive_state,
            "right": _RYU_JONES_2A_PROBLEM.right_primitive_state,
        }
        for state_name, primitive_state in primitive_states.items():
            with self.subTest(state_name=state_name):
                primitive_fields = (
                    primitive_state.density,
                    primitive_state.velocity_normal,
                    primitive_state.velocity_transverse_1,
                    primitive_state.velocity_transverse_2,
                    primitive_state.magnetic_field_transverse_1,
                    primitive_state.magnetic_field_transverse_2,
                    primitive_state.pressure,
                )
                conserved_vector = mhd_state.compute_conserved_vector(
                    primitive_state=primitive_state,
                    magnetic_field_normal=magnetic_field_normal,
                    gamma=gamma,
                )
                numpy.testing.assert_allclose(
                    finite_volume_solution._compute_conserved_fields(
                        primitive_fields,
                        magnetic_field_normal,
                        gamma,
                    ),
                    conserved_vector,
                    rtol=_FORMULA_RELATIVE_TOLERANCE,
                )
                numpy.testing.assert_allclose(
                    finite_volume_solution._compute_primitive_fields(
                        tuple(conserved_vector),
                        magnetic_field_normal,
                        gamma,
                    ),
                    primitive_fields,
                    rtol=_FORMULA_RELATIVE_TOLERANCE,
                )
                numpy.testing.assert_allclose(
                    finite_volume_solution._compute_flux_fields(
                        primitive_fields,
                        magnetic_field_normal,
                        gamma,
                    ),
                    mhd_state.compute_flux(
                        primitive_state=primitive_state,
                        magnetic_field_normal=magnetic_field_normal,
                        gamma=gamma,
                    ),
                    rtol=_FORMULA_RELATIVE_TOLERANCE,
                )
                magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
                    primitive_state=primitive_state,
                    magnetic_field_normal=magnetic_field_normal,
                    gamma=gamma,
                )
                self.assertAlmostEqual(
                    finite_volume_solution._compute_fast_speed(
                        primitive_fields,
                        magnetic_field_normal,
                        gamma,
                    ),
                    magnetosonic_speeds.c_fast,
                    places=_FORMULA_DECIMAL_PLACES,
                )


class TestEvolveSnapshot_ConvergesToExactSolution(unittest.TestCase):

    def test_density_error_falls_as_cells_double(
        self,
    ) -> None:
        coarse_density_error = _compute_density_error(num_cells=_COARSE_NUM_CELLS)
        fine_density_error = _compute_density_error(num_cells=_FINE_NUM_CELLS)
        self.assertLess(fine_density_error, _FINE_DENSITY_ERROR_CEILING)
        self.assertLess(fine_density_error, _DOUBLING_ERROR_RATIO_CEILING * coarse_density_error)


class TestEvolveSnapshot_ConservesTotals(unittest.TestCase):

    def test_totals_change_only_by_the_boundary_fluxes(
        self,
    ) -> None:
        positions = _build_cell_centers(num_cells=_COARSE_NUM_CELLS)
        cell_width = float(positions[1] - positions[0])
        initial_snapshot: list[mhd_state.PrimitiveState] = []
        for position in positions:
            if position < _DISCONTINUITY_POSITION:
                initial_snapshot.append(_RYU_JONES_2A_PROBLEM.left_primitive_state)
            else:
                initial_snapshot.append(_RYU_JONES_2A_PROBLEM.right_primitive_state)
        evolved_snapshot = finite_volume_solution.evolve_snapshot(
            riemann_problem=_RYU_JONES_2A_PROBLEM,
            positions=positions,
            time=_CONSERVATION_TIME,
            discontinuity_position=_DISCONTINUITY_POSITION,
        )
        left_boundary_flux = mhd_state.compute_flux(
            primitive_state=_RYU_JONES_2A_PROBLEM.left_primitive_state,
            magnetic_field_normal=_RYU_JONES_2A_PROBLEM.magnetic_field_normal,
            gamma=_RYU_JONES_2A_PROBLEM.gamma,
        )
        right_boundary_flux = mhd_state.compute_flux(
            primitive_state=_RYU_JONES_2A_PROBLEM.right_primitive_state,
            magnetic_field_normal=_RYU_JONES_2A_PROBLEM.magnetic_field_normal,
            gamma=_RYU_JONES_2A_PROBLEM.gamma,
        )
        expected_totals = _compute_domain_totals(
            snapshot=initial_snapshot,
            cell_width=cell_width,
        ) + _CONSERVATION_TIME * (left_boundary_flux - right_boundary_flux)
        numpy.testing.assert_allclose(
            _compute_domain_totals(
                snapshot=evolved_snapshot,
                cell_width=cell_width,
            ),
            expected_totals,
            rtol=_CONSERVATION_RELATIVE_TOLERANCE,
        )


class TestEvolveSnapshot_RejectsInvalidInputs(unittest.TestCase):

    def test_rejects_cell_layouts_that_are_not_even_and_increasing(
        self,
    ) -> None:
        invalid_layouts = {
            "uneven": numpy.array([0.0, 0.1, 0.3]),
            "decreasing": numpy.array([0.3, 0.2, 0.1]),
            "single_cell": numpy.array([0.5]),
            "two_dimensional": numpy.zeros((2, 2)),
        }
        for layout_name, positions in invalid_layouts.items():
            with self.subTest(layout_name=layout_name):
                with self.assertRaises(ValueError):
                    finite_volume_solution.evolve_snapshot(
                        riemann_problem=_RYU_JONES_2A_PROBLEM,
                        positions=positions,
                        time=_CONSERVATION_TIME,
                    )

    def test_rejects_non_positive_time(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            finite_volume_solution.evolve_snapshot(
                riemann_problem=_RYU_JONES_2A_PROBLEM,
                positions=_build_cell_centers(num_cells=_COARSE_NUM_CELLS),
                time=0.0,
            )


if __name__ == "__main__":
    unittest.main()

## } U-TEST
