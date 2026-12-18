## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import unittest

## local
from aegir import (
    exact_solution,
    mhd_state,
    reference_problems,
    riemann_types,
)

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()

##
## === TEST SUITE
##


class TestRiemannProblem_RejectsInvalidInputs(unittest.TestCase):

    def test_gamma_at_most_one_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                gamma=1.0,
            )

    def test_non_positive_density_raises(
        self,
    ) -> None:
        left_primitive_state = dataclasses.replace(
            _RYU_JONES_2A_PROBLEM.left_primitive_state,
            density=0.0,
        )
        with self.assertRaises(ValueError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                left_primitive_state=left_primitive_state,
            )

    def test_non_positive_pressure_raises(
        self,
    ) -> None:
        right_primitive_state = dataclasses.replace(
            _RYU_JONES_2A_PROBLEM.right_primitive_state,
            pressure=-1.0,
        )
        with self.assertRaises(ValueError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                right_primitive_state=right_primitive_state,
            )

    def test_non_finite_state_field_raises(
        self,
    ) -> None:
        left_primitive_state = dataclasses.replace(
            _RYU_JONES_2A_PROBLEM.left_primitive_state,
            velocity_transverse_1=math.nan,
        )
        with self.assertRaises(ValueError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                left_primitive_state=left_primitive_state,
            )

    def test_non_finite_magnetic_field_normal_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                magnetic_field_normal=math.inf,
            )


class TestRiemannProblem_RejectsUnsupportedFans(unittest.TestCase):

    def test_zero_magnetic_field_normal_raises(
        self,
    ) -> None:
        with self.assertRaises(NotImplementedError):
            dataclasses.replace(
                _RYU_JONES_2A_PROBLEM,
                magnetic_field_normal=0.0,
            )

    def test_coplanar_brio_wu_shock_tube_raises(
        self,
    ) -> None:
        with self.assertRaises(NotImplementedError):
            riemann_types.RiemannProblem(
                left_primitive_state=mhd_state.PrimitiveState(
                    density=1.0,
                    velocity_normal=0.0,
                    velocity_transverse_1=0.0,
                    velocity_transverse_2=0.0,
                    magnetic_field_transverse_1=1.0,
                    magnetic_field_transverse_2=0.0,
                    pressure=1.0,
                ),
                right_primitive_state=mhd_state.PrimitiveState(
                    density=0.125,
                    velocity_normal=0.0,
                    velocity_transverse_1=0.0,
                    velocity_transverse_2=0.0,
                    magnetic_field_transverse_1=-1.0,
                    magnetic_field_transverse_2=0.0,
                    pressure=0.1,
                ),
                magnetic_field_normal=0.75,
                gamma=2.0,
            )


class TestRiemannSolution_RejectsInvalidFans(unittest.TestCase):

    def test_overtaking_waves_raise(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        with self.assertRaises(ValueError):
            dataclasses.replace(
                riemann_solution,
                left_fast_wave=riemann_solution.right_fast_wave,
            )


class TestRiemannSolution_ListMagnetosonicWaves(unittest.TestCase):

    def test_each_wave_moves_from_upstream_into_downstream(
        self,
    ) -> None:
        """
        A left-moving wave's upstream state is the region to its left, a right-moving wave's the region to its
        right; the outermost upstream states are the given left and right states.
        """
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        magnetosonic_waves = riemann_solution.list_magnetosonic_waves()
        self.assertEqual(
            [magnetosonic_wave.wave_name for magnetosonic_wave in magnetosonic_waves],
            ["left_fast_wave", "left_slow_wave", "right_slow_wave", "right_fast_wave"],
        )
        self.assertEqual(
            magnetosonic_waves[0].upstream_primitive_state,
            _RYU_JONES_2A_PROBLEM.left_primitive_state,
        )
        self.assertEqual(
            magnetosonic_waves[0].downstream_primitive_state,
            riemann_solution.left_fast_wave.primitive_state,
        )
        self.assertEqual(
            magnetosonic_waves[3].upstream_primitive_state,
            _RYU_JONES_2A_PROBLEM.right_primitive_state,
        )
        self.assertEqual(
            magnetosonic_waves[3].downstream_primitive_state,
            riemann_solution.right_rotation_discontinuity.primitive_state,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
