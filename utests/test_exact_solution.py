## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import unittest
from dataclasses import dataclass

## third-party
import numpy

## local
from aegir import (
    exact_solution,
    mhd_state,
    reference_problems,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _TableRegion:
    density: float
    velocity_normal: float


@dataclass(frozen=True)
class _Table2ARegions:
    """Ryu & Jones (1995), ApJ 442, 228, Table 2A; each region is the state to the right of its wave."""

    left: _TableRegion
    left_fast_wave: _TableRegion
    left_rotation_discontinuity: _TableRegion
    left_slow_wave: _TableRegion
    contact: _TableRegion
    right_slow_wave: _TableRegion
    right_rotation_discontinuity: _TableRegion
    right_fast_wave: _TableRegion


##
## === CONSTANTS
##

_TABLE_2A_REGIONS = _Table2ARegions(
    left=_TableRegion(
        density=1.08,
        velocity_normal=1.2,
    ),
    left_fast_wave=_TableRegion(
        density=1.4903,
        velocity_normal=0.60588,
    ),
    left_rotation_discontinuity=_TableRegion(
        density=1.4903,
        velocity_normal=0.60588,
    ),
    left_slow_wave=_TableRegion(
        density=1.6343,
        velocity_normal=0.57538,
    ),
    contact=_TableRegion(
        density=1.4735,
        velocity_normal=0.57538,
    ),
    right_slow_wave=_TableRegion(
        density=1.3090,
        velocity_normal=0.53432,
    ),
    right_rotation_discontinuity=_TableRegion(
        density=1.3090,
        velocity_normal=0.53432,
    ),
    right_fast_wave=_TableRegion(
        density=1.0,
        velocity_normal=0.0,
    ),
)

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_TWO_LEFT_RAREFACTIONS_PROBLEM = exact_solution.RiemannProblem(
    left_primitive_state=mhd_state.PrimitiveState(
        density=1.0,
        velocity_normal=0.0,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=1.0,
        magnetic_field_transverse_2=0.5,
        pressure=1.0,
    ),
    right_primitive_state=mhd_state.PrimitiveState(
        density=0.5,
        velocity_normal=0.0,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=0.8,
        magnetic_field_transverse_2=-0.3,
        pressure=0.4,
    ),
    magnetic_field_normal=0.7,
    gamma=5.0 / 3.0,
)

##
## === HELPERS
##


def _compute_mass_conserving_speed(
    *,
    left_region: _TableRegion,
    right_region: _TableRegion,
) -> float:
    """Return the speed of a jump between `left_region` and `right_region` that conserves mass."""
    left_mass_flux = left_region.density * left_region.velocity_normal
    right_mass_flux = right_region.density * right_region.velocity_normal
    return (left_mass_flux - right_mass_flux) / (left_region.density - right_region.density)


##
## === TEST SUITE
##


class TestSolveRiemannProblem_RyuJones2a(unittest.TestCase):

    def test_region_densities_match_ryu_jones_1995(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        self.assertAlmostEqual(
            riemann_solution.left_fast_wave.primitive_state.density,
            _TABLE_2A_REGIONS.left_fast_wave.density,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.left_rotation_discontinuity.primitive_state.density,
            _TABLE_2A_REGIONS.left_rotation_discontinuity.density,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.left_slow_wave.primitive_state.density,
            _TABLE_2A_REGIONS.left_slow_wave.density,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.contact.primitive_state.density,
            _TABLE_2A_REGIONS.contact.density,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.right_slow_wave.primitive_state.density,
            _TABLE_2A_REGIONS.right_slow_wave.density,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.right_rotation_discontinuity.primitive_state.density,
            _TABLE_2A_REGIONS.right_rotation_discontinuity.density,
            places=3,
        )

    def test_each_wave_reports_its_type(
        self,
    ) -> None:
        """Ryu-Jones 2a has a shock for every fast and slow wave."""
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        expected_wave_types = {
            "left_fast_wave": exact_solution.WaveTypes.Shock,
            "left_rotation_discontinuity": exact_solution.WaveTypes.RotationalDiscontinuity,
            "left_slow_wave": exact_solution.WaveTypes.Shock,
            "contact": exact_solution.WaveTypes.Contact,
            "right_slow_wave": exact_solution.WaveTypes.Shock,
            "right_rotation_discontinuity": exact_solution.WaveTypes.RotationalDiscontinuity,
            "right_fast_wave": exact_solution.WaveTypes.Shock,
        }
        for wave_name, wave in riemann_solution.list_named_waves():
            with self.subTest(wave_name=wave_name):
                self.assertEqual(wave.wave_propagation.wave_type, expected_wave_types[wave_name])

    def test_rotational_discontinuities_preserve_density(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        self.assertAlmostEqual(
            riemann_solution.left_fast_wave.primitive_state.density,
            riemann_solution.left_rotation_discontinuity.primitive_state.density,
            places=8,
        )
        self.assertAlmostEqual(
            riemann_solution.right_slow_wave.primitive_state.density,
            riemann_solution.right_rotation_discontinuity.primitive_state.density,
            places=8,
        )

    def test_contact_matches_pressure_and_velocity_not_density(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        self.assertAlmostEqual(
            riemann_solution.left_slow_wave.primitive_state.pressure,
            riemann_solution.contact.primitive_state.pressure,
            places=6,
        )
        self.assertAlmostEqual(
            riemann_solution.left_slow_wave.primitive_state.velocity_normal,
            riemann_solution.contact.primitive_state.velocity_normal,
            places=6,
        )
        self.assertNotAlmostEqual(
            riemann_solution.left_slow_wave.primitive_state.density,
            riemann_solution.contact.primitive_state.density,
            places=2,
        )

    def test_wave_speeds_match_ryu_jones_1995(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        magnetic_field_normal = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
        expected_left_fast_wave = _compute_mass_conserving_speed(
            left_region=_TABLE_2A_REGIONS.left,
            right_region=_TABLE_2A_REGIONS.left_fast_wave,
        )
        expected_left_rotation_discontinuity = (
            _TABLE_2A_REGIONS.left_fast_wave.velocity_normal -
            magnetic_field_normal / math.sqrt(_TABLE_2A_REGIONS.left_fast_wave.density)
        )
        expected_left_slow_wave = _compute_mass_conserving_speed(
            left_region=_TABLE_2A_REGIONS.left_rotation_discontinuity,
            right_region=_TABLE_2A_REGIONS.left_slow_wave,
        )
        expected_contact = _TABLE_2A_REGIONS.left_slow_wave.velocity_normal
        expected_right_slow_wave = _compute_mass_conserving_speed(
            left_region=_TABLE_2A_REGIONS.contact,
            right_region=_TABLE_2A_REGIONS.right_slow_wave,
        )
        expected_right_rotation_discontinuity = (
            _TABLE_2A_REGIONS.right_rotation_discontinuity.velocity_normal +
            magnetic_field_normal / math.sqrt(_TABLE_2A_REGIONS.right_rotation_discontinuity.density)
        )
        expected_right_fast_wave = _compute_mass_conserving_speed(
            left_region=_TABLE_2A_REGIONS.right_rotation_discontinuity,
            right_region=_TABLE_2A_REGIONS.right_fast_wave,
        )
        self.assertAlmostEqual(
            riemann_solution.left_fast_wave.wave_propagation.head_speed,
            expected_left_fast_wave,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.left_rotation_discontinuity.wave_propagation.head_speed,
            expected_left_rotation_discontinuity,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.left_slow_wave.wave_propagation.head_speed,
            expected_left_slow_wave,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.contact.wave_propagation.head_speed,
            expected_contact,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.right_slow_wave.wave_propagation.head_speed,
            expected_right_slow_wave,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.right_rotation_discontinuity.wave_propagation.head_speed,
            expected_right_rotation_discontinuity,
            places=3,
        )
        self.assertAlmostEqual(
            riemann_solution.right_fast_wave.wave_propagation.head_speed,
            expected_right_fast_wave,
            places=3,
        )


class TestSampleSnapshot_ReturnsCorrectRegion(unittest.TestCase):

    def test_sample_snapshot_returns_expected_region_at_sample_points(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        time = 0.2
        discontinuity_position = 0.5
        sample_positions = numpy.array([0.0, 0.4, 0.58, 0.62, 0.69, 1.0])
        expected_regions = [
            riemann_solution.riemann_problem.left_primitive_state,
            riemann_solution.left_fast_wave.primitive_state,
            riemann_solution.left_slow_wave.primitive_state,
            riemann_solution.contact.primitive_state,
            riemann_solution.right_slow_wave.primitive_state,
            riemann_solution.right_fast_wave.primitive_state,
        ]
        snapshot = exact_solution.sample_snapshot(
            riemann_solution=riemann_solution,
            positions=sample_positions,
            time=time,
            discontinuity_position=discontinuity_position,
        )
        for expected_region, got_primitive_state in zip(expected_regions, snapshot):
            self.assertAlmostEqual(
                got_primitive_state.density,
                expected_region.density,
                places=8,
            )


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
            exact_solution.RiemannProblem(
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


class TestSampleSnapshot_RejectsInvalidInputs(unittest.TestCase):

    def test_non_positive_time_raises(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        with self.assertRaises(ValueError):
            exact_solution.sample_snapshot(
                riemann_solution=riemann_solution,
                positions=numpy.array([0.5]),
                time=0.0,
            )

    def test_non_finite_position_raises(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        with self.assertRaises(ValueError):
            exact_solution.sample_snapshot(
                riemann_solution=riemann_solution,
                positions=numpy.array([0.5, math.nan]),
                time=0.2,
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


class TestSampleSnapshot_RarefactionFans(unittest.TestCase):

    def test_left_fast_fan_is_sampled_inside(
        self,
    ) -> None:
        """
        Every position inside the left fast fan returns a state moving at its own characteristic speed, and
        the pressure falls across the fan from the left state toward the fan's downstream state.
        """
        riemann_solution = exact_solution.solve_riemann_problem(
            riemann_problem=_TWO_LEFT_RAREFACTIONS_PROBLEM,
        )
        wave_propagation = riemann_solution.left_fast_wave.wave_propagation
        self.assertEqual(wave_propagation.wave_type, exact_solution.WaveTypes.Rarefaction)
        time = 0.2
        positions = time * numpy.linspace(
            wave_propagation.head_speed,
            wave_propagation.tail_speed,
            9,
        )[:-1]
        snapshot = exact_solution.sample_snapshot(
            riemann_solution=riemann_solution,
            positions=positions,
            time=time,
        )
        for position, primitive_state in zip(positions, snapshot):
            magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
                primitive_state=primitive_state,
                magnetic_field_normal=_TWO_LEFT_RAREFACTIONS_PROBLEM.magnetic_field_normal,
                gamma=_TWO_LEFT_RAREFACTIONS_PROBLEM.gamma,
            )
            self.assertAlmostEqual(
                primitive_state.velocity_normal - magnetosonic_speeds.c_fast,
                float(position) / time,
                places=9,
            )
        pressures = [primitive_state.pressure for primitive_state in snapshot]
        self.assertEqual(pressures, sorted(pressures, reverse=True))
        self.assertGreater(pressures[-1], riemann_solution.left_fast_wave.primitive_state.pressure)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
