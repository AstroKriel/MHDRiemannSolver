## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import unittest

from dataclasses import dataclass
from unittest import mock

## third-party
import numpy

from scipy import optimize as scipy_optimize

## local
from aegir import (
    _solve_fan,
    exact_solution,
    mhd_state,
    rankine_hugoniot,
    reference_problems,
    riemann_types,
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
_BRIO_WU_PROBLEM = reference_problems.build_brio_wu_problem()
_TWO_LEFT_RAREFACTIONS_PROBLEM = riemann_types.RiemannProblem(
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
_EXPANDING_FLOW_PROBLEM = riemann_types.RiemannProblem(
    left_primitive_state=mhd_state.PrimitiveState(
        density=1.0,
        velocity_normal=-0.5,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=1.0,
        magnetic_field_transverse_2=0.5,
        pressure=1.0,
    ),
    right_primitive_state=mhd_state.PrimitiveState(
        density=1.0,
        velocity_normal=0.5,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=0.8,
        magnetic_field_transverse_2=-0.3,
        pressure=1.0,
    ),
    magnetic_field_normal=0.7,
    gamma=5.0 / 3.0,
)
_RIEMANN_PROBLEMS_BY_NAME = {
    "ryu_jones_2a": _RYU_JONES_2A_PROBLEM,
    "brio_wu": _BRIO_WU_PROBLEM,
    "expanding_flow": _EXPANDING_FLOW_PROBLEM,
}
_SAMPLE_TIME = 1.0
_NUM_FAN_QUADRATURE_NODES = 64

##
## === HELPERS
##


def _compute_conserved_vector(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    primitive_state: mhd_state.PrimitiveState,
) -> mhd_state.ConservedVector:
    return mhd_state.compute_conserved_vector(
        primitive_state=primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )


def _compute_fan_integral(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_solution: riemann_types.RiemannSolution,
    wave: riemann_types.Wave,
) -> mhd_state.ConservedVector:
    """Return the conserved variables integrated across the rarefaction fan `wave` by Gauss-Legendre."""
    head_position = wave.wave_propagation.head_speed * _SAMPLE_TIME
    tail_position = wave.wave_propagation.tail_speed * _SAMPLE_TIME
    half_width = 0.5 * (tail_position - head_position)
    legendre_nodes, legendre_weights = numpy.polynomial.legendre.leggauss(_NUM_FAN_QUADRATURE_NODES)
    fan_primitive_states = exact_solution.sample_snapshot(
        riemann_solution=riemann_solution,
        positions=0.5 * (head_position + tail_position) + half_width * legendre_nodes,
        time=_SAMPLE_TIME,
    )
    fan_conserved_vectors = numpy.array(
        [
            _compute_conserved_vector(
                riemann_problem=riemann_problem,
                primitive_state=primitive_state,
            ) for primitive_state in fan_primitive_states
        ],
    )
    fan_integral = half_width * legendre_weights @ fan_conserved_vectors
    return fan_integral


def _compute_conservation_residual(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_solution: riemann_types.RiemannSolution,
) -> float:
    """
    Return how far the conserved variables integrated over a domain enclosing every wave miss the initial
    totals plus the boundary fluxes over `_SAMPLE_TIME`, relative to the largest conserved total. This covers
    rarefaction fans, which have no jump conditions to check.
    """
    named_waves = riemann_solution.list_named_waves()
    max_wave_speed = max(
        max(
            abs(wave.wave_propagation.head_speed),
            abs(wave.wave_propagation.tail_speed),
        ) for _, wave in named_waves
    )
    domain_edge = (max_wave_speed + 1.0) * _SAMPLE_TIME
    left_conserved_vector = _compute_conserved_vector(
        riemann_problem=riemann_problem,
        primitive_state=riemann_problem.left_primitive_state,
    )
    right_conserved_vector = _compute_conserved_vector(
        riemann_problem=riemann_problem,
        primitive_state=riemann_problem.right_primitive_state,
    )
    left_flux = mhd_state.compute_flux(
        primitive_state=riemann_problem.left_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    right_flux = mhd_state.compute_flux(
        primitive_state=riemann_problem.right_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    expected_integral = (
        domain_edge * (left_conserved_vector + right_conserved_vector) + _SAMPLE_TIME *
        (left_flux - right_flux)
    )
    sampled_integral = numpy.zeros_like(expected_integral)
    region_start = -domain_edge
    region_conserved_vector = left_conserved_vector
    for _, wave in named_waves:
        head_position = wave.wave_propagation.head_speed * _SAMPLE_TIME
        sampled_integral += region_conserved_vector * (head_position - region_start)
        if wave.wave_propagation.wave_type == riemann_types.WaveTypes.Rarefaction:
            sampled_integral += _compute_fan_integral(
                riemann_problem=riemann_problem,
                riemann_solution=riemann_solution,
                wave=wave,
            )
        region_start = wave.wave_propagation.tail_speed * _SAMPLE_TIME
        region_conserved_vector = _compute_conserved_vector(
            riemann_problem=riemann_problem,
            primitive_state=wave.primitive_state,
        )
    sampled_integral += region_conserved_vector * (domain_edge - region_start)
    conservation_residual = float(
        numpy.max(numpy.abs(sampled_integral - expected_integral)) / numpy.max(numpy.abs(expected_integral)),
    )
    return conservation_residual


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
            "left_fast_wave": riemann_types.WaveTypes.Shock,
            "left_rotation_discontinuity": riemann_types.WaveTypes.RotationalDiscontinuity,
            "left_slow_wave": riemann_types.WaveTypes.Shock,
            "contact": riemann_types.WaveTypes.Contact,
            "right_slow_wave": riemann_types.WaveTypes.Shock,
            "right_rotation_discontinuity": riemann_types.WaveTypes.RotationalDiscontinuity,
            "right_fast_wave": riemann_types.WaveTypes.Shock,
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


class TestSolveRiemannProblem_BrioWu(unittest.TestCase):

    def test_waves_form_the_regular_solution(
        self,
    ) -> None:
        """
        The regular solution has fast rarefactions, rotational discontinuities and slow shocks; schemes find a
        compound wave on the left instead.
        """
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_BRIO_WU_PROBLEM)
        expected_wave_types = {
            "left_fast_wave": riemann_types.WaveTypes.Rarefaction,
            "left_rotation_discontinuity": riemann_types.WaveTypes.RotationalDiscontinuity,
            "left_slow_wave": riemann_types.WaveTypes.Shock,
            "contact": riemann_types.WaveTypes.Contact,
            "right_slow_wave": riemann_types.WaveTypes.Shock,
            "right_rotation_discontinuity": riemann_types.WaveTypes.RotationalDiscontinuity,
            "right_fast_wave": riemann_types.WaveTypes.Rarefaction,
        }
        for wave_name, wave in riemann_solution.list_named_waves():
            with self.subTest(wave_name=wave_name):
                self.assertEqual(wave.wave_propagation.wave_type, expected_wave_types[wave_name])

    def test_left_rotational_discontinuity_reverses_the_field(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_BRIO_WU_PROBLEM)
        upstream_primitive_state = riemann_solution.left_fast_wave.primitive_state
        downstream_primitive_state = riemann_solution.left_rotation_discontinuity.primitive_state
        self.assertAlmostEqual(
            downstream_primitive_state.magnetic_field_transverse_1,
            -upstream_primitive_state.magnetic_field_transverse_1,
            places=9,
        )

    def test_fan_stays_coplanar(
        self,
    ) -> None:
        riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_BRIO_WU_PROBLEM)
        for wave_name, wave in riemann_solution.list_named_waves():
            with self.subTest(wave_name=wave_name):
                self.assertAlmostEqual(
                    wave.primitive_state.magnetic_field_transverse_2,
                    0.0,
                    places=9,
                )


class TestSolveRiemannProblem_MeetsAccuracyTarget(unittest.TestCase):

    def test_discontinuities_meet_their_jump_conditions(
        self,
    ) -> None:
        for problem_name, riemann_problem in _RIEMANN_PROBLEMS_BY_NAME.items():
            riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
            upstream_primitive_state = riemann_problem.left_primitive_state
            for wave_name, wave in riemann_solution.list_named_waves():
                wave_is_discontinuity = (
                    wave.wave_propagation.wave_type != riemann_types.WaveTypes.Rarefaction
                )
                if wave_is_discontinuity:
                    jump_residual = rankine_hugoniot.compute_jump_residual(
                        upstream_primitive_state=upstream_primitive_state,
                        downstream_primitive_state=wave.primitive_state,
                        magnetic_field_normal=riemann_problem.magnetic_field_normal,
                        gamma=riemann_problem.gamma,
                        shock_speed=wave.wave_propagation.head_speed,
                    )
                    with self.subTest(
                            problem_name=problem_name,
                            wave_name=wave_name,
                    ):
                        self.assertLess(
                            numpy.max(numpy.abs(jump_residual)),
                            mhd_state.SOLUTION_RELATIVE_TOLERANCE,
                        )
                upstream_primitive_state = wave.primitive_state

    def test_whole_fan_conserves_every_quantity(
        self,
    ) -> None:
        """Covers rarefaction fans, which have no jump conditions to check."""
        for problem_name, riemann_problem in _RIEMANN_PROBLEMS_BY_NAME.items():
            riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
            conservation_residual = _compute_conservation_residual(
                riemann_problem=riemann_problem,
                riemann_solution=riemann_solution,
            )
            with self.subTest(problem_name=problem_name):
                self.assertLess(
                    conservation_residual,
                    mhd_state.SOLUTION_RELATIVE_TOLERANCE,
                )


class TestSolveRiemannProblem_ViaIntermediateProblems(unittest.TestCase):

    def test_intermediate_problems_match_direct_solve_on_ryu_jones_2a(
        self,
    ) -> None:
        direct_riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=_RYU_JONES_2A_PROBLEM)
        intermediate_riemann_params = exact_solution._solve_via_intermediate_problems(
            riemann_problem=_RYU_JONES_2A_PROBLEM,
        )
        intermediate_riemann_solution = _solve_fan.build_riemann_solution_from_params(
            riemann_problem=_RYU_JONES_2A_PROBLEM,
            riemann_params=intermediate_riemann_params,
        )
        for (wave_name, direct_wave), (_, intermediate_wave) in zip(
                direct_riemann_solution.list_named_waves(),
                intermediate_riemann_solution.list_named_waves(),
        ):
            for field_name, direct_value in vars(direct_wave.primitive_state).items():
                with self.subTest(
                        wave_name=wave_name,
                        field_name=field_name,
                ):
                    self.assertAlmostEqual(
                        getattr(intermediate_wave.primitive_state, field_name),
                        direct_value,
                        places=9,
                    )


class TestSolveRiemannProblem_SaysWhyItFailed(unittest.TestCase):

    def test_each_level_adds_its_own_line(
        self,
    ) -> None:
        riemann_problem = riemann_types.RiemannProblem(
            left_primitive_state=mhd_state.PrimitiveState(
                density=0.3,
                velocity_normal=0.0,
                velocity_transverse_1=-1.0,
                velocity_transverse_2=0.0,
                magnetic_field_transverse_1=0.6,
                magnetic_field_transverse_2=0.0,
                pressure=3.7,
            ),
            right_primitive_state=mhd_state.PrimitiveState(
                density=0.1,
                velocity_normal=-3.0,
                velocity_transverse_1=1.0,
                velocity_transverse_2=0.0,
                magnetic_field_transverse_1=-1.4,
                magnetic_field_transverse_2=0.0,
                pressure=0.4,
            ),
            magnetic_field_normal=1.0,
            gamma=5.0 / 3.0,
        )
        with self.assertRaises(RuntimeError) as raised:
            exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
        message_lines = str(raised.exception).splitlines()
        self.assertEqual(len(message_lines), 3)
        self.assertRegex(
            message_lines[0],
            r"^riemann-problem solve via intermediate problems failed at problem \d+ of 10\.$",
        )
        self.assertRegex(message_lines[1], r"^caused by: riemann-problem root-find tried a pressure")
        self.assertRegex(
            message_lines[2],
            r"^caused by: `pressure_downstream` must lie within reach of a slow shock",
        )

    def test_unphysical_fan_names_the_waves(
        self,
    ) -> None:
        riemann_params = _solve_fan.solve_from_initial_guess(
            riemann_problem=_RYU_JONES_2A_PROBLEM,
            initial_guess=_solve_fan.build_initial_guess(riemann_problem=_RYU_JONES_2A_PROBLEM),
        )
        with self.assertRaisesRegex(
                RuntimeError,
                r"unphysical fan\.\ncaused by: `contact` must end before `right_slow_wave` begins",
        ):
            _solve_fan._ensure_physical_fan(
                riemann_problem=_RYU_JONES_2A_PROBLEM,
                riemann_params=dataclasses.replace(
                    riemann_params,
                    pressure_star=0.3 * riemann_params.pressure_star,
                ),
            )

    def test_scipy_message_stays_on_one_line(
        self,
    ) -> None:
        failed_root = scipy_optimize.OptimizeResult(
            success=False,
            message="No progress, as measured by the \n improvement of ten iterations.",
        )
        with mock.patch.object(_solve_fan, "scipy_root", return_value=failed_root):
            with self.assertRaisesRegex(
                    RuntimeError,
                    r"did not converge: No progress, as measured by the improvement of ten iterations\.$",
            ):
                _solve_fan.solve_from_initial_guess(
                    riemann_problem=_RYU_JONES_2A_PROBLEM,
                    initial_guess=_solve_fan.build_initial_guess(riemann_problem=_RYU_JONES_2A_PROBLEM),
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
        self.assertEqual(wave_propagation.wave_type, riemann_types.WaveTypes.Rarefaction)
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
