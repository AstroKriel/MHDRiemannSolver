## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from aegir import (
    mhd_state,
    reference_problems,
    solve_rarefaction,
    solve_shock,
)

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_LEFT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.left_primitive_state
_RIGHT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.right_primitive_state
_MAGNETIC_FIELD_NORMAL = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
_GAMMA = _RYU_JONES_2A_PROBLEM.gamma
_WEAK_WAVE_PRESSURE_JUMP = 1e-4
_STRONG_SLOW_RAREFACTION_UPSTREAM_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.0,
    velocity_normal=0.0,
    velocity_transverse_1=0.0,
    velocity_transverse_2=0.0,
    magnetic_field_transverse_1=0.5,
    magnetic_field_transverse_2=0.15,
    pressure=1.0,
)
_STRONG_SLOW_RAREFACTION_MAGNETIC_FIELD_NORMAL = 0.3
_STRONG_SLOW_RAREFACTION_PRESSURE_DOWNSTREAM = 0.5
_WEAK_TRANSVERSE_FIELD_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.0,
    velocity_normal=0.0,
    velocity_transverse_1=0.0,
    velocity_transverse_2=0.0,
    magnetic_field_transverse_1=1e-6,
    magnetic_field_transverse_2=0.0,
    pressure=0.3,
)
_FAST_FLOOR_UPSTREAM_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.0,
    velocity_normal=0.0,
    velocity_transverse_1=0.0,
    velocity_transverse_2=0.0,
    magnetic_field_transverse_1=1.5,
    magnetic_field_transverse_2=0.45,
    pressure=1.0,
)
_FAST_FLOOR_MAGNETIC_FIELD_NORMAL = 1.0
_FAN_UPSTREAM_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.0,
    velocity_normal=0.0,
    velocity_transverse_1=0.0,
    velocity_transverse_2=0.0,
    magnetic_field_transverse_1=1.0,
    magnetic_field_transverse_2=0.5,
    pressure=1.0,
)
_FAN_MAGNETIC_FIELD_NORMAL = 0.7
_FAN_PRESSURE_DOWNSTREAM = 0.75
_JACOBIAN_STEP = 1e-6

##
## === HELPERS
##


def _compute_primitive_flux_jacobian(
    *,
    primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> numpy.ndarray:
    """Return the primitive flux Jacobian of `primitive_state`, by central differences of `compute_flux`."""
    primitive_vector = numpy.array(
        [
            primitive_state.density,
            primitive_state.velocity_normal,
            primitive_state.velocity_transverse_1,
            primitive_state.velocity_transverse_2,
            primitive_state.magnetic_field_transverse_1,
            primitive_state.magnetic_field_transverse_2,
            primitive_state.pressure,
        ],
    )
    flux_jacobian = numpy.zeros((7, 7))
    conserved_jacobian = numpy.zeros((7, 7))
    for column in range(7):
        perturbation = numpy.zeros(7)
        perturbation[column] = _JACOBIAN_STEP * max(abs(primitive_vector[column]), 1.0)
        forward_primitive_state = mhd_state.PrimitiveState(*(primitive_vector + perturbation))
        backward_primitive_state = mhd_state.PrimitiveState(*(primitive_vector - perturbation))
        flux_jacobian[:, column] = (
            mhd_state.compute_flux(
                primitive_state=forward_primitive_state,
                magnetic_field_normal=magnetic_field_normal,
                gamma=gamma,
            ) - mhd_state.compute_flux(
                primitive_state=backward_primitive_state,
                magnetic_field_normal=magnetic_field_normal,
                gamma=gamma,
            )
        ) / (2.0 * perturbation[column])
        conserved_jacobian[:, column] = (
            mhd_state.compute_conserved_vector(
                primitive_state=forward_primitive_state,
                magnetic_field_normal=magnetic_field_normal,
                gamma=gamma,
            ) - mhd_state.compute_conserved_vector(
                primitive_state=backward_primitive_state,
                magnetic_field_normal=magnetic_field_normal,
                gamma=gamma,
            )
        ) / (2.0 * perturbation[column])
    return numpy.linalg.solve(conserved_jacobian, flux_jacobian)


##
## === TEST SUITE
##


class TestPrimitiveEigenvector_SolvesEigenproblem(unittest.TestCase):

    def _assert_solves_eigenproblem(
        self,
        *,
        primitive_state: mhd_state.PrimitiveState,
        magnetic_field_normal: float,
    ) -> None:
        flux_jacobian = _compute_primitive_flux_jacobian(
            primitive_state=primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=_GAMMA,
        )
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=_GAMMA,
        )
        for wave_family in mhd_state.WaveFamilies:
            for wave_direction in mhd_state.WaveDirections:
                with self.subTest(
                        wave_family=wave_family,
                        wave_direction=wave_direction,
                ):
                    eigenvector = solve_rarefaction.compute_primitive_eigenvector(
                        primitive_state=primitive_state,
                        magnetic_field_normal=magnetic_field_normal,
                        gamma=_GAMMA,
                        wave_family=wave_family,
                        wave_direction=wave_direction,
                        transverse_direction=solve_rarefaction.compute_transverse_direction(
                            primitive_state=primitive_state,
                        ),
                    )
                    eigenvalue = (
                        primitive_state.velocity_normal +
                        wave_direction.sign * magnetosonic_speeds.get_speed(wave_family=wave_family)
                    )
                    residual = flux_jacobian @ eigenvector - eigenvalue * eigenvector
                    self.assertLess(
                        float(numpy.linalg.norm(residual) / numpy.linalg.norm(eigenvector)),
                        1e-6,
                    )

    def test_ryu_jones_2a_left_primitive_state(
        self,
    ) -> None:
        """
        The analytic eigenvectors must solve the eigenproblem of the flux Jacobian built from
        `compute_flux`; a `compute_flux` bug shows up here even when every jump condition holds.
        """
        self._assert_solves_eigenproblem(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
        )

    def test_weak_transverse_field_past_alfven_crossing(
        self,
    ) -> None:
        """Where `c_fast` nears `c_alfven` the eigenvectors must stay finite and solve the eigenproblem."""
        self._assert_solves_eigenproblem(
            primitive_state=_WEAK_TRANSVERSE_FIELD_PRIMITIVE_STATE,
            magnetic_field_normal=_FAST_FLOOR_MAGNETIC_FIELD_NORMAL,
        )


class TestPrimitiveEigenvector_IsentropicConsistency(unittest.TestCase):

    def test_density_component_matches_isentropic_slope(
        self,
    ) -> None:
        """Fast and slow eigenvectors must follow the isentrope `d(rho)/dp = rho / (gamma * p)`."""
        for wave_family in mhd_state.WaveFamilies:
            with self.subTest(wave_family=wave_family):
                eigenvector = solve_rarefaction.compute_primitive_eigenvector(
                    primitive_state=_LEFT_PRIMITIVE_STATE,
                    magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
                    gamma=_GAMMA,
                    wave_family=wave_family,
                    wave_direction=mhd_state.WaveDirections.Left,
                    transverse_direction=solve_rarefaction.compute_transverse_direction(
                        primitive_state=_LEFT_PRIMITIVE_STATE,
                    ),
                )
                self.assertAlmostEqual(
                    eigenvector[0] / eigenvector[6],
                    _LEFT_PRIMITIVE_STATE.density / (_GAMMA * _LEFT_PRIMITIVE_STATE.pressure),
                    places=12,
                )


class TestSolveRarefaction_WeakWaveLimit(unittest.TestCase):

    def test_weak_fast_rarefaction_converges_to_weak_fast_shock(
        self,
    ) -> None:
        """A vanishingly weak rarefaction and shock of the same family must coincide."""
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        rarefaction_primitive_state = solve_rarefaction.solve_rarefaction(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_LEFT_PRIMITIVE_STATE.pressure - _WEAK_WAVE_PRESSURE_JUMP,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Left,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_LEFT_PRIMITIVE_STATE.pressure - _WEAK_WAVE_PRESSURE_JUMP,
            initial_relative_speed_guess=magnetosonic_speeds.c_fast,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.velocity_normal,
            shock_solution.downstream_primitive_state.velocity_normal,
            places=8,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.density,
            shock_solution.downstream_primitive_state.density,
            places=8,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.magnetic_field_transverse_1,
            shock_solution.downstream_primitive_state.magnetic_field_transverse_1,
            places=8,
        )

    def test_weak_slow_rarefaction_converges_to_weak_slow_shock(
        self,
    ) -> None:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        rarefaction_primitive_state = solve_rarefaction.solve_rarefaction(
            upstream_primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_RIGHT_PRIMITIVE_STATE.pressure + _WEAK_WAVE_PRESSURE_JUMP,
            wave_family=mhd_state.WaveFamilies.Slow,
            wave_direction=mhd_state.WaveDirections.Right,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_RIGHT_PRIMITIVE_STATE.pressure + _WEAK_WAVE_PRESSURE_JUMP,
            initial_relative_speed_guess=-magnetosonic_speeds.c_slow,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.velocity_normal,
            shock_solution.downstream_primitive_state.velocity_normal,
            places=8,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.density,
            shock_solution.downstream_primitive_state.density,
            places=8,
        )
        self.assertAlmostEqual(
            rarefaction_primitive_state.magnetic_field_transverse_1,
            shock_solution.downstream_primitive_state.magnetic_field_transverse_1,
            places=8,
        )


class TestSolveRarefaction_StrongWave(unittest.TestCase):

    def test_strong_slow_rarefaction_stays_in_slow_family(
        self,
    ) -> None:
        """
        A slow rarefaction keeps the transverse field direction and spreads its characteristics; following
        a neighbouring family instead rotates the field or stalls the integration.
        """
        upstream_primitive_state = _STRONG_SLOW_RAREFACTION_UPSTREAM_PRIMITIVE_STATE
        downstream_primitive_state = solve_rarefaction.solve_rarefaction(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=_STRONG_SLOW_RAREFACTION_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_STRONG_SLOW_RAREFACTION_PRESSURE_DOWNSTREAM,
            wave_family=mhd_state.WaveFamilies.Slow,
            wave_direction=mhd_state.WaveDirections.Left,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.magnetic_field_transverse_2 /
            downstream_primitive_state.magnetic_field_transverse_1,
            upstream_primitive_state.magnetic_field_transverse_2 /
            upstream_primitive_state.magnetic_field_transverse_1,
            places=8,
        )
        upstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=upstream_primitive_state,
            magnetic_field_normal=_STRONG_SLOW_RAREFACTION_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        downstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=downstream_primitive_state,
            magnetic_field_normal=_STRONG_SLOW_RAREFACTION_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        self.assertLess(
            upstream_primitive_state.velocity_normal - upstream_magnetosonic_speeds.c_slow,
            downstream_primitive_state.velocity_normal - downstream_magnetosonic_speeds.c_slow,
        )


class TestSolveRarefaction_FastPressureFloor(unittest.TestCase):

    def test_pressure_above_floor_keeps_field_direction(
        self,
    ) -> None:
        upstream_primitive_state = _FAST_FLOOR_UPSTREAM_PRIMITIVE_STATE
        downstream_primitive_state = solve_rarefaction.solve_rarefaction(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=_FAST_FLOOR_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=0.5,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Left,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.magnetic_field_transverse_2 /
            downstream_primitive_state.magnetic_field_transverse_1,
            upstream_primitive_state.magnetic_field_transverse_2 /
            upstream_primitive_state.magnetic_field_transverse_1,
            places=8,
        )

    def test_pressure_below_floor_raises(
        self,
    ) -> None:
        """
        Once `c_alfven` exceeds the sound speed, a fast rarefaction lowers the transverse field rather than
        the pressure, so the pressure cannot fall below where that field reaches zero.
        """
        with self.assertRaises(ValueError):
            solve_rarefaction.solve_rarefaction(
                upstream_primitive_state=_FAST_FLOOR_UPSTREAM_PRIMITIVE_STATE,
                magnetic_field_normal=_FAST_FLOOR_MAGNETIC_FIELD_NORMAL,
                gamma=_GAMMA,
                pressure_downstream=0.1,
                wave_family=mhd_state.WaveFamilies.Fast,
                wave_direction=mhd_state.WaveDirections.Left,
            )


class TestSampleRarefaction_SelfSimilarity(unittest.TestCase):

    def _compute_fast_characteristic_speed(
        self,
        *,
        primitive_state: mhd_state.PrimitiveState,
    ) -> float:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=primitive_state,
            magnetic_field_normal=_FAN_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        return primitive_state.velocity_normal - magnetosonic_speeds.c_fast

    def _sample_fast_fan(
        self,
        *,
        self_similar_speeds: numpy.ndarray,
    ) -> list[mhd_state.PrimitiveState]:
        return solve_rarefaction.sample_rarefaction(
            upstream_primitive_state=_FAN_UPSTREAM_PRIMITIVE_STATE,
            magnetic_field_normal=_FAN_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_FAN_PRESSURE_DOWNSTREAM,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Left,
            self_similar_speeds=self_similar_speeds,
        )

    def _solve_fast_fan_downstream(
        self,
    ) -> mhd_state.PrimitiveState:
        return solve_rarefaction.solve_rarefaction(
            upstream_primitive_state=_FAN_UPSTREAM_PRIMITIVE_STATE,
            magnetic_field_normal=_FAN_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=_FAN_PRESSURE_DOWNSTREAM,
            wave_family=mhd_state.WaveFamilies.Fast,
            wave_direction=mhd_state.WaveDirections.Left,
        )

    def test_fan_edges_return_upstream_and_downstream_states(
        self,
    ) -> None:
        downstream_primitive_state = self._solve_fast_fan_downstream()
        head_speed = self._compute_fast_characteristic_speed(primitive_state=_FAN_UPSTREAM_PRIMITIVE_STATE)
        tail_speed = self._compute_fast_characteristic_speed(primitive_state=downstream_primitive_state)
        head_primitive_state, tail_primitive_state = self._sample_fast_fan(
            self_similar_speeds=numpy.array([head_speed, tail_speed]),
        )
        for expected_primitive_state, sampled_primitive_state in (
            (_FAN_UPSTREAM_PRIMITIVE_STATE, head_primitive_state),
            (downstream_primitive_state, tail_primitive_state),
        ):
            self.assertAlmostEqual(
                sampled_primitive_state.pressure,
                expected_primitive_state.pressure,
                places=10,
            )
            self.assertAlmostEqual(
                sampled_primitive_state.velocity_normal,
                expected_primitive_state.velocity_normal,
                places=10,
            )

    def test_interior_state_moves_at_its_own_characteristic_speed(
        self,
    ) -> None:
        """Inside a fan, the state at `x / t` is the one whose characteristic speed is `x / t`."""
        downstream_primitive_state = self._solve_fast_fan_downstream()
        self_similar_speeds = numpy.linspace(
            self._compute_fast_characteristic_speed(primitive_state=_FAN_UPSTREAM_PRIMITIVE_STATE),
            self._compute_fast_characteristic_speed(primitive_state=downstream_primitive_state),
            7,
        )
        sampled_primitive_states = self._sample_fast_fan(self_similar_speeds=self_similar_speeds)
        for self_similar_speed, sampled_primitive_state in zip(self_similar_speeds, sampled_primitive_states):
            self.assertAlmostEqual(
                self._compute_fast_characteristic_speed(primitive_state=sampled_primitive_state),
                float(self_similar_speed),
                places=9,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
