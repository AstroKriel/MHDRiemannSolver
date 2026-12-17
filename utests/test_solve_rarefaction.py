## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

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

##
## === TEST SUITE
##


class TestEigensystem_MatchesAnalyticWaveSpeeds(unittest.TestCase):

    def test_eigenvalues_match_fast_slow_alfven_entropy_speeds(
        self,
    ) -> None:
        """
        The eigenvalues of the numerical primitive Jacobian must reproduce the 7 MHD characteristic speeds;
        a `compute_flux` bug can shift `v_0 +/- c_fast` and `v_0 +/- c_slow` without breaking any jump
        condition.
        """
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        c_alfven = mhd_state.compute_alfven_speed(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
        )
        expected = sorted(
            [
                _LEFT_PRIMITIVE_STATE.velocity_normal - magnetosonic_speeds.c_fast,
                _LEFT_PRIMITIVE_STATE.velocity_normal - c_alfven,
                _LEFT_PRIMITIVE_STATE.velocity_normal - magnetosonic_speeds.c_slow,
                _LEFT_PRIMITIVE_STATE.velocity_normal,
                _LEFT_PRIMITIVE_STATE.velocity_normal + magnetosonic_speeds.c_slow,
                _LEFT_PRIMITIVE_STATE.velocity_normal + c_alfven,
                _LEFT_PRIMITIVE_STATE.velocity_normal + magnetosonic_speeds.c_fast,
            ],
        )
        primitive_eigensystem = solve_rarefaction._compute_primitive_eigensystem(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        for expected_value, got_value in zip(expected, sorted(primitive_eigensystem.eigenvalues)):
            self.assertAlmostEqual(
                got_value,
                expected_value,
                places=6,
            )


class TestEigensystem_IsentropicConsistency(unittest.TestCase):

    def test_fast_family_density_component_matches_isentropic_slope(
        self,
    ) -> None:
        """A fast eigenvector must follow the isentrope `d(rho)/dp = rho / (gamma * p)`."""
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        direction = solve_rarefaction._select_rarefaction_direction(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            target_eigenvalue=_LEFT_PRIMITIVE_STATE.velocity_normal - magnetosonic_speeds.c_fast,
        )
        self.assertAlmostEqual(
            direction[0],
            _LEFT_PRIMITIVE_STATE.density / (_GAMMA * _LEFT_PRIMITIVE_STATE.pressure),
            places=6,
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
            wave_speed_sign=-1.0,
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
            wave_speed_sign=1.0,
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
            wave_speed_sign=-1.0,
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


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
