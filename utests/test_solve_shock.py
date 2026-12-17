## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from aegir import (
    mhd_state,
    rankine_hugoniot,
    solve_shock,
)

##
## === CONSTANTS
##

_LEFT_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.08,
    velocity_normal=1.2,
    velocity_transverse_1=0.01,
    velocity_transverse_2=0.5,
    magnetic_field_transverse_1=1.0155412503859613,
    magnetic_field_transverse_2=0.5641895835477562,
    pressure=0.95,
)
_RIGHT_PRIMITIVE_STATE = mhd_state.PrimitiveState(
    density=1.0,
    velocity_normal=0.0,
    velocity_transverse_1=0.0,
    velocity_transverse_2=0.0,
    magnetic_field_transverse_1=1.1283791670955125,
    magnetic_field_transverse_2=0.5641895835477562,
    pressure=1.0,
)
_MAGNETIC_FIELD_NORMAL = 0.5641895835477562
_GAMMA = 5.0 / 3.0

##
## === TEST SUITE
##


class TestSolveShock_JumpConditions(unittest.TestCase):

    def test_fast_shock_from_ryu_jones_2a_left_primitive_state_satisfies_rankine_hugoniot(
        self,
    ) -> None:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=1.5,
            initial_relative_speed_guess=magnetosonic_speeds.c_fast,
        )
        jump_residual = rankine_hugoniot.compute_jump_residual(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            downstream_primitive_state=shock_solution.downstream_primitive_state,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            shock_speed=shock_solution.shock_speed,
        )
        for component in jump_residual:
            self.assertAlmostEqual(
                float(component),
                0.0,
                places=8,
            )

    def test_slow_shock_from_ryu_jones_2a_right_primitive_state_satisfies_rankine_hugoniot(
        self,
    ) -> None:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=1.3,
            initial_relative_speed_guess=-magnetosonic_speeds.c_slow,
        )
        jump_residual = rankine_hugoniot.compute_jump_residual(
            upstream_primitive_state=_RIGHT_PRIMITIVE_STATE,
            downstream_primitive_state=shock_solution.downstream_primitive_state,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            shock_speed=shock_solution.shock_speed,
        )
        for component in jump_residual:
            self.assertAlmostEqual(
                float(component),
                0.0,
                places=8,
            )

    def test_hydro_limit_satisfies_rankine_hugoniot(
        self,
    ) -> None:
        upstream_primitive_state = mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=0.0,
            magnetic_field_transverse_2=0.0,
            pressure=1.0,
        )
        magnetic_field_normal = 0.0
        gamma = 1.4
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=upstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            pressure_downstream=2.0,
            initial_relative_speed_guess=magnetosonic_speeds.c_fast,
        )
        jump_residual = rankine_hugoniot.compute_jump_residual(
            upstream_primitive_state=upstream_primitive_state,
            downstream_primitive_state=shock_solution.downstream_primitive_state,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            shock_speed=shock_solution.shock_speed,
        )
        for component in jump_residual:
            self.assertAlmostEqual(
                float(component),
                0.0,
                places=8,
            )
        self.assertGreater(
            shock_solution.downstream_primitive_state.density,
            upstream_primitive_state.density,
        )


class TestSolveShock_TransverseFieldDirection(unittest.TestCase):

    def test_shock_preserves_transverse_field_direction(
        self,
    ) -> None:
        """
        A shock, unlike a rotational discontinuity, scales the transverse field but preserves its direction.
        """
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        shock_solution = solve_shock.solve_shock(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            pressure_downstream=1.5,
            initial_relative_speed_guess=magnetosonic_speeds.c_fast,
        )
        self.assertAlmostEqual(
            shock_solution.downstream_primitive_state.magnetic_field_transverse_1 /
            shock_solution.downstream_primitive_state.magnetic_field_transverse_2,
            _LEFT_PRIMITIVE_STATE.magnetic_field_transverse_1 /
            _LEFT_PRIMITIVE_STATE.magnetic_field_transverse_2,
            places=10,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
