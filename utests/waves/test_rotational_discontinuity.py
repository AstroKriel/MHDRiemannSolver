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
    reference_problems,
)
from aegir.waves import rotational_discontinuity

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_LEFT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.left_primitive_state
_MAGNETIC_FIELD_NORMAL = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
_GAMMA = _RYU_JONES_2A_PROBLEM.gamma

##
## === TEST SUITE
##


class TestRotationalDiscontinuity_JumpConditions(unittest.TestCase):

    def test_rotation_moving_at_alfven_speed_satisfies_rankine_hugoniot(
        self,
    ) -> None:
        """In each direction, for either sign of `b_0`, the jump must move at `v_0 -/+ c_alfven`."""
        for wave_direction in mhd_state.WaveDirections:
            for magnetic_field_normal in (_MAGNETIC_FIELD_NORMAL, -_MAGNETIC_FIELD_NORMAL):
                with self.subTest(
                        wave_direction=wave_direction,
                        magnetic_field_normal=magnetic_field_normal,
                ):
                    downstream_primitive_state = rotational_discontinuity.apply_rotation(
                        upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
                        magnetic_field_normal=magnetic_field_normal,
                        angle=0.7,
                        wave_direction=wave_direction,
                    )
                    c_alfven = mhd_state.compute_alfven_speed(
                        primitive_state=_LEFT_PRIMITIVE_STATE,
                        magnetic_field_normal=magnetic_field_normal,
                    )
                    jump_residual = rankine_hugoniot.compute_jump_residual(
                        upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
                        downstream_primitive_state=downstream_primitive_state,
                        magnetic_field_normal=magnetic_field_normal,
                        gamma=_GAMMA,
                        shock_speed=_LEFT_PRIMITIVE_STATE.velocity_normal + wave_direction.sign * c_alfven,
                    )
                    for component in jump_residual:
                        self.assertAlmostEqual(
                            float(component),
                            0.0,
                            places=10,
                        )

    def test_rotation_preserves_density_pressure_and_normal_velocity(
        self,
    ) -> None:
        downstream_primitive_state = rotational_discontinuity.apply_rotation(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            angle=1.1,
            wave_direction=mhd_state.WaveDirections.Right,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.density,
            _LEFT_PRIMITIVE_STATE.density,
            places=12,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.velocity_normal,
            _LEFT_PRIMITIVE_STATE.velocity_normal,
            places=12,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.pressure,
            _LEFT_PRIMITIVE_STATE.pressure,
            places=12,
        )
        self.assertAlmostEqual(
            downstream_primitive_state.magnetic_field_transverse_magnitude,
            _LEFT_PRIMITIVE_STATE.magnetic_field_transverse_magnitude,
            places=12,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
