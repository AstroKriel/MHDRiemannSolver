## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## local
from aegir import rankine_hugoniot, reference_problems

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_LEFT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.left_primitive_state
_MAGNETIC_FIELD_NORMAL = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
_GAMMA = _RYU_JONES_2A_PROBLEM.gamma
_CONTACT_DENSITY_RATIO = 2.0

##
## === TEST SUITE
##


class TestJumpResidual_KnownDiscontinuities(unittest.TestCase):

    def test_identical_states_give_zero_residual_at_any_speed(
        self,
    ) -> None:
        for shock_speed in [-1.0, 0.0, 2.5]:
            jump_residual = rankine_hugoniot.compute_jump_residual(
                upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
                downstream_primitive_state=_LEFT_PRIMITIVE_STATE,
                magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
                gamma=_GAMMA,
                shock_speed=shock_speed,
            )
            self.assertTrue(
                numpy.allclose(
                    jump_residual,
                    0.0,
                ),
            )

    def test_contact_moving_with_the_flow_gives_zero_residual(
        self,
    ) -> None:
        contact_primitive_state = dataclasses.replace(
            _LEFT_PRIMITIVE_STATE,
            density=_CONTACT_DENSITY_RATIO * _LEFT_PRIMITIVE_STATE.density,
        )
        jump_residual = rankine_hugoniot.compute_jump_residual(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            downstream_primitive_state=contact_primitive_state,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            shock_speed=_LEFT_PRIMITIVE_STATE.velocity_normal,
        )
        self.assertTrue(
            numpy.allclose(
                jump_residual,
                0.0,
            ),
        )

    def test_contact_moving_faster_than_the_flow_gives_nonzero_residual(
        self,
    ) -> None:
        contact_primitive_state = dataclasses.replace(
            _LEFT_PRIMITIVE_STATE,
            density=_CONTACT_DENSITY_RATIO * _LEFT_PRIMITIVE_STATE.density,
        )
        jump_residual = rankine_hugoniot.compute_jump_residual(
            upstream_primitive_state=_LEFT_PRIMITIVE_STATE,
            downstream_primitive_state=contact_primitive_state,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
            shock_speed=_LEFT_PRIMITIVE_STATE.velocity_normal + 1.0,
        )
        self.assertFalse(
            numpy.allclose(
                jump_residual,
                0.0,
            ),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
