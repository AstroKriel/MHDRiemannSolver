## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from aegir import mhd_state, reference_problems

##
## === CONSTANTS
##

_RYU_JONES_2A_PROBLEM = reference_problems.build_ryu_jones_2a_problem()
_LEFT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.left_primitive_state
_RIGHT_PRIMITIVE_STATE = _RYU_JONES_2A_PROBLEM.right_primitive_state
_MAGNETIC_FIELD_NORMAL = _RYU_JONES_2A_PROBLEM.magnetic_field_normal
_GAMMA = _RYU_JONES_2A_PROBLEM.gamma
_SPEED_ORDERING_SLACK = 1e-12

##
## === TEST SUITE
##


class TestWaveSpeeds_Ordering(unittest.TestCase):

    def test_slow_below_alfven_below_fast_for_generic_primitive_state(
        self,
    ) -> None:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        c_alfven = mhd_state.compute_alfven_speed(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
        )
        self.assertLessEqual(
            magnetosonic_speeds.c_slow,
            c_alfven + _SPEED_ORDERING_SLACK,
        )
        self.assertLessEqual(
            c_alfven,
            magnetosonic_speeds.c_fast + _SPEED_ORDERING_SLACK,
        )

    def test_slow_below_alfven_below_fast_for_ryu_jones_2a_right_primitive_state(
        self,
    ) -> None:
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        c_alfven = mhd_state.compute_alfven_speed(
            primitive_state=_RIGHT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
        )
        self.assertLessEqual(
            magnetosonic_speeds.c_slow,
            c_alfven + _SPEED_ORDERING_SLACK,
        )
        self.assertLessEqual(
            c_alfven,
            magnetosonic_speeds.c_fast + _SPEED_ORDERING_SLACK,
        )


class TestWaveSpeeds_HydroLimit(unittest.TestCase):

    def test_zero_field_recovers_sound_speed(
        self,
    ) -> None:
        primitive_state = mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=0.0,
            magnetic_field_transverse_2=0.0,
            pressure=1.0,
        )
        magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
            primitive_state=primitive_state,
            magnetic_field_normal=0.0,
            gamma=_GAMMA,
        )
        c_sound = mhd_state.compute_sound_speed(
            primitive_state=primitive_state,
            gamma=_GAMMA,
        )
        self.assertAlmostEqual(
            magnetosonic_speeds.c_fast,
            c_sound,
            places=12,
        )
        self.assertAlmostEqual(
            magnetosonic_speeds.c_slow,
            0.0,
            places=12,
        )


class TestConservedPrimitive_RoundTrip(unittest.TestCase):

    def test_compute_conserved_vector_and_back_recovers_primitive_state(
        self,
    ) -> None:
        conserved_vector = mhd_state.compute_conserved_vector(
            primitive_state=_LEFT_PRIMITIVE_STATE,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        recovered_primitive_state = mhd_state.compute_primitive_state(
            conserved_vector=conserved_vector,
            magnetic_field_normal=_MAGNETIC_FIELD_NORMAL,
            gamma=_GAMMA,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.density,
            _LEFT_PRIMITIVE_STATE.density,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.velocity_normal,
            _LEFT_PRIMITIVE_STATE.velocity_normal,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.velocity_transverse_1,
            _LEFT_PRIMITIVE_STATE.velocity_transverse_1,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.velocity_transverse_2,
            _LEFT_PRIMITIVE_STATE.velocity_transverse_2,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.magnetic_field_transverse_1,
            _LEFT_PRIMITIVE_STATE.magnetic_field_transverse_1,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.magnetic_field_transverse_2,
            _LEFT_PRIMITIVE_STATE.magnetic_field_transverse_2,
            places=12,
        )
        self.assertAlmostEqual(
            recovered_primitive_state.pressure,
            _LEFT_PRIMITIVE_STATE.pressure,
            places=12,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
