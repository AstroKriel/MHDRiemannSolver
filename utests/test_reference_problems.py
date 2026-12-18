## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## local
from aegir import reference_problems

##
## === CONSTANTS
##

## Ryu & Jones (1995), ApJ 442, 228, Table 2A: first and last rows, in `PrimitiveState` field order
_TABLE_2A_LEFT_ROW = (1.08, 1.2, 0.01, 0.5, 1.0155, 0.56419, 0.95)
_TABLE_2A_RIGHT_ROW = (1.0, 0.0, 0.0, 0.0, 1.1284, 0.56419, 1.0)
_TABLE_2A_MAGNETIC_FIELD_NORMAL = 0.56419

## Brio & Wu (1988), J. Comput. Phys. 75, 400: left and right states, in `PrimitiveState` field order
_BRIO_WU_LEFT_ROW = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0)
_BRIO_WU_RIGHT_ROW = (0.125, 0.0, 0.0, 0.0, -1.0, 0.0, 0.1)

##
## === TEST SUITE
##


class TestBuildRyuJones2aProblem_MatchesTable2A(unittest.TestCase):

    def test_left_and_right_states_match_table_2a(
        self,
    ) -> None:
        riemann_problem = reference_problems.build_ryu_jones_2a_problem()
        for expected_row, primitive_state in [
            (_TABLE_2A_LEFT_ROW, riemann_problem.left_primitive_state),
            (_TABLE_2A_RIGHT_ROW, riemann_problem.right_primitive_state),
        ]:
            for expected_value, got_value in zip(expected_row, dataclasses.astuple(primitive_state)):
                self.assertAlmostEqual(
                    got_value,
                    expected_value,
                    places=4,
                )

    def test_magnetic_field_normal_and_gamma_match_paper(
        self,
    ) -> None:
        riemann_problem = reference_problems.build_ryu_jones_2a_problem()
        self.assertAlmostEqual(
            riemann_problem.magnetic_field_normal,
            _TABLE_2A_MAGNETIC_FIELD_NORMAL,
            places=4,
        )
        self.assertEqual(riemann_problem.gamma, 5.0 / 3.0)


class TestBuildBrioWuProblem_MatchesPaper(unittest.TestCase):

    def test_states_match_brio_wu_1988(
        self,
    ) -> None:
        riemann_problem = reference_problems.build_brio_wu_problem()
        for expected_row, primitive_state in [
            (_BRIO_WU_LEFT_ROW, riemann_problem.left_primitive_state),
            (_BRIO_WU_RIGHT_ROW, riemann_problem.right_primitive_state),
        ]:
            self.assertEqual(dataclasses.astuple(primitive_state), expected_row)
        self.assertEqual(riemann_problem.magnetic_field_normal, 0.75)
        self.assertEqual(riemann_problem.gamma, 2.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
