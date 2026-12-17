## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy

## local
from aegir import validate_inputs

##
## === TEST SUITE
##


class TestEnsureFinite_ScalarValues(unittest.TestCase):

    def test_finite_value_passes(
        self,
    ) -> None:
        validate_inputs.ensure_finite(
            param=1.0,
            param_name="value",
        )

    def test_non_finite_value_raises(
        self,
    ) -> None:
        for value in [math.nan, math.inf, -math.inf]:
            with self.assertRaises(ValueError):
                validate_inputs.ensure_finite(
                    param=value,
                    param_name="value",
                )


class TestEnsureGreaterThan_LowerBound(unittest.TestCase):

    def test_value_above_bound_passes(
        self,
    ) -> None:
        validate_inputs.ensure_greater_than(
            param=1.5,
            lower_bound=1.0,
            param_name="value",
        )

    def test_value_at_or_below_bound_raises(
        self,
    ) -> None:
        for value in [1.0, 0.5, math.nan]:
            with self.assertRaises(ValueError):
                validate_inputs.ensure_greater_than(
                    param=value,
                    lower_bound=1.0,
                    param_name="value",
                )


class TestEnsureAllFinite_ArrayEntries(unittest.TestCase):

    def test_finite_array_passes(
        self,
    ) -> None:
        validate_inputs.ensure_all_finite(
            values=numpy.array([0.0, 1.0]),
            param_name="values",
        )

    def test_array_with_non_finite_entry_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_inputs.ensure_all_finite(
                values=numpy.array([0.0, math.inf]),
                param_name="values",
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
