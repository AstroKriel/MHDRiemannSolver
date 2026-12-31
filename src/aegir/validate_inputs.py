## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

##
## === SCALAR CHECKS
##


def ensure_finite(
    *,
    param: float,
    param_name: str,
) -> None:
    if not numpy.isfinite(param):
        raise ValueError(f"`{param_name}` must be finite; got {param}.")


def ensure_greater_than(
    *,
    param: float,
    lower_bound: float,
    param_name: str,
) -> None:
    ensure_finite(
        param=param,
        param_name=param_name,
    )
    if not (param > lower_bound):
        raise ValueError(f"`{param_name}` must be greater than {lower_bound}; got {param}.")


##
## === ARRAY CHECKS
##


def ensure_all_finite(
    *,
    values: NDArray[Any],
    param_name: str,
) -> None:
    if not numpy.all(numpy.isfinite(values)):
        raise ValueError(f"`{param_name}` must be finite everywhere.")


## } MODULE
