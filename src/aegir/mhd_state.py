## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias

## third-party
import numpy

from numpy.typing import NDArray

##
## === CONSTANTS
##

## a relative margin well above round-off and far below the gaps between wave speeds
SPEED_COMPARISON_TOLERANCE: float = 1e-8
## the root-find and the rarefaction integration share this tolerance (so neither asks more of the other)
SOLUTION_RELATIVE_TOLERANCE: float = 1e-10

##
## === TYPE ALIASES
##

ConservedVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


class WaveFamilies(str, Enum):
    Fast = "fast"
    Slow = "slow"


class WaveDirections(str, Enum):
    """The way a wave moves relative to the flow: `Left` along `v_0 - c`, `Right` along `v_0 + c`."""

    Left = "left"
    Right = "right"

    @property
    def sign(
        self,
    ) -> float:
        """Return the sign of `c` in `v_0 +/- c`: `-1.0` for `Left`, `+1.0` for `Right`."""
        if self == WaveDirections.Left:
            return -1.0
        else:
            return 1.0


@dataclass(frozen=True)
class PrimitiveState:
    """A pointwise ideal-MHD primitive state; the shared `magnetic_field_normal` is not stored."""

    density: float
    velocity_normal: float
    velocity_transverse_1: float
    velocity_transverse_2: float
    magnetic_field_transverse_1: float
    magnetic_field_transverse_2: float
    pressure: float

    @property
    def magnetic_field_transverse_magnitude(
        self,
    ) -> float:
        return float(
            numpy.hypot(
                self.magnetic_field_transverse_1,
                self.magnetic_field_transverse_2,
            ),
        )


@dataclass(frozen=True)
class MagnetosonicSpeeds:
    """The fast and slow magnetosonic speeds of one primitive state."""

    c_fast: float
    c_slow: float

    def get_speed(
        self,
        *,
        wave_family: WaveFamilies,
    ) -> float:
        """Return the speed of `wave_family`."""
        if wave_family == WaveFamilies.Fast:
            return self.c_fast
        else:
            return self.c_slow


##
## === WAVE SPEEDS
##


def compute_sound_speed(
    *,
    primitive_state: PrimitiveState,
    gamma: float,
) -> float:
    """Return the adiabatic sound speed of `primitive_state`."""
    return float(numpy.sqrt(gamma * primitive_state.pressure / primitive_state.density))


def compute_alfven_speed(
    *,
    primitive_state: PrimitiveState,
    magnetic_field_normal: float,
) -> float:
    """Return the Alfven speed of `primitive_state` along `magnetic_field_normal`."""
    return float(numpy.abs(magnetic_field_normal) / numpy.sqrt(primitive_state.density))


def compute_magnetosonic_speeds(
    *,
    primitive_state: PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> MagnetosonicSpeeds:
    """
    Return the fast and slow magnetosonic speeds of `primitive_state` along `magnetic_field_normal`;
    a negative round-off under either square root clamps to zero.
    """
    c_sound_squared = gamma * primitive_state.pressure / primitive_state.density
    c_alfven_squared = (
        magnetic_field_normal**2 + primitive_state.magnetic_field_transverse_1**2 +
        primitive_state.magnetic_field_transverse_2**2
    ) / primitive_state.density
    c_alfven_normal_squared = magnetic_field_normal**2 / primitive_state.density
    discriminant = (c_sound_squared + c_alfven_squared)**2 - 4.0 * c_sound_squared * c_alfven_normal_squared
    discriminant_sqrt = numpy.sqrt(
        max(
            discriminant,
            0.0,
        ),
    )
    c_fast = numpy.sqrt(0.5 * (c_sound_squared + c_alfven_squared + discriminant_sqrt))
    c_slow = numpy.sqrt(
        max(
            0.5 * (c_sound_squared + c_alfven_squared - discriminant_sqrt),
            0.0,
        ),
    )
    return MagnetosonicSpeeds(
        c_fast=float(c_fast),
        c_slow=float(c_slow),
    )


##
## === CONSERVED, PRIMITIVE, AND FLUX CONVERSIONS
##


def compute_total_energy(
    *,
    primitive_state: PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> float:
    """Return the total energy density of `primitive_state` (internal + kinetic + magnetic)."""
    kinetic_energy = 0.5 * primitive_state.density * (
        primitive_state.velocity_normal**2 + primitive_state.velocity_transverse_1**2 +
        primitive_state.velocity_transverse_2**2
    )
    magnetic_energy = 0.5 * (
        magnetic_field_normal**2 + primitive_state.magnetic_field_transverse_1**2 +
        primitive_state.magnetic_field_transverse_2**2
    )
    internal_energy = primitive_state.pressure / (gamma - 1.0)
    return internal_energy + kinetic_energy + magnetic_energy


def compute_conserved_vector(
    *,
    primitive_state: PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> ConservedVector:
    """Return `primitive_state` resolved to its conserved-variable representation."""
    momentum_0 = primitive_state.density * primitive_state.velocity_normal
    momentum_1 = primitive_state.density * primitive_state.velocity_transverse_1
    momentum_2 = primitive_state.density * primitive_state.velocity_transverse_2
    total_energy = compute_total_energy(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    return numpy.array(
        [
            primitive_state.density,
            momentum_0,
            momentum_1,
            momentum_2,
            primitive_state.magnetic_field_transverse_1,
            primitive_state.magnetic_field_transverse_2,
            total_energy,
        ],
    )


def compute_primitive_state(
    *,
    conserved_vector: ConservedVector,
    magnetic_field_normal: float,
    gamma: float,
) -> PrimitiveState:
    """Return `conserved_vector` resolved to its primitive-variable representation."""
    density = conserved_vector[0]
    momentum_0 = conserved_vector[1]
    momentum_1 = conserved_vector[2]
    momentum_2 = conserved_vector[3]
    magnetic_field_transverse_1 = conserved_vector[4]
    magnetic_field_transverse_2 = conserved_vector[5]
    total_energy = conserved_vector[6]
    velocity_normal = momentum_0 / density
    velocity_transverse_1 = momentum_1 / density
    velocity_transverse_2 = momentum_2 / density
    kinetic_energy = 0.5 * density * (
        velocity_normal**2 + velocity_transverse_1**2 + velocity_transverse_2**2
    )
    magnetic_energy = 0.5 * (
        magnetic_field_normal**2 + magnetic_field_transverse_1**2 + magnetic_field_transverse_2**2
    )
    pressure = (total_energy - kinetic_energy - magnetic_energy) * (gamma - 1.0)
    return PrimitiveState(
        density=density,
        velocity_normal=velocity_normal,
        velocity_transverse_1=velocity_transverse_1,
        velocity_transverse_2=velocity_transverse_2,
        magnetic_field_transverse_1=magnetic_field_transverse_1,
        magnetic_field_transverse_2=magnetic_field_transverse_2,
        pressure=pressure,
    )


def compute_flux(
    *,
    primitive_state: PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> ConservedVector:
    """Return the ideal-MHD flux vector of `primitive_state`."""
    total_pressure = primitive_state.pressure + 0.5 * (
        magnetic_field_normal**2 + primitive_state.magnetic_field_transverse_1**2 +
        primitive_state.magnetic_field_transverse_2**2
    )
    total_energy = compute_total_energy(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    mass_flux = primitive_state.density * primitive_state.velocity_normal
    momentum_0_flux = (
        primitive_state.density * primitive_state.velocity_normal**2 + total_pressure -
        magnetic_field_normal**2
    )
    momentum_1_flux = (
        primitive_state.density * primitive_state.velocity_normal * primitive_state.velocity_transverse_1 -
        magnetic_field_normal * primitive_state.magnetic_field_transverse_1
    )
    momentum_2_flux = (
        primitive_state.density * primitive_state.velocity_normal * primitive_state.velocity_transverse_2 -
        magnetic_field_normal * primitive_state.magnetic_field_transverse_2
    )
    magnetic_field_transverse_1_flux = (
        primitive_state.velocity_normal * primitive_state.magnetic_field_transverse_1 -
        primitive_state.velocity_transverse_1 * magnetic_field_normal
    )
    magnetic_field_transverse_2_flux = (
        primitive_state.velocity_normal * primitive_state.magnetic_field_transverse_2 -
        primitive_state.velocity_transverse_2 * magnetic_field_normal
    )
    total_energy_flux = primitive_state.velocity_normal * (
        total_energy + total_pressure
    ) - magnetic_field_normal * (
        primitive_state.velocity_normal * magnetic_field_normal +
        primitive_state.velocity_transverse_1 * primitive_state.magnetic_field_transverse_1 +
        primitive_state.velocity_transverse_2 * primitive_state.magnetic_field_transverse_2
    )
    return numpy.array(
        [
            mass_flux,
            momentum_0_flux,
            momentum_1_flux,
            momentum_2_flux,
            magnetic_field_transverse_1_flux,
            magnetic_field_transverse_2_flux,
            total_energy_flux,
        ],
    )


## } MODULE
