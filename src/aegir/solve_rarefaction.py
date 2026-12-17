## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    TypeAlias,
)

## third-party
import numpy
from numpy.typing import NDArray
from scipy.integrate import solve_ivp as scipy_solve_ivp

## local
from aegir import mhd_state

##
## === CONSTANTS
##

_JACOBIAN_STEP: float = 1e-6
_RAREFACTION_RELATIVE_TOLERANCE: float = 1e-10
_RAREFACTION_ABSOLUTE_TOLERANCE: float = 1e-12

##
## === TYPE ALIASES
##

PrimitiveVector: TypeAlias = NDArray[Any]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _PrimitiveEigensystem:
    """
    Eigenvalues and eigenvectors of the primitive-variable flux Jacobian, with
    `eigenvectors[:, k]` the perturbation direction for `eigenvalues[k]`.
    """

    eigenvalues: NDArray[Any]
    eigenvectors: NDArray[Any]


##
## === PRIMITIVE-VARIABLE EIGENSYSTEM
## built numerically, not hand-derived.
##


def _compute_primitive_vector(
    *,
    primitive_state: mhd_state.PrimitiveState,
) -> PrimitiveVector:
    """Return `primitive_state` flattened to a `PrimitiveVector`."""
    return numpy.array(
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


def _compute_primitive_state_from_vector(
    *,
    primitive_vector: PrimitiveVector,
) -> mhd_state.PrimitiveState:
    return mhd_state.PrimitiveState(
        density=primitive_vector[0],
        velocity_normal=primitive_vector[1],
        velocity_transverse_1=primitive_vector[2],
        velocity_transverse_2=primitive_vector[3],
        magnetic_field_transverse_1=primitive_vector[4],
        magnetic_field_transverse_2=primitive_vector[5],
        pressure=primitive_vector[6],
    )


def _compute_jacobian(
    *,
    vector_fn: Callable[[NDArray[Any]], NDArray[Any]],
    evaluation_vector: NDArray[Any],
    step: float = _JACOBIAN_STEP,
) -> NDArray[Any]:
    """Central-difference Jacobian of `vector_fn: R^n -> R^n` at `evaluation_vector`."""
    num_components = evaluation_vector.shape[0]
    jacobian = numpy.zeros((num_components, num_components))
    for column in range(num_components):
        perturbation = numpy.zeros(num_components)
        perturbation[column] = step * max(abs(evaluation_vector[column]), 1.0)
        forward = vector_fn(evaluation_vector + perturbation)
        backward = vector_fn(evaluation_vector - perturbation)
        jacobian[:, column] = (forward - backward) / (2.0 * perturbation[column])
    return jacobian


def _compute_primitive_eigensystem(
    *,
    primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
) -> _PrimitiveEigensystem:
    """Return the eigensystem of the primitive-variable flux Jacobian at `primitive_state`."""
    ## built numerically, not hand-derived, to avoid a fresh eigenvector-formula error
    primitive_vector = _compute_primitive_vector(primitive_state=primitive_state)

    def compute_flux_from_vector(
        vector: NDArray[Any],
    ) -> NDArray[Any]:
        return mhd_state.compute_flux(
            primitive_state=_compute_primitive_state_from_vector(primitive_vector=vector),
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )

    def compute_conserved_from_vector(
        vector: NDArray[Any],
    ) -> NDArray[Any]:
        return mhd_state.compute_conserved_vector(
            primitive_state=_compute_primitive_state_from_vector(primitive_vector=vector),
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
        )

    flux_jacobian = _compute_jacobian(
        vector_fn=compute_flux_from_vector,
        evaluation_vector=primitive_vector,
    )
    conserved_jacobian = _compute_jacobian(
        vector_fn=compute_conserved_from_vector,
        evaluation_vector=primitive_vector,
    )
    primitive_flux_jacobian = numpy.linalg.solve(
        conserved_jacobian,
        flux_jacobian,
    )
    eigenvalues, eigenvectors = numpy.linalg.eig(primitive_flux_jacobian)
    return _PrimitiveEigensystem(
        eigenvalues=numpy.real(eigenvalues),
        eigenvectors=numpy.real(eigenvectors),
    )


def _select_rarefaction_direction(
    *,
    primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    target_eigenvalue: float,
) -> NDArray[Any]:
    """
    Return the primitive-space derivative with respect to pressure for the
    characteristic family whose eigenvalue is closest to `target_eigenvalue`,
    normalized so its own pressure component is `1`.
    """
    primitive_eigensystem = _compute_primitive_eigensystem(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    closest_index = int(numpy.argmin(numpy.abs(primitive_eigensystem.eigenvalues - target_eigenvalue)))
    direction = primitive_eigensystem.eigenvectors[:, closest_index]
    pressure_component = direction[6]
    return direction[:6] / pressure_component


##
## === RAREFACTION SOLVE
##


def _compute_state_derivative(
    *,
    pressure: float,
    state_vector: NDArray[Any],
    entropy_constant: float,
    magnetic_field_normal: float,
    gamma: float,
    target_eigenvalue: float,
) -> NDArray[Any]:
    """
    Return the derivative of `state_vector` with respect to pressure along the characteristic whose
    eigenvalue is closest to `target_eigenvalue`; density follows from `entropy_constant`.
    """
    density = (pressure / entropy_constant)**(1.0 / gamma)
    primitive_state = mhd_state.PrimitiveState(
        density=density,
        velocity_normal=state_vector[0],
        velocity_transverse_1=state_vector[1],
        velocity_transverse_2=state_vector[2],
        magnetic_field_transverse_1=state_vector[3],
        magnetic_field_transverse_2=state_vector[4],
        pressure=pressure,
    )
    direction = _select_rarefaction_direction(
        primitive_state=primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
        target_eigenvalue=target_eigenvalue,
    )
    return direction[1:]


def solve_rarefaction(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    magnetic_field_normal: float,
    gamma: float,
    pressure_downstream: float,
    wave_family: mhd_state.WaveFamilies,
    wave_speed_sign: float,
) -> mhd_state.PrimitiveState:
    """
    Integrate the fast/slow simple-wave ODE from `upstream_primitive_state` to `pressure_downstream`;
    density follows the upstream entropy algebraically, since the wave is isentropic.

    Parameters
    ---
    - `wave_speed_sign`:
        `+1.0` for the `velocity_normal + c` branch, `-1.0` for `velocity_normal - c`.
    """
    upstream_magnetosonic_speeds = mhd_state.compute_magnetosonic_speeds(
        primitive_state=upstream_primitive_state,
        magnetic_field_normal=magnetic_field_normal,
        gamma=gamma,
    )
    c_upstream = upstream_magnetosonic_speeds.get_speed(wave_family=wave_family)
    target_eigenvalue = upstream_primitive_state.velocity_normal + wave_speed_sign * c_upstream
    entropy_constant = upstream_primitive_state.pressure / upstream_primitive_state.density**gamma

    def compute_state_derivative_from_vector(
        pressure: float,
        state_vector: NDArray[Any],
    ) -> NDArray[Any]:
        return _compute_state_derivative(
            pressure=pressure,
            state_vector=state_vector,
            entropy_constant=entropy_constant,
            magnetic_field_normal=magnetic_field_normal,
            gamma=gamma,
            target_eigenvalue=target_eigenvalue,
        )

    initial_vector = numpy.array(
        [
            upstream_primitive_state.velocity_normal,
            upstream_primitive_state.velocity_transverse_1,
            upstream_primitive_state.velocity_transverse_2,
            upstream_primitive_state.magnetic_field_transverse_1,
            upstream_primitive_state.magnetic_field_transverse_2,
        ],
    )
    rarefaction_ode_solution = scipy_solve_ivp(
        fun=compute_state_derivative_from_vector,
        t_span=(upstream_primitive_state.pressure, pressure_downstream),
        y0=initial_vector,
        method="RK45",
        rtol=_RAREFACTION_RELATIVE_TOLERANCE,
        atol=_RAREFACTION_ABSOLUTE_TOLERANCE,
    )
    if not rarefaction_ode_solution.success:
        raise RuntimeError(f"rarefaction ode integration failed: {rarefaction_ode_solution.message}.")
    final_state_vector = rarefaction_ode_solution.y[:, -1]
    density_downstream = (pressure_downstream / entropy_constant)**(1.0 / gamma)
    return mhd_state.PrimitiveState(
        density=density_downstream,
        velocity_normal=final_state_vector[0],
        velocity_transverse_1=final_state_vector[1],
        velocity_transverse_2=final_state_vector[2],
        magnetic_field_transverse_1=final_state_vector[3],
        magnetic_field_transverse_2=final_state_vector[4],
        pressure=pressure_downstream,
    )


## } MODULE
