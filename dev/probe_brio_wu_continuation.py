## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import math
import signal
from types import FrameType

## third-party
import numpy

## local
from aegir import (
    exact_solution,
    mhd_state,
    riemann_types,
)

##
## === CONSTANTS
##

TOTAL_BUDGET_SECONDS = 100
NUM_COARSE_STEPS = 30
INITIAL_FIELD_ANGLE = 0.1
FINE_OFFSETS_FROM_REVERSAL = (0.1, 0.03, 0.01, 3e-3, 1e-3, 1e-4)

##
## === CONTINUATION
##


def build_problem(
    *,
    field_angle: float,
) -> riemann_types.RiemannProblem:
    """
    Return the Brio-Wu states with the right transverse field turned `field_angle` from the left one;
    `field_angle = pi` is Brio-Wu itself, which is coplanar.
    """
    return riemann_types.RiemannProblem(
        left_primitive_state=mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=1.0,
            magnetic_field_transverse_2=0.0,
            pressure=1.0,
        ),
        right_primitive_state=mhd_state.PrimitiveState(
            density=0.125,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=math.cos(field_angle),
            magnetic_field_transverse_2=math.sin(field_angle),
            pressure=0.1,
        ),
        magnetic_field_normal=0.75,
        gamma=2.0,
    )


def compute_field_phase(
    *,
    primitive_state: mhd_state.PrimitiveState,
) -> float:
    return math.atan2(
        primitive_state.magnetic_field_transverse_2,
        primitive_state.magnetic_field_transverse_1,
    )


def compute_rotation_angle(
    *,
    upstream_primitive_state: mhd_state.PrimitiveState,
    downstream_primitive_state: mhd_state.PrimitiveState,
) -> float:
    """Return the angle the transverse field turns through, wrapped into `(-pi, pi]`."""
    return math.remainder(
        compute_field_phase(primitive_state=downstream_primitive_state) -
        compute_field_phase(primitive_state=upstream_primitive_state),
        2.0 * math.pi,
    )


def extract_riemann_params(
    *,
    riemann_solution: riemann_types.RiemannSolution,
) -> exact_solution._RiemannParams:
    """
    Return the 5 root-find parameters that reproduce `riemann_solution`; each wave stores the state to its
    right, so the right rotation runs from `right_rotation_discontinuity` to `right_slow_wave`.
    """
    return exact_solution._RiemannParams(
        left_fast_wave_downstream_pressure=riemann_solution.left_fast_wave.primitive_state.pressure,
        left_rotation_angle=compute_rotation_angle(
            upstream_primitive_state=riemann_solution.left_fast_wave.primitive_state,
            downstream_primitive_state=riemann_solution.left_rotation_discontinuity.primitive_state,
        ),
        pressure_star=riemann_solution.contact.primitive_state.pressure,
        right_rotation_angle=compute_rotation_angle(
            upstream_primitive_state=riemann_solution.right_rotation_discontinuity.primitive_state,
            downstream_primitive_state=riemann_solution.right_slow_wave.primitive_state,
        ),
        right_fast_wave_downstream_pressure=riemann_solution.right_rotation_discontinuity.primitive_state.
        pressure,
    )


def solve_from_seed(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    seed_riemann_params: exact_solution._RiemannParams | None,
) -> riemann_types.RiemannSolution:
    """
    Solve `riemann_problem` starting from `seed_riemann_params`; `solve_riemann_problem` takes no starting
    point, so the private `_build_initial_guess` is swapped out for the call.
    """
    build_default_guess = exact_solution._build_initial_guess
    if seed_riemann_params is not None:

        def build_seeded_guess(
            *,
            riemann_problem: riemann_types.RiemannProblem,
        ) -> exact_solution._RiemannParams:
            del riemann_problem
            return seed_riemann_params

        exact_solution._build_initial_guess = build_seeded_guess
    try:
        return exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
    finally:
        exact_solution._build_initial_guess = build_default_guess


def handle_alarm(
    _signal_number: int,
    _frame: FrameType | None,
) -> None:
    raise TimeoutError(f"continuation exceeded {TOTAL_BUDGET_SECONDS} s")


##
## === PROGRAM MAIN
##


def main() -> None:
    """
    Turn the right transverse field of the Brio-Wu states from near-aligned towards the full reversal,
    seeding each solve from the last, and report where the solve stops converging, if anywhere.
    """
    signal.signal(signal.SIGALRM, handle_alarm)
    signal.alarm(TOTAL_BUDGET_SECONDS)
    coarse_field_angles = numpy.linspace(
        INITIAL_FIELD_ANGLE,
        math.pi - FINE_OFFSETS_FROM_REVERSAL[0],
        NUM_COARSE_STEPS,
    )
    fine_field_angles = [math.pi - offset for offset in FINE_OFFSETS_FROM_REVERSAL[1:]]
    seed_riemann_params = None
    for field_angle in [*coarse_field_angles, *fine_field_angles]:
        riemann_problem = build_problem(field_angle=float(field_angle))
        try:
            riemann_solution = solve_from_seed(
                riemann_problem=riemann_problem,
                seed_riemann_params=seed_riemann_params,
            )
        except RuntimeError as error:
            print(f"pi - {math.pi - field_angle:.1e}: failed; {error} <- {error.__cause__}")
            break
        seed_riemann_params = extract_riemann_params(riemann_solution=riemann_solution)
        wave_types = " ".join(
            wave.wave_propagation.wave_type.value for _, wave in riemann_solution.list_named_waves()
        )
        print(
            f"pi - {math.pi - field_angle:.1e}: pressure_star {seed_riemann_params.pressure_star:.5f}, "
            f"contact speed {riemann_solution.contact.wave_propagation.head_speed:+.5f}, "
            f"rotations {seed_riemann_params.left_rotation_angle:+.4f} "
            f"and {seed_riemann_params.right_rotation_angle:+.4f}; {wave_types}",
        )
    signal.alarm(0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
