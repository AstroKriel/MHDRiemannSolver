## { SCRIPT

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from aegir import (
    exact_solution,
    mhd_state,
    rankine_hugoniot,
    reference_problems,
    riemann_types,
)

##
## === SAMPLING SETUP
##

SAMPLE_TIME = 1.0
NUM_FAN_QUADRATURE_NODES = 64

##
## === PROBLEMS
##

EXPANDING_FLOW_PROBLEM = riemann_types.RiemannProblem(
    left_primitive_state=mhd_state.PrimitiveState(
        density=1.0,
        velocity_normal=-0.5,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=1.0,
        magnetic_field_transverse_2=0.5,
        pressure=1.0,
    ),
    right_primitive_state=mhd_state.PrimitiveState(
        density=1.0,
        velocity_normal=0.5,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=0.8,
        magnetic_field_transverse_2=-0.3,
        pressure=1.0,
    ),
    magnetic_field_normal=0.7,
    gamma=5.0 / 3.0,
)

##
## === ACCURACY CHECKS
##


def compute_conserved_vector(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    primitive_state: mhd_state.PrimitiveState,
) -> mhd_state.ConservedVector:
    return mhd_state.compute_conserved_vector(
        primitive_state=primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )


def compute_fan_integral(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_solution: riemann_types.RiemannSolution,
    wave: riemann_types.Wave,
) -> mhd_state.ConservedVector:
    """Return the conserved variables integrated across the rarefaction fan `wave` by Gauss-Legendre."""
    head_position = wave.wave_propagation.head_speed * SAMPLE_TIME
    tail_position = wave.wave_propagation.tail_speed * SAMPLE_TIME
    half_width = 0.5 * (tail_position - head_position)
    legendre_nodes, legendre_weights = numpy.polynomial.legendre.leggauss(NUM_FAN_QUADRATURE_NODES)
    fan_primitive_states = exact_solution.sample_snapshot(
        riemann_solution=riemann_solution,
        positions=0.5 * (head_position + tail_position) + half_width * legendre_nodes,
        time=SAMPLE_TIME,
    )
    fan_conserved_vectors = numpy.array(
        [
            compute_conserved_vector(
                riemann_problem=riemann_problem,
                primitive_state=primitive_state,
            ) for primitive_state in fan_primitive_states
        ],
    )
    return half_width * legendre_weights @ fan_conserved_vectors


def compute_conservation_residual(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    riemann_solution: riemann_types.RiemannSolution,
) -> float:
    """
    Return how far the conserved variables integrated over a domain enclosing every wave miss the initial
    totals plus the boundary fluxes over `SAMPLE_TIME`, relative to the largest conserved total. This covers
    rarefaction fans, which have no jump conditions to check.
    """
    named_waves = riemann_solution.list_named_waves()
    max_wave_speed = max(
        max(
            abs(wave.wave_propagation.head_speed),
            abs(wave.wave_propagation.tail_speed),
        ) for _, wave in named_waves
    )
    domain_edge = (max_wave_speed + 1.0) * SAMPLE_TIME
    left_conserved_vector = compute_conserved_vector(
        riemann_problem=riemann_problem,
        primitive_state=riemann_problem.left_primitive_state,
    )
    right_conserved_vector = compute_conserved_vector(
        riemann_problem=riemann_problem,
        primitive_state=riemann_problem.right_primitive_state,
    )
    left_flux = mhd_state.compute_flux(
        primitive_state=riemann_problem.left_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    right_flux = mhd_state.compute_flux(
        primitive_state=riemann_problem.right_primitive_state,
        magnetic_field_normal=riemann_problem.magnetic_field_normal,
        gamma=riemann_problem.gamma,
    )
    expected_integral = (
        domain_edge * (left_conserved_vector + right_conserved_vector) + SAMPLE_TIME *
        (left_flux - right_flux)
    )
    sampled_integral = numpy.zeros_like(expected_integral)
    region_start = -domain_edge
    region_conserved_vector = left_conserved_vector
    for _, wave in named_waves:
        head_position = wave.wave_propagation.head_speed * SAMPLE_TIME
        sampled_integral += region_conserved_vector * (head_position - region_start)
        if wave.wave_propagation.wave_type == riemann_types.WaveTypes.Rarefaction:
            sampled_integral += compute_fan_integral(
                riemann_problem=riemann_problem,
                riemann_solution=riemann_solution,
                wave=wave,
            )
        region_start = wave.wave_propagation.tail_speed * SAMPLE_TIME
        region_conserved_vector = compute_conserved_vector(
            riemann_problem=riemann_problem,
            primitive_state=wave.primitive_state,
        )
    sampled_integral += region_conserved_vector * (domain_edge - region_start)
    return float(
        numpy.max(numpy.abs(sampled_integral - expected_integral)) / numpy.max(numpy.abs(expected_integral)),
    )


def report_accuracy(
    *,
    problem_name: str,
    riemann_problem: riemann_types.RiemannProblem,
) -> None:
    riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
    print(f"{problem_name}:")
    print("  jump-condition residual across each wave:")
    upstream_primitive_state = riemann_problem.left_primitive_state
    for wave_name, wave in riemann_solution.list_named_waves():
        if wave.wave_propagation.wave_type == riemann_types.WaveTypes.Rarefaction:
            print(f"    {wave_name}: rarefaction, checked by conservation below")
        else:
            jump_residual = rankine_hugoniot.compute_jump_residual(
                upstream_primitive_state=upstream_primitive_state,
                downstream_primitive_state=wave.primitive_state,
                magnetic_field_normal=riemann_problem.magnetic_field_normal,
                gamma=riemann_problem.gamma,
                shock_speed=wave.wave_propagation.head_speed,
            )
            print(f"    {wave_name}: {numpy.max(numpy.abs(jump_residual)):.1e}")
        upstream_primitive_state = wave.primitive_state
    conservation_residual = compute_conservation_residual(
        riemann_problem=riemann_problem,
        riemann_solution=riemann_solution,
    )
    print(f"  conservation residual over the whole fan: {conservation_residual:.1e}")


##
## === PROGRAM MAIN
##


def main() -> None:
    print(f"Every solve targets a relative accuracy of {mhd_state.SOLUTION_RELATIVE_TOLERANCE:.0e}.")
    report_accuracy(
        problem_name="Ryu & Jones (1995) 2a",
        riemann_problem=reference_problems.build_ryu_jones_2a_problem(),
    )
    report_accuracy(
        problem_name="expanding flow",
        riemann_problem=EXPANDING_FLOW_PROBLEM,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
