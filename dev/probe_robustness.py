## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import signal
import time
from dataclasses import dataclass
from enum import Enum
from types import FrameType

## third-party
import numpy

## local
from aegir import (
    exact_solution,
    mhd_state,
    reference_problems,
    riemann_types,
)

##
## === CONSTANTS
##

RANDOM_SEED = 2026
NUM_RANDOM_PROBLEMS = 100
PER_PROBLEM_SECONDS = 5
TOTAL_BUDGET_SECONDS = 120
GAMMA = 5.0 / 3.0
MAX_DETAIL_LENGTH = 220

##
## === DATA TYPES
##


class ProbeOutcomes(str, Enum):
    Solved = "solved"
    Timeout = "timeout"
    FastRarefactionFloor = "fast_rarefaction_floor"
    SlowShockCeiling = "slow_shock_ceiling"
    RarefactionIntegrationFailed = "rarefaction_integration_failed"
    UnphysicalFan = "unphysical_fan"
    OuterRootFindUnconverged = "outer_root_find_unconverged"
    Unclassified = "unclassified"


@dataclass(frozen=True)
class ProbeCase:
    case_name: str
    riemann_problem: riemann_types.RiemannProblem


@dataclass(frozen=True)
class ProbeResult:
    case_name: str
    probe_outcome: ProbeOutcomes
    elapsed_seconds: float
    error_chain: str


class ProbeTimeoutError(Exception):
    pass


##
## === PROBLEMS
##


def build_primitive_state(
    *,
    density: float,
    velocity_normal: float,
    magnetic_field_transverse_1: float,
    magnetic_field_transverse_2: float,
    pressure: float,
) -> mhd_state.PrimitiveState:
    """Return a state with no transverse velocity, as the hand-picked problems use."""
    return mhd_state.PrimitiveState(
        density=density,
        velocity_normal=velocity_normal,
        velocity_transverse_1=0.0,
        velocity_transverse_2=0.0,
        magnetic_field_transverse_1=magnetic_field_transverse_1,
        magnetic_field_transverse_2=magnetic_field_transverse_2,
        pressure=pressure,
    )


def build_ryu_jones_2a_variants() -> list[ProbeCase]:
    """Return Ryu-Jones 2a as published, with its states swapped, and with its normal field negated."""
    ryu_jones_2a_problem = reference_problems.build_ryu_jones_2a_problem()
    swapped_problem = riemann_types.RiemannProblem(
        left_primitive_state=ryu_jones_2a_problem.right_primitive_state,
        right_primitive_state=ryu_jones_2a_problem.left_primitive_state,
        magnetic_field_normal=ryu_jones_2a_problem.magnetic_field_normal,
        gamma=ryu_jones_2a_problem.gamma,
    )
    negated_field_problem = riemann_types.RiemannProblem(
        left_primitive_state=ryu_jones_2a_problem.left_primitive_state,
        right_primitive_state=ryu_jones_2a_problem.right_primitive_state,
        magnetic_field_normal=-ryu_jones_2a_problem.magnetic_field_normal,
        gamma=ryu_jones_2a_problem.gamma,
    )
    return [
        ProbeCase(
            case_name="ryu_jones_2a",
            riemann_problem=ryu_jones_2a_problem,
        ),
        ProbeCase(
            case_name="ryu_jones_2a_swapped",
            riemann_problem=swapped_problem,
        ),
        ProbeCase(
            case_name="ryu_jones_2a_negated_field",
            riemann_problem=negated_field_problem,
        ),
    ]


def build_handpicked_cases() -> list[ProbeCase]:
    """Return Ryu-Jones 2a variants, rising pressure ratios, meeting or parting flows, two rarefactions."""
    probe_cases = build_ryu_jones_2a_variants()
    for pressure_ratio in (10.0, 100.0, 1000.0):
        probe_cases.append(
            ProbeCase(
                case_name=f"pressure_ratio_{pressure_ratio:g}",
                riemann_problem=riemann_types.RiemannProblem(
                    left_primitive_state=build_primitive_state(
                        density=1.0,
                        velocity_normal=0.0,
                        magnetic_field_transverse_1=1.0,
                        magnetic_field_transverse_2=0.5,
                        pressure=0.1 * pressure_ratio,
                    ),
                    right_primitive_state=build_primitive_state(
                        density=1.0,
                        velocity_normal=0.0,
                        magnetic_field_transverse_1=0.8,
                        magnetic_field_transverse_2=-0.3,
                        pressure=0.1,
                    ),
                    magnetic_field_normal=0.75,
                    gamma=GAMMA,
                ),
            ),
        )
    for flow_speed in (0.5, 2.0):
        for case_label, left_velocity_normal in (("expanding", -flow_speed), ("colliding", flow_speed)):
            probe_cases.append(
                ProbeCase(
                    case_name=f"{case_label}_{flow_speed:g}",
                    riemann_problem=riemann_types.RiemannProblem(
                        left_primitive_state=build_primitive_state(
                            density=1.0,
                            velocity_normal=left_velocity_normal,
                            magnetic_field_transverse_1=1.0,
                            magnetic_field_transverse_2=0.5,
                            pressure=1.0,
                        ),
                        right_primitive_state=build_primitive_state(
                            density=1.0,
                            velocity_normal=-left_velocity_normal,
                            magnetic_field_transverse_1=0.8,
                            magnetic_field_transverse_2=-0.3,
                            pressure=1.0,
                        ),
                        magnetic_field_normal=0.7,
                        gamma=GAMMA,
                    ),
                ),
            )
    probe_cases.append(
        ProbeCase(
            case_name="two_left_rarefactions",
            riemann_problem=riemann_types.RiemannProblem(
                left_primitive_state=build_primitive_state(
                    density=1.0,
                    velocity_normal=0.0,
                    magnetic_field_transverse_1=1.0,
                    magnetic_field_transverse_2=0.5,
                    pressure=1.0,
                ),
                right_primitive_state=build_primitive_state(
                    density=0.5,
                    velocity_normal=0.0,
                    magnetic_field_transverse_1=0.8,
                    magnetic_field_transverse_2=-0.3,
                    pressure=0.4,
                ),
                magnetic_field_normal=0.7,
                gamma=GAMMA,
            ),
        ),
    )
    return probe_cases


def build_random_primitive_state(
    *,
    random_generator: numpy.random.Generator,
) -> mhd_state.PrimitiveState:
    """Return a state with density and pressure in [0.1, 2], and velocities and fields in [-1, 1]."""
    return mhd_state.PrimitiveState(
        density=float(
            random_generator.uniform(
                0.1,
                2.0,
            ),
        ),
        velocity_normal=float(
            random_generator.uniform(
                -1.0,
                1.0,
            ),
        ),
        velocity_transverse_1=float(
            random_generator.uniform(
                -1.0,
                1.0,
            ),
        ),
        velocity_transverse_2=float(
            random_generator.uniform(
                -1.0,
                1.0,
            ),
        ),
        magnetic_field_transverse_1=float(
            random_generator.uniform(
                -1.0,
                1.0,
            ),
        ),
        magnetic_field_transverse_2=float(
            random_generator.uniform(
                -1.0,
                1.0,
            ),
        ),
        pressure=float(
            random_generator.uniform(
                0.1,
                2.0,
            ),
        ),
    )


def build_random_cases() -> list[ProbeCase]:
    """Return random problems whose normal field has either sign and magnitude in [0.2, 1.5]."""
    random_generator = numpy.random.default_rng(RANDOM_SEED)
    probe_cases: list[ProbeCase] = []
    for case_index in range(NUM_RANDOM_PROBLEMS):
        left_primitive_state = build_random_primitive_state(random_generator=random_generator)
        right_primitive_state = build_random_primitive_state(random_generator=random_generator)
        field_sign = float(random_generator.choice([-1.0, 1.0]))
        field_magnitude = float(
            random_generator.uniform(
                0.2,
                1.5,
            ),
        )
        probe_cases.append(
            ProbeCase(
                case_name=f"random_{case_index:03d}",
                riemann_problem=riemann_types.RiemannProblem(
                    left_primitive_state=left_primitive_state,
                    right_primitive_state=right_primitive_state,
                    magnetic_field_normal=field_sign * field_magnitude,
                    gamma=GAMMA,
                ),
            ),
        )
    return probe_cases


##
## === PROBING
##


def list_error_chain(
    *,
    error: BaseException,
) -> list[BaseException]:
    """Return `error` followed by each error it was raised from."""
    error_chain: list[BaseException] = []
    current_error: BaseException | None = error
    while current_error is not None:
        error_chain.append(current_error)
        current_error = current_error.__cause__
    return error_chain


def classify_error(
    *,
    error_chain: list[BaseException],
) -> ProbeOutcomes:
    """Name the failure from the aegir messages anywhere in `error_chain`."""
    joined_messages = " | ".join(str(chained_error) for chained_error in error_chain)
    if "transverse field vanishes" in joined_messages:
        return ProbeOutcomes.FastRarefactionFloor
    elif "within reach of a slow shock" in joined_messages:
        return ProbeOutcomes.SlowShockCeiling
    elif "rarefaction ode integration failed" in joined_messages:
        return ProbeOutcomes.RarefactionIntegrationFailed
    elif "unphysical fan" in joined_messages:
        return ProbeOutcomes.UnphysicalFan
    elif "riemann-problem root-find did not converge" in joined_messages:
        return ProbeOutcomes.OuterRootFindUnconverged
    else:
        return ProbeOutcomes.Unclassified


def run_case(
    *,
    probe_case: ProbeCase,
) -> ProbeResult:
    """Solve `probe_case` under a `PER_PROBLEM_SECONDS` alarm and classify how it ended."""
    start_time = time.perf_counter()
    probe_outcome = ProbeOutcomes.Solved
    error_chain_text = ""
    signal.alarm(PER_PROBLEM_SECONDS)
    try:
        exact_solution.solve_riemann_problem(riemann_problem=probe_case.riemann_problem)
    except ProbeTimeoutError:
        probe_outcome = ProbeOutcomes.Timeout
    except Exception as error:
        error_chain = list_error_chain(error=error)
        probe_outcome = classify_error(error_chain=error_chain)
        error_chain_text = " <- ".join(
            f"{type(chained_error).__name__}: {chained_error}" for chained_error in error_chain
        )
    finally:
        signal.alarm(0)
    return ProbeResult(
        case_name=probe_case.case_name,
        probe_outcome=probe_outcome,
        elapsed_seconds=time.perf_counter() - start_time,
        error_chain=error_chain_text,
    )


def handle_alarm(
    _signal_number: int,
    _frame: FrameType | None,
) -> None:
    raise ProbeTimeoutError()


##
## === REPORTING
##


def report_results(
    *,
    probe_results: list[ProbeResult],
    handpicked_case_names: set[str],
    total_seconds: float,
) -> None:
    outcome_counts: dict[ProbeOutcomes, int] = {}
    for probe_result in probe_results:
        outcome_counts[probe_result.probe_outcome] = outcome_counts.get(probe_result.probe_outcome, 0) + 1
    print(f"ran {len(probe_results)} cases in {total_seconds:.1f} s")
    for probe_outcome, outcome_count in sorted(outcome_counts.items(), key=lambda item: -item[1]):
        print(f"  {probe_outcome.value}: {outcome_count}")
    print("hand-picked:")
    for probe_result in probe_results:
        if probe_result.case_name in handpicked_case_names:
            print(
                f"  {probe_result.case_name}: {probe_result.probe_outcome.value} "
                f"({probe_result.elapsed_seconds:.2f} s)",
            )
    print("failures:")
    for probe_result in probe_results:
        if probe_result.probe_outcome != ProbeOutcomes.Solved:
            print(
                f"  {probe_result.case_name}: {probe_result.probe_outcome.value} "
                f"({probe_result.elapsed_seconds:.2f} s) {probe_result.error_chain[:MAX_DETAIL_LENGTH]}",
            )
    elapsed_seconds = [probe_result.elapsed_seconds for probe_result in probe_results]
    print(f"slowest {max(elapsed_seconds):.2f} s; median {numpy.median(elapsed_seconds):.3f} s")


##
## === PROGRAM MAIN
##


def main() -> None:
    """Solve hand-picked and random problems, each capped in time, and tally how each one ends."""
    signal.signal(signal.SIGALRM, handle_alarm)
    handpicked_cases = build_handpicked_cases()
    probe_cases = handpicked_cases + build_random_cases()
    probe_results: list[ProbeResult] = []
    probe_start_time = time.perf_counter()
    for probe_case in probe_cases:
        if time.perf_counter() - probe_start_time > TOTAL_BUDGET_SECONDS:
            print(
                f"stopped: total budget of {TOTAL_BUDGET_SECONDS} s reached after {len(probe_results)} cases",
            )
            break
        probe_results.append(run_case(probe_case=probe_case))
    report_results(
        probe_results=probe_results,
        handpicked_case_names={probe_case.case_name
                               for probe_case in handpicked_cases},
        total_seconds=time.perf_counter() - probe_start_time,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
