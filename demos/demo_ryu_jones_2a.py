## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import matplotlib.pyplot as mpl_plot
import numpy
from matplotlib import colormaps
from matplotlib import figure as mpl_figure
from numpy.typing import NDArray

## local
from aegir import exact_solution, mhd_state

##
## === DATA TYPES
##


@dataclass
class ProfileEvolution:
    """
    One physical quantity's spatial profile, evolving across every sampled time.

    Fields
    ---
    - `values_by_time`:
        `values_by_time[i]` is this quantity's values across `positions`, at `times[i]`.
    """

    label: str
    values_by_time: list[NDArray[Any]]


##
## === PROBLEM SETUP
##
## Edit this section to point the demo at a different Riemann problem: the
## left/right states either side of the discontinuity, the (constant) normal
## field, and the equation of state.
##


def build_ryu_jones_2a_problem() -> exact_solution.RiemannProblem:
    """Return the Ryu & Jones (1995), ApJ 442, 228, "2a" shock tube."""
    return exact_solution.RiemannProblem(
        left_primitive_state=mhd_state.PrimitiveState(
            density=1.08,
            velocity_normal=1.2,
            velocity_transverse_1=0.01,
            velocity_transverse_2=0.5,
            magnetic_field_transverse_1=1.0155412503859613,
            magnetic_field_transverse_2=0.5641895835477562,
            pressure=0.95,
        ),
        right_primitive_state=mhd_state.PrimitiveState(
            density=1.0,
            velocity_normal=0.0,
            velocity_transverse_1=0.0,
            velocity_transverse_2=0.0,
            magnetic_field_transverse_1=1.1283791670955125,
            magnetic_field_transverse_2=0.5641895835477562,
            pressure=1.0,
        ),
        magnetic_field_normal=0.5641895835477562,
        gamma=5.0 / 3.0,
    )


##
## === SAMPLING SETUP
##
## Edit this section to change where/when the (self-similar) solution is
## sampled: spatial resolution, the discontinuity's position in that domain,
## and the range of times shown as ridges.
##

## off-center: the fan is asymmetric (the right-going fast wave outruns the left-going one)
DISCONTINUITY_POSITION = 0.35
NUM_POSITIONS = 1001
TIME_MIN = 1e-9
TIME_MAX = 0.3
NUM_TIMES = 10

##
## === PLOT STYLE
##
## Edit this section to change how the ridgeline wave is drawn.
##

BOTTOM_MARGIN = 0.05
TOP_MARGIN = 0.15
AMPLITUDE_SCALE = 0.5

LINEWIDTH = 2.0
COLORMAP_NAME = "viridis"

##
## === SAMPLING
##


def extract_profile_evolutions(
    *,
    riemann_problem: exact_solution.RiemannProblem,
    snapshots_by_time: list[list[mhd_state.PrimitiveState]],
) -> list[ProfileEvolution]:
    """Return one `ProfileEvolution` per quantity, each holding its values at every snapshot in `snapshots_by_time`."""
    return [
        ## row 1: density, then velocity components
        ProfileEvolution(
            label=r"gas density",
            values_by_time=[
                numpy.array([_snapshot_primitive_state.density
                             for _snapshot_primitive_state in _snapshot])
                for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"velocity normal-component",
            values_by_time=[
                numpy.array(
                    [_snapshot_primitive_state.velocity_normal for _snapshot_primitive_state in _snapshot],
                ) for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"velocity $\perp_1$ component",
            values_by_time=[
                numpy.array(
                    [
                        _snapshot_primitive_state.velocity_transverse_1
                        for _snapshot_primitive_state in _snapshot
                    ],
                )
                for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"velocity $\perp_2$ component",
            values_by_time=[
                numpy.array(
                    [
                        _snapshot_primitive_state.velocity_transverse_2
                        for _snapshot_primitive_state in _snapshot
                    ],
                )
                for _snapshot in snapshots_by_time
            ],
        ),
        ## row 2: energy, then magnetic components
        ProfileEvolution(
            label=r"gas pressure",
            values_by_time=[
                numpy.array([_snapshot_primitive_state.pressure
                             for _snapshot_primitive_state in _snapshot])
                for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"total energy",
            values_by_time=[
                numpy.array(
                    [
                        mhd_state.compute_total_energy(
                            primitive_state=_snapshot_primitive_state,
                            magnetic_field_normal=riemann_problem.magnetic_field_normal,
                            gamma=riemann_problem.gamma,
                        ) for _snapshot_primitive_state in _snapshot
                    ],
                ) for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"magnetic $\perp_1$ component",
            values_by_time=[
                numpy.array(
                    [
                        _snapshot_primitive_state.magnetic_field_transverse_1
                        for _snapshot_primitive_state in _snapshot
                    ],
                )
                for _snapshot in snapshots_by_time
            ],
        ),
        ProfileEvolution(
            label=r"magnetic $\perp_2$ component",
            values_by_time=[
                numpy.array(
                    [
                        _snapshot_primitive_state.magnetic_field_transverse_2
                        for _snapshot_primitive_state in _snapshot
                    ],
                )
                for _snapshot in snapshots_by_time
            ],
        ),
    ]


def sample_profile_evolutions(
    *,
    riemann_solution: exact_solution.RiemannSolution,
    positions: NDArray[Any],
    times: NDArray[Any],
) -> list[ProfileEvolution]:
    """Return one `ProfileEvolution` per quantity, each sampled at every time in `times`."""
    snapshots_by_time = [
        exact_solution.sample_snapshot(
            riemann_solution=riemann_solution,
            positions=positions,
            time=float(_time),
            discontinuity_position=DISCONTINUITY_POSITION,
        ) for _time in times
    ]
    return extract_profile_evolutions(
        riemann_problem=riemann_solution.riemann_problem,
        snapshots_by_time=snapshots_by_time,
    )


##
## === PLOTTING
##


def plot_wave_grid(
    *,
    profile_evolutions: list[ProfileEvolution],
    positions: NDArray[Any],
    times: NDArray[Any],
) -> mpl_figure.Figure:
    """Return a 2x4 grid figure, one ridgeline wave panel per quantity in `profile_evolutions`."""
    mpl_plot.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 24,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        },
    )
    num_times = len(times)
    ## spacing between ridge baselines, sized so the whole stack fits in [BOTTOM_MARGIN, 1 - TOP_MARGIN]
    ridge_spacing = (1.0 - BOTTOM_MARGIN - TOP_MARGIN) / (num_times - 1)
    ridge_amplitude = AMPLITUDE_SCALE * ridge_spacing
    colormap = colormaps[COLORMAP_NAME]
    figure, axes = mpl_plot.subplots(
        nrows=2,
        ncols=4,
        figsize=(17, 10),
        sharex=True,
    )
    for axis, profile_evolution in zip(axes.flatten(), profile_evolutions):
        ## anchor the scale on the first (t=0) and last (t=end) snapshots, not the global extrema
        value_min = profile_evolution.values_by_time[0].min()
        value_max = profile_evolution.values_by_time[-1].max()
        value_span = value_max - value_min
        for ridge_index, (time, ridge_values) in enumerate(zip(
                times,
                profile_evolution.values_by_time,
        ), ):
            baseline = BOTTOM_MARGIN + ridge_index * ridge_spacing
            normalised_values = (ridge_values - value_min) / value_span
            ridge_curve = baseline + ridge_amplitude * normalised_values
            axis.plot(
                positions - DISCONTINUITY_POSITION,
                ridge_curve,
                color=colormap((time - TIME_MIN) / (TIME_MAX - TIME_MIN)),
                linewidth=LINEWIDTH,
                zorder=ridge_index,
            )
        axis.set_yticks([])
        axis.set_ylim(
            bottom=0,
            top=1,
        )
        axis.text(
            0.5,
            0.975,
            profile_evolution.label,
            transform=axis.transAxes,
            horizontalalignment="center",
            verticalalignment="top",
            fontsize=16,
        )
    for column_index in range(axes.shape[1]):
        axes[-1, column_index].set_xlabel(r"$x_0 - x_{\mathrm{discontinuity}}$")
    figure.subplots_adjust(
        wspace=0.05,
        hspace=0.05,
    )
    return figure


##
## === PROGRAM MAIN
##


def main() -> None:
    riemann_problem = build_ryu_jones_2a_problem()
    print("Solving the Riemann problem...")
    riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
    print("Sampling every quantity at each time...")
    positions = numpy.linspace(
        start=0.0,
        stop=1.0,
        num=NUM_POSITIONS,
    )
    times = numpy.linspace(
        start=TIME_MIN,
        stop=TIME_MAX,
        num=NUM_TIMES,
    )
    profile_evolutions = sample_profile_evolutions(
        riemann_solution=riemann_solution,
        positions=positions,
        times=times,
    )
    print("Plotting the waves...")
    figure = plot_wave_grid(
        profile_evolutions=profile_evolutions,
        positions=positions,
        times=times,
    )
    print("Saving figure...")
    gallery_dir = Path(__file__).parents[1] / "gallery"
    gallery_dir.mkdir(exist_ok=True)
    figure_path = gallery_dir / "ryu_jones_2a.png"
    figure.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )
    mpl_plot.close(figure)
    print("Saved:", figure_path)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
