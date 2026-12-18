## { SCRIPT
"""
Compare aegir's solution of each reference Riemann problem against a simple finite-volume solution.
"""

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal
from jormi.ww_plots import (
    annotate_panel,
    manage_figure,
    style_figure,
)
from jormi.ww_types import box_positions

## local
from aegir import (
    exact_solution,
    finite_volume_solution,
    mhd_state,
    reference_problems,
    riemann_types,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ShockTube:
    """One Riemann problem and the time to show it at."""

    problem_name: str
    riemann_problem: riemann_types.RiemannProblem
    snapshot_time: float


@dataclass(frozen=True)
class ShockTubeProfiles:
    """Every quantity of one snapshot, sampled at `positions`."""

    positions: NDArray[Any]
    density: NDArray[Any]
    pressure: NDArray[Any]
    velocity_normal: NDArray[Any]
    total_energy: NDArray[Any]
    velocity_transverse_1: NDArray[Any]
    magnetic_field_transverse_1: NDArray[Any]
    velocity_transverse_2: NDArray[Any]
    magnetic_field_transverse_2: NDArray[Any]


##
## === SETUP
##

## the two problems in `reference_problems`; each snapshot time keeps every wave inside the unit domain
SHOCK_TUBES = [
    ShockTube(
        problem_name="ryu_jones_2a",
        riemann_problem=reference_problems.build_ryu_jones_2a_problem(),
        snapshot_time=0.2,
    ),
    ShockTube(
        problem_name="brio_wu",
        riemann_problem=reference_problems.build_brio_wu_problem(),
        snapshot_time=0.1,
    ),
]
RIEMANN_SOLUTION_RESOLUTION = 2001
FINITE_VOLUME_RESOLUTION = 512
DISCONTINUITY_POSITION = 0.5

##
## === PLOT STYLE
##

RIEMANN_SOLUTION_COLOR = "red"
FINITE_VOLUME_COLOR = "royalblue"
FINITE_VOLUME_MARKER = "s"
MARKER_SIZE_PT = 2.5
MARKER_EDGE_WIDTH_PT = 0.3
## a quantity that varies by less than this draws flat, rather than zoomed in onto round-off
MIN_PANEL_HEIGHT = 1e-3
GALLERY_DIRECTORY = Path(__file__).parents[1] / "gallery"

##
## === SAMPLING
##


def create_shock_tube_profiles(
    *,
    riemann_problem: riemann_types.RiemannProblem,
    positions: NDArray[Any],
    snapshot: list[mhd_state.PrimitiveState],
) -> ShockTubeProfiles:
    total_energy = [
        mhd_state.compute_total_energy(
            primitive_state=_primitive_state,
            magnetic_field_normal=riemann_problem.magnetic_field_normal,
            gamma=riemann_problem.gamma,
        ) for _primitive_state in snapshot
    ]
    shock_tube_profiles = ShockTubeProfiles(
        positions=positions,
        density=numpy.array([_primitive_state.density for _primitive_state in snapshot]),
        pressure=numpy.array([_primitive_state.pressure for _primitive_state in snapshot]),
        velocity_normal=numpy.array([_primitive_state.velocity_normal for _primitive_state in snapshot]),
        total_energy=numpy.array(total_energy),
        velocity_transverse_1=numpy.array(
            [_primitive_state.velocity_transverse_1 for _primitive_state in snapshot],
        ),
        magnetic_field_transverse_1=numpy.array(
            [_primitive_state.magnetic_field_transverse_1 for _primitive_state in snapshot],
        ),
        velocity_transverse_2=numpy.array(
            [_primitive_state.velocity_transverse_2 for _primitive_state in snapshot],
        ),
        magnetic_field_transverse_2=numpy.array(
            [_primitive_state.magnetic_field_transverse_2 for _primitive_state in snapshot],
        ),
    )
    return shock_tube_profiles


def compute_riemann_shock_tube_profiles(
    *,
    shock_tube: ShockTube,
) -> ShockTubeProfiles:
    riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=shock_tube.riemann_problem)
    positions = numpy.linspace(
        start=0.0,
        stop=1.0,
        num=RIEMANN_SOLUTION_RESOLUTION,
    )
    snapshot = exact_solution.sample_snapshot(
        riemann_solution=riemann_solution,
        positions=positions,
        time=shock_tube.snapshot_time,
        discontinuity_position=DISCONTINUITY_POSITION,
    )
    riemann_shock_tube_profiles = create_shock_tube_profiles(
        riemann_problem=shock_tube.riemann_problem,
        positions=positions,
        snapshot=snapshot,
    )
    return riemann_shock_tube_profiles


def compute_finite_volume_shock_tube_profiles(
    *,
    shock_tube: ShockTube,
) -> ShockTubeProfiles:
    cell_centers = (0.5 + numpy.arange(FINITE_VOLUME_RESOLUTION)) / FINITE_VOLUME_RESOLUTION
    snapshot = finite_volume_solution.evolve_snapshot(
        riemann_problem=shock_tube.riemann_problem,
        positions=cell_centers,
        time=shock_tube.snapshot_time,
        discontinuity_position=DISCONTINUITY_POSITION,
    )
    finite_volume_shock_tube_profiles = create_shock_tube_profiles(
        riemann_problem=shock_tube.riemann_problem,
        positions=cell_centers,
        snapshot=snapshot,
    )
    return finite_volume_shock_tube_profiles


##
## === PLOTTING
##


def plot_shock_tube_profiles(
    *,
    panel_grid: manage_figure.PanelGrid,
    shock_tube_profiles: ShockTubeProfiles,
    color: str,
    marker: str | None,
) -> None:
    if (marker is None):
        plot_kwargs: dict[str, Any] = {"color": color}
    else:
        plot_kwargs = {
            "marker": marker,
            "markerfacecolor": "none",
            "markeredgecolor": color,
            "markersize": MARKER_SIZE_PT,
            "markeredgewidth": MARKER_EDGE_WIDTH_PT,
            "linestyle": "",
        }
    shifted_positions = shock_tube_profiles.positions - DISCONTINUITY_POSITION
    panel_grid[0, 0].plot(shifted_positions, shock_tube_profiles.density, **plot_kwargs)
    panel_grid[0, 1].plot(shifted_positions, shock_tube_profiles.pressure, **plot_kwargs)
    panel_grid[1, 0].plot(shifted_positions, shock_tube_profiles.velocity_normal, **plot_kwargs)
    panel_grid[1, 1].plot(shifted_positions, shock_tube_profiles.total_energy, **plot_kwargs)
    panel_grid[2, 0].plot(shifted_positions, shock_tube_profiles.velocity_transverse_1, **plot_kwargs)
    panel_grid[2, 1].plot(shifted_positions, shock_tube_profiles.magnetic_field_transverse_1, **plot_kwargs)
    panel_grid[3, 0].plot(shifted_positions, shock_tube_profiles.velocity_transverse_2, **plot_kwargs)
    panel_grid[3, 1].plot(shifted_positions, shock_tube_profiles.magnetic_field_transverse_2, **plot_kwargs)


def widen_flat_panels(
    *,
    panel_grid: manage_figure.PanelGrid,
) -> None:
    for panel in panel_grid.flat:
        y_min, y_max = panel.get_ylim()
        if (y_max - y_min < MIN_PANEL_HEIGHT):
            y_center = 0.5 * (y_min + y_max)
            panel.set_ylim(y_center - 0.5 * MIN_PANEL_HEIGHT, y_center + 0.5 * MIN_PANEL_HEIGHT)


def annotate_panels(
    *,
    panel_grid: manage_figure.PanelGrid,
    snapshot_time: float,
) -> None:
    annotate_panel.add_custom_legend(
        panel=panel_grid[3, 0],
        artists=["-", FINITE_VOLUME_MARKER],
        labels=["Riemann solution", "finite volume"],
        colors=[RIEMANN_SOLUTION_COLOR, FINITE_VOLUME_COLOR],
        marker_size_pt=4,
        markers_are_open=True,
        anchor_point_fraction=(0.03, 0.03),
        anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
    )
    annotate_panel.add_text(
        panel=panel_grid[0, 0],
        x_pos_fraction=0.95,
        y_pos_fraction=0.925,
        label=rf"$t = {snapshot_time:.2f}$",
        x_alignment=box_positions.Positions.Side.Right,
        y_alignment=box_positions.Positions.Side.Top,
    )
    annotate_panel.add_text(
        panel=panel_grid[3, 0],
        x_pos_fraction=0.95,
        y_pos_fraction=0.925,
        label=rf"$N_\mathrm{{cells}} = {FINITE_VOLUME_RESOLUTION}$",
        x_alignment=box_positions.Positions.Side.Right,
        y_alignment=box_positions.Positions.Side.Top,
    )
    panel_grid[0, 0].set_ylabel(r"$\rho$")
    panel_grid[0, 1].set_ylabel(r"$p$")
    panel_grid[1, 0].set_ylabel(r"$u_0$")
    panel_grid[1, 1].set_ylabel(r"$e_\mathrm{tot}$")
    panel_grid[2, 0].set_ylabel(r"$u_1$")
    panel_grid[2, 1].set_ylabel(r"$b_1$")
    panel_grid[3, 0].set_ylabel(r"$u_2$")
    panel_grid[3, 1].set_ylabel(r"$b_2$")
    panel_grid[3, 0].set_xlabel(r"$x_0 - x_\mathrm{discontinuity}$")
    panel_grid[3, 1].set_xlabel(r"$x_0 - x_\mathrm{discontinuity}$")
    for panel in panel_grid[:, 1]:
        panel.tick_params(
            axis="y",
            which="both",
            left=True,
            right=True,
            labelleft=False,
            labelright=True,
        )
        panel.yaxis.set_label_position("right")


def plot_shock_tube(
    *,
    shock_tube: ShockTube,
) -> None:
    print(f"{shock_tube.problem_name}: solving the Riemann problem with aegir...")
    riemann_shock_tube_profiles = compute_riemann_shock_tube_profiles(shock_tube=shock_tube)
    print(f"{shock_tube.problem_name}: evolving it on {FINITE_VOLUME_RESOLUTION} finite-volume cells...")
    finite_volume_shock_tube_profiles = compute_finite_volume_shock_tube_profiles(shock_tube=shock_tube)
    figure, panel_grid = manage_figure.create_figure(
        num_panel_rows=4,
        num_panel_cols=2,
        panel_aspect_ratio=3.0 / 2.0,
        panel_row_gap_pt=5.0,
        figure_layout=style_figure.FigureLayout(
            figure_width=style_figure.FigureWidth(width_fraction=0.85),
        ),
        share_x_axis=True,
    )
    plot_shock_tube_profiles(
        panel_grid=panel_grid,
        shock_tube_profiles=finite_volume_shock_tube_profiles,
        color=FINITE_VOLUME_COLOR,
        marker=FINITE_VOLUME_MARKER,
    )
    plot_shock_tube_profiles(
        panel_grid=panel_grid,
        shock_tube_profiles=riemann_shock_tube_profiles,
        color=RIEMANN_SOLUTION_COLOR,
        marker=None,
    )
    widen_flat_panels(panel_grid=panel_grid)
    annotate_panels(
        panel_grid=panel_grid,
        snapshot_time=shock_tube.snapshot_time,
    )
    figure_path = GALLERY_DIRECTORY / f"riemann_vs_finite_volume_{shock_tube.problem_name}.png"
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=figure_path,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    GALLERY_DIRECTORY.mkdir(exist_ok=True)
    for shock_tube in SHOCK_TUBES:
        plot_shock_tube(shock_tube=shock_tube)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
