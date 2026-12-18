# MHDRiemannSolver (`aegir`; god of the sea)

An exact solver for the 1D ideal-MHD Riemann problem: given two constant states either side of an initial discontinuity, it root-finds the full 7-wave fan (a fast wave, a rotational discontinuity, and a slow wave on each side of a contact discontinuity) and returns each wave's propagation speed and the resolved state between it and its neighbour. Unlike the approximate Riemann solvers (HLLD, Roe, ...) used inside a CFD code's per-timestep flux update, this one is deliberately slow and exact: it's built for generating reference solutions to validate MHD codes against, not for use inside a simulation's main loop.

This assumes the standard 7-wave topology with a nonzero normal field; `RiemannProblem` raises `NotImplementedError` for a zero one. Coplanar problems such as Brio-Wu solve to the regular solution, where a rotational discontinuity flips the direction of the transverse field. When the root-find from its default guess fails, `solve_riemann_problem` moves the right state over from the left one, solving a chain of intermediate problems, each seeding the next (numerical continuation). It raises `RuntimeError` when that also fails, or when the root-find converges to a fan whose waves overlap or whose shocks are not physical. Every solve targets a relative accuracy of `1e-10` (`mhd_state.SOLUTION_RELATIVE_TOLERANCE`), set by the rarefaction integration; solutions made only of discontinuities land closer to round-off. `demos/demo_accuracy.py` shows how far each wave misses its jump conditions, and how far the whole fan misses conservation, so you can check any solution the same way.

Here is the Riemann solution to the Brio & Wu (1988) shock tube, the standard coplanar test problem, plotted against the finite-volume scheme in `finite_volume_solution`. Each panel is one physical quantity. `demos/demo_riemann_vs_finite_volume.py` makes this figure, and the same comparison for the non-coplanar Ryu & Jones (1995) "2a" shock tube (`gallery/riemann_vs_finite_volume_ryu_jones_2a.png`).

<div align="center">
  <img src="https://raw.githubusercontent.com/AstroKriel/MHDRiemannSolver/refs/heads/main/gallery/riemann_vs_finite_volume_brio_wu.png" width="70%" />
</div>

> **Note:** just left of the contact wave, the two solutions differ. This is because the transverse magnetic field is coplanar, so the ideal equations can have more than one solution (Takahashi & Yamada 2012). aegir only supports the regular solution, where a rotational discontinuity flips the direction of the field, and this yields the small dip that you can see in `u_1` (and in `b_1` and `e_tot`). For more detail on why finite-volume schemes find a different solution, see Torrilhon (2003).

## Getting set up

Clone the repository and set up a development environment with [uv](https://docs.astral.sh/uv/):

```bash
git clone git@github.com:AstroKriel/MHDRiemannSolver.git
cd MHDRiemannSolver
uv sync
```

`finite_volume_solution` evolves the same problem with a second-order finite-volume scheme, compiled with numba, so you can see how a simulation approaches the Riemann solution. numba is an optional extra; install it with `pip install aegir[finite-volume]`, or `uv sync --extra finite-volume` in a clone. The development environment already includes it.

To install what the demos need (matplotlib, [jormi](https://github.com/AstroKriel/PythonHelpers), and numba), use:

```bash
uv sync --group demo --extra finite-volume
```

Run the demos with:

```bash
uv run demos/demo_riemann_vs_finite_volume.py
uv run demos/demo_accuracy.py
```

## Quick start

`exact_solution.solve_riemann_problem` is the main entry point: give it a `riemann_types.RiemannProblem`, and it root-finds the resolved `riemann_types.RiemannSolution`. `exact_solution.sample_snapshot` then evaluates that solution at any `(position, time)`. `reference_problems` sets up published test problems for you, such as the Ryu & Jones (1995) "2a" shock tube:

```python
import numpy
from aegir import exact_solution, reference_problems

riemann_problem = reference_problems.build_ryu_jones_2a_problem()
riemann_solution = exact_solution.solve_riemann_problem(riemann_problem=riemann_problem)
positions = numpy.linspace(
    start=0.0,
    stop=1.0,
    num=2001,
)
snapshot = exact_solution.sample_snapshot(
    riemann_solution=riemann_solution,
    positions=positions,
    time=0.2,
    discontinuity_position=0.5,
)
```

To solve your own problem, build a `riemann_types.RiemannProblem` from a left and right `mhd_state.PrimitiveState`, the normal magnetic field, and the adiabatic index; `reference_problems.build_ryu_jones_2a_problem` is a worked example.

## Running the test suite

Run the suite of unit tests:

```bash
uv run pytest
```

## Project layout

```text
MHDRiemannSolver/  # project root
├── src/
│   └── aegir/  # package root
│       ├── __init__.py
│       ├── py.typed  # marker for type checkers (PEP 561)
│       ├── mhd_state.py  # primitive state, wave speeds, conserved/flux conversions
│       ├── rankine_hugoniot.py  # jump-condition residual, used to validate wave relations
│       ├── waves/  # one module per kind of wave in the fan
│       │   ├── __init__.py
│       │   ├── shock.py  # fast/slow shocks: bracketed jump-condition solve, physical-shock check
│       │   ├── rarefaction.py  # fast/slow eigenvectors, the rarefaction curve, fan sampling
│       │   └── rotational_discontinuity.py  # rotation of the transverse field across an Alfven wave
│       ├── validate_inputs.py  # `ensure_*` checks for user inputs
│       ├── riemann_types.py  # the problem, the solved fan and its waves, and the checks they run when built
│       ├── exact_solution.py  # coupled 7-wave root-find and snapshot sampling; the main entry point
│       ├── finite_volume_solution.py  # second-order HLL scheme that evolves the same problem on a grid
│       └── reference_problems.py  # published test problems, ready to solve
├── dev/
│   └── probe_robustness.py  # tallies which of 111 problems solve, and why the rest fail
├── demos/
│   ├── demo_accuracy.py  # checks jump conditions and conservation for two solved problems
│   └── demo_riemann_vs_finite_volume.py  # plots the Riemann solution against the finite-volume scheme, per reference problem
├── gallery/
│   ├── riemann_vs_finite_volume_brio_wu.png
│   └── riemann_vs_finite_volume_ryu_jones_2a.png
├── utests/  # unit tests, one file per src module, mirroring its folder
│   ├── waves/
│   │   └── test_*.py
│   └── test_*.py
├── pyproject.toml  # project metadata and dependencies
├── uv.lock  # lock file (used by uv to pin dependencies)
├── LICENSE  # terms of use and distribution
└── README.md  # this file
```

## References

- Brio, M. & Wu, C. C. (1988), J. Comput. Phys. 75, 400: the coplanar shock tube in `reference_problems`, used in the demo.
- Ryu, D. & Jones, T. W. (1995), ApJ 442, 228: the "2a" shock tube in `reference_problems`, used in the demo.
- Takahashi, K. & Yamada, S. (2012), J. Plasma Phys. 79, 335, doi:10.1017/S0022377812001006: the regular and non-regular solutions of Brio-Wu.
- Torrilhon, M. (2003), J. Comput. Phys. 192, 73, doi:10.1016/S0021-9991(03)00347-4: why finite-volume schemes converge to a different solution than the regular one for coplanar problems.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
