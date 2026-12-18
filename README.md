# MHDRiemannSolver (`aegir`; god of the sea)

The Riemann problem asks how a fluid evolves when two uniform states meet at a discontinuity. In ideal MHD, the Riemann solution describes how waves propagate away from the discontinuity and affect the density, velocity, magnetic field and pressure of the fluid. This problem is a standard test for MHD codes, but solving it exactly requires implicit methods, which are often too expensive for finite-volume (Godunov-based) codes to do at every cell face, so they use an approximate Riemann solver instead. `aegir` provides an implementation that solves the Riemann problem exactly, and offers a convenient interface for configuring different problems. It solves problems with a nonzero normal magnetic field, where the solution has the standard seven waves, and for coplanar problems such as Brio-Wu it gives the regular solution.

## Getting set up

Clone the repository and install the library with [uv](https://docs.astral.sh/uv/):

```bash
git clone git@github.com:AstroKriel/MHDRiemannSolver.git
cd MHDRiemannSolver
uv sync
```

To also install what the example needs (matplotlib, [jormi](https://github.com/AstroKriel/PythonHelpers), and numba, which compiles the finite-volume scheme), use:

```bash
uv sync --group demo
```

## Quick start

### Running the example

```bash
uv run demos/demo_riemann_vs_finite_volume.py
```

This plots the Riemann solution (red) to the Brio & Wu (1988) shock tube against the simple finite-volume scheme that comes with `aegir` (blue), and makes the same comparison for the Ryu & Jones (1995) "2a" shock tube (`gallery/riemann_vs_finite_volume_ryu_jones_2a.png`).

<div align="center">
  <img src="https://raw.githubusercontent.com/AstroKriel/MHDRiemannSolver/refs/heads/main/gallery/riemann_vs_finite_volume_brio_wu.png" width="85%" />
</div>

> **Note:** just left of the contact wave (`x_0 - x_discontinuity ~ 0.06`), the finite-volume and Riemann solutions differ in their shape. This is because the transverse magnetic field is coplanar, so the ideal equations can have more than one solution (Takahashi & Yamada 2012). `aegir` only supports the regular solution, where a rotational discontinuity flips the direction of the field, and this yields the small dip that you can see in `u_1` (and in `b_1` and `e_tot`). For more detail on why finite-volume schemes find a different solution, see Torrilhon (2003).

### Using the interface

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

Every solve targets a relative accuracy of `1e-10` (`mhd_state.SOLUTION_RELATIVE_TOLERANCE`). `RiemannProblem` raises `NotImplementedError` for a zero normal magnetic field, and `solve_riemann_problem` raises `RuntimeError` when it cannot find a solution, or when the one it finds is not physical.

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
