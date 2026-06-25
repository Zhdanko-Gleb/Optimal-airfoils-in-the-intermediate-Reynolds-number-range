# Optimal airfoils in the intermediate Reynolds number range

Solver and optimization code accompanying the paper

> **Optimal airfoils in the intermediate Reynolds number range**
> Gleb Zhdanko and Dmitry Kolomenskiy, Skolkovo Institute of Science and
> Technology, 2026.

The study searches for airfoil shapes and angles of attack that maximize
aerodynamic performance — the glide ratio C_L/C_D and the endurance factor
C_L^(3/2)/C_D — in the underexplored **intermediate Reynolds-number regime**
(Re ≈ 1–3000), relevant to small animals and miniature vehicles. Flow is modeled
as two-dimensional, steady, incompressible, laminar Navier–Stokes around
**Joukowski airfoils** (and, more generally, airfoils with adjustable maximum-
camber position via the **Wegmann** map). Equation and section numbers in the
code comments refer to this paper.

## Method in brief

- **Formulation.** Navier–Stokes in streamfunction–vorticity form (Eqs. 1–2),
  solved on a body-fitted grid built by a conformal map.
- **Geometry.** A two-stage conformal map sends a rectangular `(r, s)` grid to
  the airfoil exterior through an intermediate annulus (Sec. 2.1, Fig. 1). The
  Joukowski map is used by default (Sec. 2.3, Eq. 6); the Wegmann map (Sec. 2.4)
  adds control over the chordwise position of maximum camber.
- **Discretization.** Second-order finite differences on a 450×600 grid,
  periodic in the circumferential direction (Sec. 2.5).
- **Solver.** Damped Newton–Raphson with backtracking line search (Sec. 2.5,
  Appendix A, Eqs. 13–15). Low Re is seeded from a potential-flow solution;
  higher Re is reached by **continuation** through increasing Reynolds numbers.
- **Forces.** Lift and drag from surface pressure and wall shear (Eq. 11).

## Repository layout

### `SolverCode/` — core Joukowski solver (start here)

The clean, documented reference implementation behind the Joukowski-airfoil
results.

| File | Role |
|------|------|
| `setup_jouk.py` | Grid generation, Joukowski conformal map, derivative operators, and Newton-system assembly. |
| `solver_jouk_seq2_modified.py` | Newton solver with line search + Reynolds-number continuation driver. Runnable as a script. |
| `forces_new.py` | Surface pressure and aerodynamic force/coefficient reconstruction (Eq. 11). |
| `plotting.py` | Visualization of a saved solution (streamfunction, velocity, ΔCp, vorticity). |

### `SolverCodeWegmann/` — extended pipeline (Wegmann map + optimization)

A generalized variant using the **Wegmann** conformal map (Sec. 2.4) and **CST**
(Class-Shape Transformation) airfoil parametrisation, driven by a **CMA-ES**
optimizer and parallel parameter sweeps.

| File | Role |
|------|------|
| `wegmann_foil.py` | Conformal map from the unit circle to an arbitrary airfoil via Wegmann's iteration (Sec. 2.4, Eqs. 9–10). |
| `setup_theodorsen.py` | Same machinery as `setup_jouk.py` but with a series-form (Theodorsen) map. |
| `solver_jouk_seq2_modified.py`, `forces_new.py` | Adapted copies of the `SolverCode/` versions for this pipeline. |
| `cst_airfoil.py` | CST airfoil geometry in camber / half-thickness form (non-crossing by box constraint). |
| `parametrisation.py`, `cst_parametrisation.py` | CST Bernstein shape functions; the latter is an interactive slider GUI. |
| `run_map.py` | Driver building a target NACA-style profile (Eqs. 7–8) and computing its Wegmann map. |
| `cma_optimisation.py` | Parallel CMA-ES optimization over CST airfoils. |
| `parral_modified.py` | Parallel grid sweep over geometry/angle parameters. |
| `validate.py` | Validation of the conformal map against analytic cases (e.g. NACA, Joukowsky). |

## Quick start

Requirements (Python 3.14):

```bash
pip install numpy scipy matplotlib cma
```

Run the reference solver — edit the parameters in the `__main__` block of
`SolverCode/solver_jouk_seq2_modified.py` (Reynolds number, thickness, angle of
attack), then:

```bash
cd SolverCode
python solver_jouk_seq2_modified.py
```

This runs the Reynolds-number continuation up to the target `Re` and writes, per
Re level, into a `Results_*/Re_<n>/` folder:

- `psi_solution_*.npy`, `omega_solution_*.npy` — the converged fields,
- `coefficients_*.txt` — the lift and drag coefficients,
- (optionally) `data_<Re>.csv` — a log of parameters → C_L, C_D and their
  pressure/friction split, when `A_param`/`C_param` are passed.

Visualize a saved solution by editing the `np.load(...)` paths near the bottom
of `SolverCode/plotting.py` to point at your `Results_*` folder, then:

```bash
python plotting.py
```
## Data and citation

- Paper (preprint): [arXiv:2605.19468](https://arxiv.org/abs/2605.19468) ·
  doi:[10.48550/arXiv.2605.19468](https://doi.org/10.48550/arXiv.2605.19468)
- Datasets and supplementary material (including unsteady OpenFOAM checks):
  <https://osf.io/y4pr8>

If you use this code, please cite the paper (see `CITATION.cff`).

> **Equation numbering.** Equation, section, and appendix references in this
> README and in the code comments track the **arXiv version** (v2), which
> includes the linearization appendix (Appendix A, Eqs. 13–15). The journal
> version (*J. Fluid Mech.*, under review) omits this appendix and may number
> the remaining equations differently.
