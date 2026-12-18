# GSForge

**Grad–Shafranov equilibrium toolkit for tokamak boundary modelling.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-0.1%20research-orange.svg)

Rebuild a tokamak equilibrium from a reference **EFIT g-file** plus a **target profile table**,
and hand the four files JOREK needs at startup to the solver.

The reference g-file contributes the *plasma boundary contour*, the *divertor topology* and the
*shape of `FF'(psi)`*; the target table contributes `n_e(psi_N)`, `T_e(psi_N)`, `T_i(psi_N)` and
`p(psi_N)`. Everything else is solved, not copied. A second mode inverts the steady-state
energy and particle balance and answers a different question: **which `ZK_perp` / `D_perp`
actually hold that profile, given the heating power you intend to apply?**

Written by the repository owner together with two AI assistants — **Google Gemini** and
**DeepSeek** (see [Acknowledgements](#acknowledgements)).

---

## Contents

| | |
|---|---|
| [Install](#install) | three commands, no system packages |
| [Quick start](#quick-start) | rebuild an equilibrium from the bundled example target |
| [The reference case](#the-reference-case) | what the reference g-file is, and why it is not shipped |
| [Inputs](#inputs) | g-file and target-table formats |
| [Outputs](#outputs) | the four JOREK files and the two reports |
| [How the chain works](#how-the-chain-works-and-why-each-link-exists) | the five links, and the failure each one prevents |
| [Conventions that must not be guessed](#conventions-that-must-not-be-guessed) | normalisation and the model600 variable map |
| [Plasma current and FF'](#plasma-current-and-ff) | why `k` is not `Ip_target/Ip` |
| [Boundary geometry](#boundary-geometry-x-point-and-psi-at-the-axis) | X-point drift, `--edge-snap`, `--pin-axis-psi` |
| [Inverse transport](#inverse-transport-which-zk_perp--d_perp-keep-a-profile-steady) | the second mode |
| [The SOL tail](#the-sol-tail-what-should-t-be-at-the-separatrix) | the separatrix temperature, and why the profile must not be a cliff |
| [Command-line reference](#command-line-reference) | the three entry points |
| [Tests](#tests-the-eleven-rung-ladder) | the rung ladder and its measured output |
| [Limitations](#limitations-and-known-issues) | read this before trusting a number |
| [Contributing](#contributing) · [Citation](#citation) · [License](#license) | |

---

## What this is, and what it is not

It **is** a fixed-boundary Grad–Shafranov solver with a documented, tested path from
"here is the equilibrium I want" to "here is a JOREK case that starts".

It is **not** an equilibrium reconstruction code: it does not fit magnetic diagnostics, and it
does not try to reproduce the reference field. A g-file from a *free-boundary* EFIT reconstruction
is not a solution of the *fixed-boundary* problem, so "field matches the reference" is not a
meaningful pass criterion and is not attempted (see [Limitations](#limitations-and-known-issues)).

Status: research code, `0.x`, no API-stability promise. The physics conventions are pinned to
JOREK `model600` sources, with the exact file:line references kept in the code docstrings.

---

## Install

Requires Python 3.10+ (NumPy 2 / SciPy / a compiled `gmsh` extension).

```bash
git clone https://github.com/liuyiliang1/gsforge-jorek.git
cd gsforge-jorek
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .
```

`pip install -e .` installs the package and the two console scripts
`gsforge` and `gsforge-transport`. Running `python -m gsforge` works
identically without installing, as long as the repository root is on `sys.path`.

Dependencies (from `requirements.txt`): `numpy>=2.0`, `scipy>=1.10`, `gmsh>=4.11`,
`scikit-fem>=8.0`. Nothing else, and no system-level mesh library.
`h5py` is needed **only** by `tests/validate_against_real_run.py`.

> **Licence note on `gmsh`:** the `gmsh` Python wheel ships the GPL-licensed Gmsh SDK.
> This project's own code is MIT, but a *binary distribution* that bundles `gmsh` inherits GPL
> obligations. Installing `gmsh` at run time (as here) or shipping it separately avoids that.

---

## Quick start

A full rebuild needs a g-file, which is not shipped (see the next section). The mechanical
parts of the pipeline — profile writing, the inverse-transport round trip, the contour
oracle — run without one:

```bash
python -m gsforge --help
python tests/rung2_operator_order.py        # discretisation order, synthesises its own case
python tests/rung6_profile_files.py         # JOREK profile-file format, synthesises its own case
python tests/run_all.py                     # the whole ladder; rungs without a g-file print SKIP
```

With a g-file of your own:

```bash
python -m gsforge \
  --reference /path/to/your/gfile \
  --target    examples/synthetic_target.csv \
  --outdir    out/rebuild
```

`examples/synthetic_target.csv` is a 201-row *analytic* target table (`psi_N` 0 to 1) that ships
with the repository: `n_e = 9.0 x 10^19 m^-3` on axis falling as `sqrt(1 - 0.8 psi_N^2)`,
`T_e = 12 (1 - psi_N^2)^1.5 + 0.02 keV`, `T_i = 1.5 T_e`, axis pressure 433 kPa. None of it comes
from a specific machine -- it exists so the pipeline has a runnable example, not a measurement
(see [Data and redistribution](#data-and-redistribution)).

A run takes seconds to a minute on a laptop for the fixed-boundary mode; the free-boundary
exterior mode and `--verify-jorek` cost more (P2 meshes, coil feedback iterations).

---

## The reference case

The code was developed and validated on one in-house case, described here so that the numbers
quoted elsewhere in this README can be reproduced conceptually, and so that anyone pointing
the tool at their own machine knows which quantities were held fixed.

The source comments abbreviate this case as **EHL** — and the specific run as `EHL 3900` or
plain `3900`. Wherever a docstring or comment says "the EHL case", it means exactly the numbers
in the table below; no other device data is implied.

| quantity | value |
|---|---|
| equilibrium type | EFIT `g-file` (EQDSK standard), free-boundary reconstruction of an H-mode discharge |
| grid | `129 × 129`, `R = 0.40 … 2.50 m`, `Z = -2.80 … 2.80 m` |
| plasma current | 3.0 MA |
| toroidal field at the axis | 3.0 T |
| magnetic axis | `R_axis = 1.34794 m` (reference); the solver lands at `1.34339 m` |
| topology | double null (upper and lower X point) |
| separatrix, outer / inner midplane | `R = 1.8906 m` / `R = 0.4786 m` |
| LCFS area (shoelace, from the contour) | 2.606975 m² |
| axis pressure of the target | 590.47 kPa |
| SOL extension of the target table | `psi_N` 1.0 to 1.4 (`--sol-extension 0.4`, dimensionless -- not metres) |

**The g-file itself is not redistributed.** It is a machine-specific reconstruction owned by
the institution that produced it; the repository ships the *numbers above* and one analytic
example table, not the file. Bring your own g-file.

Two properties of this kind of g-file are worth knowing before you point the tool at one:

* **The header's `ssibry` is not always self-consistent with the `psirz` block.** On the
  in-house case the outer midplane point sits at `psi = -0.0479` while `ssibry = -0.1143`,
  which would label that point `psi_N = 1.124`; the X points are consistent to `1e-4`.
  Locating the separatrix from `ssibry` alone therefore moves the boundary by ~3.8 cm.
  The code takes the boundary from the contour level set, not from the header.
* **Values are in Wb/rad and the signs matter.** `psi` is negative at the axis and near zero
  at the boundary; `psi_N = (psi - psi_ax) / (psi_bnd - psi_ax)` is the only normalisation used
  internally.

---

## Inputs

### Reference g-file

Any EQDSK file readable by the built-in reader (`gsforge/gfile_io.py`): ASCII, the
usual 5-line header followed by `nh`-row `psirz` blocks and the 1-D `fpol` / `pres` / `ffprim`
/ `pprime` / `qpsi` arrays. `normal = .true.` (the `psirz` map is stored `[Z, R]` and the writer
emits the *normal* style JOREK's `get_eqdsk_style` expects; a transposed map reads fine and
is wrong everywhere — rung 1 exists for that).

Only three things are taken from it: the LCFS contour, the exterior topology (for the affine
mapping outside the LCFS), and the *shape* of `FF'`.

### Target profile table

`.csv`, `.tsv` or `.xlsx`; the extension decides the reader. One header line, optional leading
`#` comment lines.

| column | unit | used for |
|---|---|---|
| `psi_N` | — | the abscissa; must span 0 → 1 monotonically enough to differentiate |
| `ne_m3` | m^-3 | density profile → `jorek_density` |
| `Te_keV`, `Ti_keV` | keV | total temperature `T = T_e + T_i` → `jorek_temperature` |
| `p_kPa`, `p_Pa_derived` | kPa / Pa | cross-checks only; the solver uses `p = n T` |
| `R_cm` | cm | informational, not consumed |

Above `psi_N = 1` the profiles are held (or extended with the C1 SOL tail, see `--sol-*`) as
JOREK expects; density and temperature may **not** be left flat through the SOL, because flat
`T` past the separatrix means a badly wrong resistivity under `eta_T_dependent = .t.`
(rung 9 locks this: 30.0 eV held flat vs 5.17 eV measured is a 13.98× resistivity error).

---

## Outputs

```
out/rebuild/
├── eqdsk_new.dat        the Grad–Shafranov solution, same 129×129 grid as the reference
├── jorek_density        rho(psi_N)   on the n_ext abscissa JOREK uses
├── jorek_temperature    T(psi_N)     on the same abscissa
├── jorek_ffprime        FF'(psi_N)   on the same abscissa
├── rebuild_report.md    every number, every check, in reading order
└── rebuild.json         the same in machine-readable form
```

The three profile files are written in the format `read_num_profiles.f90` parses
(`n_ext` rows, strictly increasing abscissa, `FF'` negative in the core), because a format
error there is not a crash — it is a `STOP` ten minutes into a cluster job (rung 6).

---

## How the chain works (and why each link exists)

**1. reference g-file → LCFS contour → the GS domain.**
The domain is the `psi = psi_bnd` contour around the plasma, not a rectangle. On the in-house
case 67 % of a rectangular domain's nodes fall outside the LCFS while carrying real GS
sources, and no `(p, F)` pair can match that. Marching squares on the reference grid gives
the polygon; `--lc` sets the target mesh size (0.03 m on the reference case).

**2. target table → `p(psi_N)` → `p'(psi_N)` on the same abscissa.**
Differentiating an interpolant, not differentiating twice through a spline of a spline.

**3. solve `Delta* psi = mu0 R p' + FF'/R`** with `psi = psi_bnd` on the contour,
under-relaxed Picard at `alpha = 0.8`, `Delta_psi` **fixed** — it is an *input* in JOREK
(`equilibrium.f90:215-221` overwrites `delta_psi_GS` from `psi_bnd - psi_axis`; the plasma
current is the *output*).

**4. map back** — annotate the FEM field onto the original regular `(R, Z)` grid. Outside the
LCFS the default is the free-boundary delta-psi solve (`--exterior-mode free-boundary`); `--exterior-mode affine` instead affinely rescales the reference `psi`, which preserves the topology (X point, limiter)
bit for bit while changing only the value scale; JOREK reads the field for flux labels and
geometry, so building a vacuum solution there is unnecessary.

**5. profiles** — `rho` and `T` from the target table, `FF'` from the solve.

---

## Conventions that must not be guessed

Each of these was wrong at least once during development, and each one is a *silent* error:
the run looks plausible and the numbers are off by a factor of `~1e9` or `2`.

**JOREK normalisation, pinned against the JOREK Wiki `normalization.pdf`,
`models/constants.f90:17` and `diagnostics/mod_integrals3D.f90:2086,2357-2469`:**

| quantity | exact relation | verified on the in-house case |
|---|---|---|
| `t0` [s] | `sqrt(mu0 * central_mass * AMU * n0)`, `AMU = 1.660539040e-27` | `4.47730409e-7 s`, 0.00 % vs `h5/t_norm` |
| `P_code = ∫ S_T dV` | `(gamma - 1) * P_phys / q0`, `q0 = 1 / (mu0 * t0)` | 19.87 MW vs `h5/heat_src_tot_t` 19.98 MW (0.994) |
| `N_code = ∫ S_rho dV` | `Ndot_phys * t0 / n0` (no `gamma`) | 3.27e22 /s vs `h5/part_src_tot_t` 3.29e22 /s (0.994) |
| `D_SI` [m²/s] | `D_code / t0`, i.e. `D / sqrt(mu0 * rho0)` | exact |
| `chi_SI` [m²/s] | `ZK_prof / ((gamma - 1) * rho * t0)` | exact |

The `gamma - 1` is not cosmetic: the pressure equation carries `gamma * P`, and a source
written for `T` is `(gamma - 1)` times smaller than the same source written for `p`.

**model600 restart-file variable map** (`models/model600/mod_model_settings.f90:59-60`):

| array index | variable | |
|---|---|---|
| `values[0]` | `psi` | **total** flux, not the perturbation |
| `values[4]` | `rho` | `var_rho = 5` |
| `values[5]` | `T` | `var_T = 6` — the **total** temperature, so `T_e = T_i = T/2` in a single-temperature run |

**Temperature unit:** `T[eV] = T_jorek / (e * MU0 * n_norm)` for the *total* temperature, and
`/ (2 * e * MU0 * n_norm)` for a single species (`particles/mod_project_particles.f90:1380`).

---

## Plasma current and FF'

`FF'` is the one profile nobody supplies, so it is the one degree of freedom left. It is
taken from the reference g-file **in shape** and rescaled by `k` so the resulting `Ip` lands
where you asked:

```
k = (Ip_target - Ip_p) / Ip_f          # only the FF' half responds to k
```

iterated twice, because the `psi` map shifts slightly. **The naive `Ip_target / Ip` is wrong
by a factor of two here** (measured split on the reference case: `p'` carries +2.42 MA,
`FF'` carries +0.58 MA).

If the required `k` is **negative**, the target pressure support cannot be carried at that
current with a positive `FF'`, and the code says so instead of shipping a reversed field.
Use `--current auto` to accept whatever `Ip` the target produces.

---

## Boundary geometry: X point and psi at the axis

A fixed-boundary solve fixes all three anchors only if you tell it to:

* **`--pin-axis-psi` (default on).** A constant offset is applied after the solve so that
  `psi` at the magnetic axis equals the reference value. Only gradients and `psi_N` enter the
  GS equation, so no flux surface moves; `psi_bnd` absorbs the difference in `Delta_psi`.
  `--no-pin-axis-psi` restores the old behaviour (`psi_bnd` pinned, `psi_ax` floating).
* **`--edge-snap W`.** Inside the LCFS, `psi` is blended towards the affine reference map
  over the outermost `W` metres (smoothstep). The LCFS polygon is built by marching squares
  and is therefore coarser than the FEM element near the saddle; without the blend the solved
  `psi = psi_bnd` level set drifts by about half a grid cell there and the X point moves with
  it. Measured: **9.5 mm at `W = 0`, 1.45 mm at `W = 0.10 m`**, with the bulk solution
  unchanged (`psi` rms vs the reference `3.384e-2` either way).

  This does **not** fix the axis `R`. In a fixed-boundary solve the axis has no independent
  degree of freedom; it follows from `p(psi)`, `FF'(psi)` and the boundary. After the
  derivative-convention fix the case lands at `R_axis = 1.34339 m` against `1.34794`
  (−4.55 mm); the identity test (feed the reference its own `p`) closes to −1.13 mm, so the
  residual is the target pressure being flatter than EFIT's (`p(0)/p(0.5) = 2.85` vs 4.00),
  which costs +0.63 MA at the same boundary.
* **`--ffprime-tilt T`** scales the `FF'` shape by `1 + T*(2 psi_N - 1)`, moving current from
  the core to the edge. It is a *weak* lever: 2.8 mm of axis per unit `T`, at the price of
  ~0.09 in `q0` and ~0.09 MA. `--current 3.0` is not reachable this way at all (the controller
  reverses `FF'` and `F^2` goes negative). Documented as a shape knob, not as a default path.

---

## Inverse transport: which `ZK_perp` / `D_perp` keep a profile steady?

The four files above describe an equilibrium; they do not say how much transport you need to
*hold* it. `gsforge.transport_inverse` answers that: given the target
`rho(psi_N)`, `T(psi_N)` and the total heating power, it integrates the steady,
flux-surface-averaged balance and writes the two JOREK profile files for `zk_perp_file` /
`d_perp_file`, plus the matching namelist source amplitudes.

```bash
python -m gsforge.transport_inverse \
  --gfile <g-file> --rho <jorek_density> --temp <jorek_temperature> \
  --power-MW 20 --part-total 3.3e22 --central-mass 1 --outdir out/inverse
```

In `model600` (`models/model600/mod_elt_matrix_fft.f90:1654-1660,2002-2025`) both
perpendicular diffusion terms are **conservative divergences**
`div(D_prof grad_perp rho)` and `div(ZK_prof grad_perp T)`, so Gauss's theorem is exact even
for radially varying coefficients:

```
ZK_prof(psi) = Q_tot_code(psi) / [ V'(psi) <|grad psi|^2>(psi) |dT/dpsi| ]
D_prof(psi)  = N_tot_code(psi) / [ V'(psi) <|grad psi|^2>(psi) |d rho/dpsi| ]
```

Useful options:

* **Composite deposition** — `--heat-gauss-frac` or `--heat-gauss-ratio` (with
  `--heat-gauss-psin`, `--heat-gauss-sig`) matches JOREK's `heatsource` (tanh) + `heatsource_gauss`
  combination; source integrals are normalised strictly inside the LCFS (`--dep-xmax 1.0`).
* **FEM geometry** — `--jorek-h5` evaluates `V'`, `<|grad psi|^2>`, `L_r` and the surface
  averages on the JOREK finite-element mesh (cubic Hermite dofs from `jorek*.h5`, 5x5 Gauss per
  element, coarea histogram with a psi_N Gaussian kernel) instead of the EQDSK raster, so a
  pedestal 0.03 wide in psi_N is no longer sampled through the 129x129 g-file grid. The
  confined-core gate defaults to the band between the two X points found on the mesh (the
  double-null private-flux region sits outside them and would otherwise be counted); rung 12
  checks it against the EQDSK geometry and end-to-end against `invert()`.
* **Ohmic heating** — `--eta-ohmic <code eta>` adds JOREK's `(gamma-1) * eta(T) * <(j/R)^2>`
  term to the steady energy balance.
* **Density-weighted `ZK_perp`** — on by default (`--zk-times-density`, `/ --no-zk-times-density`
  to opt out), because that is how the production namelists run it: with
  `use_zkperp_times_density = .true.` JOREK multiplies the namelist `ZK_perp` by the normalised
  density, so the file holds `ZK_prof / max(rho, --zk-density-floor)` and the *physical* χ stays
  the profile you asked for. Flip it off and the same χ needs `ZK_prof` itself.
* **Two unit systems per coefficient** — `zkperp.dat` / `dperp.dat` are JOREK code units (what
  `zk_perp_file` / `d_perp_file` read); `zkperp_SI.dat` / `dperp_SI.dat` are the same profiles in
  m^2/s (`chi = ZK * gamma0/(gamma-1)`, `D = D_perp * gamma0`, `gamma0 = R0 v0 = 2.2335e6 m^2/s`
  for a 1 m, 1 T normalisation). Compare the SI table with experiment; paste the code table into JOREK.
* **Smoothing** — a Whittaker smoother on `log(y)`; `--smooth-lam 0` auto-selects from the
  second-difference noise estimate, `--no-smooth` keeps raw pointwise values. Beyond
  `--xn-valid-max` (default 0.92) the last resolved value is held out to `--xn-out-max` (default 1.8).
* **Pedestal-only `D` control** — `--d-ped-scale` (default `1.0`, disabled) multiplies `D_perp`
  independently of `chi` inside `--d-ped-range LO HI` (default `0.90 0.98`). The edges use a
  C2 quintic ramp of width `--d-ped-sig` (default `0.01`) outside the plateau, so the profile
  and its first two derivatives stay continuous. The multiplier is applied after `--d-from-zk`
  and before `--sol-d`, leaving the SOL plateau unchanged. With the default scale the
  arithmetic is skipped and `zkperp.dat` / `dperp.dat` are byte-identical to the unmodified code.
* **Read-only two-point diagnostic** — `--two-point-geometry <json>` reads measured
  `n_sep_m3`, `L_parallel_m` and `A_parallel_m2` from this case and adds a `two_point` block
  to the report, using the run's own `P_ext_MW + P_ohm_MW` (never a hard-coded power).

The round trip is tested: forward-solve a constant `ZK`, invert it back, recover `2.5e-3`.

---

## The SOL tail: what should `T` be at the separatrix?

The inverse solver is only as good as the profile it is handed. A target profile that holds
`T = 1e-4` (code units, ~2.6 eV at `central_density = 0.96067`) from `psi_N ~ 1.01` outward is
a **cliff, not a gradient**: no 20 MW SOL crosses a 2.6 eV boundary layer, and the inversion
answers the cliff with the only coefficients it can — a 100 m²/s plateau and a value five times
lower just inside it, a 293× jump inside 1–2 cm. That is an ill-posed target, not a transport
coefficient.

`gsforge.two_point` supplies the missing number and writes it in:

```bash
# 1. what the separatrix temperature should be (coupled conduction + pressure + sheath)
python -m gsforge.two_point --q 50,100,200,400 --L 15 --gas h

# 2. replace the SOL segment of jorek_temperature with a decay tail at that value
python -m gsforge.two_point --profile jorek_temperature --tsep 63 \
  --lambda-cm 1.5 --amin 0.6801 --central-density 0.96067 --out jorek_temperature_new

# 3. check what a profile actually says, in eV and in log-slope
python -m gsforge.two_point --report jorek_temperature --central-density 0.96067
```

The model solves, simultaneously,

```
T_u^{7/2} = T_t^{7/2} + (7/2) q_par L_par / kappa0e       electron conduction
n_u T_u   = 2 n_t T_t                                    total pressure conserved
q_par     = gamma n_t e T_t c_s                          sheath, c_s = sqrt(2 e T_t / m_i)
```

**Do not drop `T_t^{7/2}`.** In the regime that matters (`n_u = 1.4e19`, `q_par >= 50 MW/m²`)
the SOL is sheath limited, and the conduction-only shortcut
`T_u = (3.5 q_par L_par / kappa0)^{2/7}` underestimates `T_u` by **1.4–3.0×**
(56/68/83/101 eV instead of 78/121/190/300 eV for deuterium at `L_par = 15–20 m`).
Hydrogen runs ~20 % cooler than deuterium at the same flux, and that is the EHL case
(`central_mass = 1`), so quote the gas.

`build_sol_tail` returns the base profile **bitwise unchanged** below `--psi-join` (default
`0.97`), blends a smoothstep handover up to `psi_N = 1`, and then follows
`T_sep * exp(-(psi_N - 1) / (lambda_T / a_min))` down to a *soft* floor (a p-norm max, so the
log-slope stays continuous where the tail meets the floor — a hard floor there recreates the very
kink this exists to remove). The function asserts the result is finite, positive and monotone
past the junction; rung 11 pins all of it.

What it does **not** fix: the pedestal *ratio* inside `psi_N < 1`, because that ratio is not a fault.
A temperature pedestal collapsing 55× from 3.4 keV at `psi_N = 0.95` to 63 eV at `psi_N = 1.00`
is ordinary: `T_sep` is pinned by parallel conduction (the model above puts it at 60-240 eV and
depends on `q_par` only as `~q^{2/7}`), while `T_ped` grows with heating, so 10-50× is the
normal high-power regime. (The 2-5× figure people quote belongs to the **density** pedestal.)
What *is* artificial is the segment after it: the old target held the `1e-4` code floor from
`psi_N ~ 1.0125` outward, so `kappa_par ~ T^{5/2}` fell another `24^{2.5} = 2.8e3` inside two
grid cells on top of the physical pedestal drop. The tail replaces that segment; it does not
and should not flatten the pedestal.

---

## Bootstrap current (`--ffprime-mode sauter-bootstrap`)

This branch builds `<j>(psi_N) = j_bs + c_oh * j_oh` on **every** Picard pass:

* `j_bs` is the Sauter (1999) bootstrap current, evaluated on the current
  iterate's flux surfaces (`gsforge.bootstrap.flux_surface_metrics` supplies
  `<B>`, `<B^2>`, `<1/R>`, `q`, `ft`, `eps`, `dA/dpsi`).  Its coefficients
  `L31/L32/L34/alpha` are pinned against JOREK's compiled Fortran in rung 10.
* `j_oh` carries the rest of the plasma current.  A constant loop voltage drives
  it through the **neoclassical** conductivity, `j_oh ∝ sigma_neo F <1/R^2>_V`
  (`gsforge.bootstrap.sauter_sigma_neo`, Sauter 1999 Eq. 18); the trapped
  fraction peaks near mid-radius, so `sigma_neo` there is only ~0.3-0.45 of
  Spitzer and the ohmic current concentrates towards the axis.  Using the bare
  `T_e^{3/2}` shape instead spreads it too wide and leaves the axis under-fed:
  measured on the EHL new-grid equilibrium, `q0` came out 1.34 instead of 1.07
  for the same total current.  Only the amplitude `c_oh` is free, and it follows
  from requiring the total to carry the requested `Ip`.  `--ohmic-model flat`
  spreads it evenly instead (diagnostic only).
* `--tite-mode` decides which temperatures drive the fits: the table's own
  `T_e`/`T_i` (`table`) or `T = (T_e + T_i)/2` (`equal`, the default, which is
  what a single-temperature JOREK run can represent).

The report gains a `bootstrap` block (`I_bs_MA`, `I_oh_MA`, `I_ps_MA`, `f_bs`,
`c_oh`, `j_bs_peak_MA_m2`, `j_bs_peak_psi_n`, `j_axis_MA_m2`,
`j_mid_in_MA_m2`, `j_mid_out_MA_m2`, and a per-pass `f_bs_history`).  The
midplane values are the true HFS/LFS crossings `R_in`/`R_out` fed into
`j(R) = -R p' + (<j> + <R> p')/(<1/R> R)`; at the axis this collapses to `<j>`
exactly (rung 10 pins that).  `I_ps_MA` is the Pfirsch-Schlueter net current --
**diagnostic only**: the equilibrium already contains it once `FF'` is inverted
from `<j_phi>`, so adding it to the target double-counts it (measured: `q0`
1.1503 -> 1.2458 when it was added).  Two unit conventions matter: temperature
*gradients* enter `sauter_bootstrap` in **joules** per (Wb/rad), and `pprime`
stays in the engine's per-`psi_N` convention (`gs_engine.assemble_load` divides
by `dpsi` itself).

## Command-line reference

### `python -m gsforge` (equilibrium rebuild)

Required: `--reference`, `--target`, `--outdir`.

| option | meaning |
|---|---|
| `--reference PATH` | reference g-file; supplies the contour, topology and `FF'` shape |
| `--target PATH` | target profile table (`.csv` / `.tsv` / `.xlsx`) |
| `--outdir DIR` | where the four JOREK files and the two reports go |
| `--lc METRES` | target mesh size (`0.03` on the reference case) |
| `--edge-snap METRES` | blend width near the LCFS for X-point placement (`0.10` recommended) |
| `--pin-axis-psi` / `--no-pin-axis-psi` | pin `psi_ax` (default) or `psi_bnd` |
| `--current MA` | `auto`, a number, or the reference value; see [Plasma current](#plasma-current-and-ff) |
| `--ffprime-mode {reference,jshape-ref,jshape-target,sauter-bootstrap,file}` | how `FF'` is obtained (`jshape-target` inverts a `<j>(psi_N)` column taken from the target table; `sauter-bootstrap` builds `j = j_bs(Sauter) + j_oh`, see below) |
| `--ffprime-file PATH` | `FF'(psi_N)` when `--ffprime-mode file` |
| `--jshape-file PATH` | target table carrying the current-profile column when `--ffprime-mode jshape-target` (defaults to `--target`) |
| `--jshape-fallback {jshape-ref,sauter-bootstrap}` | what `jshape-target` falls back to when the table has no current column (default `jshape-ref`) |
| `--bs-scale F` | multiply the Sauter bootstrap current (default `1.0`; a debug lever, not a physics knob) |
| `--zeff F` | effective charge for the Sauter fits (default `1.0`, matching JOREK's hard-coded `ZZ = 1`) |
| `--ohmic-model {spitzer,flat}` | shape of the ohmic part: neoclassical (`sigma_neo F <1/R^2>`, default) or evenly spread (diagnostic only) |
| `--tite-mode {table,equal}` | temperatures driving the Sauter fits: the table's own `T_e`/`T_i` (default) or the single-fluid `T = (T_e+T_i)/2`, which is what `with_TiTe = .false.` can represent |
| `--bs-psin-cutoff F` | taper the bootstrap current to zero beyond this `psi_N` (`1.0` = no cut, the default; JOREK's own `0.95` would cut a pedestal-top bump) |
| `--ffprime-axis-smooth F` | core smoothing of the `FF'` shape |
| `--ffprime-tilt T` | core↔edge current tilt (weak lever, see above) |
| `--exterior-mode {free-boundary,ip-affine,affine}` | how the region outside the LCFS is filled |
| `--fb-lc`, `--fb-iters`, `--fb-lam`, `--wall-file`, `--strike-weight` | free-boundary exterior: P2 mesh size, coil-feedback iterations, Tikhonov regularisation, wall geometry, strike-point weighting |
| `--f-anchor {edge,axis}` | which side `F` is anchored to |
| `--verify-jorek` | run an independent full-wall P2 JOREK-like GS check afterwards |
| `--alpha` | Picard relaxation factor (`0.8`) |
| `--psi-max`, `--n-psi` | upper `psi_N` of the profile files and the sampling density in `[0,1]` |
| `--sol-extension`, `--sol-rho-floor`, `--sol-rho-width`, `--sol-T-floor`, `--sol-T-width` | C1 SOL tail past `psi_N = 1` |
| `--central-density` | `central_density` matching the namelist (default 0.96067 for the reference case) |

`--target` accepts `.csv`, `.tsv` and `.xlsx`. The workbook reader uses only the
standard library (no pandas, no openpyxl); a missing shared-string table or a
non-`.xlsx` suffix falls through to the text readers.

With `--ffprime-mode jshape-target` the current profile is taken from the
target table itself: the column is matched by name (`j_tor`, `currdens`,
`j_parallel`, `j(a/m2)`, ...), and an unnamed trailing column (the 8th column of
the in-house workbook) is used when no name matches. If the table has no such
column the run falls back to `jshape-ref` and records
`solve.ffprime_mode_requested` / `solve.ffprime_mode_effective` in
`rebuild.json`.

### `python -m gsforge.transport_inverse`

| option | meaning |
|---|---|
| `--gfile`, `--rho`, `--temp`, `--outdir` | inputs and outputs (`--gfile` optional if `--jorek-h5` is given) |
| `--jorek-h5`, `--jorek-psi-axis`, `--jorek-psi-bnd`, `--jorek-z-window`, `--jorek-n-gauss`, `--jorek-kde-bw` | flux-surface geometry on the JOREK finite-element mesh (cubic Hermite, 5x5 Gauss, coarea V'(psi_N) with a psi_N Gaussian kernel; default topology gate = between the two X points found on the mesh). `--eta-ohmic` still needs `--gfile` |
| `--power-MW`, `--part-total`, `--central-mass` | total heating power, particle throughput, `central_mass` in AMU |
| `--eta-ohmic` | add Ohmic heating at the given code `eta` |
| `--heat-gauss-frac` / `--heat-gauss-ratio`, `--heat-gauss-psin`, `--heat-gauss-sig` | Gaussian part of the deposition |
| `--zk-times-density` (default), `--zk-density-floor` | divide by `rho` for `use_zkperp_times_density = .true.` |
| `--smooth-lam`, `--no-smooth`, `--xn-valid-max`, `--xn-out-max` | smoothing and out-of-range holding |
| `--dep-xmax` | outermost `psi_N` that receives deposition |

Run either module with `--help` for the authoritative option list.

### Profile deviation against the true target

`gsforge.profile_deviation` compares outer (LFS) and inner (HFS) postproc frames with the
actual target files, never with step 0 and never after averaging the two sides:

```bash
python -m gsforge.profile_deviation \
  --rho-target jorek_density --temp-target jorek_temperature \
  --outer "data/exprs_outer-midplane_s*.dat" \
  --inner "data/exprs_inner-midplane_s*.dat" \
  --central-density 0.96067 --json-out deviation.json --csv-out deviation.csv
```

The four default bands are core `< 0.90`, pedestal `0.90–0.98`, separatrix `0.98–1.02`
and SOL `> 1.02` (change with `--band-edges`). Each band reports the median signed relative
deviation `(frame-target)/target`, its mean absolute value and maximum absolute deviation.
Consecutive frames are also converted to per-100-step rates; `decay_ratio_mae` is the current
absolute MAE rate divided by the previous one (below 1 means the relaxation is slowing).
Postproc nodes outside the target file's `psi_N` range are excluded and counted in
`frames[].excluded_outside_target` rather than extrapolated.

### `python -m gsforge.two_point`

| option | meaning |
|---|---|
| `--q`, `--L`, `--n` | parallel flux at the target [MW/m²] (comma list), connection length [m], upstream density [m⁻³] |
| `--gas`, `--kappa0`, `--gamma` | ion mass (h/d/t), Spitzer conductivity, sheath transmission coefficient |
| `--profile`, `--out` | read a `jorek_temperature`, write the retailed one |
| `--tsep`, `--lambda-cm`, `--amin` | separatrix electron temperature [eV], decay length, minor radius |
| `--central-density` | sets the eV-per-code-unit factor (`const.t_norm_eV_per_unit_electron`) |
| `--psi-join`, `--floor-ev` | where the smoothstep handover starts/ends, and the soft floor |
| `--report` | print `T_eV` and `dlnT/dpsi` at a few `psi_N` values, read-only |
| `--case-report` | read `P_ext_MW`, `P_ohm_MW` from a `transport_inverse.json` for a read-only case diagnostic |
| `--n-sep`, `--n-sep-from` | measured upstream density [m⁻³], or take `ne` at `Psi_N=1.0` (and `Te` if `--tsep-observed` is absent) from a postproc file |
| `--L-par`, `--A-par`, `--power-fraction` | measured connection length [m], total parallel exhaust area [m²], fraction of `P_ext+P_ohm` entering the SOL |
| `--tsep-observed`, `--json-out` | optional measured separatrix electron temperature [eV] and diagnostic JSON |

Run either module with `--help` for the authoritative option list.

---

## Tests: the fourteen-rung ladder

```bash
python tests/run_all.py --reference <g-file>        # the full ladder
python tests/run_all.py --reference <g-file> --quick  # skip rungs 2 and 5
```

Each rung pins one link in the chain, so a failure names the broken link instead of saying
"the equilibrium is off":

| rung | what it pins | without it |
|---|---|---|
| 1 | g-file read/write round trip, `psirz` is `[Z, R]`, the writer emits the *normal* style `get_eqdsk_style` demands | a transposed map, or a reader JOREK never picks, looks fine and is wrong everywhere |
| 2 | `Delta*` converges on a manufactured solution | dropping the two `1/R` factors still yields a smooth, plausible, wrong answer |
| 3 | the level contour that defines the domain matches a matplotlib oracle | a ring stitched across the double-null X point solves on the wrong region |
| 4 | `dpr` / `df2` / `T = p * mu0 / rho` conventions | all four were wrong at least once; the factor is `~1e9`, not 2 |
| 5 | a real fixed-boundary solve closes | the only rung exercising Picard, Dirichlet elimination and `q` |
| 6 | the three profile files satisfy `read_num_profiles.f90` | JOREK `STOP`s ten minutes into a cluster job |
| 7 | the inverted `ZK_perp`/`D_perp` close a round trip (forward-solve a constant `ZK`, invert it back: `2.5e-3`), and the written files satisfy `check_num_prof` | a lost `3/2` or a stray `rho` in the flux-surface balance is wrong by 2–7× and looks plausible |
| 8 | end-to-end: `jorek_ffprime / eqdsk_new.df2 = 1.0`, `F(1) = F_vac`, `eqdsk_new` X-point `< 0.5 mm`, independent full-wall P2 JOREK-like GS X-point drift `< 1.5 mm` | a missing `/dpsi` in `jorek_ffprime`, or an exterior surface-current sheet, shifts X-points by tens to hundreds of mm once JOREK solves GS |
| 9 | surface statistics close on the LCFS area (`0.3 %`) and the SOL tails are C1 at `psi_N = 1` | pixel-binned shell areas overshot the LCFS area by 49.86 % and injected 67.0 mm RMS noise into `<R>`, which then fed `J_phi` inversion |
| 10 | the Sauter `L31` / `L34` / `L32` / `alpha` coefficients match JOREK's own `bootstrap_current` (compiled-Fortran oracle, 30 points, agreement `< 1e-12`), and `sauter_bootstrap` reproduces a 101-surface reference table for a **synthetic circular tokamak** (`tests/data/sauter_ref_synthetic.csv`, no device data) to `1e-9`, plus an `F -> -F` sign-invariance check; a fourth section checks `flux_surface_metrics` and `sauter_sigma_neo` against closed-form algebra on a circular flux function | a dropped `(1 - f_t)` factor or a swapped `Zeff` in one of the four sums shifts `I_bs` by tens of percent, and the equilibrium still closes and still looks smooth; a bad unit chain shifts it by a factor two while every intermediate quantity still looks plausible |
| 11 | the two-point model carries exactly the sheath flux it was given (`< 1e-8` relative), conserves `n_u T_u = 2 n_t T_t`, and its coupled `T_u` sits strictly above the conduction-only shortcut at 50–400 MW/m²; `build_sol_tail` leaves the base bitwise untouched below `psi_join`, is continuous at `psi_N = 1`, and softens the junction's worst log-slope below the cliff's own | the shortcut `T_u = (3.5 q L / kappa)^{2/7}` looks like a formula and lands in a report 1.4–3× low; a tail with a slope kink or a shifted core re-solves the equilibrium the run started from, without failing |

`test_encoding.py` runs inside rung 1 and is also callable alone: it fails on a BOM or on
double-encoded comment text — neither of which breaks a run, both of which make the docs
untrustworthy.

Rungs 1, 3, 4, 5, 7, 8 and 9 need `EQDSK_REF` (or `--reference`) pointing at a readable
g-file; rung 8 additionally needs a target table (default `examples/synthetic_target.csv`); rungs 2, 6 and 11
synthesise their own cases, and rung 10 reads only the shipped oracle table. A rung that cannot run exits with code `77` and prints `SKIP`,
and **`SKIP` is not `PASS`**: `run_all.py` maps `77` to `SKIP` and says so in its last line.

Measured on the reference g-file at `lc = 0.03`:

```
rung 1  PASS   normal=True normal_wall=True, round-trip rel 0.000e+00
rung 2  PASS   rel L2 2.6e-09 over lc 0.20 -> 0.025
rung 3  PASS   area rel 2.7e-15, 0/16641 cells on the wrong side
rung 4  PASS   dpr ratio -1.00000, df2 ratio -1.000000, T_axis 0.710111
rung 5  PASS   Ip 3.0030 vs 3.0000 MA, rms(psi_N) 5.7e-4, q within 1.4%
rung 6  PASS   193 rows, strictly monotonic, ffprime negative in the core
```

A rung 2 note worth keeping: the observed rates are 3.9 / 6.0 / 4.3, not 2.0. That is
super-convergence, not a better operator — the manufactured field is cubic and P1 triangles
resolve it almost exactly, so the residual comes from higher-order terms. The assertion is
`rate > 1.8`, which rules out a first-order mistake (the shape of a missing `1/R`), and
deliberately does not claim the exact order.

---

## Validation status

* Against JOREK `model600` sources: every convention in
  [Conventions](#conventions-that-must-not-be-guessed) carries its `file:line` in the code.
* Against a live JOREK `model600` restart file of the in-house case (manual script,
  `tests/validate_against_real_run.py`, needs `h5py` and `JOREK_RUN_DIR`): `Norm(central_density,
  central_mass)` reproduces `h5/t_norm`; the namelist composite source integrates to
  19.87 MW vs 19.98 MW measured and 3.27e22 /s vs 3.29e22 /s.
* Against the downstream JOREK run: the rebuilt package starts and runs; the profile files
  load without `STOP`.
* Against an independent implementation of the same Sauter formulas (a separate prototype
  that builds its geometry by contour integration rather than field-line stepping):
  `sauter_bootstrap` agrees on `⟨j_bs·B⟩`, `j_tor` and `I_bs` to `2e-14` on the three
  reference equilibria used for the stage-1 figure (3900 `I_bs = 1.6685 MA`, TEQ
  `1.1828 MA`, v7_excel `1.6563 MA`).  No bootstrap option is wired into `rebuild.py`:
  the module is importable, tested, and inert until stage 2 connects it.
* `flux_surface_metrics` against the same independent prototype: on the real 3900
  X-point equilibrium the twelve surface metrics (`dA/dpsi`, `dV/dpsi`, `B_avg`,
  `B2_avg`, `q_calc`, `q_eq`, `f_t`, `eps`, `R0_geom`, `R_A`, `1/R_A`, `1/R^2`)
  and `a_lcfs` agree to **2.6e-16** -- i.e. the two implementations are
  indistinguishable in double precision.
* The integration weights themselves are checked without any oracle: for a
  circular flux function `psi = ((R-R0)^2 + Z^2)/a^2` nine of those metrics have
  closed forms, and rung 10 reproduces them to `5e-5` (`dA/dpsi = pi a^2`,
  `dV/dpsi = 2 pi^2 R0 r/|grad psi|`, `B_avg = sqrt(F^2+|grad psi|^2)/R0`, ...).
  `sauter_sigma_neo` returns the Spitzer value to `1e-12` when `f_t = 0`.
* The dict returned by `flux_surface_metrics` is a drop-in `geom` for both consumers:
  it carries `q` (set to `q_calc`), keeps `R_ax` exactly as the caller passed it, uses the
  analytic axis limit for the `psi_N = 0` level, and fills any level whose contour failed
  to close by interpolating from its neighbours -- so a Picard loop can chain
  metrics -> `sauter_bootstrap` -> `sauter_sigma_neo` without reshaping anything.

**What is *not* claimed:** that the rebuilt equilibrium reproduces the reference field to
some tolerance (impossible, different problem), that it is converged in mesh size beyond the
`lc` values in the ladder, or that it has been validated on any machine other than the one
case in [The reference case](#the-reference-case).

---

## Limitations and known issues

* **A g-file from a free-boundary EFIT code is not a fixed-boundary solution.** The reference
  supplies the *contour* and the *topology*; its profiles are not reused.
* **The target table must be monotonic enough to differentiate.** Flat or non-monotonic
  `psi_N` columns are rejected rather than silently smoothed.
* **The `Ip` your target produces may differ from the reference.** That is the point — it is
  reported, not rescaled. See [Plasma current](#plasma-current-and-ff) for what a negative
  `k` means.
* **Single temperature only.** `model600` with `with_TiTe = .false.` stores one temperature,
  so `T_e = T_i` inside JOREK even if your table has `T_i = 1.5 T_e`; the *total* `T` is
  what is preserved. A `T_i / T_e` split cannot be represented by this file set.
* **The exterior of the LCFS is not a vacuum solution.** It is an affine rescaling of the
  reference `psi` (topology preserved, values scaled). `--exterior-mode free-boundary`
  replaces it with a real solve at a large cost in mesh and iterations.
* **`_surface_stats` shell areas must be checked** whenever the contour changes: rung 9's
  `0.3 %` closure is the gate, and a 49.86 % overshoot once passed unnoticed into `J_phi`.
* Windows is the reference platform; POSIX is untested but nothing in the code is
  platform-specific except the shell helpers.

---

## Repository layout

```
gsforge/
  const.py             physical constants and the normalisation factors
  gfile_io.py          EQDSK reader/writer (normal-vs-wall style, BOM-safe)
  contour.py           LCFS contour extraction (marching squares + shoelace area)
  gs_engine.py         the Grad–Shafranov operator, conventions, `dpr`/`df2`
  gs_fem.py            P1/P2 FEM assembly and the Dirichlet solve
  rebuild.py           the end-to-end chain (CLI `python -m gsforge`)
  free_boundary.py     virtual-coil least-squares feedback for the exterior mode
  profiles.py          `jorek_density` / `jorek_temperature` / `jorek_ffprime` writers
  make_jorek_inputs.py assemble a complete JOREK input directory
  transport_inverse.py inverse steady-state transport (CLI)
  two_point.py       coupled two-point model + jorek_temperature SOL tail (CLI)
  bootstrap.py         Sauter bootstrap current, ported from JOREK's Fortran
tests/                 the ten-rung ladder, encoding test, manual JOREK validation
tests/data/            the compiled-Fortran coefficient oracle used by rung 10
examples/              an analytic target table -- no device data ships here
```

---

## Contributing

Issues and pull requests are welcome, especially:

* a **g-file** you can legally share, so the ladder can run on a second machine;
* a machine where `--exterior-mode free-boundary` disagrees with your own GS solver;
* a failed `check_num_prof` / `read_num_profiles.f90` parse.

Please run `python tests/run_all.py` before opening a PR, and keep the `file:line` references
when you touch a convention — those comments are the only thing preventing a silent
re-derivation error later. See `CONTRIBUTING.md` for the short version.

---

## Data and redistribution

* **The reference g-file is not in this repository and will not be added.** It is
  machine-specific reconstruction data owned by the institution that produced it.
  **No profile table derived from a specific machine ships here either.** `examples/synthetic_target.csv` is an analytic table, included only so the pipeline has a runnable example; bring your own target table in the same columns.
* **Datasets produced by this code are not committed.** `.gitignore` carries the note
  *"NEVER commit a solved equilibrium, it is data not code"* — outputs belong in a run
  directory, not in git.
* Code is MIT; see [License](#license) and the `gmsh` note under [Install](#install).

---

## Citation

If this code contributes to a publication, cite the repository (`CITATION.cff` is
machine-readable and GitHub renders a "Cite this repository" button):

```bibtex
@software{gsforge,
  title  = {gsforge: rebuild a JOREK equilibrium from an EFIT g-file and a target profile table},
  author = {Liu, Yiliang},
  year   = {2026},
  url    = {https://github.com/liuyiliang1/gsforge-jorek},
  note   = {Developed in collaboration with the AI assistants Google Gemini and DeepSeek}
}
```

---

## Acknowledgements

The implementation in this repository was produced in an iterative collaboration between the
repository owner and two large-language-model assistants:

* **Google Gemini** — independent re-derivations, alternative implementations, and
  adversarial review of results (it repeatedly found real bugs by re-computing a quantity
  a second way).
* **DeepSeek** — code generation, the JOREK source pinning, and running the validation ladder.

Both assistants wrote code that is in this repository. Neither is an author of record; the
repository owner specified the physics targets, reviewed every decision, and takes
responsibility for the content.

Physics conventions and validation numbers lean on the **JOREK** code base
(<https://github.com/iterorganization/JOREK>) and its Wiki, in particular `models/`,
`communication/eqdsk2jorek.f90`, `communication/mod_export_restart.f90` and
`diagnostics/mod_integrals3D.f90`. They are the authority whenever this README and the code
disagree.

---

## License

MIT — see [`LICENSE`](LICENSE).

Copyright (c) 2026 Yiliang Liu
