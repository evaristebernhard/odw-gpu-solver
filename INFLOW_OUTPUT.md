# Inflow and snapshots for the 2D and 3D solvers

The 2D and 3D solvers share the same profile options. Run `make -j2 gpu` to rebuild the CUDA programs.

```sh
./odw2d_gpu --dx 32e-6 --tend 5e-6 --snap 5e-6 \
    --inflow_phi_y0 1.2 --inflow_phi_y1 0.6 \
    --inflow_unsteady sin --inflow_freq 2e5 --inflow_p_amp 0.15 \
    --out_fmt both --out /tmp/stratified
```

## Named CUDA mixtures

All three CUDA executables accept one `--inflow_mix`. For example,
`--inflow_mix 'X_H2=2,X_O2=1,X_N2=3.76,X_H2O=0.1'` includes water in
the base mixture. A mass-ratio example is `--inflow_mix 'Y_N2=77,Y_O2=23'`.
Use exact species names from the active mechanism and finite nonnegative
ratios with a positive finite sum. Omitted species have zero abundance.
Keep one basis throughout. This replaces the global `--phi`, phi profiles
and `--inflow_Y`. Use `--inflow_at 0.001,0 --dry_run 1` on a flow grid
to see the resulting mass fractions. Changing the inlet composition
invalidates existing checkpoints.

### Changing composition at the boundary

For CUDA tables, follow `y_m`, `t_s` or `t_s,y_m` with `p_Pa,T_K,Mach`,
optional `Tv_K`, then any subset of the mechanism's named species, e.g.
`X_N2,X_H2,X_O2`. Use either X or Y for the entire file. Omitted species
are zero. Each row is normalized independently before interpolation.
The solver interpolates fractions in the **input basis**, first in height
and then in time. It converts the interpolated mole fractions to mass
fractions using mechanism molecular weights. This matters when the mean
molecular weight changes between stations. Endpoints are held outside
the tabulated range.

The table controls the common inlet only. The initial bulk outside any
regions follows the base setting (`--phi`, `--inflow_mix` or the generated
mechanism's composition). Prescribed 3D total-pressure and mass-flow patches
keep their own boundary treatment and base composition. Use `--inflow_at`
to inspect mass fractions. The reported patch fractions in `surfaces.csv`
are area averages. A point probe samples the nearest active interior cell.

Do not combine species columns with a `phi` column, a linear phi profile
or a phi amplitude. To vary only pressure, temperature or Mach with a fixed
`--inflow_mix`, end the table header at `Mach` or `Tv_K`. The same format
works with a generated mechanism's fixed composition. Named tables require
one extra double per species per row on the device. The checkpoint records
both the basis and the normalized values in mechanism order.

See [example data](examples/species_inlet_gpu.csv) and the corresponding
[3D case](examples/species_inlet_gpu.json).

## Initial regions

By default the interior starts at the uniform base state. Repeat `--init_box`
or supply a list under `init_box` in a case file to override the interior only.
An example is `--init_box 'x=0:0.003,y=0.001:0.002,T=900,Mach=0'`.

- Use metres and half-open intervals, lower bound included. Omit an axis to
  span it. Only 3D accepts `z`. Selection uses physical cell centres at time
  zero, including Plot3D, imported unstructured and rotated foreground grids.
- On CUDA, specify `r` and two centre coordinates for a disk in 2D or
  a cylinder in 3D. For example, `cy=0.001,cz=0.0002,r=0.00015` selects
  a cylinder along x. Specify all of `cx,cy,cz` for a ball. A cell centre at
  Euclidean distance d is selected if `rmin <= d < r`, with `rmin` defaulting
  to zero. All lengths are in metres. Axis intervals intersect the radial
  region. Use `x=0:0.002` to shorten the cylinder above. Selection uses
  the original cell coordinates even with periodic faces. No periodic
  images or partial-cell volume fractions are added.
- Each region needs at least one state entry. Options include `p` (Pa),
  `T`, `Tv` (100 to 30000 K) and built-in H₂/air `phi`. The `Mach` and
  `theta` (degrees from +x toward −y) settings give an in-plane velocity.
- CUDA accepts signed `u`, `v` and, in 3D, `w` in m/s. These are physical
  Cartesian components even on a rotated foreground grid. For example,
  `--init_box 'w=-250'` sets both in-plane velocities to zero. Omitted
  components are zero when any component is set. Do not mix components
  with `Mach` or `theta` within one box. The total energy includes all
  components. The base inlet remains unchanged.
- The CUDA solvers also accept a composition on its own or with other
  state entries. Use either mole ratios (`X_O2=1,X_N2=3.76`) or mass
  ratios (`Y_H2O=1,Y_N2=3`) per box. Use exact species names from the
  built-in or generated mechanism. Supply nonnegative finite values
  with a positive finite sum. The solver normalizes them and sets all
  unlisted species to zero. Mixing bases, repeating keys or combining
  explicit species with `phi` in one box is an error. This sets only the
  initial interior. Inlet composition still follows the inlet settings.
- Each region independently inherits missing entries from the uniform base.
  Tv follows the region's T unless set by `--Tv1` or the region itself.
  Independent Tv requires NEQ and vibrational modes. The last matching box
  wins. A box covering no centres after overlap resolution is an error.
- Both `--dry_run 1` and normal setup report geometric background and
  foreground counts per region. These include overlap cells. Keep the same
  region definitions and order for restart. Loading a checkpoint restores
  the saved state without reapplying regions.

Use `--init_only 1` to export the initial or loaded field without advancing
the clock. The stem gains `_init` in place of the usual numeric suffix.
The same VTK and Tecplot switches apply. The initial history row, diagnostics
and checkpoint are optional. Turbulent viscosity is zero and PaSR uses the
output default because transport scratch fields have not been evaluated.
Combining with `--dry_run 1` only validates the setup and writes no files.

## Boundary conditions

Profiles apply
to the left and top of the 2D background and to all physical inflow faces
in 3D. Heights use face centers in the grid frame, so a rigid ALE translation
carries the profile with the mesh. Plot3D heights use the edge midpoints.
Use global time stepping for physical transients. Optional `--dt_max S` caps
the CFL step in seconds, including 2D local steps and 3D foreground substeps.
The actual accepted step may be shorter due to stability, retries or a time limit.

| Options | Default | Effect |
| --- | --- | --- |
| `--inflow_phi_y0`, `--inflow_phi_y1` | −1, −1 | H₂/air equivalence ratio, otherwise 1 |
| `--inflow_T_y0`, `--inflow_T_y1` | −1, −1 | Temperature in K, otherwise 300 |
| `--Tv1` | follow local T | Initial and uniform inlet vibration temperature in K, NEQ only |
| `--inflow_Tv_y0`, `--inflow_Tv_y1` | −1, −1 | Independent NEQ vibration temperature endpoints in K |
| `--inflow_Tv_amp` | 0 | Relative vibration temperature perturbation |
| `--inflow_M_y0`, `--inflow_M_y1` | −1, −1 | Mach number, otherwise 7 |
| `--inflow_bl_delta` | 0 | Layer thickness in m. Below this height multiply the velocity magnitude by `clamp(y/delta, 0.05, 1)^(1/7)` |
| `--inflow_unsteady` | `none` | `sin`, `step`, or Gaussian `pulse` |
| `--inflow_p_amp`, `--inflow_T_amp`, `--inflow_M_amp`, `--inflow_phi_amp` | 0 | Fractional changes, e.g. 0.15 for 15% |
| `--inflow_freq` | 200000 Hz | Sine frequency |
| `--inflow_t_step` | 2e-6 s | Step onset or pulse center |
| `--inflow_t_width` | 1e-6 s | Pulse standard deviation, floored at 1e-12 s |
| `--inflow_csv` | absent | Spatial, temporal or time-height table |
| `--inflow_at` | absent | Repeatable profile query `y_m,time_s`, also supported in preflight |

Supply both endpoints of each linear profile. The interpolation fraction
is `clamp(y/Ly,0,1)`. The default pressure is 101325 Pa. A CSV supplies the
base values, then any explicit endpoint pair overrides its column. Each
modulated variable is multiplied by `1 + amplitude * f(t)` before applying
the velocity layer. The step is inclusive at its onset. The mixture uses
mole proportions `2*phi H2 + O2 + 3.76 N2` and the original inflow angle.

CSV input takes one or more numeric rows. One-dimensional tables require a strictly increasing first column.
For an equivalence-ratio table the order is `y_m,p_Pa,T_K,Mach,phi` (space) or
`t_s,p_Pa,T_K,Mach,phi` (time). Short forms `y`, `t`, `p`, `T` and `Ma`
are also accepted. An optional final column named `Tv_K` sets the NEQ
vibration temperature. Interpolation is linear and holds
the nearest endpoint outside the sampled range.

For time-dependent spatial profiles use `t_s,y_m,p_Pa,T_K,Mach,phi[,Tv_K]`.
Group rows by strictly increasing time. Within a group, heights must strictly
increase. Each group may have its own height stations. A single row at a
given time supplies a uniform profile. The solver interpolates in y within
each of the two bounding times and then in t. Both dimensions hold their
nearest endpoint outside the data. The GPU uses the same lookup on device.

```bash
python3 tools/odw_case.py check examples/time_height.json
./odw2d_gpu --dx 1e-4 --mode neq --inflow_csv examples/time_height.csv \
  --inflow_at 0.001,1e-8 --inflow_at 0.002,3e-8 --dry_run 1
```

These queries report the common inlet profile after endpoint overrides,
time modulation and boundary-layer scaling, before any patch-specific
boundary solve. They do not change the initial volume state or the checkpoint
fingerprint. The time-height table itself is fingerprinted including times.
See [the sample data](examples/time_height.csv) and [its case](examples/time_height.json).

```csv
t_s,p_Pa,T_K,Mach,phi
0,101325,300,7,1
0.000001,110000,350,6.8,0.9
0.000002,101325,300,7,1
```

For a two-temperature inflow, use `--mode neq` with a mechanism that has
vibrational modes. Static T and Tv inputs must lie in [100, 30000] K.
Preflight checks the full range of the configured wave, including the
product of T and Tv perturbations when Tv follows T. With no
independent Tv input, vibrational energy is evaluated at the final local T.
Otherwise the inlet uses `--Tv1`, overridden first by a CSV `Tv_K` and then
by a pair of Tv endpoints. The Tv waveform acts last. An explicit Tv also
disables the translational cold-zone skip so V–T relaxation is not lost.
Prescribed 3D total and mass-flow inlet patches accept `tv=800` in kelvin.
They otherwise use `--Tv1` if set or the patch static temperature.

```csv
y_m,p_Pa,T_K,Mach,phi,Tv_K
0,101325,1200,2,1,700
0.003,101325,1200,2,1,950
```

Both CUDA solvers sample unsteady inlets at the start and end of the RK2
step, including shortened final steps. In 2D, `--inflow_stages 2` uses the
device clock and the current step inside CUDA Graph replay. Set
`--inflow_stages 1` to reuse the start value in the corrector and replay
older 2D unsteady checkpoints. Keep the same setting on continuation.
Static profiles are cached. Local pseudo-time stepping uses the common
clock for the inlet. Use global stepping to study time-varying boundaries.

## Snapshot formats

The CUDA solvers recover primitive variables, species, SST and PaSR diagnostics
on the device. Full snapshots also compute the magnitude of the density
gradient there. Plot3D and 3D full snapshots keep the original double-precision
cell centres on the GPU (16 and 24 bytes per cell, respectively). Initialization
reuses them. Compact output needs no extra centre arrays. The common field tile
is at most 2 MiB per solver and reused across grids. Disabling field output
skips both allocations.

For VTK-only 2D runs the device packs big-endian float32 columns and an
optional int32 mask. With Tecplot, the solver transfers the requested fields
as double-precision rows once for both writers. In 3D both formats use
double-precision rows. With the built-in mechanism the compact set contains
6 fields per cell in 2D and 7 in 3D. Full output contains 23 and 24, respectively.

For runs with snapshots, `--perf_json` includes `snapshot_transfers`. Its
`zones` and `cells` count each written grid at each time once. `field_tiles`
counts packed field batches. `d2h_bytes` sums `fields_bytes`, `mask_bytes`,
`heat_bytes` and `status_bytes` across all snapshots, excluding checkpoints,
probes, other diagnostics and geometry uploads. File sizes also depend on
coordinate arrays, connectivity and encoding.

On CUDA flow solvers, `--heat_field 1` adds the signed instantaneous chemical heat release field `heat_release_W_m3` to both full and basic snapshots. Its per-cell values use double precision, including in binary 2D VTK. Overset receptors and holes carry zero placeholders. The separate [per-grid power history](README.md#cuda-heat-release-across-a-grid) uses active volumes only.

Use `--out_fmt vtk` (default), `tecplot`, `both`, or `none`. The last option
disables field files, including the final snapshot. It keeps the step schedule,
history, checkpoints and requested patch statistics. The 2D probe CSV is
independent of this setting. VTK keeps the existing filenames. Tecplot uses
the background filename stem with extension `.dat`. Overset snapshots use
two VTK files and one Tecplot file with zones `Background` and
`Foreground_Overset`. Use `iblank` for value blanking where appropriate.

The default `--full_out 1` writes the following fields.

- `rho u v Mach p T Tv T_minus_Tv p_max_smokefoil schlieren`, plus `w` in 3D.
  The 2D background retains the existing CFL-sampled smokefoil. Schlieren
  is the norm of the spatial density gradient in physical coordinates.
- `Y_H2 Y_H Y_O2 Y_O Y_OH Y_H2O Y_HO2 Y_H2O2 Y_N2`.
- `k omega mu_t pasr_kappa`. Disabled closures yield zeros. SST viscosity
  comes from the transport update. PaSR uses the snapshot chemistry time
  and the mixing time from the solver, with a factor of one for cold cells.
  Both foreground grids advance their own SST fields and exchange k and
  omega at the fringe. With SST and PaSR enabled, foreground chemistry
  uses the local mixing time at each substep.
- `iblank` on both overset grids.

Use `--full_out 0` for the compact set `T Tv p p_max_smokefoil Y_H2O Y_OH`,
plus `Mach` in 3D and `iblank` on overset grids.

Tecplot ordered 2D zones use cell centers, i-fastest, with point packing.
3D zones use nodal coordinates, cell-centered field blocks and one-based
connectivity. Pure tet zones use FETETRAHEDRON. FEBRICK zones repeat nodes
for prisms, pyramids and tets. Standard OpenFOAM shapes are reconstructed
from outward faces. Other polyhedra use a face fan and cell centroid with
one copy of the parent values per subelement. This requires a valid positive
volume subdivision. The writer rejects inverted or volume-inconsistent
splits, which can occur in concave cells. VTK preserves the original polyhedra.

Run `python3 tests/inflow_output_checks.py` with VTK and NumPy for CPU and
CUDA cross-format checks. See [ODW3D.md](ODW3D.md) for the numerical tests.

## Verification on the RTX 5060 Laptop

A forced build of all four targets and `make all` succeeded with CUDA 13.3.73,
`sm_120` and GCC 13.3.0. The runs below used NEQ. The first three enabled SST,
no-slip and PaSR. All fields were finite. VTK 9.1 opened the VTK and Tecplot
files. Its Tecplot reader ignores SOLUTIONTIME, so the Python checks parsed
the headers independently and compared the fields at VTK precision. The
maximum absolute cross-format difference at that precision was zero.

| GPU case | Steps | Final time (s) | ms/step | Grid and fields per zone | Peak snapshot T (K) |
| --- | ---: | ---: | ---: | --- | ---: |
| 32 µm, φ 1.2 to 0.6, 200 kHz pressure sine, amplitude 0.15 | 1734 | 5e-6 | 0.99 | 188 × 94 POINT, 23 | 3541.919921875 |
| 30 × 15 × 2 tet, φ 1.2 to 0.7, temperature pulse | 200 | 9.3849624142204795e-7 | 0.54969356 | 1488 nodes, 4500 FETETRAHEDRON, 24 | 2971.202976426786 |
| 40 × 20 × 2 hex, 60 µm foreground at 15° | 150 | 1.6849264153970308e-6 | 1.12156742 | 2583 nodes / 1600 bricks and 2709 nodes / 1680 bricks, 25 each | 2962.749842669268 and 1869.6529014679104 |
| 32 µm, five-row spatial CSV, laminar | 100 | 2.933214e-7 (probe precision) | 0.26 | 188 × 94 VTK, 23 | 1673.0537109375 |

The tet pulse had amplitude 0.15, center 1 µs and width 0.5 µs. Both 3D runs
had zero retries. Overset took 450 foreground substeps with 230 background
receptors and 240 foreground fringe cells. The inlet column decreased in all
93 adjacent pairs for both 2D tests. Its first and last VTK `Y_H2` values were
0.03376366198062897 and 0.017341703176498413 for the sine case, and
0.03389166668057442 and 0.017336636781692505 for the CSV. The CSV used
101325 Pa, 300 K, Mach 7 and φ from 1.2 to 0.6 in decrements of 0.15
at 0.75 mm intervals. All four disabled closure fields were exactly zero.

### Uniform inflow timing

Medians below use alternating old and rebuilt binaries. The 2D cases used
1000 steps. The 3D cases ran to 5 µs on 100 × 50 × 4 hex cells. The 3D
SST case follows the harmonic ALE benchmark in ODW3D.md. The SST cases
include PaSR and no-slip. All six original 2D fields and seven original 3D
fields matched exactly in the paired snapshot comparisons.

| Case | Runs per version | Steps | Original ms/step | Rebuilt ms/step |
| --- | ---: | ---: | ---: | ---: |
| 2D 16 µm SST | 5 | 1000 | 1.69 | 1.68 |
| 3D SST with ALE | 5 | 1635 | 1.242239708 | 1.233558155 |
| 2D 16 µm default physics | 5 | 1000 | 1.09 | 1.07 |
| 3D default physics | 10 | 1046 | 1.6755026245 | 1.672035089 |

These timings exclude the final snapshot. Full output increases file size and
writing time. Another GPU process was present during part of the benchmark,
so small timing differences are within the observed run-to-run variation.
