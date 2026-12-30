# ODW 3D solver

Run `make odw3d_gpu` for the 3D CUDA solver or `make -j2 gpu` to include
the GPU reactor and 2D solver. Check a tetrahedral grid without stepping
the flow with

```sh
./odw3d_gpu --mesh_type tet --nx 60 --ny 30 --nz 3 --mode neq \
    --turb 2 --noslip 1 --pasr 1 --diff 1 --mesh_quality 1 --dry_run 1
```

See [Inflow and snapshots](INFLOW_OUTPUT.md) for spatial and time-dependent profiles,
CSV tables, full-field VTK and Tecplot output in all four solvers.

## Inputs and boundary conditions

Dimensions are in metres and time is in seconds. The built-in domain defaults
to 6 × 3 × 0.4 mm with 100 × 50 × 4 bricks. Both meshes use the Wu Case 1
inflow from `odw2d_common.hpp` at Mach 7 and 33 degrees. The initial domain
contains the inflow mixture by default. [Initial regions](INFLOW_OUTPUT.md#initial-regions)
can change selected cells independently of the inlet. Use `--init_only 1`
to inspect the starting field or a saved checkpoint without advancing time.

| Input | Interpretation |
| --- | --- |
| `--mesh_type hex` or `tet` | Set `--nx --ny --nz` and `--Lx --Ly --Lz`. Tet splits every brick into five cells. |
| `--msh file.msh` | Gmsh 2.2 ASCII with first-order tet, hex, prism and pyramid elements. Named triangle and quad physical groups can specify boundaries. |
| `--polymesh dir` | Serial ASCII OpenFOAM points, faces, owner, neighbour and boundary lists. Use an assembled mesh with uncoupled patches. |
| `--noslip 0` or `1` | Adiabatic slip (default) or no-slip wall. Explicitly named slip and no-slip patches override this choice. |
| `--bc wall:noslip_wall:tw=400` | 3D CUDA isothermal no-slip patch. Use a fixed temperature in kelvin or omit `tw` for an adiabatic wall. |
| `--mode neq` or `eq` | Two-temperature (default) or equilibrium vibrational thermodynamics. |
| `--order 1` or `2` | Piecewise constant or limited Green–Gauss reconstruction (default). |
| `--turb 0` or `2` | Laminar viscosity (default) or k–ω SST. |
| `--diff 1 --le Le` | CUDA multicomponent cases can enable Fick diffusion. Leave Le at zero for the built-in species table or unity for custom mechanisms. |
| `--sct Sc` | Turbulent Schmidt number, default 0.70. Requires `--diff 1 --turb 2`. |
| `--pasr 1 --pasr_cmix 0.1` | Enable PaSR with SST. The mixing time is C_mix / (0.09 ω). PaSR defaults off. |
| `--move_vy --move_amp --move_freq` | The entire grid translates at vy + amp sin(2π freq t). Velocities are in m/s and frequency is in Hz. |
| `--cfl --tend --max_steps` | Defaults are 0.45, 121 µs and no step cap. The first limit reached stops the run. |
| `--out prefix --snap seconds` | Write snapshots at the interval and at termination. Zero selects final output only. The parent directory must exist. |

The left and top boundaries supply inflow, the right is outflow, the bottom
is the wedge wall, and both spanwise boundaries default to symmetry. Imported
meshes recognize inlet/inflow, outlet/outflow, top, wedge, wall, symmetry
and front/back names. OpenFOAM empty patches use symmetry. Unrecognized
faces use the built-in convention according to the dominant outward normal.
Check boundary names on rotated or non-box geometries. Mesh coordinates
are read directly without unit conversion.

## CUDA spanwise periodicity

Use `--periodic_z 1` to join the two planar ends at the minimum and maximum
z coordinates. The CUDA solver evaluates a single interior flux for each
matched pair and gathers it with opposite signs. Reconstruction, viscous
and species transport, non-orthogonality and the density gradient use the
translated neighbour. Plane probes clip the original physical cells.
External patch totals exclude the joined faces.

- Built-in hex meshes allow any positive `--nz`, including one layer.
  The alternating tet subdivision requires even `--nz`.
- Imported ends must be symmetry faces with matching projected vertices
  and opposite polygon orientation. Their x and y coordinates must match
  exactly. Do not assign boundary overrides on these faces. The option
  represents a pure translation in z. A mesh with different end shapes,
  rotational coupling or a nonconforming triangulation requires remeshing.
- Both overset grids must span the same z interval. Set `--ov_z0` to the
  lower bound of a shifted background. Different layer counts are supported.
  The donor search uses the shortest periodic distance for each distinct
  background donor and the trilinear stencil wraps across foreground layers.
  Overset interpolation still does not enforce conservation between grids.
- Run `--dry_run 1` to inspect `periodic_z` pair counts before advancing.
  A checkpoint must use the same topology on continuation.

```bash
python3 tools/odw_case.py init examples/periodic_gpu.json --out-dir runs/span
python3 tools/odw_report.py runs/span -o span.html --view points --field Y_H2
```

The [example](examples/periodic_gpu.json) puts hydrogen in the first of
four layers. For the optional three-step diffusion test, use the `run`
action with a fresh directory. Compare the second and last layers and
check the species inventories in `history.csv`.

For a signed transport check, use `--init_box 'w=-250'` and then
`--init_box 'z=0:0.0006,phi=1.8,w=-250'` on a four-layer mesh with
0.6 mm layers. Repeat the velocity in the tracer region because each box
inherits the base state independently. Reversing the sign swaps the
downstream neighbour of the first layer from the last to the second.

## Rotated 3D overset grid

Use `--overset 1` on either 3D executable with a built-in hex or tet mesh,
a Gmsh file, or an OpenFOAM polyMesh. For example,

```sh
./odw3d_gpu --mesh_type hex --nx 80 --ny 40 --nz 3 --mode neq \
    --turb 2 --noslip 1 --pasr 1 --overset 1 --ov_dx 40e-6 --ov_alpha 15 \
    --tend 5e-6 --snap 5e-6 --out /tmp/wu_ov
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--overset` | `0` | Set to `1` for one rotated hexahedral foreground grid. |
| `--ov_x0`, `--ov_y0`, `--ov_z0` | `0.0010`, `0.0002`, `0.0` | World coordinates of the foreground local origin, in metres. |
| `--ov_lx`, `--ov_ly` | `0.0025`, `0.0012` | Foreground lengths along its local x and y axes, in metres. |
| `--ov_lz` | `-1` | Span in metres. The default uses the background's full z extent. Set `--ov_z0` separately for a shifted mesh. |
| `--ov_dx` | `30e-6` | Target x and y spacing in metres. Each length divided by this spacing rounds to the nearest cell count, with ties rounded up. Both counts must be at least three. The mesh preserves the specified lengths. |
| `--ov_nz` | `0` | Positive layer count or automatic. Built-in meshes use `--nz`. Imported meshes use `max(2, round(ov_lz / ov_dx))` after resolving the span. |
| `--ov_alpha` | `15.0` | Rotation in degrees about the z axis through the local origin. Positive angles rotate local +x toward +y. |

Place the foreground inside the background fluid region. Both grids follow
the same ALE translation, so the relative pose stays fixed. Only the x and
y perimeter receives data from the background. The z faces use symmetry,
including when a shorter span is specified. For SST, foreground wall
distances refer to the physical background walls.

The host builds both donor tables once. A 3D spatial hash finds the four
nearest active background centroids for each foreground fringe cell.
Weights are proportional to inverse distance. Coincident centres copy
directly. A tiny mesh with fewer than four active donors uses those available.
The reverse transfer uses a rotated inverse coordinate transform and eight
cell-centred trilinear weights, clamped at the first and last z centres.

Each accepted background step supplies the foreground fringe. The foreground
advances to the same time in one or more CFL-limited steps, then supplies
the background receptors. The log reports the total as `ov_substeps`.
Both meshes use the same transport, SST, PaSR, chemistry and V–T routines.
Transfers include all 14 conserved variables, Tv and, for SST, ρk and ρω.
This interpolation does not enforce a global flux balance across the overlap.

With overset enabled, each output writes `prefix_snapN.vtk` and
`prefix_fg_snapN.vtk`, numbered from 1. Both are VTK unstructured grids
with 24 full fields plus `iblank` by default. The integer mask uses 1 for active cells and 2 for receptors.
Background receptors have centroids inside the foreground span and at
least one foreground cell in from each x and y face. Foreground receptors
form the outermost x and y ring in every layer. Only active cells advance.
Value 0 is reserved for holes. This cut keeps all covered background cells
as receptors. With overset disabled, the original `prefix_STEP.vtk` naming
is unchanged. Use `--full_out 0` for the original seven fields.

## CUDA species diffusion

Set `--diff 1` to add an explicit, mixture-corrected Fick flux at both
Heun stages. This is off by default. For species i the coefficient ρDᵢ
is μ / (0.72 Leᵢ) plus μₜ / Scₜ when SST is active. The face uses the
arithmetic mean of adjacent viscosities. A positive `--le` overrides all
Lewis numbers. The model omits Soret, Dufour and full multicomponent
cross-diffusion. Single-species mechanisms skip the operator.

For owner-to-neighbour vector d, unit normal n and area A, each face
caches d − (d·n)n and A / (d·n) in 16 bytes. Nonpositive normal distances
fail preflight. The difference in cell mass fractions is corrected by the
average Green–Gauss gradient dotted with the cached tangential offset.
The correction velocity removes the sum of raw mass fluxes using the
normalized face composition. Each species carries its full enthalpy.
In NEQ mode its vibrational energy is also transported in the separate
vibrational equation. A common limiter bounds each outgoing transfer
by the donor inventory divided by the number of incident faces. The
signed FP32 face flux is shared by the adjacent cells and summed in FP64.

The additional time-step bound before applying the CFL number is half
the cell mass divided by the sum of face conductances, using the smallest
Lewis number. Physical boundary faces have zero diffusive species flux.
The operator runs on each overset grid, with receptor cells providing
external states. Intergrid interpolation can change the combined balance.
Surface CSV species rates currently report the advective contribution.

The [closed example](examples/species_gpu.json) places a probe just
inside the air half. `make check-quick-gpu` checks one-step fluxes on
orthogonal and sheared hexes, closed hex and tet conservation, timestep
scaling, mixed cells, overset sampling and restart. The stored model
fingerprint includes diffusion and the active Lewis and Schmidt numbers.

## CUDA isothermal walls

```sh
python3 tools/odw_case.py init examples/wall_gpu.json --out-dir runs/walls
python3 tools/odw_report.py runs/walls -o walls.html --view surfaces --field wall_heat_W
```

The [two-wall example](examples/wall_gpu.json) sets 400 K at the bottom
and 1000 K at the top of a closed box. `init` evaluates the initial rates
without advancing the flow. `run` in a separate directory takes five
chemistry-free steps. The patch syntax also works in `--bc_file`.
Use `tw` in [100, 30000] K on `noslip_wall` patches. Restart checks the
prescribed temperature. A heated or cooled face requires a positive normal
centroid distance and an active owner cell outside the receptor region.

The outward conductive flux is μ cp (Tcell − Tw) / (0.72 dn), where dn is
the normal distance from the owner centroid to the wall. The model uses
molecular conductivity even with SST. EQ cp includes vibrational modes.
NEQ uses frozen cp with zero direct wall flux of vibrational energy.
Walls are impermeable and noncatalytic. The flux enters both Heun stages
and the thermal rate Σ(μ cp A / (0.72 dn)) / (ρ cv V) enters the CFL
estimate. The stencil uses the existing exterior geometry record.
This is a local, one-sided approximation. It does not model conjugate heat
transfer, wall chemistry, radiation or an unresolved thermal boundary layer.

When any patch specifies `tw`, the terminal summary and `--surface_csv`
include `wall_T_K`, total conductive power `wall_heat_W` and area-mean
`wall_q_W_m2`. Positive values mean the gas loses heat. The original
`T_K` remains the gas-side temperature. Other patches and planes leave the
new columns empty. The power excludes mechanical work. Diagnostics use
accepted states, so integrating sparse samples can miss transients.

## CUDA surface diagnostics

`--surface_csv surfaces.csv --surface_every 10 --plane_probe mid:x=0.003`
samples the initial, scheduled and final accepted states. Add `--forces 1`
for pressure and viscous loads. The final patch, plane and force summaries
use the same CUDA reductions, even when CSV output is disabled. Inlet
diagnostics reconstruct the profile or prescribed state at the sample time.
Patch velocities are relative to the mesh. Plane velocities refer to the
laboratory frame.

The device decodes the sampled cells, evaluates face contributions and
merges area-weighted statistics in FP64. Only one result per patch or plane
returns to the host. Small static surveys reuse the uploaded geometry.
Larger surveys stream groups of up to 16,384 faces or cuts. On moving
meshes, y-normal cuts are recomputed at their fixed laboratory position.
Overset diagnostics count the background representation once, including
interpolated receptors. The reported flow is a diagnostic of the accepted
state and can differ from the stage fluxes used in the time integrator.

## Numerical checks

Each face contributes one area-integrated flux with opposite CSR signs in
its adjacent cells. Heun advances transport, followed by a local chemistry
and V–T update with the original two-tier integrator. A failed transport
stage retries the full step at reduced CFL and first order. Persistent
invalid states stop the run. Reported step times include synchronization
and retries and exclude mesh setup and VTK writing. CUDA buffer accounting
sums requested allocations. Device usage also includes the CUDA context
and other processes.

Run the small CPU regression checks from this directory with

```sh
g++ -O2 -fopenmp -std=c++17 tests/odw3d_checks.cpp -o /tmp/odw3d_checks
/tmp/odw3d_checks
```

They check mesh geometry, signed face orientation, mixed Gmsh input,
overset wall distances, donor search against an exhaustive scan, rotated
interpolation of a linear field including SST variables, the ALE
flux of a uniform flow, and the chemistry update with nonzero spanwise
momentum. The smoke tests below check execution and output. A temperature
threshold alone cannot establish a self-sustaining detonation or numerical
convergence.

## CUDA execution

The GPU uses a CUDA graph for each attempted background step or foreground
substep. A device reduction computes the CFL limit. The device also tracks
the stage time for ALE, retry count, current grid and snapshot boundary.
`--sync_batch N` controls how many graph launches the host queues between
progress checks. Zero selects 20 for moving grids and 64 for fixed grids.
Use 1 to check progress after every launch. At an output time or step limit,
the rest of the batch does no work. A foreground grid always finishes its
subcycles before output.

The conserved state, signed flux sums, Heun updates and chemistry
conservation corrections use FP64. Once per stage the GPU computes an FP32
structure of arrays for primitives. The gradient, limiter, HLLC and viscous
SST calculations use FP32. Second-order faces evaluate the equation of
state at the reconstructed composition and pressure. Geometry offsets are
calculated in double precision during setup before conversion to float.

With the built-in mechanism, only single-temperature chemistry uses the
380 K energy prefilter. Two-temperature CUDA updates check relaxation
using the local state after transport, including cold inflow cells. The
reduced model skips relaxation when T < 350 K and |T−Tv| < 1 K and skips
chemistry below 450 K. Use `--mode neq --chem 1 --vt_only 1` for relaxation
alone. The full source path combines V–T and the first chemistry substep,
followed by up to 15 more chemistry substeps for stiff cells.

Use `--history_csv history.csv --history_species 1` to record species
masses, mass-fraction extrema and their zero-based background cell indices.
The built-in mechanism adds the instantaneous H, O and N inventories.
See [run history](README.md#run-history-and-uniform-initial-conditions)
for the sampling and source conventions.

To reproduce the CUDA resource audit and the three GPU cases plus the
eight-thread CPU check, run these commands with VTK and NumPy installed.

```sh
make -B all ODW3D_GPU_FLAGS=--ptxas-options=-v
/usr/bin/python3 tests/odw3d_gpu_checks.py
```

The script checks VTK connectivity, finite arrays, overset mask counts and
byte equality of snapshots with two different batch sizes on a short
moving EQ overset run. It removes its temporary output automatically.

## Mixed-precision benchmarks on the RTX 5060 Laptop

WSL2, CUDA 13.3, sm_120 and GCC 13.3. The three cases used NEQ, no-slip,
SST, PaSR and second-order transport to 5 µs. The 100 × 50 × 4 hex mesh used
a 3.14159265 m/s harmonic velocity at 100 kHz. The tet mesh used 60 × 30 × 3
bricks. Overset used an 80 × 40 × 3 hex background and a 15° foreground
with 40 µm target spacing. Each overset timing includes all 2,406 foreground
substeps in the 1,132 background steps.

The original binary was timed once before editing. Optimized times are the
medians of three full runs. All runs had zero retries. Speedups in the table
use the supplied baselines of 3.98, 4.23 and approximately 4.5 ms per step.
The measured overset baseline was higher, giving 3.35× against that run.

| Case | Steps | Original measured ms/step | Optimized ms/step | Speedup | Buffers before → after (MiB) | Device used at end (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hex | 1,635 | 3.940 | 1.156 | 3.44× | 37.26 → 25.17 | 1153.56 |
| Tet | 3,191 | 4.218 | 1.475 | 2.87× | 43.94 → 29.83 | 1157.56 |
| Overset | 1,132 | 7.271 | 2.172 | ≈2.07× | 29.05 → 19.72 | 1141.56 |

The table below compares the final VTK fields against the original binary
at the same physical time. Relative L1 is the sum of absolute differences
divided by the sum of absolute reference values, with equal cell weights.
The adaptive tet run took one extra step. Peak values alone understate
some local differences, especially in the reacting species.

| Mesh | Max T (K) | Max T − Tv (K) | Max Y_H2O | Relative L1 T | Largest pointwise ΔT (K, absolute) | Relative L1 Y_H2O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hex | 3216.697 | 723.567 | 0.22302911 | 0.101% | 130.0 | 0.284% |
| Tet | 3484.993 | 1120.942 | 0.20738600 | 0.270% | 192.9 | 0.945% |
| Overset background | 3278.578 | 837.156 | 0.21907346 | 0.037% | 23.1 | 0.138% |
| Overset foreground | 2374.276 | 903.144 | 0.10953265 | 0.054% | 34.1 | 2.784% |

The 2,000-cell CPU tet check finished 50 steps with byte-identical VTK
output to the original run. Additional GPU checks covered the four-cell
mixed Gmsh mesh, the 4,418-cell Stage 2 polyMesh, a single hex cell and a
rotated overset tet case. VTK read all fields as finite.

The sm_120 build reported zero spill stores and loads for every kernel.
Register counts were 88 for NEQ primitives, 58 for gradients, 40 for SST
properties, 78 for face fluxes, 72 for gather and 79/92 for NEQ chemistry
tiers 1/2. The chemistry kernels retain 528-byte stack frames for local
arrays. The time-step selection kernel has a 40-byte stack frame.

## Original verification on the RTX 5060 Laptop and 8 OpenMP threads

All four runs completed with zero retries. VTK 9.1 read all seven scalar
arrays as finite cell data. The 27,000 tetrahedra had 49,860 internal faces
and 8,280 exterior triangles. Every exterior triangle lay on the domain
boundary. The reference polyMesh produced 4,418 VTK polyhedra.

| Case | Steps | Final time (s) | ms/step | CUDA buffers (bytes) | Device used at end (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 × 50 × 4 hex, ALE | 1635 | 5e-6 | 3.977719046 | 39068284 | 1169.5625 |
| 60 × 30 × 3 tet | 3190 | 5e-6 | 4.228227465 | 46076716 | 1171.5625 |
| Stage 2 polyMesh | 200 | 2.14675746591e-7 | 1.369985975 | 9627276 | 1131.5625 |
| 20 × 10 × 2 tet, CPU | 50 | 3.50375348825e-7 | 15.65380152 | — | — |

| Final cell data | Hex | Tet | polyMesh | CPU |
| --- | ---: | ---: | ---: | ---: |
| Minimum T (K) | 299.83093071 | 284.462200574 | 299.981469211 | 299.31677929 |
| Maximum T (K) | 3218.88355493 | 3483.59286716 | 1532.55157864 | 1435.35958435 |
| Minimum Tv (K) | 299.999999264 | 299.852740367 | 300 | 300 |
| Maximum Tv (K) | 3213.17136574 | 3332.85257401 | 1160.41569444 | 1035.7880725 |
| Maximum T − Tv (K) | 723.877802084 | 1121.04374184 | 720.122480526 | 491.203792026 |
| Minimum p (Pa) | 101099.690649 | 96858.9886333 | 101303.287945 | 96875.5404967 |
| Maximum p (Pa) | 4287375.64956 | 4383761.78 | 3160292.63117 | 2706880.98279 |
| Peak smokefoil p (Pa) | 4308193.85984 | 5900776.62657 | 3160292.63117 | 2706880.98279 |
| Maximum Y_H2O | 0.222928729517 | 0.207503327073 | 2.92387131185e-7 | 2.50097167379e-8 |
| Maximum Y_OH | 0.032112934649 | 0.0361882341838 | 4.18659106154e-8 | 4.79063388332e-9 |
| Minimum Mach | 1.47269769207 | 0.722966088289 | 2.41288667925 | 2.25109414475 |
| Maximum Mach | 7.00246107732 | 7.19299219909 | 7.0009216175 | 7.00838325093 |

Minimum water and OH fractions were zero and minimum smokefoil pressure was
101325 Pa in each case. All four used NEQ, no-slip, SST and PaSR with C_mix
0.1. The hex case used a harmonic velocity amplitude of 3.14159265 m/s at
100 kHz.

## Original overset verification

The three NEQ runs below used the default 15° rotation, origin and lengths.
The GPU runs used no-slip, SST and PaSR. The CPU run used eight threads and
the default laminar model. All completed with zero retries. VTK 9.1 read
all six files with 214,240 finite cell values across the eight arrays.
Independent checks of the rotated vertices and all 26,780 masks passed.

| Case and target spacing | Background cells (receptors) | Foreground dimensions (fringe cells) | Steps | Foreground substeps | Final time (s) | CUDA buffers (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU hex 80 × 40 × 3, 40 µm | 9,600 (1,446) | 63 × 30 × 3 (546) | 1,132 | 2,406 | 5e-6 | 30,462,360 |
| GPU tet 40 × 20 × 2, 60 µm | 8,000 (1,144) | 42 × 20 × 2 (240) | 300 | 300 | 1.0275981906e-6 | 17,591,272 |
| CPU hex 30 × 15 × 2, 80 µm | 900 (124) | 31 × 15 × 2 (176) | 30 | 90 | 4.77949672599e-7 | — |

The hex GPU run stopped at 5 µs. The other runs stopped at their step
limits. The final ranges below include receptor cells. Pressure is in
pascals and temperature is in kelvin.

| Final cell data | GPU hex BG | GPU hex FG | GPU tet BG | GPU tet FG | CPU hex BG | CPU hex FG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Min T | 299.732166948 | 299.50972284 | 299.16105358 | 299.776333305 | 299.999995972 | 299.99993111 |
| Max T | 3278.63580327 | 2374.9869394 | 2935.89879579 | 1693.09994946 | 1439.50359064 | 1181.26210855 |
| Min Tv | 299.999999983 | 299.999999939 | 299.999841675 | 299.999999786 | 300 | 300 |
| Max Tv | 3274.95352883 | 2313.79022497 | 2715.12168641 | 1275.23013544 | 1180.58017152 | 1002.42485739 |
| Min p | 101007.422201 | 101003.559818 | 100733.445888 | 101146.693753 | 101324.97884 | 101324.986723 |
| Max p | 4893726.81243 | 4721912.12662 | 4445159.02362 | 2003479.27396 | 2258822.59005 | 865712.537767 |
| Min smokefoil p | 101325 | 101325 | 101325 | 101325 | 101325 | 101325 |
| Max smokefoil p | 4908777.12933 | 4739378.22167 | 4540805.41427 | 2003479.27396 | 2258822.59005 | 865712.537767 |
| Min Y_H2O | 0 | 0 | 0 | 0 | 0 | 0 |
| Max Y_H2O | 0.219063432572 | 0.109776754067 | 0.183357692566 | 0.0209604315235 | 2.19952082296e-07 | 6.53897692053e-08 |
| Min Y_OH | 0 | 0 | 0 | 0 | 0 | 0 |
| Max Y_OH | 0.0334717854751 | 0.0226609915528 | 0.0298874461217 | 0.0027488687054 | 1.85438099202e-08 | 6.23007399474e-09 |
| Min Mach | 1.40722614578 | 1.55363053245 | 0.954764827885 | 2.36109628255 | 2.54234123554 | 3.03828809627 |
| Max Mach | 7.00319114594 | 7.00547728808 | 7.01417315851 | 7.0023050858 | 7.00000105351 | 7.00000102589 |
| Max T − Tv | 837.158410226 | 903.823969833 | 761.71046838 | 445.15268935 | 558.329409064 | 178.837251153 |

BG denotes background and FG denotes foreground. Additional smoke tests
covered a mixed-element Gmsh mesh, a 4,418-cell OpenFOAM polyMesh and
an EQ run with ALE translation and a single foreground z layer.
