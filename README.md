# odw-gpu-solver

Standalone CUDA/C++17 solvers for hydrogen/air reactive flow. The GPU programs cover homogeneous constant-volume reactors, structured 2D grids and unstructured 3D grids. They share the built-in nine-species, 19-reaction mechanism, equilibrium thermodynamics and a two-temperature model with vibrational relaxation.

The default build needs no external CFD framework. Mesh import, initialization, diagnostics and checkpoints are included.

> [GPU 快速上手](GPU_QUICKSTART_CN.md) · [中文说明](README_CN.md) · [三维网格与模型](ODW3D.md) · [入口与输出](INFLOW_OUTPUT.md)

## Features

- **0D CUDA reactors (`odw0d_gpu`)** support batched initial mixtures, static species and reaction rates, V-T exchange, chemical integration and EQ mechanism export.
- **2D structured solver (`odw2d_gpu`)**
  - Cartesian and Plot3D (`.xyz`) curvilinear grids (`curvilinear_grid.cuh`, `curvilinear_tiled_fast.cuh`)
  - 9-species, 19-reaction H₂/air kinetics with equilibrium (1T) and thermal-chemical nonequilibrium (2T V-T) modes (`mech_data.cuh`, `thermo_vt.cuh`, `chem_step_v4.cuh`)
  - HLLC flux with Venkatakrishnan limiter, Fick species diffusion with correction velocity (`diffusion_fick.cuh`)
  - Local Time Stepping (LTS), ALE moving mesh, and 2D structured overset grids (`overset_2d.cuh`)
  - Compressible `k-ω SST` turbulence (`k_omega_sst_gpu.cuh`), PaSR turbulence-chemistry interaction (`pasr_tci.cuh`), and PySR symbolic turbulence hook (`turbulence_pysr_gpu.cuh`)
- **3D unstructured solver (`odw3d_gpu`)**
  - Face-based unstructured finite-volume solver supporting built-in hex (`--mesh_type hex`), conformal 5-tet (`--mesh_type tet`), Gmsh 2.2 and 4.1 ASCII `.msh`, and OpenFOAM ASCII `polyMesh` import (`unstruct_mesh_3d.hpp`)
  - 3D HLLC with Green-Gauss gradients and Barth-Jespersen limiter (`flux_hllc_3d_unstruct.cuh`, `flux_3d_gpu.cuh`)
  - 3D ALE moving mesh, 9-species 19-step 2T NEQ, 3D `k-ω SST` + PaSR, and 3D rotating overset (`overset_3d.cuh`)
  - CUDA Graph acceleration, FP32 primitive cache and optional nonorthogonal Fick transport on both grids
- **Output Formats**:
  - VTK (`.vtk`), Tecplot ASCII (`.dat`), and CSV probe/profile outputs
  - CUDA wall heat fluxes and loads, 3D sections, point histories and species inventories
  - Self-contained interactive HTML reports via `tools/odw_report.py`

## Build

The default build and all example case files target CUDA. Use the NVIDIA CUDA Toolkit (`nvcc`) and a supported C++17 host compiler. OpenMP is only needed for the optional CPU solvers.

```bash
# Build odw0d_gpu, odw2d_gpu and odw3d_gpu
make -j2

# Or specify CUDA architecture / compiler explicitly
make gpu CUDA_ARCH=-arch=sm_89 NVCC=/usr/local/cuda/bin/nvcc

# Optional legacy build of both flow backends
make all
```

All three CUDA executables support `--help` / `-h`.

The equilibrium (EQ) path recovers the common temperature from energy, including the configured oscillator degeneracies. A cached temperature serves only as a starting guess. The EQ sound speed and heat capacity include vibration. The NEQ sound speed uses the frozen vibrational energy. `check-build` and `check-gpu-build` exercise these inversions over 390 combinations of composition, temperature and starting guess, including 100 K and 30000 K bounds. These numerical bounds do not establish the validity range of a chemistry or transport model.

The default build writes to the source directory. Use a separate `BUILD_DIR` for each mechanism or compiler configuration. For example, `make -j2 BUILD_DIR=build/h2 check-gpu-build` puts the CUDA programs and unit tests in `build/h2/`. Pass `--bin-dir build/h2` to `tools/odw_case.py` for those binaries. `make BUILD_DIR=build/h2 clean` removes the selected products and generated headers. Use paths without spaces and keep one build configuration per directory during concurrent builds.

| Target | Scope with the built-in H₂ mechanism |
| --- | --- |
| `make check-tools` | Python unit tests for the case runner, offline reports, build rules and Sod reference |
| `make check-build` | CPU compilation, C++ unit tests and case preflight without a flow time loop |
| `make check-gpu-build` | CUDA-only compilation, GPU unit checks, preflight and zero-step previews |
| `make check-guards-gpu` | Build three separate CUDA test programs. Check allocation boundaries, output consistency and cleanup after allocation, graph and output failures without advancing the flow. See [GPU checks](GPU_QUICKSTART_CN.md#3-按需选择检查范围) |
| `make check-quick` | CPU setup checks plus inert flow tests of up to 12 steps each |
| `make check-quick-gpu` | GPU setup plus nonreacting tests of at most 12 steps each, including V-T relaxation |
| `make check-rates-gpu` | Check 4 EQ and 48 NEQ states, including reaction heat release. Requires Cantera and NumPy |
| `make check-custom-rates-gpu` | Build an isolated 0D CUDA test mechanism and check directional rates with Cantera, NumPy and PyYAML |
| `make check-sources-gpu` | GPU reactor checks, a stationary 0D/2D/3D source comparison and synthetic single-step tests for the chemistry limit, including overset grids and restart replay |
| `make check` | Also run small CPU reactor, restart and history tests |
| `make check-gpu` | GPU-only suite including reactive restart and history checks |
| `make check-gpu-inspect` | Separately build the offline reader and inspect CUDA zero-step checkpoints |
| `make check-reference` | Optional 0D comparison using Cantera, NumPy, SciPy and PyYAML |

Use `make -j2` to compile the GPU solvers. Add `check-gpu-build` to check the setup without entering the flow time loop. Set `PYTHON` to select a Python interpreter. The fast targets leave the larger regression and benchmark suites to explicit invocations.

## GPU selection and independent sweeps

```bash
./odw2d_gpu --list_gpus
./odw3d_gpu --device 0 --nx 12 --ny 6 --nz 2 --dry_run 1
python3 tools/odw_case.py plan examples/h2_sweep.json --devices 0,1
```

The three CUDA binaries list visible GPUs as JSON and accept a zero-based `--device`. Ordinals follow the current process's `CUDA_VISIBLE_DEVICES` mapping. The preflight line and performance JSON record the selected device and compute capability.

The case runner accepts distinct comma-separated ordinals with `--devices`. Use this option or a case-level `device` setting. The example assigns four independent cases to devices 0, 1, 0, 1. The runner checks all jobs before launching at most one solver per assigned GPU. Each flow stays on a single GPU. Without `--devices`, execution remains serial.

Match parallel summary rows by ID since they are flushed in completion order. The report follows manifest order. A pause or fatal error stops new submissions while active solvers finish. `--keep-going` continues after failures and still respects pauses. Recovery can change device assignments. Reused rows keep their original GPU information.

## Plan and check cases without advancing the flow

```bash
python3 tools/odw_case.py plan examples/h2_sweep.json
python3 tools/odw_case.py check examples/h2_sweep.json --backend gpu
python3 tools/odw_case.py check examples/thermal_inlet.yaml
```

Use [h2_sweep.json](examples/h2_sweep.json) for a four-case EQ/NEQ and equivalence ratio sweep or [thermal_inlet.yaml](examples/thermal_inlet.yaml) for a 3D inlet table and two plane probes. JSON needs only Python 3. YAML also needs PyYAML. `plan` expands argument lists without launching a binary. `check` invokes each binary with `--dry_run 1`. The solver name selects the dimension and backend. Use `--bin-dir` for an alternate build directory. File options resolve relative to the case file.

Give fixed solver flags without leading dashes in `options`. Use lists for repeated `bc`, `bc_file` or `plane_probe` entries. Each `sweep` list contributes one Cartesian-product axis. Do not repeat an axis in `options` or `--set`. The runner manages output filenames, performance reports, dry runs and checkpoints. Set `history_every` and `restart_every` to enable the corresponding files.

```bash
python3 tools/odw_case.py run examples/h2_sweep.json --out-dir runs/first
python3 tools/odw_case.py run examples/h2_sweep.json --resume-from runs/first \
    --set max_steps=80 --out-dir runs/continued
```

`run` checks the entire batch before creating a new directory. It runs jobs sequentially by default, records commands and preflight results in `manifest.json`, and flushes `summary.csv` after every job. Each job has its own `solver.log`, `perf.json`, optional `history.csv`, `state.odwrst` and `flow` outputs. Existing directories are refused. Continuation needs the same sweep values and order. The solver checks checkpoint compatibility. A failed job returns a nonzero batch status even with `--keep-going`.

To finish a partially completed batch, use `--recover-from` with the same case and a new output directory. You can inspect the selection first.

```bash
python3 tools/odw_case.py plan examples/h2_sweep.json --recover-from runs/first
python3 tools/odw_case.py run examples/h2_sweep.json --recover-from runs/first --out-dir runs/recovered
```

- `--resume-from` extends **every** job and requires a checkpoint per job. `--recover-from` reuses successful jobs, restores interrupted jobs from the latest checkpoint if present and starts any remaining jobs from scratch. Remove the stop flag before continuing.
- Recovery checks the recorded command, sweep order, binary and input paths, byte sizes and SHA-256 digests. Use the same build and case options. Only the stop controls and checkpoint frequency may change. Old manifests without file records can still be used with `--resume-from`. Recovery preflights pending jobs, including their checkpoint checks.
- `result_dir` in `summary.csv` locates each job. A row marked `reused` points to the existing output without copying large files. Keep earlier directories for chained recovery or extension.

Both benchmark suites select CUDA solvers only. `--plan` prints commands without a GPU or a build. `--preflight` asks each binary for cell counts and memory requirements without advancing time. Add `--bin-dir build/h2` for an isolated build.

```sh
python3 tools/hfoam_bench.py --suite quick --plan
python3 tools/hfoam_bench.py --suite standard --preflight --out memory.json
```

Omitting both options starts timing runs. Use `--warmup 1 --repeat 3 --out times.json --md-out times.md` for the median of three independent processes following one warm-up per case. JSON keeps individual measured samples. MCUPS, loop time, cell and step counts come from each solver's performance JSON. Process time includes startup and output. Telemetry is sampled after exit and cannot measure peak VRAM. It is omitted when multiple devices make identification ambiguous.

## Mesh quality before time integration

```bash
python3 gen_plot3d_sample.py channel.xyz --nx 60 --ny 30
./odw2d_gpu --grid channel.xyz --mesh_quality 1 --dry_run 1
./odw3d_gpu --msh tests/odw3d_mixed.msh --max_cell_ratio 3 --max_nonorth_deg 15 --dry_run 1
python3 tools/odw_case.py init examples/overset_preview.json --out-dir runs/grid
python3 tools/odw_report.py runs/grid -o grid.html --view quality
```

The 2D and 3D solvers can emit one `mesh_quality={...}` line per block. A dry run only prints the data. A preview or run also records the array under `mesh_quality` in the optional performance JSON and the batch manifest. Each block includes holes. Overlap areas or volumes are counted in each block, so the sum cannot be used as the physical domain measure.

Optional limits enable diagnostics and reject the grid before field output. Examples above illustrate usage. No extra thresholds apply by default.

* `--min_cell_h` sets the minimum length in metres, computed as area over longest edge in 2D or volume over largest face in 3D.
* `--max_nonorth_deg` bounds the angle from the owner-outward face normal to the owner-to-neighbour centre vector on interior faces, in [0, 180] degrees.
* `--max_cell_ratio` bounds the larger-to-smaller adjacent cell area or volume ratio. The limit must be at least 1.

Comparisons allow relative roundoff of about `1e-12` in lengths and ratios and `1e-10` degrees in angles. Relative closure is the norm of the sum of outward face vectors divided by perimeter or surface area. IDs are zero-based per block, using `j*nx+i` in 2D and internal cell order in 3D. With no interior faces both pairs are `-1` and angle and ratio use 0 and 1 as placeholders.

## Inspect initial regions without taking a time step

```bash
python3 tools/odw_case.py check examples/initial_regions.json
python3 tools/odw_case.py init examples/initial_regions.json --out-dir runs/preview
# Open runs/preview/case-0001/flow_neq_init.vtk in ParaView.
./odw3d_gpu --nx 20 --ny 10 --nz 4 --init_only 1 --mode neq --Ma1 0 \
    --init_box 'x=0:0.002,z=0:0.0002,T=900,Tv=600,p=110000' --out preview3d
```

The `init` action runs preflight and exports the starting state with `--init_only 1`. A supplied checkpoint is inspected at its stored time. No step is taken. See [initial field conventions](INFLOW_OUTPUT.md#initial-regions) for the overlap rule, available fields and output names. The [example](examples/initial_regions.json) covers 800 and 200 cells after resolving overlap.

The 2D and 3D CUDA solvers also accept named species in each box. Use `--init_box 'X_O2=1,X_N2=3.76'` for mole ratios or `--init_box 'x=0:0.002,T=900,Y_H2O=1,Y_N2=3'` for mass ratios. Omitted species get zero when a composition is supplied. This works with generated mechanisms and leaves the inlet unchanged. The [mixed example](examples/heat_regions_gpu.json) uses two rows of [synthetic states](examples/rates_gpu.csv) to exercise both signs of the heat release field in a single snapshot.

Set signed Cartesian velocities in m/s with `--init_box 'x=0:0.002,u=120,v=-30'`. In 3D, `--init_box 'w=-250'` starts the entire interior moving along −z. Once a component is given, missing components are zero. Use either velocity components or Mach and theta in each box.

CUDA regions also support [disks and annuli](examples/radial_gpu.json), cylinders, balls and spherical shells. Use `--init_box 'cx=0.003,cy=0.0015,r=0.0008,T=900'` for a disk in 2D or a z-aligned cylinder in 3D. Add `cz` for a ball, `rmin` for a hollow interior, or axis intervals for clipping. See the [selection rules](INFLOW_OUTPUT.md#initial-regions).

For a common base composition use `--inflow_mix 'X_H2=2,X_O2=1,X_N2=3.76,X_H2O=0.1'` or `--inflow_mix 'Y_N2=77,Y_O2=23'`. This works with built-in and generated CUDA mechanisms. The 2D and 3D solvers use the mixture in the base field and inlet. Initial regions can still override their own composition. A 0D batch can share one mixture by supplying only `id,p_Pa,T_K[,Tv_K]` in the CSV. See [inflow conventions](INFLOW_OUTPUT.md#named-cuda-mixtures).

## Offline reports

GPU snapshots recover the requested fields on the device. 2D VTK-only output
transfers preformatted binary columns. The other paths transfer double-precision
rows once per grid even when writing both formats. See the
[snapshot fields and transfer counters](INFLOW_OUTPUT.md#snapshot-formats)
for details on `--full_out 0` and `snapshot_transfers` in `--perf_json`.

```bash
python3 tools/odw_case.py init examples/initial_regions.json --out-dir runs/regions
python3 tools/odw_report.py runs/regions -o regions.html --title "2D initial regions"
python3 tools/odw_report.py runs/regions/case-0001 -o points.json --max-cells 0
```

Open the self-contained HTML in a browser to inspect cells, sample traces, surface integrals and batch metrics in Chinese or English. The generator uses the Python standard library. Give it a batch or a single job directory and a new `.html` or `.json` file. By default reused jobs show summaries. Supply `--reused-root` to include old results under that directory.

- Inputs are `history.csv`, `points.csv`, `surfaces.csv`, `heat.csv`, `perf.json` and the latest 2D `flow_*_snapN.dat` or `flow_*_init.dat`. For a specific chart use e.g. `--view points --field p_Pa`.
- Use `--view heat` for integrated power, the last reaction breakdown and extrema by grid. The report accepts a standalone heat CSV. It keeps the location and temperature of each extreme over all samples before downsampling. An arrow links an extremum to a 2D snapshot when its grid, time and cell are present. Use `--view zones --field heat_release_W_m3` to open the signed field directly.
- With multiple cases containing heat logs, `--view cases --field heat_bg_W` compares final sampled powers. `heat_bg_max_W_m3` and `heat_bg_min_W_m3` compare extremes over all sampled times. Replace `bg` by `fg` for foreground values.
- Each signal retains endpoints and interval extrema, with up to 512 samples by default. Each 2D zone displays up to 24000 regularly sampled cells with 9 significant digits. Adjust `--max-points` and `--max-cells` or skip fields with `--max-cells 0`. Curved grids use logical cell order. For volumetric fields use `tools/hfoam_viz.py` on VTK.
- [pressure_pulse.json](examples/pressure_pulse.json) provides an optional 11-step inert pressure pulse regression. Use `run` with that file and a fresh directory to exercise peak tracking and point sampling. Zero-step previews do not measure solver throughput.

## v0.3 restart, probes and performance

After a CUDA restart, use physical time together with the background step to identify a sample. A run clipped by \`--tend\` can continue to a later instant at the same step number. In that case the first two samples have distinct times and the same step. Earlier replay states and exact duplicates are omitted.

All four executables support checkpoints and diagnostics. Keep the same mesh, mechanism, model, boundary conditions and time-stepping options when continuing. `--tend` and `--max_steps` are absolute limits. Use a fresh `--out` prefix to keep earlier snapshots and probe logs.

Checkpoint format v2 checks species and reactions, parsed inlet profiles, grid connectivity, patch conditions and numerical settings before restoring fields. It rejects v1 development files that lack input checks. In 3D, keep `--snap` unchanged because it clips the time step. Use the same backend for bitwise comparisons.

```bash
./odw3d_gpu --dry_run 1 --restart_save flow.bin
./odw3d_gpu --tend 2e-7 --restart_save flow.bin --out first
./odw3d_gpu --restart_load flow.bin --tend 5e-7 --out second --check_conservation 1 \
  --wall_forces 1 --plane_probe throat:x=0.003 --plane_probe span:z=0.0002 --perf_json run.json
```

- The versioned binary includes a checksum, the final state and the start of the last affected CFL interval. Continuation replays that interval so a shortened final step does not change the subsequent solution.
- Add `--restart_save flow.odwrst --restart_every 500` for long runs. Each multiple of 500 accepted background steps and the successful end of the run replace the same file via a temporary file in its directory. Without `--restart_every`, only the final checkpoint is saved. To keep updating the same file on continuation, pass both `--restart_load flow.odwrst` and `--restart_save flow.odwrst`. Keep enough space for two files during replacement.
- Keep inlet, mesh and patch files separate from outputs. Preflight checks aliases, including hard links and the numbered VTK and Tecplot names for the selected prefix. Use a fresh prefix to protect outputs from earlier runs.
- `--dry_run 1` validates the setup and reports persistent solver array sizes in decimal MB. CPU estimates cover host arrays and GPU estimates cover device buffers. Allocator overhead, CUDA context and temporary output storage are excluded. GPU preflight fails above 95% of free VRAM. `--perf_json` records steps executed this invocation, including replay, elapsed loop time, MCUPS and memory.
- `--check_conservation 1` prints initial and final background-domain integrals (unit depth in 2D) and 3D patch mass imbalance as a percentage of inflow.
- In 3D, `--wall_forces 1` reports fluid loads in N per patch using adjacent-cell pressure and a one-sided tangential velocity gradient at no-slip walls. Repeat `--plane_probe name:x=coordinate` for x, y or z cuts in metres. Each cut uses cell intersection areas, positive-axis mass flow in kg/s, mean static and total pressures in Pa, Mach and speed uniformity.

Run `python3 tests/v03_reliability_probes_checks.py` after building all four default targets.

### Pause at an accepted step

Add `--stop_file STOP --wall_limit_s 3600 --restart_save state.odwrst --perf_json perf.json` to a flow command. Both limits are optional. Create a regular file named `STOP` in the working directory to request a pause. The solver leaves it untouched. Clear the flag before continuing with `--restart_load state.odwrst`.

- An existing flag pauses at the initial or loaded state, before replay. During a run the solver checks after each CPU step, after up to ten steps on the 2D GPU or after a 3D GPU batch (`--sync_batch`). A restart first passes the loaded step. No partial overset or chemistry update is saved.
- The positive wall limit measures seconds in the time loop. It is a soft limit. Leave time for a batch and final output. Choose `--restart_every` as well for protection from forced termination.
- `perf.json` includes `loaded_step`, `final_step` and `stop_reason` (`init_only`, `tend`, `max_steps`, `stop_file` or `wall_limit_s`). A controlled pause returns 0 from the executable after normal finalization.
- The case runner resolves `stop_file` relative to the case file. Either limit enables a per-job `state.odwrst`. A pause writes `paused` in `summary.csv` and ends the batch even with `--keep-going`. The runner exits with 3 on pause or 1 if any job failed.

The `p_max_smokefoil` field and checkpoint pressure maxima include the initial state and every accepted global step endpoint, including a shortened last step. Intermediate RK states and internal 2D foreground substeps are excluded. Probe cadence does not affect this history. Resuming an older file cannot recover peaks that were never stored.

### Inspect and compare checkpoints offline

```bash
make odw_inspect
./odw_inspect state.odwrst --header-only
./odw_inspect state.odwrst --json > state.json
./odw_inspect full.odwrst --compare resumed.odwrst --atol 1e-9 --rtol 1e-7
make check-inspect
```

This standalone C++17 reader accepts native-endian v2 files, including custom mechanisms, without loading the mesh or using CUDA. It streams both records to check size, clock ordering, finite values and checksum, and reports current field ranges. `--header-only` skips payloads and returns `verified=false`. Use the solver preflight to check whether a specific case can load the file.

Comparison requires matching layout and input fingerprints. Both records are verified. Only current states are compared. Step numbers must agree. Set the time tolerance in seconds with `--time-atol`. Field values and 2D wall displacement pass when `|a-b| ≤ atol + rtol × max(|a|, |b|)`. All tolerances default to zero. Reports include the maximum absolute difference and its zero-based grid-local cell index. Exit codes are 0 for success, 1 for invalid or incompatible inputs and 2 for differences outside tolerance.

Species follow mechanism order as `rhoY[i]`. SST stores k and ω in 2D and ρk and ρω in 3D. `temperature_hint_K` is an iteration cache. Inspect physical temperatures with `--restart_load ... --init_only 1`.

## Time histories at named points

Add `--point_rates 1` to a CUDA flow run to append local species production and reaction progress rates. The columns and units match `odw0d_gpu --rates 1`. Use the [3D overset example](examples/probe_rates_gpu.json) with `init` or combine `--restart_load` and `--init_only 1` to probe a compatible checkpoint without advancing it.

Samples use the conserved state at the recorded time and include the two-temperature correction. They precede PaSR mixing and exclude transport and substep limiting. The built-in mechanism returns zero below 450 K. The option requires active chemistry with at least one reaction and excludes V-T-only mode. The optional rate buffer uses `8 × (NS + 2 NR + 1)` bytes per probe, plus `16 × NR` bytes for `--rate_pairs 1`. The built-in mechanism uses 384 or 688 bytes respectively.

```bash
./odw2d_gpu --dx 1e-4 --init_only 1 --point_csv points.csv \
    --point_probe left:0.00105,0.00155 --point_probe right:0.00505,0.00155 \
    --point_max_dist 8e-5 --point_every 10
```

Use `name:x,y,z` in 3D. Coordinates and the optional maximum distance are in metres. The solver selects the nearest active cell in either grid, excluding holes and interpolation receivers. Preflight reports the cell centre and offset. Equidistant cells are resolved in background then foreground storage order. The probe follows that cell during rigid ALE translation. Each row records the actual moving centre, initial offset, density, pressure, T, Tv, velocity, Mach and all species mass fractions. CUDA gathers just the selected samples.

The first and last states are always included. The default interval is 100 accepted background steps, independent of the history and checkpoint intervals. Replayed steps are skipped. The case runner accepts a `point_probe` list and generates `points.csv`. See the [2D](examples/initial_regions.json) and [3D](examples/thermal_inlet.yaml) examples.

### Moving grids and walls

`--move_vy V --move_amp A --move_freq f` translates both grids along y with velocity `V + A sin(2π f t)`. V and A are velocities in m/s. The frequency f is in Hz. Zero frequency leaves only V. Probes follow the selected cell. Both 2D and 3D field coordinates and probes use the analytic displacement at the reported time.

2D ALE fluxes use the mean grid velocity over each accepted step. Harmonic motion updates CFL every step with an upper bound that includes the amplitude and disables CUDA Graph replay. Constant speeds still support graph replay. No-slip stresses use relative velocities and the energy update includes wall work. Use `--dt_max` to control phase resolution and global time stepping for unsteady results. Local time stepping targets steady convergence. Checkpoints made with the old 2D harmonic integrator are incompatible.

The 2D CUDA overset CFL reduction includes the active foreground cells. It projects the mesh-relative velocity onto the rotated axes and includes the Fick bound when enabled. With N equal foreground substeps the shared interval is bounded by the minimum of the background limit, N times the foreground limit and `--dt_max`. N is the spacing ratio rounded up, at least one. The estimate is held between CFL updates. With local stepping this bound controls the shared clock and foreground, while the background retains per-cell pseudo-time steps. Reinitialize 2D overset checkpoints created before the foreground CFL change. Overset interpolation still does not conserve combined integrals exactly.

## 2D CUDA wall exchange and loads

```sh
./odw2d_gpu --dx 1e-4 --noslip 1 --wedge_x 0.002 --wall_T 400 \
  --T1 800 --Tv1 1500 --mode neq --chem 0 --Ma1 0 --init_only 1 \
  --surface_csv wall.csv --out_fmt none
python3 tools/odw_case.py init examples/wedge_wall_gpu.json --out-dir runs/wedge-wall
python3 tools/odw_report.py runs/wedge-wall -o wall.html --view surfaces --field wall_heat_W
```

On Cartesian and Plot3D grids, `--wall_T K` sets the no-slip wall temperature from the first face selected by `--wedge_x`. Use 100–30000 K and `--noslip 1`. Omit the temperature for an adiabatic wall. Restart checks the prescribed temperature.

The CUDA wall step follows viscosity. Each wall cell solves e(T′) − e(T) = β (Tw − T′) with β = Δt μ cp A / (0.72 ρ V dn) and normal wall distance dn. Conductivity is frozen at the start of this substep. EQ includes the change in vibrational energy. NEQ keeps vibrational energy fixed. Mass, momentum and composition stay fixed in the thermal step. This first-order splitting models conduction only. Check temporal convergence for transient work.

`--surface_csv file --surface_every N` reports the physical bottom wall for a **one-metre span**. A single CUDA aggregate gives area, pressure loads, tangential shear estimates and adjacent gas temperatures. Isothermal walls add the prescribed temperature, outward conductive power and mean, minimum and maximum heat fluxes from the accepted state. Sampling includes both endpoints and defaults to every 100 steps.

The [2D example](examples/wedge_wall_gpu.json) excludes the upstream 2 mm and cools the remaining 4 mm. An interior overset grid is supported. Preflight rejects masks covering sampled faces or a second overlapping active foreground wall.

## 3D boundary and section histories

```bash
./odw3d_gpu --nx 12 --ny 6 --nz 4 --init_only 1 --out_fmt none \
  --surface_csv surfaces.csv --surface_every 5 --wall_forces 1 \
  --plane_probe throat:x=0.003 --plane_probe span:z=0.0002
python3 tools/odw_case.py init examples/thermal_inlet.yaml --out-dir runs/inlet-preview
```

Both 3D solvers write a row per boundary patch and named plane at the initial or loaded state, then every N accepted background steps (default 100) and at the end. The case runner enables `surfaces.csv` when `surface_every` is present. Use unique plane names. `--dry_run 1` checks the cuts and reports how many cells are needed without creating the CSV.

- `kind` distinguishes `plane` and `patch`. Each row has time, area, signed mass flow, area-averaged pressure, total pressure, Mach, translational temperature and species mass fractions. `mdot_<species>_kg_s` is the integral of local mass fraction times the signed bulk mass flux, excluding diffusion. Total pressure uses the local sound speed and a frozen local heat-capacity ratio.
- Fixed laboratory planes use positive-axis flow and report speed uniformity `U_unif`. Patches use outward flow relative to the moving mesh. With `--wall_forces 1`, wall patches include pressure loads `Fx_N` through `Fz_N` and shear estimates `Fvx_N` through `Fvz_N`. Inapplicable fields are empty.
- Overset diagnostics use the background representation including its interpolated cells. CUDA evaluates accepted states, prescribed patch conditions, area integrals and speed variance on the device. It transfers one aggregate per patch or plane back to the host. Geometry is batched in groups of up to 16,384 contributions and stays resident for one-batch stationary cuts. Terminal summaries use the same reductions. A fixed y-plane on a moving mesh must continue intersecting the domain. A time-integrated balance additionally needs the numerical stage fluxes.

## Run history and uniform initial conditions

The 2D CUDA overset solver fills the background fringe and holes whenever the foreground catches up. Writing a snapshot leaves the next step's inputs unchanged. This update invalidates previous 2D CUDA overset checkpoints. Interpolation still does not guarantee global flux conservation across the overlap.

All four flow binaries accept `--Ma1` (nonnegative Mach number) and `--p1` (positive static pressure in Pa) in addition to `--T1`, `--theta` and mixture controls. To monitor a run without writing a flow snapshot every few steps, use

```bash
./odw2d_gpu --dx 64e-6 --Ma1 7 --p1 101325 --T1 300 --mode neq \
  --tend 5e-6 --snap 0 --out first --history_csv first.csv --history_every 50 \
  --restart_save flow.odwrst --restart_every 250 --perf_json first.json
```

The CSV contains the starting state, multiples of `--history_every` (default 100) and the final state. Each row is flushed immediately. On restart, the first row is the loaded state and replay steps are suppressed. Use a different CSV for each invocation. The history reports background-domain mass, momentum and total energy, temperature and pressure extrema, maximum Mach and maximum absolute temperature split. The 2D thickness is one metre. Overset results include the background overlap and exclude the foreground.

`rho_rel_l2` and `p_rel_l2` are volume-weighted relative L² changes from the preceding sample, zero for the first row. They depend on sample spacing and do not measure the discrete equation residual. Local time stepping uses pseudo-time. CUDA keeps two previous values per cell and reduces statistics on device. Without `--history_csv` these buffers and reductions are disabled.

With `--check_conservation 1` CUDA reduces raw conserved quantities on the device and returns one record per endpoint. The 3D GPU checkpoint writer completes pressure peaks in separate device storage. GPU restores check physical state on both grids before using an endpoint or replay frame. Dry runs check the file layout, configuration, checksum and finite values without restoring device fields.

With `--history_species 1`, both CUDA flow solvers append five columns per species, e.g. `mass_H2_kg`, `Y_H2_min`, `Y_H2_max`, `Y_H2_min_cell` and `Y_H2_max_cell`. Ties select the lowest zero-based background cell index. Two GPU reduction passes transfer one additional record per species per sample. The case runner creates `history.csv` automatically with `--set history_species=1`.

Mass integrates the stored partial density. Dividing it by the decoded mixture density preserves negative fractions for diagnostics. `species_mass_rel_error` is (sum of species masses − mixture mass) / mixture mass. The built-in mechanism also reports `element_H_kg`, `element_O_kg` and `element_N_kg`. A time-dependent balance additionally requires boundary fluxes and any overset exchange.

### CUDA relaxation without reaction

The first chemical substep directly visits all eligible cells for NEQ and custom mechanisms. The 2D overset mask and the built-in EQ energy prefilter use compact lists. Both flow solvers group warp reservations for the remaining stiff cells. 3D allocates PaSR mixing times only when they are used. `check-gpu-build` covers partial warps and sparse lists without time integration.

Use `--mode neq --chem 1 --vt_only 1` with a mechanism containing vibrational modes. Both CUDA solvers exchange translational/rotational and vibrational energy without applying chemical or PaSR sources. Only vibrational energy and its inversion hint change in this source step. Transport, diffusion and boundaries can still affect the solution. Use `--chem 0` without `--vt_only 1` to disable both processes.

CUDA now evaluates non-equilibrium relaxation using the state after transport even for cold inlets with equal initial temperatures. The reduced mechanism still skips relaxation at T < 350 K when |T−Tv| < 1 K and chemistry at T < 450 K. In 2D the terminal prints accepted background maxima for T and the signed T−Tv. History records the largest absolute difference. The new reduced NEQ source selection invalidates older reactive CUDA restarts with the default equal-temperature inlet. V-T-only and full-chemistry restarts have distinct fingerprints.

### Choosing the 2D CUDA time step

Use `--cfl_every N` to update the CFL estimate every 1 to 10 accepted background steps (default 10). For rapidly changing states, `--cfl_every 1` checks both grids each step at the cost of more reductions. Harmonic motion always uses 1. Even intervals support CUDA Graph replay. Odd intervals use direct launches so the solver can track the swapped field buffers. Restart with the same effective interval. `--dt_max` still caps the time step.

### Locating the CFL limit on CUDA without advancing time

```bash
./odw2d_gpu --dx 1e-4 --overset 1 --ov_dx 5e-5 --ov_alpha 0 \
  --mode neq --Ma1 0 --T1 300 --theta 0 --inflow_mix Y_N2=1 --chem 0 --diff 0 --cfl 0.1 \
  --init_box cx=.002025,cy=.000825,r=2e-6,T=1500 --cfl_preview 1 \
  --init_only 1 --out_fmt none --perf_json perf.json
```

Both flow solvers accept `--cfl_preview 1`. The terminal and `perf.json` report one record per grid at initialization or at the loaded checkpoint, before any replay. `--dry_run 1` only budgets the scratch space. Use `--init_only 1` for an actual estimate with zero steps. No reaction step, transport update or change to temperature hints or pressure peaks is required.

* `dt_cfl_s` is the CFL-scaled local step on that grid. The winning cell is zero-based, with ties resolved by the smallest index. Locations include the vertical grid displacement. `flow` includes acoustic and advective effects and, in 3D, viscous, wall and SST terms when applicable. `fick` indicates the separate species diffusion bound.
* In 2D take the smaller `dt_limit_s` across grids. Each value includes the fixed substep multiplier and the `--dt_max` cap. The example gives about 14.16 ns on the background and 6.33 ns on the foreground after two substeps. The CFL check covers the entire background and only evolved foreground cells. The 3D check covers active cells and reports the background step and an independent foreground substep. There is no fixed `substeps` count on the 3D foreground.
* A grid with zero `checked_cells` has no limiting cell. This diagnostic estimates a fresh CFL update. Replay, end time, 3D output times, subcycling and retries can change the accepted step. It does not test chemical stiffness. For that, use `--chem_preview_dt` with reactions enabled.

To review the example offline, run the following commands. In the CFL tab, click a cell number to open its temperature field when a matching 2D snapshot is available.

```bash
python3 tools/odw_case.py init examples/cfl_gpu.json --out-dir runs/cfl
python3 tools/odw_report.py runs/cfl --view cfl_preview --out runs/cfl.html
```

In a batch, select `--view cases --field cfl_dt_limit_s` for the shared background clock. The columns `cfl_bg_dt_limit_s` and `cfl_fg_dt_limit_s` retain each grid's limit separately. The 3D foreground is excluded from the shared clock estimate. The CSV also preserves the complete per-grid records as JSON.

### Time-dependent spatial inlet profiles

The 2D CUDA default `--inflow_stages 2` samples an unsteady inlet at the
predictor and corrector times, including an interval clipped by `--tend`.
Use `--inflow_stages 1` to replay the previous start-only convention.
Checkpoints with an unsteady inlet require the same convention.

```bash
python3 tools/odw_case.py check examples/time_height.json
./odw2d_gpu --mode neq --dx 1e-4 --inflow_csv examples/time_height.csv \
  --inflow_at 0.001,1e-8 --inflow_at 0.002,3e-8 --dry_run 1
```

The 2D and 3D solvers read [time-height tables](examples/time_height.csv). Each time slice may have different height stations. The solver interpolates along y first and then in time. Repeat `--inflow_at y_m,time_s` to query the common inlet without advancing the flow. Batch manifests store the samples under `inflow_samples`. See [inlet conventions](INFLOW_OUTPUT.md#boundary-conditions) for units and precedence.

On CUDA the inlet may also vary in composition. The [3D example](examples/species_inlet_gpu.json) interpolates [mole ratios](examples/species_inlet_gpu.csv) at each inlet face. Use `Y_` columns for interpolation in mass fractions. Each row is normalized before interpolation. See [composition, precedence and restart rules](INFLOW_OUTPUT.md#changing-composition-at-the-boundary).

## CUDA reactor ensembles

`odw0d_gpu` assigns one CUDA thread per independent, homogeneous adiabatic constant-volume reactor. It shares the GPU flow solvers' mechanism, thermodynamic conversion, V-T relaxation and implicit chemical updates. Preview [five initial conditions](examples/reactors_gpu.csv) without advancing time.

```bash
make odw0d_gpu
./odw0d_gpu --mode neq --conditions_csv examples/reactors_gpu.csv --dry_run 1
./odw0d_gpu --mode neq --conditions_csv examples/reactors_gpu.csv --init_only 1 --out initial.csv
python3 tools/odw_report.py initial.csv -o initial.html --view reactors --field Tv_K
```

For a single state use `--T1`, `--Tv1`, `--p1` and `--phi`. For batches use `--conditions_csv` instead. Its header is `id,p_Pa,T_K,phi[,Tv_K]`. Custom mechanisms omit `phi` and share the compiled composition or `--inflow_Y`. IDs must be unique ASCII letters, digits, dots, underscores or hyphens, without a leading hyphen. A Tv column needs NEQ and a mechanism with vibrational modes. Otherwise each reactor starts at Tv=T.

The following optional example advances the V-T source only.

```bash
./odw0d_gpu --mode neq --vt_only 1 --conditions_csv examples/reactors_gpu.csv \
  --dt 1e-8 --max_steps 11 --sample_every 1 --out relax.csv --perf_json relax.json
python3 tools/odw_report.py relax.csv -o relax.html --view reactors --field T_minus_Tv_K \
  --reactor-id relax --reactor-id reverse
```

* Defaults are `--mode eq --T1 1500 --p1 101325 --dt 1e-9 --tend 2.5e-5` in K, Pa and s. The last step clips to the requested end time. `--batch_steps 64` limits steps per kernel. Only sampled states need full readback.
* The default `reactor_gpu.csv` records all IDs in input order at step zero, every `--sample_every 10` steps and at completion. `--summary_only 1` writes just the final states. Fields include initial conditions, thermodynamic quantities, energy densities, mass fractions, relative mass change and substep cap hits. Only a complete CSV replaces the destination.
* `ignition_s` interpolates the first rise of `--ignition_dT` (default 400 K) above each initial temperature using every full step. It stays empty for nonreactive runs and unreached thresholds. V-T exchange can also raise T, so this indicator alone cannot establish ignition. Repeat `--reactor-id` to select particular traces in a large CSV.

### Instantaneous production and reaction progress

```sh
./odw0d_gpu --export_yaml h2_builtin.yaml
./odw0d_gpu --mode eq --conditions_csv examples/rates_gpu.csv \
  --rates 1 --init_only 1 --out rates.csv
python3 tools/odw_report.py rates.csv -o rates.html --view reactors --field omega_OH_kmol_m3_s
```

The [four synthetic mixtures](examples/rates_gpu.csv) include radicals so that both forward and reverse rates can be inspected. Follow `id,p_Pa,T_K` and optional NEQ `Tv_K` with all `Y_<species>` columns in mechanism order. The composition columns replace `phi` or the custom mechanism's fixed `--inflow_Y`. Each row must be nonnegative with a finite positive sum. The reactor normalizes each row and preserves the initial mixture in `Y0_*`.

For mole ratios use `X_<species>` throughout. The default `--species_columns ordered` checks that every species is present in mechanism order. With `--species_columns named`, a subset in any order is accepted. Omitted species are zero. Column names are case-sensitive. CUDA converts mole fractions to mass fractions at initialization, so `Y0_*` always reports mass fractions. Try the [three-column mixture file](examples/moles_gpu.csv).

```bash
./odw0d_gpu --mode neq --conditions_csv examples/moles_gpu.csv \
  --species_columns named --init_only 1 --out moles.csv
```

Use `--rates 1` with enabled chemistry to record instantaneous net species production `omega_<species>_kmol_m3_s` and net reaction progress `rop_<index>_kmol_m3_s` in kmol/(m³ s). The one-based reaction index follows mechanism order. Positive progress indicates net forward reaction. These are the source rates before the implicit update. The built-in mechanism returns zero chemistry below the solver's 450 K cutoff.

### Forward and reverse progress

Use `--rates 1 --rate_pairs 1` on a CUDA reactor or `--point_rates 1 --rate_pairs 1` on a 2D or 3D GPU probe. The [probe example](examples/probe_rates_gpu.json) enables both. The CSV appends `rop_fwd_<index>_kmol_m3_s` and `rop_rev_<index>_kmol_m3_s` for each reaction. Either direction can be large when the net progress is close to zero. An irreversible reaction has zero reverse progress. Both directions include the applicable concentration, third-body, falloff and temperature factors, before PaSR mixing.

The solver records the original net value separately. Small rounding differences are expected when subtracting the two CSV columns. The optional storage adds 16 bytes per reaction per sampled reactor or probe on the device and the same amount on the host. With the option off, existing CSV columns and memory estimates are unchanged. Choose **Rate pairs** in the offline report to compare both directions in the last sample. The bars show their shares within each reaction. The list is ordered by the sum of both rates.

`--export_yaml` alone exports the built-in EQ rates, NASA7 data and mode metadata. Two-temperature corrections and V-T dynamics are outside that export.

### CUDA heat release across a grid

Use `--heat_csv heat.csv --heat_every 10 --heat_reactions 1` to integrate the instantaneous chemistry sampled by `--point_rates`. Each grid gets its own row at initialization or restart, every ten accepted background steps in this example, and at termination. The default interval is 100. The case runner supplies the path when `heat_every` is present or `heat_reactions` is enabled.

The signed `heat_release_W` sums cell power over the active volume. `heat_positive_W` and `heat_negative_W` separate cells by the sign of their net heat release. The optional `heat_release_<index>_W` columns give the net contribution of each reaction. Local extrema retain their sign and include a zero-based cell index, moving coordinates, T and Tv. 2D uses one metre of span. Overset active volumes need not form an exact partition, so treat background and foreground separately.

Independently enable `--heat_field 1` to append `heat_release_W_m3` to basic or full VTK and Tecplot snapshots. Inactive cells have a zero placeholder. Filter on `iblank=1` when using overset meshes. All heat diagnostics default off and exclude PaSR mixing, wall conduction and V-T relaxation.

### GPU chemistry substep preview

Pass `--chem_preview_dt SEC` to any CUDA solver to evaluate a finite trial interval above 1e-18 s once on the initial or loaded state. Add `--init_only 1` to avoid advancing time. A dry run only checks the arguments and memory budget. This option requires enabled reactions, excludes V-T-only mode, and leaves integration settings and restart compatibility unchanged. There is no preview allocation when disabled.

```bash
python3 tools/odw_case.py init examples/probe_rates_gpu.json --out-dir runs/chem-preview
python3 tools/odw_report.py runs/chem-preview -o runs/chem-preview.html --view chem_preview
```

The GPU reuses the integrator's concentration limiter, including its numerical floors. It proposes a quarter of the shortest species timescale. A cell counts toward `split_cells` if that proposal leaves more than 1e-18 s of the trial interval. This snapshot precedes transport, V-T relaxation, PaSR scaling and the implicit update. Actual rates can change before and during integration. The estimate cannot predict the total number of substeps or a limit violation.

The console and `perf.json` report one `chem_preview` record per grid. Each grid uses the same trial interval, independent of local time stepping or foreground subcycling. Holes and interpolation receivers are excluded.

- `active_cells` includes the built-in low-temperature cutoff count (`cold_cells`) and other cells with exactly zero net species production (`zero_rate_cells`). Neither group contributes to the minimum.
- `min_substep_s` identifies the shortest proposal, its zero-based local `cell`, coordinates in metres and the limiting `species` when a species sets the timescale. Reactors use `reactor_id` in place of coordinates. Ties use the lowest index. Grids without any nonzero reaction sources omit the minimum and its location.
- Batch summaries retain the grid records. Compare cases with `--view cases --field chem_preview_split` for the total split count across grids or `--field chem_preview_min_dt_s` for the minimum.
- For a reactor CSV, add `--reactor-perf FILE` to the report command with the performance JSON from the same invocation. The preview and warnings cover all inputs even with a `--reactor-id` filter. The tool checks the count, final step, time and any reported reactor ID. These checks cannot identify all mismatched runs with identical metadata.

### GPU chemistry substep limit

The three CUDA solvers default to `--chem_max_substeps 16 --chem_strict 0`. The limit applies separately to each reactor or cell in each reaction source update. A nondefault policy requires enabled reactions and is part of the 2D/3D restart fingerprint. The default policy keeps compatible checkpoints usable.

On the last allowed call, the solver checks whether the proposed substep would leave more than 1e-18 s unconsumed. By default it consumes the entire remainder and warns at the end of the run. With `--chem_strict 1` it stops with a nonzero exit code and reports the step and location before taking the oversized substep. Reduce `--dt` (0D) or `--dt_max` (flow), or increase the positive integer limit and check time-step sensitivity. A zero count alone cannot establish time accuracy.

- Use `--perf_json perf.json` for the policy and `chem_forced`, the number of forced source updates executed **in this invocation**. Foreground subcycles and replayed steps count each time they run. The 2D/3D subset `chem_forced_fg` is already included in the total. These counters are independent of sampling and are never restored from a checkpoint.
- For a positive count, `chem_first_forced_step` is the earliest one-based outer step. Ties use background before foreground, then the lowest zero-based grid-local cell or reactor row. See `chem_first_forced_grid` (`bg`, `fg`, `reactor`) and `chem_first_forced_cell`. The 0D CSV column `substep_cap_hits` also counts calls that finish naturally at the limit.
- GPU batch runs include these diagnostics in `summary.csv`. Reusing a completed case preserves its original metrics. Use `--view cases --field chem_forced` in the [offline report](tools/odw_report.py) to compare cases. A blank entry means the metric was unavailable.

### Two-temperature rates and restart compatibility

The built-in CVCV efficiency uses the temperature arguments in [Shi et al. (2017), Eq. (5)](https://ira.lib.polyu.edu.hk/bitstream/10397/106528/1/Zhang_Assessment_Vibrational_Non-Equilibrium.pdf#page=5). The implementation keeps the repository's reaction directions, first controlling vibrational mode, α = 0.5, U = 50000 K, E_d/R = 55000 K and efficiency bounds [0.05, 5]. Nonpositive activation temperatures leave the CVCV correction at one. As Tv approaches T, the efficiency tends continuously to one. The zero inverse-temperature limit of the truncated partition function is evaluated analytically.

**Start a fresh built-in reactive NEQ run after upgrading from `deff406` or earlier.** The previous formula could jump to the upper bound across a 1 K difference. Both CUDA flow solvers reject those reactive NEQ checkpoints. This correction leaves EQ, frozen chemistry and V-T-only checkpoint compatibility unchanged.

`make check-gpu-build` checks the ratios of R5, R10 and R18 against the formula using only the GPU reactor and Python's standard library. With Cantera and NumPy, `make check-rates-gpu` checks all 19 reactions at 4 EQ and 48 NEQ states. [The test](tests/rate_gpu_checks.py) applies independent double-precision QCT-Park and CVCV expressions to Cantera's forward and reverse EQ rates. Each direction is checked against its own reference. The net progress error is scaled by the sum of both directions to account for cancellation. These static tests verify the implementation without integrating a reactor or validating its parameters against experiments.

### Heat release by reaction

Both `--rates 1` and `--point_rates 1` append `heat_release_W_m3` and `heat_release_<index>_W_m3`. Positive values release heat and negative values absorb it. In the offline report, select **Heat release** to rank the final contributions by magnitude for any reactor or probe.

Each contribution is `-ΔH × rop`. The GPU sums species molar enthalpies weighted by net stoichiometric coefficients to obtain ΔH. It uses the same caloric model as the energy flux, with `h = W × [(cv_tr + R) T + hf0 + ev(Tv)]` and `Tv = T` in EQ. This model anchors enthalpies to NASA7 at 298.15 K. The static check reconstructs the model enthalpies independently and checks individual contributions and their sum in both modes.

The diagnostic excludes V-T relaxation, wall heat transfer and transport. Total energy already contains formation energy, so the solver never adds this term to the update. A constant-volume temperature derivative also depends on the mixture caloric model.

## Legacy homogeneous reactor comparison

The legacy `make odw0d_cpu` target is separate from the CUDA build.

```bash
./odw0d_cpu --mode eq --T1 1500 --p1 101325 --phi 1 --dt 1e-9 --tend 25e-6 --out eq.csv
./odw0d_cpu --mode neq --T1 1800 --Tv1 700 --vt_only 1 --out relaxation.csv
./odw0d_cpu --export_yaml h2_builtin.yaml
```

The CSV records both temperatures, pressure, density, energy densities and every mass fraction. `ignition_s` interpolates the first crossing of the initial temperature plus `--ignition_dT` (400 K by default), independently of `--sample_every`. It prints `none` if the threshold is never reached. `substep_cap_hits` counts steps reaching the 16th chemistry substep.

Only the built-in single-temperature mechanism can be exported. The optional `python3 tests/cantera_checks.py` comparison uses [Cantera production rates](https://cantera.org/stable/python/kinetics.html#cantera.Kinetics.net_production_rates) and [SciPy BDF](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html) with the solver's translational, rotational and vibrational energy law. It checks integration of the same rate data, leaving the mechanism parameters and two-temperature corrections unvalidated against experiments. These libraries are optional for the solver.

## 2D species diffusion

```bash
python3 gen_plot3d_sample.py channel.xyz --nx 40 --ny 20
./odw2d_gpu --grid channel.xyz --diff 1 --mode neq --T1 700 --Tv1 500 \
  --init_box x=0:0.002,phi=1.8 --dry_run 1
```

- In 2D, `--diff 1` enables a separate explicit mixture diffusion step with enthalpy transport and, in NEQ mode, vibrational energy transport. Use `--le 1` to set a uniform Lewis number. The default uses the built-in H₂/air table or unity for a custom mechanism. The exterior diffusive flux is zero.
- Cartesian, single-block Plot3D and Cartesian backgrounds with rotated overset patches use the same CPU/CUDA face operator. Plot3D uses area-weighted faces with a transverse correction on nonorthogonal grids. Degenerate face geometry is rejected in preflight. A Plot3D background and `--overset 1` cannot be combined.
- A correction velocity removes net species mass flux. Both sides use the smaller local step for diffusion under LTS. A common per-face limiter restricts outgoing species and vibrational energy to the available inventory. Each foreground substep uses its own spacing and time increment. Interpolation between overset grids can still change the composite inventory.
- Earlier diffusion checkpoints used a different face update and could omit the Plot3D or foreground step. The model check rejects these. Start a fresh case when switching to the new diffusion operator.

### Turbulent and thermal transport

Both 2D backends accept `--turb 2 --sst_kin 100 --sst_win 1e5` for initial and inlet turbulent kinetic energy (m²/s²) and specific dissipation rate (1/s) on both grids. Use `--turb 1` for algebraic turbulence or `--turb 0 --noslip 1` for laminar viscosity and heat conduction. With only `--turb 0` the viscous step is off.

`--sct` controls turbulent species diffusion. Independent molecular diffusion uses `--diff`. Turbulent species fluxes carry enthalpy, and in two-temperature mode the total energy includes the diffused vibrational energy. Viscous momentum, heat and species use one coefficient per face and the smaller of the two local time steps. The selected transport model also runs on the foreground grid. The model check rejects older 2D viscous and turbulent checkpoints.

## 3D CUDA spanwise periodicity

Use `--periodic_z 1` to couple matching spanwise end faces. The [four-layer case](examples/periodic_gpu.json) demonstrates transport between the first and last layers. Built-in hex meshes support any positive layer count. The built-in tet subdivision needs an even layer count. See [mesh matching and overset requirements](ODW3D.md#cuda-spanwise-periodicity).

## 3D CUDA species diffusion

`odw3d_gpu --diff 1` adds Fick fluxes in both Heun stages. The default is off. Try the [closed, nonreacting GPU mixing case](examples/species_gpu.json) with `python3 tools/odw_case.py init examples/species_gpu.json --out-dir runs/mixing-init`. Use `run` with a new directory for the optional 11-step smoke test. Open its report with `--view points --field Y_H2` to inspect the air side.

The solver uses the same Lewis numbers as 2D. With `--diff 1 --turb 2`, eddy diffusion adds μₜ / Scₜ to the molecular coefficient μ / (0.72 Leᵢ). Use `--sct` to change Scₜ from 0.70. Changing diffusion settings invalidates the 3D restart. [Details and limits](ODW3D.md#cuda-species-diffusion) include the time step, face gradients and energy coupling.

## Custom gas mechanisms

Choose either input format. Cantera `.yaml` and `.yml` require PyYAML. CHEMKIN uses the Python standard library. Omit `--therm` for an inline thermo section.

```bash
python3 tools/mech_gen.py gas.yaml -o gas.cuh --inflow "CH4:1,O2:2,N2:7.52"
make gpu MECH=gas.cuh

python3 tools/mech_gen.py gas.inp --therm therm.dat -o gas.cuh --inflow "NH3:1,H2:1,O2:1.25,N2:4.7"
make gpu MECH=gas.cuh
```

The generator accepts NASA7 species and elementary, three-body, Lindemann and Troe reactions with up to three distinct species per side, excluding the collider. Unknown vibrational spectra use zero modes. The dense implicit solver needs memory proportional to the square of the species count.

Use `--inflow-mass` for mass amounts. Without `--inflow`, the first species has mass fraction one. The 2D and 3D solvers accept `--inflow_Y` with comma-separated mass fractions in header order and `--T1` in kelvin. Custom composition stays fixed across profiles. Run `make gpu` without `MECH` to restore the built-in H₂/air mechanism and its equivalence-ratio controls.

## Compressible cold flow

The dry-air build uses one species (28.9647 g/mol, γ = 1.4) and zero reactions. All four programs accept `--chem 0` to skip chemistry and V–T relaxation. The default is `1` for reactive mechanisms and `0` otherwise.

```bash
make MECH=mechanisms/air_1sp.yaml
./odw2d_gpu --chem 0 --mode eq --dx 64e-6 --max_steps 20
./odw3d_gpu --chem 0 --mode eq --mesh_type gmsh --mesh_file duct.msh \
  --bc 'inlet:total_inlet:pt=110000,tt=300,dir=1;0;0' \
  --bc 'outlet:pressure_outlet:p=101325' \
  --bc wall:noslip_wall --bc sym:symmetry --tend 5e-4 --snap 0
```

Both 3D backends read Gmsh 4.1 ASCII meshes in metres. Export first-order volumes and give every exterior triangle or quad one named physical group. Keep using `--msh` for Gmsh 2.2. Repeat `--bc` or use `--bc_file patches.txt` with one spec per line and optional `#` comments.

- For a prescribed kg/s inlet, substitute `--bc 'inlet:massflow_inlet:mdot=6e-5,tt=300'`. Both inlet types default to the inward normal. Use Pa and K. SST uses 1% inlet turbulence intensity.
- Prescribed inlets or pressure outlets start at rest unless you set `--Ma1`. Set initial static pressure with `--p1` (default 101325 Pa). Supersonic inlets extrapolate Mach and supersonic outlets ignore back pressure.
- `noslip_wall` defaults to adiabatic. On 3D CUDA, `--bc wall:noslip_wall:tw=400` sets an isothermal wall at 400 K. The final summary and `--surface_csv` give wall temperature, conductive power and mean heat flux, positive from gas to wall. See the [two-wall example](examples/wall_gpu.json) and [thermal model](ODW3D.md#cuda-isothermal-walls).
- Use `slip_wall` or `symmetry` for zero relative normal velocity without shear. Named patches print final area, outward mass flow (negative at inlets), mean static and total pressures and mean Mach. Use `--patch_stats 1` for built-in meshes.

Use a separate `BUILD_DIR` for air. Run `make gpu` without `MECH` to restore the built-in hydrogen mechanism in the selected directory.

### Sod shock tube

Use the [Sod test](https://doi.org/10.1016/0021-9991(78)90023-2) to check the inviscid flux and time integrator with chemistry off. The reference uses the [ideal-gas Euler wave curves](https://www.clawpack.org/riemann_book/html/Euler.html) at γ = 1.4. It splits cells at the wave fronts, integrates density, momentum and total energy over each cell, then recovers velocity and pressure.

```bash
# Build an independent air variant. PyYAML is needed for the mechanism.
make -j2 BUILD_DIR=build/air MECH=mechanisms/air_1sp.yaml odw2d_gpu
python3 tools/sod_check.py case --solver odw2d_gpu --nx 80 --tau 0.2 --out sod.json
python3 tools/odw_case.py check sod.json --bin-dir build/air
python3 tools/sod_check.py reference --nx 80 --tau 0.2 --out exact.csv

# Only these last two commands run and compare a flow calculation.
python3 tools/odw_case.py run sod.json --bin-dir build/air --out-dir runs/sod
python3 tools/sod_check.py compare runs/sod/case-0001/points.csv --tau 0.2 --out comparison.csv
```

Choose any of the four solvers and an even `--nx`. The left and right (ρ,u,p) states are (1,0,1) and (0.125,0,0.1). The unit scales are the left density, √(pₗ/ρₗ), left pressure and 6 mm length. Time τ = t√(pₗ/ρₗ)/L must precede shock arrival at the outlet. Profile CSVs use SI units. The JSON report gives mean absolute errors in these dimensionless variables along the probe line. `compare --tau` rejects an unintended stop time. `--max-l1` sets an optional error limit and returns status 1 on a miss.

`make -j2 check-sod-gpu` builds the air mechanism for CUDA in `build/air` and compares both GPU profiles with the exact solution on 32 columns with a 12-step cap. These are short regression checks. Use a sequence of finer grids at the same τ to study convergence.

## Quick Start

```bash
out=$(mktemp -d)

# 2D laminar NEQ setup (Ma = 7, theta = 33 deg)
./odw2d_gpu --dx 32e-6 --mode neq --max_steps 20 --out "$out/odw2d_neq"

# 2D turbulent k-omega SST + PaSR + no-slip wall (GPU)
./odw2d_gpu --dx 32e-6 --mode neq --turb 2 --noslip 1 --pasr 1 --max_steps 20 --out "$out/odw2d_sst"

# 3D hex background + rotating overset foreground (GPU)
./odw3d_gpu --mesh_type hex --nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 80e-6 --ov_alpha 15 --max_steps 20 --out_fmt tecplot --out "$out/odw3d_ov"

# 3D Gmsh 2.2 mixed-element mesh import (GPU)
./odw3d_gpu --msh tests/odw3d_mixed.msh --tend 1e-8 --out "$out/odw3d_gmsh"
```

All four programs stop at `--tend` or a positive `--max_steps`, whichever
comes first. In 2D, `--turb 0 --noslip 1` enables molecular viscous stresses
and heat conduction with an adiabatic wall. For 2D overset runs,
`--turb 2 --pasr 1` advances SST and uses local mixing times on both grids.

After building all four programs, run `python3 tests/v01_bug_regression.py`
with NumPy and VTK installed. The suite includes full 192 × 96 × 2 CPU and
GPU runs in both modes. It checks `make clean` in a temporary directory.

## Reference Benchmark

Default baseline case parameters follow the supersonic stoichiometric H₂/air oblique detonation wave benchmark (Ma = 7, T₁ = 300 K, p₁ = 101325 Pa, wedge angle θ = 33°):

- Wu et al., *Combustion and Flame* 282 (2025) 114530, Table 1 Case 1.

## License & Commercial Use

Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** — **free for non-commercial, academic, educational, and personal research use**.

**Commercial use is not permitted under this license.** For commercial licensing, multi-GPU/industrial customization, or engineering consulting, please contact the author via GitHub.
