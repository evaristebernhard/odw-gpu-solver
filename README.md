# odw-gpu-solver

Standalone **2D & 3D CUDA/C++17 GPU/CPU solver** for supersonic **H₂/air oblique detonation waves (ODW)** with thermal-chemical nonequilibrium (2-temperature V-T relaxation, 9-species 19-step kinetics), compressible turbulence (`k-ω SST` + PaSR + PySR symbolic-regression hook), ALE moving meshes, and overset grids.

Zero external CFD framework dependencies — builds directly with `nvcc` and `g++` (OpenMP).

> 中文使用说明见 [README_CN.md](README_CN.md) | 3D 求解器详解见 [ODW3D.md](ODW3D.md) | 入口与输出格式见 [INFLOW_OUTPUT.md](INFLOW_OUTPUT.md)

## Features

- **2D Structured Solver (`odw2d_gpu`, `odw2d_cpu`)**:
  - Cartesian and Plot3D (`.xyz`) curvilinear grids (`curvilinear_grid.cuh`, `curvilinear_tiled_fast.cuh`)
  - 9-species, 19-reaction H₂/air kinetics with equilibrium (1T) and thermal-chemical nonequilibrium (2T V-T) modes (`mech_data.cuh`, `thermo_vt.cuh`, `chem_step_v4.cuh`)
  - HLLC flux with Venkatakrishnan limiter, Fick species diffusion with correction velocity (`diffusion_fick.cuh`)
  - Local Time Stepping (LTS), ALE moving mesh, and 2D structured overset grids (`overset_2d.cuh`)
  - Compressible `k-ω SST` turbulence (`k_omega_sst_gpu.cuh`), PaSR turbulence-chemistry interaction (`pasr_tci.cuh`), and PySR symbolic turbulence hook (`turbulence_pysr_gpu.cuh`)
- **3D Unstructured Solver (`odw3d_gpu`, `odw3d_cpu`)**:
  - Face-based unstructured finite-volume solver supporting built-in hex (`--mesh_type hex`), conformal 5-tet (`--mesh_type tet`), Gmsh 2.2 ASCII `.msh`, and OpenFOAM ASCII `polyMesh` import (`unstruct_mesh_3d.hpp`)
  - 3D HLLC with Green-Gauss gradients and Barth-Jespersen limiter (`flux_hllc_3d_unstruct.cuh`, `flux_3d_gpu.cuh`)
  - 3D ALE moving mesh, 9-species 19-step 2T NEQ, 3D `k-ω SST` + PaSR, and 3D rotating overset (`overset_3d.cuh`)
  - FP32 primitive cache, cold-zone skip, and CUDA Graph acceleration (`solver_3d_gpu.cuh`)
- **Output Formats**:
  - VTK (`.vtk`), Tecplot ASCII (`.dat`), and CSV probe/profile outputs

## Build

Requires a C++17 compiler with OpenMP (`g++`) and NVIDIA CUDA Toolkit (`nvcc`) for GPU targets.

```bash
# Build all four executables: odw2d_gpu, odw2d_cpu, odw3d_gpu, odw3d_cpu
make all

# Or specify CUDA architecture / compiler explicitly
make all CUDA_ARCH=-arch=sm_89 NVCC=/usr/local/cuda/bin/nvcc

# Build CPU-only targets
make odw2d_cpu odw3d_cpu
```

All four executables support `--help` / `-h`.

## Custom gas mechanisms

Choose either input format. Cantera `.yaml` and `.yml` require PyYAML. CHEMKIN uses the Python standard library. Omit `--therm` for an inline thermo section.

```bash
python3 tools/mech_gen.py gas.yaml -o gas.cuh --inflow "CH4:1,O2:2,N2:7.52"
make all MECH=gas.cuh

python3 tools/mech_gen.py gas.inp --therm therm.dat -o gas.cuh --inflow "NH3:1,H2:1,O2:1.25,N2:4.7"
make all MECH=gas.cuh
```

The generator accepts NASA7 species and elementary, three-body, Lindemann and Troe reactions with up to three distinct species per side, excluding the collider. Unknown vibrational spectra use zero modes. The dense implicit solver needs memory proportional to the square of the species count.

Use `--inflow-mass` for mass amounts. Without `--inflow`, the first species has mass fraction one. All four binaries accept `--inflow_Y` with comma-separated mass fractions in header order and `--T1` in kelvin. Custom composition stays fixed across profiles. Run `make all` without `MECH` to restore the built-in H₂/air mechanism and its equivalence-ratio controls.

## Quick Start

```bash
out=$(mktemp -d)

# 2D laminar EQ vs NEQ oblique detonation wave (Ma = 7, theta = 33 deg)
./odw2d_gpu --dx 32e-6 --mode neq --max_steps 20 --out "$out/odw2d_neq"

# 2D turbulent k-omega SST + PaSR + no-slip wall (CPU OpenMP)
OMP_NUM_THREADS=4 ./odw2d_cpu --dx 32e-6 --mode neq --turb 2 --noslip 1 --pasr 1 --max_steps 20 --out "$out/odw2d_sst"

# 3D hex background + rotating overset foreground (GPU)
./odw3d_gpu --mesh_type hex --nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 80e-6 --ov_alpha 15 --max_steps 20 --out_fmt tecplot --out "$out/odw3d_ov"

# 3D Gmsh 2.2 mixed-element mesh import (CPU)
OMP_NUM_THREADS=4 ./odw3d_cpu --msh tests/odw3d_mixed.msh --tend 1e-8 --out "$out/odw3d_gmsh"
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
