CXX       ?= g++
NVCC      ?= nvcc
PYTHON    ?= python3
CXXFLAGS  ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
CUDA_ARCH ?= -arch=native
NVCCFLAGS ?= -O3 -std=c++17 $(CUDA_ARCH) --fmad=true -use_fast_math -Xcompiler -O3

.DEFAULT_GOAL := gpu
# Keep the traditional in-tree targets by default. BUILD_DIR isolates
# binaries, generated mechanisms and compiler settings for parallel builds.
BUILD_DIR ?= .
ifeq ($(strip $(BUILD_DIR)),)
$(error BUILD_DIR may not be empty)
endif
ifneq ($(words $(BUILD_DIR)),1)
$(error BUILD_DIR must be a single path without spaces)
endif
B := $(if $(filter . ./,$(BUILD_DIR)),,$(patsubst %/,%,$(BUILD_DIR))/)
export ODW_BIN_DIR := $(abspath $(BUILD_DIR))

FLOW := odw2d_cpu odw2d_gpu odw3d_cpu odw3d_gpu
GUARD_PROGRAMS := guard0d_gpu guard2d_gpu guard3d_gpu
PROGRAMS := $(FLOW) odw0d_gpu odw0d_cpu odw_inspect odw3d_checks eq_checks_cpu eq_checks_gpu fick_checks cuda_worklist $(GUARD_PROGRAMS)
.PHONY: all cpu gpu clean mech FORCE
all: $(FLOW)
cpu: odw2d_cpu
gpu: odw0d_gpu odw2d_gpu odw3d_gpu

ifneq ($(B),)
.PHONY: $(PROGRAMS)
$(PROGRAMS): %: $(B)%
$(B):
	mkdir -p -- "$@"
endif

MECH_HEADER := $(MECH)
ifneq ($(filter %.yaml %.yml,$(MECH)),)
MECH_HEADER := $(B).odw-generated.cuh
$(MECH_HEADER): $(MECH) tools/mech_gen.py $(B).odw-mech
	$(PYTHON) tools/mech_gen.py "$<" -o "$@" $(MECH_ARGS)
endif
ifneq ($(strip $(MECH)),)
MECH_FLAGS = -DODW_MECH_HEADER=\"$(MECH_HEADER)\"
endif

# Only change the stamps when the selected settings have changed. Switching
# back to the built-in mechanism and changing CUDA_ARCH must rebuild too.
$(B).odw-mech: FORCE | $(B)
	@printf '%s\n' "$(MECH) $(MECH_ARGS)" | cmp -s - "$@" || printf '%s\n' "$(MECH) $(MECH_ARGS)" > "$@"
$(B).odw-cxx: FORCE | $(B)
	@printf '%s\n' "$(CXX) $(CXXFLAGS)" | cmp -s - "$@" || printf '%s\n' "$(CXX) $(CXXFLAGS)" > "$@"
$(B).odw-nvcc: FORCE | $(B)
	@printf '%s\n' "$(NVCC) $(NVCCFLAGS) $(ODW3D_GPU_FLAGS)" | cmp -s - "$@" || printf '%s\n' "$(NVCC) $(NVCCFLAGS) $(ODW3D_GPU_FLAGS)" > "$@"

COMMON := mech_data.cuh thermo_vt.cuh chem_step_v4.cuh pasr_tci.cuh odw2d_common.hpp \
          initial_conditions.hpp inflow_profile.cuh reliability.hpp mesh_quality.hpp $(MECH_HEADER) $(B).odw-mech
FLOW_HEADERS := tecplot_writer.hpp checkpoint_format.hpp restart_io.hpp pressure_history.hpp run_history.hpp point_probe.hpp
ODW2D_HEADERS := $(COMMON) $(FLOW_HEADERS) snapshot_2d.hpp options_2d.hpp reliability_2d.hpp \
                 flux_hllc_fast.cuh diffusion_fick.cuh fick_transport_2d.cuh curvilinear_grid.cuh \
                 k_omega_sst_gpu.cuh turbulence_pysr_gpu.cuh
ODW3D_HEADERS := $(COMMON) $(FLOW_HEADERS) reliability_3d.hpp probes_3d.hpp gmsh_reader_3d.hpp \
                 surface_integral_3d.hpp surface_history_3d.hpp \
                 patch_bc_3d.hpp patch_stats_3d.hpp solver_3d_unstruct.hpp overset_3d.cuh \
                 unstruct_mesh_3d.hpp flux_hllc_3d_unstruct.cuh turb_sst_3d_unstruct.cuh tecplot_mesh_3d.hpp

$(B)odw0d_cpu: main_0d.cpp export_h2.hpp $(COMMON) $(B).odw-cxx
$(B)odw2d_cpu: main_cpu_v4.cpp $(ODW2D_HEADERS) $(B).odw-cxx
$(B)odw3d_cpu: main_3d_unstruct_cpu.cpp $(ODW3D_HEADERS) $(B).odw-cxx
$(B)odw0d_cpu $(B)odw2d_cpu $(B)odw3d_cpu:
	$(CXX) $(MECH_FLAGS) $(CXXFLAGS) -Wno-unknown-pragmas $< -o "$@"

$(B)odw_inspect: tools/odw_inspect.cpp checkpoint_format.hpp $(B).odw-cxx
	$(CXX) $(CXXFLAGS) $< -o "$@"

$(B)odw0d_gpu $(B)odw2d_gpu $(B)odw3d_gpu: cuda_rates.cuh cuda_device.cuh cuda_chem_control.cuh cuda_chem_preview.cuh cuda_mixture.cuh
$(B)odw2d_gpu $(B)odw3d_gpu: cuda_run_resources.cuh cuda_heat.cuh cuda_initial.cuh cuda_snapshot.cuh cuda_cfl_preview.cuh

$(B)odw0d_gpu: main_0d_gpu.cu reactor_gpu_options.hpp export_h2.hpp $(COMMON) $(B).odw-nvcc
	$(NVCC) $(MECH_FLAGS) $(NVCCFLAGS) $< -o "$@"

$(B)odw2d_gpu: main_gpu_v4.cu cuda_sources.cuh cuda_species_history.cuh cuda_volume.cuh cuda_wall_2d.cuh $(ODW2D_HEADERS) curvilinear_tiled_fast.cuh overset_2d.cuh turb_tiled_fast.cuh $(B).odw-nvcc
	$(NVCC) $(MECH_FLAGS) $(NVCCFLAGS) $< -o "$@"

$(B)odw3d_gpu: main_3d_unstruct_gpu.cu cuda_sources.cuh cuda_species_history.cuh solver_3d_gpu.cuh flux_3d_gpu.cuh periodic_3d.hpp \
               diffusion_fick.cuh fick_3d_gpu.cuh cuda_volume.cuh cuda_surfaces_3d.cuh $(ODW3D_HEADERS) $(B).odw-nvcc
	$(NVCC) $(MECH_FLAGS) $(NVCCFLAGS) $(ODW3D_GPU_FLAGS) $< -o "$@"

$(B)odw3d_checks: tests/odw3d_checks.cpp $(ODW3D_HEADERS) $(B).odw-cxx
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -UNDEBUG $< -o "$@"

$(B)eq_checks_cpu: tests/eq_checks.cu $(COMMON) flux_hllc_fast.cuh diffusion_fick.cuh $(B).odw-cxx
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -x c++ $< -o "$@"

$(B)eq_checks_gpu: tests/eq_checks.cu $(COMMON) flux_hllc_fast.cuh diffusion_fick.cuh cuda_mixture.cuh $(B).odw-nvcc
	$(NVCC) $(NVCCFLAGS) $< -o "$@"

$(B)cuda_worklist: tests/cuda_worklist.cu $(COMMON) cuda_sources.cuh cuda_mixture.cuh $(B).odw-nvcc
	$(NVCC) $(NVCCFLAGS) $< -o "$@"

# Optional test-only builds. Keep the release binaries and compiler flags untouched.
$(addprefix $(B),$(GUARD_PROGRAMS)): $(B)guard%d_gpu: tests/cuda_guards.cu $(wildcard *.cu *.cuh *.hpp) $(B).odw-nvcc
	$(NVCC) $(NVCCFLAGS) $(if $(filter 3,$*),$(ODW3D_GPU_FLAGS)) -DODW_GUARD_DIM=$* $< -o "$@"

.PHONY: check-guards-gpu
check-guards-gpu: $(GUARD_PROGRAMS)
	$(PYTHON) tests/guard_gpu_checks.py

$(B)fick_checks: tests/fick_checks.cpp $(ODW2D_HEADERS) $(B).odw-cxx
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -UNDEBUG $< -o "$@"

mech: | $(B)
	$(PYTHON) tools/mech_gen.py "$(INPUT)" -o "$(or $(MECH_HEADER),$(B)custom_mech.cuh)" $(MECH_ARGS)

clean:
	rm -f -- $(foreach f,$(PROGRAMS) .odw-mech .odw-cxx .odw-nvcc .odw-generated.cuh,"$(B)$(f)") $(if $(B),,*.o)

# These tests assume the built-in H2 mechanism. The mechanism generator has
# separate tests that build custom targets in temporary directories.
ifneq ($(strip $(MECH)),)
ifneq ($(filter check check-gpu check-quick check-quick-gpu check-build check-gpu-build check-sources-gpu check-rates-gpu check-custom-rates-gpu check-reference check-guards-gpu $(GUARD_PROGRAMS) odw3d_checks eq_checks_cpu eq_checks_gpu fick_checks cuda_worklist,$(MAKECMDGOALS)),)
$(error Unset MECH for the built-in H2 checks)
endif
endif

.PHONY: check-tools check-build check check-gpu check-reference check-inspect
check-inspect: odw_inspect
	$(PYTHON) tests/inspect_checks.py

check-tools:
	$(PYTHON) tests/case_tool_checks.py
	$(PYTHON) tests/report_checks.py
	$(PYTHON) tests/build_checks.py
	$(PYTHON) tests/sod_checks.py

# Opt-in, short, inert runs for the exact-solution comparison pipeline.
# Keep this custom mechanism isolated from the current build directory.
SOD_BUILD_DIR ?= build/air
.PHONY: check-sod check-sod-gpu
check-sod check-sod-gpu:
	$(MAKE) BUILD_DIR="$(SOD_BUILD_DIR)" MECH=mechanisms/air_1sp.yaml MECH_ARGS= \
	    $(if $(filter check-sod-gpu,$@),odw2d_gpu odw3d_gpu,odw2d_cpu odw3d_cpu)
	$(PYTHON) tests/sod_solver_checks.py --bin-dir "$(SOD_BUILD_DIR)" $(if $(filter check-sod-gpu,$@),--gpu-only)

# Compile and validate the setup without starting a flow time loop.
check-build: odw0d_cpu odw2d_cpu odw3d_cpu odw3d_checks eq_checks_cpu fick_checks check-tools check-inspect
	$(PYTHON) tests/inspect_checks.py --backend cpu
	OMP_NUM_THREADS=2 $(BUILD_DIR)/odw3d_checks
	$(BUILD_DIR)/eq_checks_cpu
	$(BUILD_DIR)/fick_checks
	$(PYTHON) tests/preflight_checks.py
	$(PYTHON) tests/mesh_quality_checks.py
	$(PYTHON) tests/control_checks.py
	$(PYTHON) tests/initial_checks.py
	$(PYTHON) tests/point_checks.py
	$(PYTHON) tests/transport_checks.py --init-only
	$(PYTHON) tests/inlet_table_checks.py
	$(PYTHON) tests/surface_checks.py
	$(PYTHON) tools/odw_case.py check examples/h2_sweep.json --backend cpu --bin-dir "$(BUILD_DIR)"
	$(BUILD_DIR)/odw3d_cpu --nx 12 --ny 6 --nz 2 --mode neq --inflow_csv examples/thermal_inlet.csv --dry_run 1

# Bounded cold-flow regressions, no chemistry and at most 12 steps per process.
.PHONY: check-quick check-quick-gpu
check-quick: check-build
check-quick-gpu: check-gpu-build
check-quick check-quick-gpu:
	@set -e; backend=$(if $(filter check-quick-gpu,$@),gpu,cpu); \
	    echo "Short inert checks ($$backend)"; \
	    $(PYTHON) tests/point_checks.py --advance --backend $$backend; \
	    $(PYTHON) tests/motion_checks.py --backend $$backend; \
	    $(PYTHON) tests/peak_checks.py --backend $$backend; \
	    $(PYTHON) tests/inlet_table_checks.py --advance --backend $$backend; \
	    $(PYTHON) tests/control_checks.py --advance --backend $$backend; \
	    $(PYTHON) tests/batch_checks.py --backend $$backend; \
	    $(PYTHON) tests/surface_checks.py --advance --backend $$backend; \
	    $(PYTHON) tests/fick_solver_checks.py --backend $$backend; \
	    $(PYTHON) tests/transport_checks.py --backend $$backend
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/vt_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/overset_gpu_checks.py)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/species_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/fick_3d_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/periodic_3d_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/inlet_mixture_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/cfl_preview_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/volume_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/surface_gpu_reduction.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/wall_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/wall_2d_gpu_checks.py --advance)
	$(if $(filter check-quick-gpu,$@),$(PYTHON) tests/reactor_gpu_checks.py --advance)

check: check-quick
	$(PYTHON) tests/reactor_checks.py
	$(PYTHON) tests/restart_checks.py
	$(PYTHON) tests/history_checks.py

.PHONY: check-sources-gpu check-rates-gpu check-custom-rates-gpu
# Static Cantera rate comparison. No time integration or host solver.
check-rates-gpu: odw0d_gpu
	$(PYTHON) tests/rate_gpu_checks.py --cantera

# Builds one additional 0D CUDA binary from a temporary YAML mechanism.
check-custom-rates-gpu: odw0d_gpu
	$(PYTHON) tests/custom_rate_gpu_checks.py

# Small source checks use one stationary flow step per condition.
check-sources-gpu: gpu
check-gpu: check-quick-gpu
check-gpu check-sources-gpu:
	$(PYTHON) tests/reactor_gpu_checks.py --reactive
	$(PYTHON) tests/rate_gpu_checks.py --advance
	$(PYTHON) tests/source_gpu_checks.py
	$(PYTHON) tests/chem_budget_gpu_checks.py --advance
	$(PYTHON) tests/heat_gpu_checks.py --advance
	$(if $(filter check-gpu,$@),$(PYTHON) tests/restart_checks.py --gpu-only)
	$(if $(filter check-gpu,$@),$(PYTHON) tests/history_checks.py --gpu-only)

.PHONY: check-gpu-build check-gpu-inspect
check-gpu-inspect: gpu odw_inspect
	$(PYTHON) tests/inspect_checks.py --backend gpu

# No OpenMP solver, host reactor or host checker in this dependency tree.
check-gpu-build: gpu eq_checks_gpu cuda_worklist
	$(BUILD_DIR)/eq_checks_gpu
	$(BUILD_DIR)/cuda_worklist
	$(PYTHON) tests/device_gpu_checks.py
	$(PYTHON) tests/reactor_gpu_checks.py
	$(PYTHON) tests/rate_gpu_checks.py
	$(PYTHON) tests/chem_budget_gpu_checks.py
	$(PYTHON) tests/chem_preview_gpu_checks.py
	$(PYTHON) tests/cfl_preview_gpu_checks.py
	$(PYTHON) tests/point_rates_gpu_checks.py
	$(PYTHON) tests/heat_gpu_checks.py
	$(PYTHON) tests/preflight_checks.py --backend gpu
	$(PYTHON) tests/mesh_quality_checks.py --backend gpu
	$(PYTHON) tests/control_checks.py --backend gpu
	$(PYTHON) tests/initial_checks.py --backend gpu
	$(PYTHON) tests/initial_mixture_gpu_checks.py
	$(PYTHON) tests/inlet_mixture_gpu_checks.py
	$(PYTHON) tests/snapshot_gpu_checks.py
	$(PYTHON) tests/point_checks.py --backend gpu
	$(PYTHON) tests/transport_checks.py --init-only --backend gpu
	$(PYTHON) tests/inlet_table_checks.py --backend gpu
	$(PYTHON) tests/surface_checks.py --backend gpu
	$(PYTHON) tests/vt_gpu_checks.py
	$(PYTHON) tests/species_gpu_checks.py
	$(PYTHON) tests/fick_3d_gpu_checks.py
	$(PYTHON) tests/periodic_3d_gpu_checks.py
	$(PYTHON) tests/volume_gpu_checks.py
	$(PYTHON) tests/surface_gpu_reduction.py
	$(PYTHON) tests/wall_gpu_checks.py
	$(PYTHON) tests/wall_2d_gpu_checks.py
	$(PYTHON) tools/odw_case.py check examples/h2_sweep.json --backend gpu --bin-dir "$(BUILD_DIR)"

check-reference: odw0d_cpu
	$(PYTHON) tests/cantera_checks.py
