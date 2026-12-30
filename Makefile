CXX       ?= g++
NVCC      ?= nvcc
PYTHON    ?= python3
CXXFLAGS  ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
CUDA_ARCH ?= -arch=native
NVCCFLAGS ?= -O3 -std=c++17 $(CUDA_ARCH) --fmad=true -use_fast_math -Xcompiler -O3

.DEFAULT_GOAL := all
MECH_HEADER := $(MECH)
ifneq ($(filter %.yaml %.yml,$(MECH)),)
MECH_HEADER := .odw-generated.cuh
$(MECH_HEADER): $(MECH) tools/mech_gen.py .odw-mech
	$(PYTHON) tools/mech_gen.py $(MECH) -o $@ $(MECH_ARGS)
endif
ifneq ($(strip $(MECH)),)
MECH_FLAGS = -DODW_MECH_HEADER=\"$(MECH_HEADER)\"
endif

.PHONY: gpu cpu clean mech FORCE

gpu: odw2d_gpu

odw2d_gpu: main_gpu_v4.cu mech_data.cuh thermo_vt.cuh chem_step_v4.cuh flux_hllc_fast.cuh diffusion_fick.cuh curvilinear_grid.cuh curvilinear_tiled_fast.cuh overset_2d.cuh turbulence_pysr_gpu.cuh turb_tiled_fast.cuh k_omega_sst_gpu.cuh pasr_tci.cuh odw2d_common.hpp
	$(NVCC) $(MECH_FLAGS) $(NVCCFLAGS) main_gpu_v4.cu -o odw2d_gpu

cpu: odw2d_cpu

odw0d_cpu: main_0d.cpp export_h2.hpp mech_data.cuh thermo_vt.cuh chem_step_v4.cuh pasr_tci.cuh \
           odw2d_common.hpp inflow_profile.cuh reliability.hpp $(MECH_HEADER) .odw-mech
	$(CXX) $(MECH_FLAGS) $(CXXFLAGS) -Wno-unknown-pragmas $< -o $@

odw2d_cpu: main_cpu_v4.cpp mech_data.cuh thermo_vt.cuh chem_step_v4.cuh flux_hllc_fast.cuh diffusion_fick.cuh curvilinear_grid.cuh k_omega_sst_gpu.cuh turbulence_pysr_gpu.cuh pasr_tci.cuh odw2d_common.hpp
	$(CXX) $(MECH_FLAGS) $(CXXFLAGS) -Wno-unknown-pragmas main_cpu_v4.cpp -o odw2d_cpu

clean:
	rm -f odw0d_cpu odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu odw3d_checks *.o .odw-mech .odw-generated.cuh

.PHONY: all
all: odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu

ODW3D_HEADERS = reliability_3d.hpp probes_3d.hpp gmsh_reader_3d.hpp patch_bc_3d.hpp patch_stats_3d.hpp solver_3d_unstruct.hpp overset_3d.cuh unstruct_mesh_3d.hpp flux_hllc_3d_unstruct.cuh \
                turb_sst_3d_unstruct.cuh mech_data.cuh thermo_vt.cuh chem_step_v4.cuh \
                pasr_tci.cuh odw2d_common.hpp

odw3d_gpu: main_3d_unstruct_gpu.cu solver_3d_gpu.cuh flux_3d_gpu.cuh $(ODW3D_HEADERS)
	$(NVCC) $(MECH_FLAGS) -O3 -std=c++17 $(CUDA_ARCH) --use_fast_math $(ODW3D_GPU_FLAGS) -o $@ $<

odw3d_cpu: main_3d_unstruct_cpu.cpp $(ODW3D_HEADERS)
	$(CXX) $(MECH_FLAGS) -O3 -std=c++17 -fopenmp -o $@ $<

odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu: inflow_profile.cuh tecplot_writer.hpp reliability.hpp restart_io.hpp run_history.hpp point_probe.hpp
odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu odw0d_cpu odw3d_checks: initial_conditions.hpp
odw2d_gpu odw2d_cpu: snapshot_2d.hpp options_2d.hpp reliability_2d.hpp
odw3d_gpu odw3d_cpu: tecplot_mesh_3d.hpp

# Rebuild when switching headers, including switching back to the built-in mechanism.
odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu: $(MECH_HEADER) .odw-mech
.odw-mech: FORCE
	@echo "$(MECH) $(MECH_ARGS)" | cmp -s - $@ || echo "$(MECH) $(MECH_ARGS)" > $@

mech:
	$(PYTHON) tools/mech_gen.py $(INPUT) -o $(or $(MECH_HEADER),custom_mech.cuh) $(MECH_ARGS)

# These tests assume the built-in H2 mechanism. The mechanism generator has
# separate tests that build custom targets in temporary directories.
ifneq ($(strip $(MECH)),)
ifneq ($(filter check check-gpu check-build check-gpu-build check-reference odw3d_checks,$(MAKECMDGOALS)),)
$(error Unset MECH for the built-in H2 checks)
endif
endif

.PHONY: check-tools check-build check check-gpu check-reference
odw3d_checks: tests/odw3d_checks.cpp $(ODW3D_HEADERS) inflow_profile.cuh tecplot_writer.hpp \
              reliability.hpp restart_io.hpp run_history.hpp point_probe.hpp tecplot_mesh_3d.hpp .odw-mech
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -UNDEBUG $< -o $@

check-tools:
	$(PYTHON) tests/case_tool_checks.py

# Compile and validate the setup without starting a flow time loop.
check-build: odw0d_cpu odw2d_cpu odw3d_cpu odw3d_checks check-tools
	OMP_NUM_THREADS=2 ./odw3d_checks
	$(PYTHON) tests/preflight_checks.py
	$(PYTHON) tests/initial_checks.py
	$(PYTHON) tests/point_checks.py
	$(PYTHON) tools/odw_case.py check examples/h2_sweep.json --backend cpu
	./odw3d_cpu --nx 12 --ny 6 --nz 2 --mode neq --inflow_csv examples/thermal_inlet.csv --dry_run 1

check check-gpu: check-build
	$(PYTHON) tests/reactor_checks.py
	$(PYTHON) tests/restart_checks.py $(if $(filter check-gpu,$@),--gpu)
	$(PYTHON) tests/history_checks.py $(if $(filter check-gpu,$@),--gpu)
	$(PYTHON) tests/point_checks.py --advance
	$(if $(filter check-gpu,$@),$(PYTHON) tests/point_checks.py --advance --backend gpu)

check-gpu: check-gpu-build

.PHONY: check-gpu-build
check-gpu-build: odw2d_gpu odw3d_gpu check-build
	$(PYTHON) tests/preflight_checks.py --backend gpu
	$(PYTHON) tests/initial_checks.py --backend gpu
	$(PYTHON) tests/point_checks.py --backend gpu

check-reference: odw0d_cpu
	$(PYTHON) tests/cantera_checks.py
