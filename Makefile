CXX       ?= g++
NVCC      ?= nvcc
CXXFLAGS  ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
CUDA_ARCH ?= -arch=native
NVCCFLAGS ?= -O3 -std=c++17 $(CUDA_ARCH) --fmad=true -use_fast_math -Xcompiler -O3

.PHONY: gpu cpu clean

gpu: odw2d_gpu

odw2d_gpu: main_gpu_v4.cu mech_data.cuh thermo_vt.cuh chem_step_v4.cuh flux_hllc_fast.cuh diffusion_fick.cuh curvilinear_grid.cuh curvilinear_tiled_fast.cuh overset_2d.cuh turbulence_pysr_gpu.cuh turb_tiled_fast.cuh k_omega_sst_gpu.cuh pasr_tci.cuh odw2d_common.hpp
	$(NVCC) $(NVCCFLAGS) main_gpu_v4.cu -o odw2d_gpu

cpu: odw2d_cpu

odw2d_cpu: main_cpu_v4.cpp mech_data.cuh thermo_vt.cuh chem_step_v4.cuh flux_hllc_fast.cuh diffusion_fick.cuh curvilinear_grid.cuh k_omega_sst_gpu.cuh turbulence_pysr_gpu.cuh pasr_tci.cuh odw2d_common.hpp
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas main_cpu_v4.cpp -o odw2d_cpu

clean:
	rm -f odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu *.vtk *.csv *.xyz

.PHONY: all
all: odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu

ODW3D_HEADERS = solver_3d_unstruct.hpp overset_3d.cuh unstruct_mesh_3d.hpp flux_hllc_3d_unstruct.cuh \
                turb_sst_3d_unstruct.cuh mech_data.cuh thermo_vt.cuh chem_step_v4.cuh \
                pasr_tci.cuh odw2d_common.hpp

odw3d_gpu: main_3d_unstruct_gpu.cu solver_3d_gpu.cuh flux_3d_gpu.cuh $(ODW3D_HEADERS)
	$(NVCC) -O3 -std=c++17 $(CUDA_ARCH) --use_fast_math $(ODW3D_GPU_FLAGS) -o $@ $<

odw3d_cpu: main_3d_unstruct_cpu.cpp $(ODW3D_HEADERS)
	$(CXX) -O3 -std=c++17 -fopenmp -o $@ $<

odw2d_gpu odw2d_cpu odw3d_gpu odw3d_cpu: inflow_profile.cuh tecplot_writer.hpp
odw2d_gpu odw2d_cpu: snapshot_2d.hpp
odw3d_gpu odw3d_cpu: tecplot_mesh_3d.hpp
