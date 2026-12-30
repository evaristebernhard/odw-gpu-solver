"""Exercise the Makefile in a throwaway tree, without a compiler or GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class IsolatedBuild(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        shutil.copyfile(ROOT / 'Makefile', self.dir / 'Makefile')
        for suffix in ('*.cpp', '*.cu', '*.hpp', '*.cuh'):
            for file in ROOT.glob(suffix):
                if not file.name.startswith('.'):
                    (self.dir / file.name).touch()
        (self.dir / 'mock.py').write_text(
            'import pathlib, sys\n'
            'args = sys.argv[1:]\n'
            'out = pathlib.Path(args[args.index("-o")+1])\n'
            'with out.open("a") as f: print(*args, file=f)\n')
        (self.dir / 'demo.cuh').touch()
        (self.dir / 'air.yaml').touch()
        (self.dir / 'tools').mkdir()
        shutil.copyfile(self.dir / 'mock.py', self.dir / 'tools/mech_gen.py')

    def make(self, *args, success=True):
        env = dict(os.environ)
        for var in ('MAKEFLAGS', 'MFLAGS', 'MAKELEVEL', 'MAKEOVERRIDES', 'MECH', 'MECH_ARGS',
                    'BUILD_DIR', 'CXXFLAGS', 'NVCCFLAGS', 'CUDA_ARCH', 'ODW3D_GPU_FLAGS'):
            env.pop(var, None)
        compiler = f'{sys.executable} mock.py'
        proc = subprocess.run(['make', '-j2', f'PYTHON={sys.executable}', f'CXX={compiler}',
                               f'NVCC={compiler}', *args], cwd=self.dir, env=env,
                              text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode == 0, success, proc.stdout + proc.stderr)
        return proc.stdout

    def test_check_scopes(self):
        (self.dir / 'tests').mkdir()
        for name in ('odw3d_checks.cpp', 'eq_checks.cu', 'fick_checks.cpp', 'cuda_worklist.cu', 'cuda_guards.cu'):
            (self.dir / 'tests' / name).touch()
        (self.dir / 'tools/odw_inspect.cpp').touch()
        for goal in ([], ['gpu']):
            build = self.make('-n', *goal)
            self.assertIn('main_0d_gpu.cu', build)
            self.assertIn('main_gpu_v4.cu', build)
            self.assertIn('main_3d_unstruct_gpu.cu', build)
            self.assertNotIn('cuda_guards', build)
            self.assertNotIn('_cpu', build)
        guards = self.make('-n', 'BUILD_DIR=build/guards', 'check-guards-gpu')
        for dim in (0, 2, 3):
            self.assertIn(f'-DODW_GUARD_DIM={dim}', guards)
            self.assertIn(f'build/guards/guard{dim}d_gpu', guards)
        self.assertIn('tests/guard_gpu_checks.py', guards)
        self.assertNotIn('--advance', guards)
        self.assertNotIn('_cpu', guards)
        self.make('-n', 'MECH=demo.cuh', 'check-guards-gpu', success=False)
        sources = self.make('-n', 'check-sources-gpu')
        self.assertIn('tests/source_gpu_checks.py', sources)
        self.assertIn('tests/chem_budget_gpu_checks.py --advance', sources)
        self.assertIn('tests/heat_gpu_checks.py --advance', sources)
        self.assertNotIn('history_checks', sources)
        self.assertNotIn('_cpu', sources)
        rates = self.make('-n', 'check-rates-gpu')
        self.assertIn('tests/rate_gpu_checks.py --cantera', rates)
        self.assertNotIn('_cpu', rates)
        self.assertNotIn('--backend cpu', rates)
        custom = self.make('-n', 'check-custom-rates-gpu')
        self.assertIn('tests/custom_rate_gpu_checks.py', custom)
        self.assertNotIn('_cpu', custom)
        for target in ('check-build', 'check-gpu-build', 'check-quick', 'check-quick-gpu', 'check', 'check-gpu'):
            plan = self.make('-n', target)
            gpu = 'gpu' in target
            self.assertIn('mesh_quality_checks.py', plan)
            self.assertEqual('main_gpu_v4.cu' in plan, gpu)
            self.assertEqual('tests/point_rates_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/chem_preview_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/cfl_preview_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/cfl_preview_gpu_checks.py --advance' in plan, gpu and 'build' not in target)
            self.assertEqual('tests/heat_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/initial_mixture_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/inlet_mixture_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/inlet_mixture_gpu_checks.py --advance' in plan, gpu and 'build' not in target)
            self.assertEqual('tests/snapshot_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/periodic_3d_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/periodic_3d_gpu_checks.py --advance' in plan, gpu and 'build' not in target)
            self.assertEqual('tests/heat_gpu_checks.py --advance' in plan, target == 'check-gpu')
            self.assertEqual('tests/device_gpu_checks.py' in plan, gpu)
            self.assertEqual('tests/motion_checks.py' in plan, 'build' not in target)
            self.assertEqual('tests/reactor_checks.py' in plan, target == 'check')
            if gpu:
                self.assertIn('tests/chem_budget_gpu_checks.py', plan)
                self.assertEqual('chem_budget_gpu_checks.py --advance' in plan, target == 'check-gpu')
                self.assertIn('cuda_worklist', plan)
                self.assertNotIn('_cpu', plan)
                self.assertNotIn('--backend cpu', plan)
                self.assertNotIn('odw3d_checks.cpp', plan)
                if target == 'check-gpu':
                    self.assertIn('tests/history_checks.py --gpu-only', plan)
            if 'build' not in target:
                self.assertIn('backend=' + ('gpu' if gpu else 'cpu') + ';', plan)
            self.make('-n', target, 'MECH=air.yaml', success=False)

    def test_directories(self):
        self.make('all', 'odw0d_cpu')
        built_in = self.dir / 'odw2d_cpu'
        original = built_in.read_text()
        self.assertIn('main_cpu_v4.cpp', original)
        self.assertNotIn('ODW_MECH_HEADER', original)
        variant = self.dir / 'build/air'
        self.make('all', 'odw0d_cpu', 'BUILD_DIR=build/air/', 'MECH=air.yaml')
        for name in ('odw0d_cpu', 'odw2d_gpu', 'odw2d_cpu', 'odw3d_gpu', 'odw3d_cpu'):
            self.assertIn('ODW_MECH_HEADER="build/air/.odw-generated.cuh"', (variant / name).read_text())
        self.assertIn('air.yaml', (variant / '.odw-generated.cuh').read_text())
        self.assertFalse((self.dir / '.odw-generated.cuh').exists())
        (variant / 'results.csv').touch()
        self.make('clean', 'BUILD_DIR=build/air')
        self.assertEqual([p.name for p in variant.iterdir()], ['results.csv'])
        self.assertEqual(built_in.read_text(), original)
        self.make('BUILD_DIR=', 'clean', success=False)
        self.make('check-build', 'MECH=air.yaml', success=False)

    def test_settings(self):
        args = ['cpu', 'gpu', 'BUILD_DIR=tmp']
        cpu, gpu = [self.dir / 'tmp' / name for name in ('odw2d_cpu', 'odw2d_gpu')]
        self.make(*args)
        self.make(*args)
        self.assertEqual([len(p.read_text().splitlines()) for p in (cpu, gpu)], [1, 1])
        args.append('CUDA_ARCH=-arch=sm_89')
        self.make(*args)
        self.assertEqual([len(p.read_text().splitlines()) for p in (cpu, gpu)], [1, 2])
        self.assertIn('-arch=sm_89', gpu.read_text())
        args.append('CXXFLAGS=-O0')
        self.make(*args)
        self.assertEqual([len(p.read_text().splitlines()) for p in (cpu, gpu)], [2, 2])
        self.assertIn('-O0', cpu.read_text())
        self.make(*args, 'MECH=demo.cuh')
        self.make(*args)
        for p in (cpu, gpu):
            lines = p.read_text().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertIn('ODW_MECH_HEADER="demo.cuh"', lines[2])
            self.assertNotIn('ODW_MECH_HEADER', lines[3])


if __name__ == '__main__':
    unittest.main()
