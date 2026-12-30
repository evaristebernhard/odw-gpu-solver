"""Independent reference tests. No flow executable, CUDA, or NumPy required."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import odw_case
import sod_check as sod


class Sod(unittest.TestCase):
    def test_waves(self):
        self.assertAlmostEqual(sod.P_STAR, .303130178050647, places=12)
        self.assertAlmostEqual(sod.U_STAR, .927452620048950, places=12)
        self.assertAlmostEqual(sod.LEFT, .426319428178495, places=12)
        self.assertAlmostEqual(sod.RIGHT, .265573711705307, places=12)
        self.assertEqual(tuple(sorted(sod.SPEEDS)), sod.SPEEDS)
        # Check Rankine-Hugoniot for both the contact and shock.
        def flux(state):
            rho, u, p = state
            energy = sod.conserved(state)[2]
            return rho * u, rho * u * u + p, (energy + p) * u
        for speed in sod.SPEEDS[2:]:
            l, r = sod.primitive(speed - 1e-8), sod.primitive(speed + 1e-8)
            for a, b, f, g in zip(sod.conserved(l), sod.conserved(r), flux(l), flux(r)):
                self.assertAlmostEqual(speed * (b - a), g - f, places=12)

    def test_cell_averages(self):
        for n in (2, 6, 42, 80, 200):
            for tau in (0, .01, .137, .2, .28):
                data = list(sod.reference(n, tau))
                self.assertEqual(len(data), n)
                # No wave reaches either boundary. The sole net flux is
                # momentum from the pressure difference at the end faces.
                mean = [math.fsum(x) / n for x in zip(*(sod.conserved(q) for q in data))]
                for a, b in zip(mean, (.5625, .9 * tau, 1.375)):
                    self.assertAlmostEqual(a, b, places=12)
        for n, tau in [(3, .2), (0, .2), (10, -.1), (16, .3), (16, float('nan'))]:
            with self.assertRaises(ValueError):
                list(sod.reference(n, tau))

    def test_case_expansion(self):
        with tempfile.TemporaryDirectory() as d:
            default = Path(d)/'default.json'
            self.assertEqual(sod.main(['case', '--out', str(default)]), 0)
            self.assertEqual(odw_case.load_spec(default)['solver'], 'odw2d_gpu')
            for exe in sod.SOLVERS:
                file = Path(d) / (exe + '.json')
                self.assertEqual(sod.main(['case', '--nx', '32', '--solver', exe, '--out', str(file)]), 0)
                job, = odw_case.expand(odw_case.load_spec(file), file, ROOT)
                self.assertEqual(Path(job['argv'][0]).name, exe)
                self.assertEqual(job['argv'].count('--point_probe'), 32)
                self.assertEqual(job['argv'].count('--bc'), 0 if '2d' in exe else 3)
                self.assertIn('--point_csv', job['argv'])
                self.assertIn('--init_box', job['argv'])

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            pts = Path(folder) / 'points.csv'
            rows = []
            n, tau = 40, .2
            for step, t in ((0, 0.), (80, tau)):
                for i, data in enumerate(sod.reference(n, t)):
                    rows.append([step, t * sod.LENGTH / sod.SPEED, f'c{i}', 'bg', (i+.5) * sod.LENGTH/n, 1.,
                                 *(a * b for a, b in zip(data, sod.SCALES))])
            def write():
                with pts.open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['step', 'time_s', 'name', 'grid', 'x_m', 'Y_AIR', *sod.FIELDS])
                    writer.writerows(rows)
            write()
            output = Path(folder) / 'comparison.csv'
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                self.assertEqual(sod.main(['compare', str(pts), '--out', str(output), '--max-l1', '1e-9']), 0)
            self.assertLess(json.loads(capture.getvalue())['max_l1'], 1e-12)
            self.assertEqual(len(output.read_text().splitlines()), n + 1)
            sod.compare(pts, tau)
            with self.assertRaisesRegex(ValueError, 'expected tau'):
                sod.compare(pts, tau + .01)
            rows.insert(n, [40, .5 * rows[-1][1], *rows[0][2:]])
            write()
            with self.assertRaisesRegex(ValueError, 'missing'):
                sod.compare(pts)
            rows[n][1] = rows[-1][1]
            write()
            with self.assertRaisesRegex(ValueError, 'increase'):
                sod.compare(pts)
            rows.pop(n)
            rows[-1][-1] += sod.P0
            write()
            self.assertAlmostEqual(sod.compare(pts)[0]['pressure_l1'], 1/n)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sod.main(['compare', str(pts), '--max-l1', '.01']), 1)
            rows.pop()
            write()
            with self.assertRaisesRegex(ValueError, 'missing'):
                sod.compare(pts)
            rows[0][-1] = 0
            write()
            with self.assertRaisesRegex(ValueError, 'invalid state'):
                sod.compare(pts)


if __name__ == '__main__':
    unittest.main()
