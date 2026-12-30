"""Offline reports must preserve extrema and avoid executing or following input metadata."""
import contextlib
import csv
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import odw_report as report


class TestReport(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.TemporaryDirectory()
        self.addCleanup(self.out.cleanup)
        self.base = Path(self.out.name)
        self.root = self.base / 'batch'
        self.root.mkdir()

    def test_reactor_series_and_selection(self):
        path = self.root / 'batch.csv'
        heading = ('id,step,time_s,T_K,Tv_K,p_Pa,rho_kg_m3,rhoE_J_m3,rhoEv_J_m3,'
                   'T0_K,Tv0_K,p0_Pa,mass_rel_change,substep_cap_hits,ignition_s\n')
        content = ''.join(f'{key},{i},{i*1e-9},{T+i},500,101325,.2,1e5,5,{T},500,101325,0,0,\n'
                          for i in (0, 1) for key, T in [('slow', 400), ('fast', 600)])
        path.write_text(heading + content)
        data = report.collect(path)
        report.select_view(data, 'reactors', 'T_minus_Tv_K')
        slow, fast = data['cases'][0]['reactors']
        self.assertEqual(slow['values']['T_minus_Tv_K'][0][2], -100)
        self.assertEqual(fast['values']['delta_T_K'][1][2], 1)
        self.assertNotIn('ignition_s', fast['values'])
        self.assertEqual(report.collect(path, reactors=['fast'])['cases'][0]['reactors'], [fast])
        with self.assertRaisesRegex(ValueError, 'unknown reactor'):
            report.collect(path, reactors=['unknown'])
        metrics = self.root/'reactors.json'
        q = dict(grid='reactor', step=0, trial_dt_s=1.e-9, active_cells=2, split_cells=1, cold_cells=1,
                 zero_rate_cells=0, min_substep_s=8.e-10, cell=1, reactor_id='fast', species='O2')
        perf = dict(binary='odw0d_gpu', loaded_step=0, final_time=1.e-9, final_step=1, n_cells=2, steps=1,
                    chem_forced=0, chem_max_substeps=16, chem_strict=False, chem_preview=[q])
        metrics.write_text(json.dumps(perf))
        result = report.collect(path, reactors=['slow'], reactor_perf=metrics)
        self.assertEqual(result['cases'][0]['chem_preview'][0], q)
        self.assertEqual(result['cases'][0]['n_cells'], 2)
        report.select_view(result, 'chem_preview', None)
        for change in (dict(final_time=1.e-6), dict(n_cells=1), dict(binary='odw3d_gpu'),
                       dict(chem_preview=[dict(q, reactor_id='slow')])):
            metrics.write_text(json.dumps({**perf, **change}))
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                report.collect(path, reactor_perf=metrics)
        path.write_text(heading + content.rsplit('fast', 1)[0])
        with self.assertRaisesRegex(ValueError, 'common endpoint'):
            report.collect(path)

    def test_signed_heat_contributions(self):
        (self.root/'points.csv').write_text(
            'step,time_s,name,grid,cell,x_m,y_m,z_m,heat_release_W_m3,heat_release_1_W_m3,heat_release_2_W_m3\n'
            '0,0,first,bg,0,0,0,0,-1.5,-4,2.5\n'
            '1,1e-6,first,bg,0,0,0,0,0,0,0\n')
        data = report.collect(self.root)
        report.select_view(data, 'points', 'heat_release_W_m3')
        fields = data['cases'][0]['points'][0]['values']
        self.assertEqual(fields['heat_release_1_W_m3'][0][2], -4)
        self.assertEqual(fields['heat_release_2_W_m3'][0][2], 2.5)
        self.assertEqual(fields['heat_release_W_m3'][-1][2], 0)
        self.assertIn('"field":"heat_release_W_m3"', report.render(data, True))

    @staticmethod
    def power(grid='bg', step=0, hi=5., lo=-6.):
        q = dict(step=step, time_s=step*1.e-6, grid=grid, active_cells=4, heating_cells=1,
                 cooling_cells=1, volume_m3=.04, heat_positive_W=.01*hi, heat_negative_W=.01*lo,
                 heat_release_W=.01*(hi+lo), heat_release_1_W=.01*(hi+lo)+1, heat_release_2_W=-1)
        for side, value in [('max', hi), ('min', lo)]:
            q[f'heat_release_{side}_W_m3'] = value
            for key, v in zip(('cell', 'x_m', 'y_m', 'z_m', 'T_K', 'Tv_K'), (step%3, step*.001, .002, 0, 950, 800)):
                q[f'{side}_{key}'] = v
        q['min_cell'] = 3
        return q

    def power_csv(self, *rows):
        path = self.root/'heat.csv'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_heat_power_and_peaks(self):
        path = self.power_csv(*(self.power(grid, step, hi=19 if step == 43 else 7, lo=-20 if step == 89 else -8)
                                for step in range(100) for grid in ('bg', 'fg')))
        data = report.collect(self.root, points=6)
        report.select_view(data, 'heat', 'heat_release_max_W_m3')
        job, = data['cases']
        bg, fg = job['heat']
        self.assertEqual(bg['name'], 'bg')
        self.assertEqual(fg['name'], 'fg')
        self.assertEqual(bg['n'], 100)
        self.assertTrue(all(len(v) <= 6 for v in bg['values'].values()))
        peak = fg['extrema']['max']
        self.assertEqual((peak['step'], peak['max_cell'], peak['max_x_m']), (43, 1, 43*.001))
        self.assertEqual(bg['extrema']['min']['step'], 89)
        self.assertEqual(job['heat_bg_W'], -.01)
        self.assertEqual(job['heat_fg_max_W_m3'], 19)
        self.assertEqual(job['heat_fg_min_W_m3'], -20)
        self.assertEqual(report.collect(path, points=6)['cases'][0]['heat'], job['heat'])
        report.select_view({'cases': [job, job]}, 'cases', 'heat_fg_min_W_m3')
        with self.assertRaisesRegex(ValueError, 'reactor CSV'):
            report.collect(path, reactors=['first'])
        self.assertIn('"view":"heat"', report.render(data, True))

    def test_heat_empty_and_clipped(self):
        q = {k: v for k, v in self.power(step=2).items() if not re.match(r'heat_release_\d+', k)}
        empty = {k: (v if k in ('time_s', 'grid', 'step') else 0 if k in
                 (*report.HEAT_COUNTS, *report.HEAT_POWER, 'volume_m3') else '') for k, v in q.items()}
        self.power_csv(empty, dict(q, time_s=3.e-6), dict(empty, step=3, time_s=4.e-6))
        bg, = report.collect(self.root)['cases'][0]['heat']
        self.assertEqual(bg['values']['max_cell'], [(2, 3.e-6, 2.)])
        self.assertEqual(bg['n'], 3)
        self.power_csv(empty)
        result = report.collect(self.root)['cases'][0]
        self.assertEqual(result['heat_bg_W'], 0)
        self.assertNotIn('heat_bg_min_W_m3', result)
        self.assertNotIn('extrema', result['heat'][0])
        for bad in (dict(max_cell=0), dict(heat_positive_W=1), dict(volume_m3=1)):
            self.power_csv({**empty, **bad})
            with self.assertRaises(ValueError):
                report.collect(self.root)

    def test_invalid_heat_logs(self):
        q, fg = self.power(), self.power('fg')
        for k, v in [('grid', 'other'), ('cooling_cells', 4), ('heating_cells', -1),
                     ('volume_m3', 0), ('min_cell', 1.5), ('max_x_m', 'NaN'), ('min_T_K', 0),
                     ('heat_negative_W', 1), ('heat_release_W', 2), ('heat_release_2_W', 0),
                     ('heat_release_max_W_m3', -4), ('heat_release_min_W_m3', 1),
                     ('heat_release_4_W', 0)]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                report.collect(self.power_csv(dict(q, **{k: v})))
        for rows in [(fg,), (q, fg, self.power(step=1)), (q, self.power('fg', 1)), (q, fg, fg),
                     (q, self.power(step=1), self.power('fg', 1)), (q, q)]:
            with self.assertRaises(ValueError):
                report.collect(self.power_csv(*rows))

    def test_reaction_directions(self):
        (self.root/'points.csv').write_text(
            'step,time_s,name,grid,cell,x_m,y_m,z_m,rop_1_kmol_m3_s,rop_fwd_1_kmol_m3_s,rop_rev_1_kmol_m3_s\n'
            '0,0,first,bg,0,0,0,0,0,7,7\n'
            '1,1e-6,first,bg,0,0,0,0,-0.5,2,2.5\n')
        data = report.collect(self.root)
        report.select_view(data, 'points', 'rop_rev_1_kmol_m3_s')
        fields = data['cases'][0]['points'][0]['values']
        self.assertEqual(fields['rop_1_kmol_m3_s'][-1][2], -.5)
        self.assertEqual(fields['rop_fwd_1_kmol_m3_s'][-1][2], 2)
        self.assertEqual(fields['rop_rev_1_kmol_m3_s'][-1][2], 2.5)
        self.assertIn('"field":"rop_rev_1_kmol_m3_s"', report.render(data, True))

    def test_cfl_limits_and_grid_clocks(self):
        q = dict(grid='bg', step=42, time_s=7.e-8, checked_cells=800, cfl=.1, interval_steps=1,
                 substeps=1, dt_cfl_s=1.e-8, dt_limit_s=8.e-9, dt_max_limited=True,
                 limiter='flow', cell=0, x_m=5.e-5, y_m=5.e-5, z_m=0.)
        fg = dict(q, grid='fg', checked_cells=280, substeps=2, limiter='fick', dt_cfl_s=2.e-9,
                  dt_limit_s=4.e-9, dt_max_limited=False)
        perf = dict(binary='odw2d_gpu', n_cells=1200, loaded_step=42, steps=0, final_step=42)
        entry = {}
        report.set_metrics(entry, dict(perf, cfl_preview=[q, fg]), 'perf')
        self.assertEqual(entry['cfl_dt_limit_s'], 4.e-9)
        data = dict(cases=[entry, {}])
        for key in ('cfl_dt_limit_s', 'cfl_fg_dt_limit_s', 'cfl_bg_dt_limit_s'):
            report.select_view(data, 'cases', key)
        report.select_view(data, 'cfl_preview', None)
        with self.assertRaises(ValueError):
            report.select_view(data, 'cfl_preview', 'T')
        local = dict(fg, dt_limit_s=2.e-9)
        del local['substeps']
        three = dict(perf, binary='odw3d_gpu', cfl_preview=[q, local])
        other = {}
        report.set_metrics(other, three, 'perf')
        self.assertEqual(other['cfl_dt_limit_s'], 8.e-9)
        self.assertEqual(other['cfl_fg_dt_limit_s'], 2.e-9)
        for bad in (dict(step=44), dict(checked_cells=402), dict(interval_steps=0), dict(cfl=.2),
                    dict(substeps=0), dict(time_s=0), dict(dt_limit_s=9.e-9), dict(dt_max_limited=0),
                    dict(limiter='none'), dict(cell=1200), dict(x_m=float('nan')), dict(y_m=10**400)):
            with self.assertRaisesRegex(ValueError, 'CFL preview'):
                report.set_metrics({}, dict(perf, cfl_preview=[q, dict(fg, **bad)]), 'bad')
        for records in ([], [q], [fg], [q, local], [q, dict(fg, checked_cells=0)]):
            with self.assertRaisesRegex(ValueError, 'CFL preview'):
                report.set_metrics({}, dict(perf, cfl_preview=records), 'bad')
        with self.assertRaisesRegex(ValueError, 'CFL preview'):
            report.set_metrics({}, dict(three, cfl_dt_limit_s=2.e-9), 'bad')
        with self.assertRaisesRegex(ValueError, 'CFL preview'):
            report.set_metrics({}, dict(three, final_time=2.e-9), 'bad')
        with self.assertRaisesRegex(ValueError, 'CFL preview'):
            report.set_metrics({}, dict(three, final_time=8.e-8, stop_reason='init_only'), 'bad')
        with self.assertRaisesRegex(ValueError, 'disagree'):
            report.set_metrics(entry, dict(perf, cfl_preview=[q, dict(fg, cell=2)]), 'bad')

    def test_chem_preview_integrity(self):
        q = dict(grid='bg', trial_dt_s=1.e-8, step=42, active_cells=800, split_cells=13, cold_cells=200,
                 zero_rate_cells=0, min_substep_s=1.e-9, cell=4, species='HO2', x_m=.001, y_m=.0001, z_m=0.)
        fg = dict(grid='fg', trial_dt_s=1.e-8, step=42, active_cells=220, split_cells=0, cold_cells=220,
                  zero_rate_cells=0)
        perf = dict(binary='odw2d_gpu', n_cells=1200, loaded_step=42, steps=0, final_step=42,
                    chem_forced=0, chem_forced_fg=0, chem_max_substeps=16, chem_strict=False)
        entry = {}
        report.set_metrics(entry, dict(perf, chem_preview=[q, fg]), 'perf')
        self.assertEqual(entry['chem_preview_split'], 13)
        self.assertEqual(entry['chem_preview_min_dt_s'], 1.e-9)
        data = dict(cases=[entry, {}])
        for key in ('chem_preview_split', 'chem_preview_min_dt_s'):
            report.select_view(data, 'cases', key)
        with self.assertRaises(ValueError):
            report.select_view(data, 'chem_preview', 'T_K')
        for change in (dict(trial_dt_s=-1), dict(cell=2000), dict(y_m='?'), dict(step=0), dict(grid='fg'),
                       dict(split_cells=0), dict(split_cells=True), dict(split_cells=601),
                       dict(min_substep_s=1.e-7), dict(min_substep_s=float('nan')), dict(x_m=10**400)):
            with self.assertRaisesRegex(ValueError, 'preview'):
                report.set_metrics({}, dict(perf, chem_preview=[dict(q, **change), fg]), 'bad')
        for records in ([], [q], [fg], [q, dict(fg, cell=5)], [q, dict(fg, trial_dt_s=2.e-7)]):
            with self.assertRaisesRegex(ValueError, 'preview'):
                report.set_metrics({}, dict(perf, chem_preview=records), 'bad')
        for value in (True, 14, None, '13'):
            with self.assertRaisesRegex(ValueError, 'preview'):
                report.set_metrics({}, dict(perf, chem_preview=[q, fg], chem_preview_split=value), 'bad')

    def test_chemistry_warnings_and_counters(self):
        (self.root/'summary.csv').write_text(
            'id,status,chem_max_substeps,chem_strict,chem_forced,chem_forced_fg,'
            'chem_first_forced_step,chem_first_forced_grid,chem_first_forced_cell\n'
            'case-0001,reused,16,False,4,0,1,bg,0\n'
            'case-0002,ok,32,True,0,0,,,\n'
            'case-0003,ok,,,,,,,\n')
        data = report.collect(self.root)
        report.select_view(data, 'cases', 'chem_forced')
        a, b, old = data['cases']
        self.assertEqual(a['chem_forced'], 4)
        self.assertEqual(a['chem_first_forced_cell'], 0)
        self.assertTrue(b['chem_strict'])
        self.assertNotIn('chem_first_forced_grid', b)
        self.assertNotIn('chem_forced', old)
        good = dict(chem_strict=False, chem_max_substeps=8, chem_forced=5, chem_forced_fg=2,
                    chem_first_forced_step=1, chem_first_forced_grid='fg', chem_first_forced_cell=3)
        with self.assertRaisesRegex(ValueError, 'disagree with summary'):
            report.set_metrics(a, good, 'perf.json')
        for change in (dict(chem_strict=True), dict(chem_forced_fg=6), dict(chem_first_forced_step=0),
                       dict(chem_max_substeps=2**31), dict(chem_forced=2**64), dict(steps=0),
                       dict(chem_forced_fg=0), dict(chem_max_substeps=1.5), dict(chem_forced=True),
                       dict(chem_first_forced_grid='bad'), dict(n_cells=3), dict(final_step=0)):
            with self.assertRaises(ValueError):
                report.set_metrics({}, {**good, **change}, 'bad metrics')

    def test_device_records_in_completion_order(self):
        manifest = dict(jobs=[dict(id='case-0001'), dict(id='case-0002')])
        (self.root/'manifest.json').write_text(json.dumps(manifest))
        (self.root/'summary.csv').write_text(
            'id,status,device_id,gpu_name,compute_capability\n'
            'case-0002,reused,3,Card B,9.0\ncase-0001,ok,0,Card A,12.0\n')
        a, b = report.collect(self.root)['cases']
        self.assertEqual((a['id'], a['device_id'], a['gpu_name']), ('case-0001', 0, 'Card A'))
        self.assertEqual((b['id'], b['device_id'], b['compute_capability']), ('case-0002', 3, '9.0'))
        for key, value in [('device_id', -1), ('device_id', False), ('compute_capability', 'n/a')]:
            with self.assertRaisesRegex(ValueError, key):
                report.set_metrics({}, {key: value}, 'bad device')

    def test_quality_counts_ids_and_preview(self):
        block = dict(grid='bg', dimension=2, cells=2, interior_faces=1, boundary_faces=6,
                     total_measure=3, min_measure=1, max_measure=2, min_h_m=.5, min_h_cell=0,
                     max_closure_rel=0, max_closure_cell=0, max_nonorth_deg=45, max_nonorth_owner=0,
                     max_nonorth_neighbour=1, max_cell_ratio=2, max_ratio_owner=0, max_ratio_neighbour=1)
        path = self.root / 'perf.json'
        path.write_text(json.dumps(dict(mesh_quality=[block], n_cells=2)))
        data = report.collect(self.root)
        report.select_view(data, 'quality', None)
        self.assertEqual(data['cases'][0]['quality'], [block])
        self.assertIn('"view":"quality"', report.render(data, True))
        with self.assertRaises(ValueError):
            report.select_view(data, 'quality', 'total_measure')
        for edit in (dict(min_h_cell=2), dict(cells=3), dict(max_nonorth_deg=-1),
                     dict(max_ratio_neighbour=-1), dict(grid='fg'), dict(min_h_m=float('nan'))):
            path.write_text(json.dumps(dict(mesh_quality=[{**block, **edit}], n_cells=2)))
            with self.assertRaises(ValueError):
                report.collect(self.root)

    def test_envelope_preserves_observations(self):
        for bound in (6, 7, 10, 11, 128, 513):
            series = report.Envelope(bound)
            for i in range(5143):
                y = {1403: -99., 4321: 101.}.get(i, float(i % 13))
                series.append((i, i/2, y))
            values = series.samples()
            self.assertLessEqual(len(values), bound)
            self.assertEqual(values[0], (0, 0., 0.))
            self.assertEqual(values[-1][0], 5142)
            self.assertIn((1403, 701.5, -99.), values)
            self.assertIn((4321, 2160.5, 101.), values)
            self.assertEqual(values, sorted(set(values)))

    def test_named_signals_and_blank_patch_fields(self):
        (self.root / 'history.csv').write_text('step,time_s,mass_kg\n0,0,4\n1,1e-6,3\n')
        (self.root / 'points.csv').write_text(
            'step,time_s,name,grid,cell,x_m,y_m,z_m,p_Pa\n'
            '0,0,first,bg,0,0,0,0,110\n0,0,second,fg,1,1,1,1,120\n'
            '1,2,first,bg,0,0,1,0,115\n1,2,second,fg,1,1,2,1,200\n')
        (self.root / 'surfaces.csv').write_text(
            'step,time_s,kind,name,axis,Fx_N,U_unif\n0,0,patch,test,,7,\n0,0,plane,test,x,,0.85\n')
        job, = report.collect(self.root)['cases']
        self.assertEqual(job['points'][1]['values']['p_Pa'][-1], (1, 2., 200.))
        self.assertEqual(job['history'][0]['n'], 2)
        self.assertEqual(job['surfaces'][0]['values'], {'Fx_N': [(0, 0., 7.)]})
        self.assertEqual(job['surfaces'][1]['values'], {'U_unif': [(0, 0., .85)]})

    def test_incomplete_batch_and_reuse(self):
        old = self.base / 'previous' / 'case-0001'
        old.mkdir(parents=True)
        (old / 'history.csv').write_text('step,time_s,T_max_K\n0,0,600\n')
        case = self.root / 'case-0002'
        case.mkdir()
        (case / 'history.csv').write_text('bad partial output')
        (self.root / 'manifest.json').write_text(json.dumps({
            'jobs': [{'id': f'case-000{i}', 'sweep': {'phi': i/2}} for i in (1, 2, 3)]}))
        (self.root / 'summary.csv').write_text(
            f'id,status,param_phi,result_dir\ncase-0001,reused,0.5,{old}\ncase-0002,failed,1,{case}\n')
        results = report.collect(self.root)
        self.assertNotIn(str(old), report.render(results, False))
        self.assertNotIn('history', results['cases'][0])
        self.assertEqual([j['status'] for j in results['cases']], ['reused', 'failed', 'pending'])
        self.assertEqual(results['cases'][2]['params']['phi'], '1.5')
        self.assertNotIn('history', report.collect(self.root, previous=self.root)['cases'][0])
        self.assertIn('history', report.collect(self.root, previous=old.parent)['cases'][0])

    def test_invalid_metadata(self):
        for key in ('../case-0001', 'case-0001/../../', 'unknown'):
            (self.root / 'summary.csv').write_text(f'id,status\n{key},ok\n')
            with self.assertRaisesRegex(ValueError, 'case id'):
                report.collect(self.root)

    def test_initial_view(self):
        (self.root / 'history.csv').write_text('step,time_s,mass_kg\n0,0,4\n1,1e-6,3\n')
        data = report.collect(self.root)
        report.select_view(data, 'history', 'mass_kg')
        self.assertEqual((data['view'], data['field']), ('history', 'mass_kg'))
        for args in [(None, 'mass_kg'), ('points', 'mass_kg'), ('history', 'p'), ('cases', None)]:
            with self.assertRaises(ValueError):
                report.select_view(data, *args)

    def test_clipped_restart_step(self):
        history = self.root/'history.csv'
        history.write_text('step,time_s,mass_kg\n3,1e-6,10\n3,2e-6,11\n4,3e-6,12\n')
        data = report.collect(self.root)['cases'][0]['history'][0]
        self.assertEqual(data['values']['mass_kg'], [(3, 1e-6, 10.), (3, 2e-6, 11.), (4, 3e-6, 12.)])
        for rows in ('3,1,1\n3,1,1', '3,1,1\n2,2,1', '2,1,1\n3,2,1\n3,3,1', '3,1,1\n3,2,1\n3,3,1'):
            history.write_text('step,time_s,mass_kg\n'+rows+'\n')
            with self.assertRaises(ValueError):
                report.collect(self.root)

    def test_bad_data_rejected(self):
        for content in ['step,time_s,a,a\n0,0,1,2', 'step,time_s,a\n1,0,nan',
                        'step,time_s,a\n0,0,2\n0,1,9', 'step,time_s,a\n1,0,1\n2,0,9',
                        'step,time_s,a\n0,0', 'step,time_s,a\n0,0,1,7', '']:
            (self.root / 'history.csv').write_text(content)
            with self.assertRaises(ValueError):
                report.collect(self.root)
        with self.assertRaises(ValueError):
            report.collect(self.root, points=5)

    def test_snapshots(self):
        def zone(name, nx, ny, offset):
            return (f'ZONE T="{name}", I={nx}, J={ny}, DATAPACKING=POINT, SOLUTIONTIME=0.125\n' +
                    ''.join(f'{i%nx} {i//nx} {i+offset}\n' for i in range(nx*ny)))
        header = 'TITLE = "ODW 2D"\nVARIABLES = "X" "Y" "T"\n'
        (self.root / 'flow_neq_snap9.dat').write_text('old')
        selected = self.root / 'flow_neq_snap10.dat'
        selected.write_text(header + zone('Background', 8, 6, 700) + zone('Foreground_Overset', 2, 2, 400))
        bg, fg = report.collect(self.root, cells=12)['cases'][0]['zones']
        self.assertEqual((bg['stride'], bg['time']), (2, .125))
        self.assertEqual(bg['values']['T'], [700+2*i+16*j for j in range(3) for i in range(4)])
        self.assertEqual(fg['values']['T'], [400, 401, 402, 403])
        self.assertEqual(fg['grid'], 'fg')
        selected.write_text(header + zone('Background', 2, 2, 700).split('1 1 703')[0])
        with self.assertRaisesRegex(ValueError, 'truncated'):
            report.collect(self.root)
        (self.root / 'history.csv').write_text('step,time_s,E_tot_J\n0,0,123\n')
        self.assertNotIn('zones', report.collect(self.root, cells=0)['cases'][0])

    def test_escape_and_exclusive_output(self):
        evil = '</script><script>throw 1</script>&'
        (self.root / 'surfaces.csv').write_text(f'step,time_s,kind,name,axis,area_m2\n0,0,patch,{evil},,0.2\n')
        target = self.base / 'output.html'
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = [str(self.root), '-o', str(target), '--title', evil]
            self.assertEqual(report.main(args), 0)
            html = target.read_text(encoding='utf-8')
            self.assertNotIn(evil, html)
            payload = json.loads(re.search(r'id="payload">(.*?)</script>', html).group(1))
            self.assertEqual(payload['title'], evil)
            self.assertEqual(payload['cases'][0]['surfaces'][0]['name'], evil)
            self.assertEqual(report.main([str(self.root), '-o', str(target)]), 1)
            self.assertEqual(target.read_text(encoding='utf-8'), html)
            out = self.base / 'report.json'
            self.assertEqual(report.main([str(self.root), '-o', str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())['cases'], payload['cases'])


if __name__ == '__main__':
    unittest.main()
