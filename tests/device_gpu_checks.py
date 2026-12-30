"""Verify CUDA binding, preflight and zero-step performance records."""
import json
from pathlib import Path
import re
import tempfile

from restart_checks import BACKGROUNDS, run


def check(tmp, exe, options, devices):
    listed = json.loads(run(tmp, exe, '--list_gpus'))
    assert listed and (devices is None or listed == devices)
    assert [d['device_id'] for d in listed] == list(range(len(listed)))
    assert all(d['sm_count'] > 0 and d['vram_total_bytes'] > 0 for d in listed)
    device = listed[0]
    run(tmp, exe, '--list_gpus --dry_run 1', 'use --list_gpus alone')
    for opt, error in [('-1', 'nonnegative'), ('0.0', 'nonnegative'),
                       ('0 --device 0', 'duplicate'), (str(len(listed)), 'unavailable')]:
        run(tmp, exe, options+' --device '+opt+' --dry_run 1', error)
    args = options+' --device 0 --init_only 1 --perf_json perf.json'
    dry = run(tmp, exe, args+' --dry_run 1')
    assert not (tmp/'perf.json').exists()
    assert ' device_id=0 ' in dry and 'compute_capability='+device['compute_capability'] in dry
    run(tmp, exe, args)
    perf = json.loads((tmp/'perf.json').read_text())
    for field in ('device_id', 'compute_capability', 'gpu_name'):
        assert perf[field] == device[field]
    assert perf['steps'] == 0 and 0 < perf['vram_free_mb'] <= perf['vram_total_mb']
    assert float(re.search(r'est_mem_mb=([0-9.e+-]+)', dry)[1]) == perf['est_mem_mb']
    print(exe, 'bound to visible CUDA device', device['device_id'], device['gpu_name'], flush=True)
    return listed


if __name__ == '__main__':
    devices = None
    for dim in (0, 2, 3):
        opts = BACKGROUNDS[dim]+' --out_fmt none' if dim else '--out states.csv'
        with tempfile.TemporaryDirectory() as root:
            devices = check(Path(root), f'odw{dim}d_gpu', opts, devices)
