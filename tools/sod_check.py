#!/usr/bin/env python3
"""Generate or check a finite-volume Sod test. This tool never launches a solver.

Sod, JCP 27 (1978), https://doi.org/10.1016/0021-9991(78)90023-2
Euler wave curves: https://www.clawpack.org/riemann_book/html/Euler.html
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

# Dimensionless left state (rho, u, p) = (1, 0, 1). The physical scaling
# matches mechanisms/air_1sp.yaml and the built-in Cartesian domain.
GAMMA = 1.4
RHO_R = .125
P_R = .1
LENGTH = .006
P0 = 100000.
T0 = 350.
R_GAS = 8314.462618 / 28.9647
SPEED = math.sqrt(R_GAS * T0)
RHO0 = P0 / (R_GAS * T0)
FIELDS = ('rho_kg_m3', 'u_m_s', 'p_Pa')
SCALES = (RHO0, SPEED, P0)
SOLVERS = tuple(f'odw{dim}d_{backend}' for dim in (2, 3) for backend in ('cpu', 'gpu'))


def star():
    """Intersect the left rarefaction and right shock pressure curves."""
    g = GAMMA
    c = math.sqrt(g)
    b = (g - 1) / (g + 1)
    lo, hi = P_R, 1.
    for _ in range(64):
        p = (lo + hi) / 2
        u_left = 2 * c * (1 - p ** ((g - 1) / (2 * g))) / (g - 1)
        u_right = (p - P_R) * math.sqrt(2 / ((g + 1) * RHO_R * (p + b * P_R)))
        if u_left > u_right:
            lo = p
        else:
            hi = p
    left = p ** (1 / g)
    right = RHO_R * (p + b * P_R) / (b * p + P_R)
    shock = math.sqrt(((g + 1) * p + (g - 1) * P_R) / (2 * RHO_R))
    return p, u_left, left, right, (-c, u_left - math.sqrt(g * p / left), u_left, shock)


P_STAR, U_STAR, LEFT, RIGHT, SPEEDS = star()


def primitive(xi):
    """Return the entropy solution at the similarity coordinate (x-1/2)/tau."""
    head, tail, contact, shock = SPEEDS
    if xi <= head:
        return 1., 0., 1.
    if xi < tail:
        velocity = 2 * (math.sqrt(GAMMA) + xi) / (GAMMA + 1)
        ratio = 1 - (GAMMA - 1) * velocity / (2 * math.sqrt(GAMMA))
        return ratio ** 5, velocity, ratio ** 7
    if xi < contact:
        return LEFT, U_STAR, P_STAR
    if xi < shock:
        return RIGHT, U_STAR, P_STAR
    return RHO_R, 0., P_R


def conserved(state):
    rho, u, p = state
    return rho, rho * u, p / (GAMMA - 1) + rho * u * u / 2


# At gamma=7/5 the conserved variables inside the fan have degree at
# most seven in x. Four-point Gauss quadrature is exact on each smooth
# segment after splitting a cell at all wave fronts.
QUAD = tuple((sign * math.sqrt((3 + side * 2 * math.sqrt(6 / 5)) / 7),
              (18 - side * math.sqrt(30)) / 36)
             for side in (-1, 1) for sign in (-1, 1))


def check_parameters(n, tau):
    if n < 2 or n % 2:
        raise ValueError('use a positive even cell count so the jump lies on a face')
    if not (0 <= tau < .5 / SPEEDS[-1]):
        raise ValueError('comparison time must precede arrival of the shock at the outlet')


def reference(n, tau):
    check_parameters(n, tau)
    cuts = [.5 + tau * speed for speed in SPEEDS]
    for i in range(n):
        if tau == 0:
            yield (1., 0., 1.) if i < n // 2 else (RHO_R, 0., P_R)
            continue
        a, b = i / n, (i + 1) / n
        edges = [a, *(x for x in cuts if a < x < b), b]
        avg = [0., 0., 0.]
        for l, r in zip(edges, edges[1:]):
            for node, weight in QUAD:
                xi = ((l + r + (r - l) * node) / 2 - .5) / tau
                for k, q in enumerate(conserved(primitive(xi))):
                    avg[k] += q * weight * (r - l) * n / 2
        rho, m, energy = avg
        yield rho, m / rho, (GAMMA - 1) * (energy - .5 * m * m / rho)


def case(n, tau, solver):
    check_parameters(n, tau)
    if solver not in SOLVERS:
        raise ValueError('unknown solver')
    if tau <= 0:
        raise ValueError('a run needs positive --tau. Use odw_case.py init for a zero-step inspection')
    dx = LENGTH / n
    opts = dict(mode='eq', chem=False, inflow_Y='1', Ma1=0, theta=0, p1=P0, T1=T0, cfl=.4,
                init_box=f'x={LENGTH/2}:{LENGTH},p={P0*P_R},T={T0*P_R/RHO_R}',
                tend=tau * LENGTH / SPEED, snap=0, out_fmt='none',
                point_max_dist=dx * .01, point_every=2147483647)
    if solver.startswith('odw2d'):
        opts.update(dx=dx, top_outflow=True)
        transverse = f'{(n//4 + .5) * dx:.17g}'
    else:
        opts.update(nx=n, ny=4, nz=2, order=2,
                    bc=['top:symmetry', 'inlet:symmetry', 'outlet:symmetry'])
        transverse = '0.001125,0.0001'
    opts['point_probe'] = [f'c{i}:{(i+.5)*dx:.17g},{transverse}' for i in range(n)]
    return {'solver': solver, 'options': opts}


def sample_frames(stream):
    """Stream complete frames. Reject a damaged or concatenated time series."""
    reader = csv.DictReader(stream, strict=True)
    names = reader.fieldnames or []
    required = {'step', 'time_s', 'name', 'grid', 'x_m', *FIELDS}
    if (not required.issubset(names) or len(names) != len(set(names))
            or [name for name in names if name.startswith('Y_')] != ['Y_AIR']):
        raise ValueError('expected an air_1sp.yaml build and a point-probe CSV')
    prev = None
    frame = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f'wrong number of fields at line {reader.line_num}')
        step, time = int(row['step']), float(row['time_s'])
        if not (step >= 0 and 0 <= time < math.inf):
            raise ValueError('invalid time or step')
        if prev != (step, time):
            if prev is not None:
                if step <= prev[0] or time <= prev[1]:
                    raise ValueError('steps and times must increase together')
                yield prev[0], prev[1], frame
            prev = step, time
            frame = {}
        if row['name'] in frame:
            raise ValueError('duplicate probe ' + row['name'])
        frame[row['name']] = row
    if prev is not None:
        yield prev[0], prev[1], frame


def read_line(path):
    """Require the known initial state and a complete line at every output."""
    n = None
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for step, time, frame in sample_frames(stream):
            if n is None:
                if step or time:
                    raise ValueError('need initial and final samples from one complete Sod run')
                n = len(frame)
                check_parameters(n, 0)
            if set(frame) != {f'c{i}' for i in range(n)}:
                raise ValueError('missing or unexpected point names')
            data = []
            for i in range(n):
                row = frame[f'c{i}']
                if (row['grid'] != 'bg' or not math.isclose(float(row['x_m']), (i + .5)*LENGTH/n,
                                                             rel_tol=1e-9, abs_tol=1e-13)
                        or not math.isclose(float(row['Y_AIR']), 1., abs_tol=1e-7)):
                    raise ValueError(f'wrong position or composition for c{i}')
                state = tuple(float(row[k]) / scale for k, scale in zip(FIELDS, SCALES))
                if not all(map(math.isfinite, state)) or min(state[0], state[2]) <= 0:
                    raise ValueError(f'invalid state for c{i}')
                data.append(state)
            if not step:
                for i, (a, b) in enumerate(zip(data, reference(n, 0.))):
                    if any(abs(x - y) > 2e-6 for x, y in zip(a, b)):
                        raise ValueError(f'incompatible initial state at c{i}')
    if n is None or step < 1:
        raise ValueError('need initial and final samples from one complete Sod run')
    return step, time * SPEED / LENGTH, data


def compare(path, expected_tau=None):
    step, tau, data = read_line(path)
    if expected_tau is not None and not math.isclose(tau, expected_tau, rel_tol=1e-10):
        raise ValueError(f'expected tau={expected_tau:g}, last sample has tau={tau:g}')
    n = len(data)
    exact = list(reference(n, tau))
    errors = [sum(abs(a[k] - b[k]) for a, b in zip(data, exact)) / n for k in range(3)]
    return dict(nx=n, steps=step, tau=tau, density_l1=errors[0], velocity_l1=errors[1],
                pressure_l1=errors[2], max_l1=max(errors)), exact, data


def write_line(stream, exact, data=None):
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['x_m', *('exact_' + k for k in FIELDS),
                     *(['solver_' + k for k in FIELDS] if data is not None else [])])
    for i, ref in enumerate(exact):
        row = [(i + .5) * LENGTH / len(exact), *(v * scale for v, scale in zip(ref, SCALES))]
        if data is not None:
            row.extend(v * scale for v, scale in zip(data[i], SCALES))
        writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('case', 'reference', 'compare'):
        cmd = sub.add_parser(action)
        cmd.add_argument('--out', type=Path, help='fresh JSON case file or physical line profile CSV')
        if action == 'compare':
            cmd.add_argument('points', type=Path)
            cmd.add_argument('--tau', type=float, help='require this normalized final time, including with --max-l1')
            cmd.add_argument('--max-l1', type=float, help='fail if any normalized L1 error exceeds this')
        else:
            cmd.add_argument('--nx', type=int, default=80)
            cmd.add_argument('--tau', type=float, default=.2,
                             help='time in units of domain length / sqrt(p_left / rho_left)')
        if action == 'case':
            cmd.add_argument('--solver', choices=SOLVERS, default='odw2d_gpu')
    args = parser.parse_args(argv)
    try:
        if args.action == 'compare':
            if args.max_l1 is not None and not 0 <= args.max_l1 < math.inf:
                raise ValueError('invalid --max-l1 tolerance')
            metrics, exact, data = compare(args.points, args.tau)
            if args.out:
                with args.out.open('x', encoding='utf-8', newline='') as out:
                    write_line(out, exact, data)
            print(json.dumps(metrics, indent=2, allow_nan=False))
            return int(args.max_l1 is not None and metrics['max_l1'] > args.max_l1)
        if args.action == 'case':
            payload = json.dumps(case(args.nx, args.tau, args.solver), indent=2) + '\n'
            if args.out:
                with args.out.open('x', encoding='utf-8') as out:
                    out.write(payload)
            else:
                sys.stdout.write(payload)
        else:
            exact = list(reference(args.nx, args.tau))
            if args.out:
                with args.out.open('x', encoding='utf-8', newline='') as out:
                    write_line(out, exact)
            else:
                write_line(sys.stdout, exact)
        return 0
    except (OSError, KeyError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
