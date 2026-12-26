#!/usr/bin/env python3
"""Compile a gas-phase Cantera YAML or CHEMKIN mechanism to an ODW header."""
import argparse
import json
import math
from pathlib import Path
import re

RU = 8314.462618
PER_KMOL = {'kmol': 1., 'mol': 1e3, 'mole': 1e3, 'moles': 1e3,
            'molec': 6.02214076e26, 'molecule': 6.02214076e26, 'molecules': 6.02214076e26}
WEIGHT = dict(H=1.00794, O=15.9994, C=12.0107, N=14.0067, AR=39.948, HE=4.002602,
              NE=20.1797, KR=83.798, XE=131.293, S=32.065, P=30.973762, F=18.998403,
              CL=35.453, BR=79.904, I=126.90447, D=2.014102, SI=28.0855, B=10.811,
              AL=26.981538, NA=22.98977, K=39.0983, MG=24.305, CA=40.078, FE=55.845,
              LI=6.941, BE=9.012182, E=0.00054858)
# Approximate characteristic temperatures in K and degeneracies. NIST gas-phase
# frequencies (hc/k = 1.4388 K cm), grouped into at most three bands. Retain
# the Wu oscillator parameters for the built-in mixture.
MODES = {
    'H2': [(6332, 1)], 'O2': [(2273, 1)], 'N2': [(3395, 1)], 'OH': [(5370, 1)],
    'H2O': [(2295, 1), (5261, 1), (5404, 1)], 'HO2': [(1580, 1), (2000, 1), (4944, 1)],
    'H2O2': [(1250, 2), (1850, 2), (5180, 2)], 'CO': [(3122, 1)],
    'CO2': [(960, 2), (1918, 1), (3380, 1)], 'CH4': [(1879, 3), (2206, 2), (4310, 4)],
    'CH3': [(872, 1), (2012, 2), (4490, 3)], 'CH2': [(1385, 1), (4310, 1), (4610, 1)],
    'CH': [(4116, 1)], 'CH2O': [(1770, 3), (2513, 1), (4050, 2)],
    'HCO': [(1554, 1), (2684, 1), (3502, 1)], 'C2H2': [(966, 4), (2835, 1), (4780, 2)],
    'C2H4': [(1340, 5), (2090, 3), (4400, 4)], 'C2H6': [(416, 1), (1650, 11), (4290, 6)],
    'NH3': [(1367, 1), (2344, 2), (4900, 3)], 'NH2': [(2152, 1), (4630, 1), (4750, 1)],
    'NH': [(4720, 1)], 'NO': [(2740, 1)], 'NO2': [(1079, 1), (1890, 1), (2329, 1)],
    'N2O': [(847, 2), (1840, 1), (3200, 1)], 'HCN': [(1025, 2), (3017, 1), (4760, 1)],
    'CN': [(2976, 1)], 'C2': [(2668, 1)], 'HCL': [(4300, 1)], 'AR': [], 'HE': [],
}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'


def number(s):
    x = float(str(s).replace('d', 'e').replace('D', 'E'))
    if not math.isfinite(x):
        raise ValueError(f'nonfinite number {s}')
    return x


def species(data):
    name = data['name']
    comp = {k.upper(): number(v) for k, v in data['composition'].items()}
    weights = data.get('_weights', WEIGHT)
    mass = sum(weights[e] * n for e, n in comp.items())
    atoms = sum(n for e, n in comp.items() if e != 'E')
    linear = atoms == 2 or name.upper() in ('CO2', 'C2H2', 'N2O', 'HCN', 'HNC', 'NCO', 'C3')
    geometry = data.get('geometry', data.get('transport', {}).get('geometry'))
    geometry = geometry or ('atom' if atoms == 1 else 'linear' if linear else 'nonlinear')
    dof = {'atom': 1.5, 'linear': 2.5, 'nonlinear': 3.0}[geometry]
    modes = MODES.get(name.upper(), [])
    if 'vibrational-temperatures' in data:
        theta = data['vibrational-temperatures']
        g = data.get('vibrational-degeneracies', [1] * len(theta))
        if len(g) != len(theta):
            raise ValueError(f'{name}: inconsistent vibrational data')
        modes = list(zip(map(number, theta), map(number, g)))
    if len(modes) > 3 or any(min(pair) <= 0 for pair in modes):
        raise ValueError(f'{name}: expected up to three positive vibrational modes')
    th = data['thermo']
    ranges = list(map(number, th['temperature-ranges']))
    rows = [list(map(number, a)) for a in th['data']]
    if (mass <= 0 or th['model'].upper() != 'NASA7' or len(rows) not in (1, 2)
            or len(ranges) != len(rows) + 1 or any(len(a) != 7 for a in rows)
            or any(a >= b for a, b in zip(ranges, ranges[1:]))):
        raise ValueError(f'{name}: expected a positive mass and one or two NASA7 ranges')
    return dict(name=name, mass=mass, dof=dof, modes=modes, mid=ranges[1],
                lo=rows[0], hi=rows[-1], composition=comp)


def quantity(value):
    m = re.fullmatch(f'({NUMBER})\\s*(.*)', str(value).strip())
    if not m:
        raise ValueError(f'invalid quantity {value}')
    return number(m[1]), m[2].lower().replace(' ', '')


def activation(value, units):
    x, unit = quantity(value)
    default = units.get('energy', 'J') + '/' + units.get('quantity', 'kmol')
    u = (unit or units.get('activation-energy', default)).lower().replace(' ', '')
    if u in ('k', 'kelvin', 'kelvins'):
        return x
    energy, amount = u.split('/')
    factor = {'cal': 4.184, 'kcal': 4184, 'j': 1, 'kj': 1000, 'erg': 1e-7}
    return number(x * factor[energy.replace('joules', 'j')] * PER_KMOL[amount] / RU)


def arrhenius(rate, order, units):
    A, explicit = quantity(rate['A'])
    length, amount = units.get('length', 'm'), units.get('quantity', 'kmol')
    time = units.get('time', 's')
    if explicit:
        # A may be written as cm^6/mol^2/s or cm6/(mol2*s).
        parts = re.findall(r'[a-z]+', explicit)
        if order != 1:
            length, amount, time = parts
        else:
            time, = parts
    volume = {'m': 1., 'cm': 1e-6, 'mm': 1e-9}[length.lower()]
    per_kmol = PER_KMOL[amount.lower()]
    seconds = {'s': 1., 'sec': 1., 'ms': 1e-3, 'us': 1e-6}[time.lower()]
    A *= (volume * per_kmol) ** (order - 1) / seconds
    return number(A), number(rate.get('b', 0)), activation(rate.get('Ea', 0), units)


def reaction(data, names, units):
    eq = data['equation']
    kind = data.get('type', 'elementary').lower()
    if kind not in ('elementary', 'three-body', 'falloff') or any(
            k in data for k in ('orders', 'SRI', 'Tsang', 'Blowers-Masel')):
        raise ValueError(f'unsupported kinetics for {eq}')
    colliders = re.findall(r'\(\s*\+\s*([^()]+?)\s*\)', eq)
    fall = kind == 'falloff' or 'low-P-rate-constant' in data
    if colliders and not fall:
        raise ValueError(f'missing low-pressure rate for {eq}')
    eq = re.sub(r'\(\s*\+[^()]+\)', '', eq)
    left, arrow, right = re.split(r'(<=>|=>|=)', eq)
    reversible = str(data.get('reversible', arrow != '=>')).lower()
    if reversible not in ('true', 'false'):
        raise ValueError(f'invalid reversibility for {eq}')

    def side(text):
        result = {}
        for term in text.split('+'):
            term = term.strip()
            if term.upper() == 'M':
                colliders.append('M')
                continue
            coef = 1.
            if term not in names:
                m = re.match(NUMBER, term)
                if m:
                    coef, term = number(m[0]), term[m.end():].strip()
            if term not in names or coef <= 0:
                raise ValueError(f'invalid species or coefficient {term!r} in {eq}')
            i = names.index(term)
            result[i] = result.get(i, 0.) + coef
        if not 1 <= len(result) <= 3:
            raise ValueError(f'expected 1-3 distinct species per side in {eq}')
        return result

    lhs, rhs = side(left), side(right)
    if colliders and (len(colliders) != 2 or colliders[0] != colliders[1]):
        raise ValueError(f'unmatched collider in {eq}')
    # An explicitly named collider on both sides is already in the product
    # of concentrations, e.g. H + O2 + N2 <=> HO2 + N2.
    if kind == 'three-body' and not colliders and lhs.keys() & rhs.keys():
        kind = 'elementary'
    third = bool(colliders) or kind == 'three-body' or fall
    eff = [number(data.get('default-efficiency', 1))] * len(names)
    if colliders and colliders[0].upper() != 'M':
        eff = [0.] * len(names)
        eff[names.index(colliders[0])] = 1.
    for name, value in data.get('efficiencies', {}).items():
        eff[names.index(name)] = number(value)
    order = sum(lhs.values())
    units = {**units, **data.get('units', {})}
    high = arrhenius(data['high-P-rate-constant' if fall else 'rate-constant'],
                     order + (third and not fall), units)
    low = arrhenius(data['low-P-rate-constant'], order + 1, units) if fall else (0.,)*3
    troe = []
    if 'Troe' in data:
        t = data['Troe']
        troe = [number(t[k]) for k in ('A', 'T3', 'T1')] + [number(t.get('T2', 0))]
        if not fall or min(troe[1:3]) <= 0:
            raise ValueError(f'invalid Troe parameters in {eq}')
    net = {i: rhs.get(i, 0) - lhs.get(i, 0) for i in sorted(lhs.keys() | rhs.keys())}
    return dict(lhs=lhs, rhs=rhs, net={i: v for i, v in net.items() if v}, high=high, low=low,
                third=third, eff=eff, reversible=reversible == 'true', troe=troe,
                falloff=2 if troe else int(fall))


def read_yaml(path):
    import yaml
    # YAML 1.1 implicit booleans would turn the species NO into False.
    try:
        data = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    if data.get('elements'):
        weights = WEIGHT.copy()
        for elem in data['elements']:
            if isinstance(elem, dict) and 'atomic-weight' in elem:
                weights[elem['symbol'].upper()] = number(elem['atomic-weight'])
        for sp in data['species']:
            sp['_weights'] = weights
    return data['species'], data.get('reactions', []), data.get('units', {})


def chemkin_sections(path):
    sections = {}
    current = None
    for line in path.read_text().splitlines():
        line = line.split('!')[0].rstrip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        key = fields[0].upper()
        if current is None:
            current = {'ELEM': 'elements', 'SPEC': 'species', 'THER': 'thermo',
                       'REAC': 'reactions'}.get(key[:4])
            if current is None:
                continue
            sections[current] = []
            if current == 'thermo':
                continue
            line = fields[1] if len(fields) == 2 else ''
        end = re.search(r'(?i)(?:^|\s)END\s*$', line)
        if end:
            line = line[:end.start()]
        if line or current == 'reactions' and not sections[current]:
            sections[current].append(line)
        if end:
            current = None
    return sections


def nasa_records(lines, names):
    lines = iter(lines)
    default_mid = 1000.
    for head in lines:
        fields = head.split()
        if not fields or head.lstrip().startswith('!'):
            continue
        if len(fields) == 3 and all(re.fullmatch(NUMBER, x) for x in fields):
            default_mid = number(fields[1])
            continue
        name = head[:18].split()[0]
        if name not in names:
            continue
        comp = {}
        for i in range(24, 44, 5):
            element = head[i:i+2].strip()
            if element:
                comp[element] = number(head[i+2:i+5])
        low, high = number(head[45:55]), number(head[55:65])
        mid = number(head[65:73].strip() or default_mid)
        coefficients = []
        for count in (5, 5, 4):
            row = next(lines, '')
            coefficients.extend(number(row[i:i+15]) for i in range(0, count*15, 15))
        yield dict(name=name, composition=comp, thermo={
            'model': 'NASA7', 'temperature-ranges': [low, mid, high],
            'data': [coefficients[7:], coefficients[:7]]})


def read_chemkin(path, therm):
    sections = chemkin_sections(path)
    names = ' '.join(sections['species']).split()
    elements = {e.upper() for e in ' '.join(sections['elements']).split()}
    lines = sections.get('thermo', [])
    if therm:
        external = chemkin_sections(therm).get('thermo') or therm.read_text().splitlines()
        lines = external + lines
    records = {s['name']: s for s in nasa_records(lines, names)}
    for name in names:
        if name not in records:
            raise ValueError(f'missing NASA7 record for {name}')
        if any(e.upper() not in elements for e in records[name]['composition']):
            raise ValueError(f'undeclared element in {name}')
    header, *lines = sections['reactions']
    units = {'length': 'cm', 'quantity': 'mol', 'activation-energy': 'cal/mol'}
    for token in header.lower().split():
        if token in ('mole', 'moles', 'molecule', 'molecules'):
            units['quantity'] = token
        else:
            units['activation-energy'] = token
    reactions = []
    for raw in lines:
        line = raw.strip()
        if '=' in line:
            equation, A, b, Ea = line.rsplit(None, 3)
            rx = {'equation': equation, 'rate-constant': dict(A=A, b=b, Ea=Ea)}
            reactions.append(rx)
        elif line.upper() in ('DUP', 'DUPLICATE'):
            continue  # Each duplicate contributes a separate progress rate.
        elif re.match(r'(?i)^(LOW|TROE)\s*/', line):
            key, values, rest = line.split('/')
            values = values.split()
            if key.strip().upper() == 'LOW':
                A, b, Ea = values
                rx['high-P-rate-constant'] = rx.pop('rate-constant')
                rx['low-P-rate-constant'] = dict(A=A, b=b, Ea=Ea)
            else:
                if len(values) not in (3, 4):
                    raise ValueError(f'invalid TROE line {line}')
                rx['Troe'] = dict(zip(('A', 'T3', 'T1', 'T2'), values))
        else:
            pairs = line.split('/')
            if pairs.pop().strip() or len(pairs) % 2:
                raise ValueError(f'unsupported reaction line {line}')
            for key, val in zip(pairs[::2], pairs[1::2]):
                rx.setdefault('efficiencies', {})[key.strip()] = number(val)
    return [records[n] for n in names], reactions, units


def inflow(species_list, text, mass_basis):
    names = [s['name'] for s in species_list]
    # With no specified mixture use one pure species, as in a Cantera phase.
    amounts = [0.] * len(names)
    if text is None:
        amounts[0] = 1.
    else:
        for item in text.split(','):
            name, amount = item.rsplit(':', 1)
            x = number(amount)
            if x < 0:
                raise ValueError('negative inflow amount')
            amounts[names.index(name.strip())] += x
    if not mass_basis:
        amounts = [x*s['mass'] for x, s in zip(amounts, species_list)]
    total = number(sum(amounts))
    if total <= 0:
        raise ValueError('empty inflow')
    return [x/total for x in amounts]


def array(items):
    return '{' + ', '.join(map(str, items)) + '}'


def header(name, sp, reactions, y):
    modes = max(1, sum(len(s['modes']) for s in sp))
    lines = [f'''// Generated by tools/mech_gen.py. All rates use kmol, m, s and K.
#pragma once
#define ODW_CUSTOM_MECH 1
namespace odw2d {{
inline constexpr const char* MECHANISM_NAME = {json.dumps(name)};
constexpr int NS = {len(sp)}, NR = {len(reactions)}, MAX_VT_MODES = {modes};
inline constexpr const char* SPECIES_NAMES[NS] = {array(json.dumps(s['name']) for s in sp)};
inline constexpr double DEFAULT_INFLOW_Y[NS] = {array(y)};
}} // namespace odw2d

#ifndef ODW_MECH_HEADER
#include "mech_data.cuh"
#endif

namespace odw2d {{
// The layout in mech_data.cuh depends on NS and NR. Defer construction until
// that layout is complete.
struct MechParams;
template<class Params = MechParams>
inline Params build_custom_mech() {{
    struct Species {{
        double W, dof, mid;
        int modes;
        double theta[3], g[3], lo[7], hi[7];
    }};
    static constexpr Species species[NS] = {{''']
    for s in sp:
        bands = s['modes']
        lines.append('        ' + array([s['mass'], s['dof'], s['mid'], len(bands),
                                         array(t for t, g in bands), array(g for t, g in bands),
                                         array(s['lo']), array(s['hi'])]) + ',')
    lines.append('''    };
    struct Reaction {
        int nl, nr, nnz, lhs[3], rhs[3], ids[6];
        double ln[3], rn[3], nu[6];
        bool reversible, third;
        int falloff;
        double high[3], low[3], troe[4], eff[NS];
    };
    static constexpr Reaction reactions[NR > 0 ? NR : 1] = {''')
    for r in reactions:
        sides = [r['lhs'], r['rhs'], r['net']]
        lines.append('        ' + array([*(len(side) for side in sides),
                                         *(array(side) for side in sides),
                                         *(array(side.values()) for side in sides),
                                         int(r['reversible']), int(r['third']), r['falloff'],
                                         *(array(r[k]) for k in ('high', 'low', 'troe', 'eff'))]) + ',')
    lines.append('''    };
    Params mp{};
    for (int i = 0; i < NS; ++i) {
        mp.inflow_y[i] = DEFAULT_INFLOW_Y[i];
        const auto& a = species[i];
        auto& s = mp.sp[i];
        s.W = a.W;
        s.R = RU / a.W;
        s.cv_tr = a.dof * s.R;
        s.T_mid = a.mid;
        s.n_modes = a.modes;
        for (int m = 0; m < a.modes; ++m) {
            s.theta_v[m] = a.theta[m];
            s.g_v[m] = a.g[m];
        }
        for (int k = 0; k < 7; ++k) {
            s.nasa_lo[k] = a.lo[k];
            s.nasa_hi[k] = a.hi[k];
        }
        align_formation_energy(s);
    }
    for (int i = 0; i < NR; ++i) {
        const auto& a = reactions[i];
        auto& r = mp.rx[i];
        r.lhs_count = a.nl; r.rhs_count = a.nr; r.nnz = a.nnz;
        for (int j = 0; j < 3; ++j) {
            r.lhs_sp[j] = a.lhs[j]; r.lhs_nu[j] = a.ln[j];
            r.rhs_sp[j] = a.rhs[j]; r.rhs_nu[j] = a.rn[j];
        }
        for (int j = 0; j < a.nnz; ++j) {
            r.ids[j] = a.ids[j]; r.nu[j] = a.nu[j];
        }
        r.third = a.third; r.reversible = a.reversible; r.falloff_type = a.falloff;
        r.A = a.high[0]; r.beta = a.high[1]; r.Ta = a.high[2];
        r.A_low = a.low[0]; r.beta_low = a.low[1]; r.Ta_low = a.low[2];
        for (int j = 0; j < 4; ++j) r.troe[j] = a.troe[j];
        for (int j = 0; j < NS; ++j) r.eff[j] = a.eff[j];
    }
    build_vt_parameters(mp);
    return mp;
}
} // namespace odw2d
''')
    return '\n'.join(lines)


def generate(path, therm=None, mixture=None, mass_basis=False, name=None):
    if path.suffix.lower() in ('.yaml', '.yml'):
        raw, steps, units = read_yaml(path)
    elif path.suffix.lower() == '.inp':
        raw, steps, units = read_chemkin(path, therm)
    else:
        raise ValueError('expected .yaml, .yml or .inp')
    sp = list(map(species, raw))
    names = [s['name'] for s in sp]
    if not names or len(set(names)) != len(names):
        raise ValueError('expected one or more unique species')
    reactions = []
    for step in steps:
        rx = reaction(step, names, units)
        balance = {}
        for i, nu in rx['net'].items():
            for element, atoms in sp[i]['composition'].items():
                balance[element] = balance.get(element, 0.) + nu * atoms
        if any(abs(v) > 1.e-8 for v in balance.values()):
            raise ValueError(f"unbalanced reaction {step['equation']}")
        reactions.append(rx)
    y = inflow(sp, mixture, mass_basis)
    return header(name or path.stem, sp, reactions, y)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('-o', '--output', type=Path, required=True)
    cli.add_argument('--therm', type=Path, help='external CHEMKIN NASA7 database')
    cli.add_argument('--inflow', help='comma-separated species:amount pairs (moles by default)')
    cli.add_argument('--inflow-mass', action='store_true', help='use mass amounts')
    cli.add_argument('--name', help='mechanism name (defaults to input stem)')
    args = cli.parse_args()
    try:
        result = generate(args.input, args.therm, args.inflow, args.inflow_mass, args.name)
        args.output.write_text(result)
    except (ImportError, OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
