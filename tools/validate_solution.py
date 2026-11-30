"""Stream a FILO2 instance and validate routes expressed in internal vertex IDs."""

import argparse
from array import array
import json
import math
from pathlib import Path
import tempfile


def parse_instance(path):
    """Use row order, as Parser.cpp does (the first row is internal depot 0).

    Printed node IDs and DEPOT_SECTION do not change the solver's indexing.
    Compact arrays keep memory linear and small even for a million vertices.
    """
    dimension = capacity = None
    xs, ys, demands = array('d'), array('d'), array('q')
    section = None
    with open(path, encoding='utf-8-sig') as source:
        for number, raw in enumerate(source, 1):
            line = raw.strip()
            if not line:
                continue
            if line in ('NODE_COORD_SECTION', 'DEMAND_SECTION', 'DEPOT_SECTION', 'EOF'):
                section = line
                if line in ('DEPOT_SECTION', 'EOF'):
                    break
                continue
            fields = line.split()
            if section == 'NODE_COORD_SECTION':
                if len(fields) != 3:
                    raise ValueError(f'bad coordinate row at line {number}')
                int(fields[0])
                x, y = float(fields[1]), float(fields[2])
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError('coordinates must be finite')
                xs.append(x)
                ys.append(y)
            elif section == 'DEMAND_SECTION':
                if len(fields) != 2:
                    raise ValueError(f'bad demand row at line {number}')
                int(fields[0])
                demand = int(fields[1])
                if demand < 0:
                    raise ValueError('demands must be nonnegative')
                demands.append(demand)
            else:
                header = line.replace(':', ' ').split()
                if header[0] == 'DIMENSION':
                    dimension = int(header[1])
                elif header[0] == 'CAPACITY':
                    capacity = int(header[1])
    if dimension is None or dimension < 1 or capacity is None or capacity < 0:
        raise ValueError('missing or invalid DIMENSION/CAPACITY')
    if len(xs) != dimension or len(demands) != dimension:
        raise ValueError('coordinate/demand counts do not match DIMENSION')
    return dimension, capacity, xs, ys, demands


def validate_solution(instance_path, solution_path):
    """Return a JSON-compatible result, including errors for missing/bad files."""
    result = dict(valid=False, routes=0, recomputed_cost=0,
                  reported_cost=None, max_load=0, errors=[])

    def error(message):
        # Do not accumulate millions of diagnostics for a badly formed solution.
        if len(result['errors']) < 20:
            result['errors'].append(message)

    try:
        dimension, capacity, xs, ys, demands = parse_instance(instance_path)
        seen = bytearray(dimension)
        unique = 0

        def distance(a, b):
            dx, dy = xs[a] - xs[b], ys[a] - ys[b]
            return int(math.sqrt(dx * dx + dy * dy) + 0.5)

        with open(solution_path, encoding='utf-8-sig') as source:
            for number, raw in enumerate(source, 1):
                line = raw.strip()
                if not line:
                    continue
                if result['reported_cost'] is not None:
                    error(f'content after final Cost line at line {number}')
                    continue
                if line.startswith('Route #'):
                    prefix, separator, body = line.partition(':')
                    if not separator or not prefix[7:].isdigit():
                        raise ValueError(f'bad route header at line {number}')
                    result['routes'] += 1
                    previous = load = 0
                    for token in body.split():
                        vertex = int(token)
                        if not 1 <= vertex < dimension:
                            error(f'depot or out-of-range vertex {vertex} at line {number}')
                            continue
                        if seen[vertex]:
                            error(f'duplicate customer {vertex}')
                        else:
                            seen[vertex] = 1
                            unique += 1
                        load += demands[vertex]
                        result['recomputed_cost'] += distance(previous, vertex)
                        previous = vertex
                    result['recomputed_cost'] += distance(previous, 0)
                    result['max_load'] = max(result['max_load'], load)
                    if load > capacity:
                        error(f'route at line {number} has load {load} > {capacity}')
                else:
                    fields = line.split()
                    if len(fields) != 2 or fields[0] != 'Cost':
                        raise ValueError(f'unrecognized solution line {number}')
                    reported = float(fields[1])
                    if not math.isfinite(reported):
                        raise ValueError('reported cost must be finite')
                    result['reported_cost'] = reported
        if unique != dimension - 1:
            error(f'missing {dimension - 1 - unique} customers')
        if result['reported_cost'] is None:
            error('missing final Cost line')
        elif abs(result['recomputed_cost'] - result['reported_cost']) >= 0.5:
            error('recomputed and reported costs differ by at least 0.5')
        result['valid'] = not result['errors']
    except (OSError, ValueError, OverflowError, IndexError) as exc:
        error(str(exc))
    return result


def selftest():
    with tempfile.TemporaryDirectory() as directory:
        instance = Path(directory) / 'tiny.vrp'
        solution = Path(directory) / 'tiny.sol'
        # Nonconsecutive printed IDs exercise the solver's row-order mapping.
        instance.write_text('NAME: tiny\nDIMENSION:\t3\nCAPACITY : 5\n'
                            'NODE_COORD_SECTION\n42 0 0\n7 3 0\n99 3 4\n'
                            'DEMAND_SECTION\n42 0\n7 2\n99 3\n'
                            'DEPOT_SECTION\n42\n-1\nEOF\n', encoding='utf-8')
        cases = [
            ('valid', 'Route #1: 1 2\nCost 12\n', True),
            ('separate routes', 'Route #1: 1\nRoute #2: 2\nCost 16\n', True),
            ('duplicate', 'Route #1: 1 1 2\nCost 12\n', False),
            ('missing', 'Route #1: 1\nCost 6\n', False),
            ('depot', 'Route #1: 0 1 2\nCost 12\n', False),
            ('out of range', 'Route #1: 1 3\nCost 6\n', False),
            ('wrong cost', 'Route #1: 1 2\nCost 12.5\n', False),
            ('missing cost', 'Route #1: 1 2\n', False),
            ('nonfinite cost', 'Route #1: 1 2\nCost nan\n', False),
            ('trailing content', 'Route #1: 1 2\nCost 12\nCost 12\n', False),
        ]
        for name, text, expected in cases:
            solution.write_text(text, encoding='utf-8')
            actual = validate_solution(instance, solution)
            if actual['valid'] != expected:
                raise AssertionError(f'{name}: {actual}')
        instance.write_text(instance.read_text(encoding='utf-8').replace('CAPACITY : 5', 'CAPACITY : 4'), encoding='utf-8')
        solution.write_text('Route #1: 1 2\nCost 12\n', encoding='utf-8')
        if validate_solution(instance, solution)['valid']:
            raise AssertionError('overloaded route accepted')
    print(f'Self-test passed ({len(cases) + 1} cases).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance', nargs='?')
    parser.add_argument('solution', nargs='?')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not args.instance or not args.solution:
        parser.error('INSTANCE and SOLUTION are required')
    result = validate_solution(args.instance, args.solution)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(f"{'valid' if result['valid'] else 'invalid'}: routes={result['routes']}, "
              f"recomputed cost={result['recomputed_cost']}, "
              f"reported cost={result['reported_cost']}, max load={result['max_load']}"
              + (f"; {'; '.join(result['errors'])}" if result['errors'] else ''))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
