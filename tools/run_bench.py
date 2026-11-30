"""Run solver instance/seed combinations and append validated results to CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from validate_solution import validate_solution


COLUMNS = ['label', 'instance', 'seed', 'cost', 'solver_seconds',
           'wall_seconds', 'routes', 'valid', 'extra_args']


def main():
    # Split explicitly so all tokens after -- retain their original order/value.
    tokens = sys.argv[1:]
    split = tokens.index('--') if '--' in tokens else len(tokens)
    extras = tokens[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--instances', nargs='+', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args(tokens[:split])
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / 'results.csv'
    existing = set()
    if results_path.exists() and results_path.stat().st_size:
        with results_path.open(newline='', encoding='utf-8') as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != COLUMNS:
                parser.error(f'{results_path} has an incompatible header')
            existing = {(r['label'], r['instance'], r['seed']) for r in reader}
    failed = False
    with results_path.open('a', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=COLUMNS)
        if target.tell() == 0:
            writer.writeheader()
            target.flush()
        for instance in args.instances:
            filename = Path(instance).name
            directory = args.out / args.label / Path(instance).stem
            directory.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds:
                key = (args.label, filename, str(seed))
                if args.skip_existing and key in existing:
                    print(f'skip {args.label} {filename} seed={seed}', flush=True)
                    continue
                output = directory / f'{filename}_seed-{seed}.out'
                solution = directory / f'{filename}_seed-{seed}.vrp.sol'
                # Remove stale solver artifacts so a failed rerun cannot use them.
                output.unlink(missing_ok=True)
                solution.unlink(missing_ok=True)
                command = [str(Path(args.exe).resolve()), instance, '--seed', str(seed), '--outpath',
                           str(directory.resolve()) + '/', *extras]
                start = time.perf_counter()
                with (directory / f'seed-{seed}.log').open('w', encoding='utf-8') as log:
                    try:
                        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                                   check=False)
                        returncode = completed.returncode
                    except OSError as exc:
                        log.write(f'Could not start solver: {exc}\n')
                        returncode = -1
                wall = time.perf_counter() - start
                validation = validate_solution(instance, solution)
                cost = seconds = ''
                output_ok = False
                try:
                    fields = output.read_text(encoding='utf-8').split()
                    if len(fields) != 2:
                        raise ValueError('expected cost and seconds')
                    cost, seconds = map(float, fields)
                    output_ok = (math.isfinite(cost) and math.isfinite(seconds)
                                 and seconds >= 0
                                 and abs(cost - validation['recomputed_cost']) < 0.5)
                except (OSError, ValueError):
                    pass
                valid = returncode == 0 and validation['valid'] and output_ok
                failed |= not valid
                writer.writerow(dict(label=args.label, instance=filename, seed=seed,
                                     cost=cost, solver_seconds=seconds, wall_seconds=wall,
                                     routes=validation['routes'], valid=valid,
                                     extra_args=json.dumps(extras)))
                target.flush()
                existing.add(key)
                print(f"{args.label} {filename} seed={seed}: cost={cost}, "
                      f"wall={wall:.3f}s, routes={validation['routes']}, "
                      f"valid={valid}, exit={returncode}", flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
