"""Summarize benchmark CSV results as Markdown and optionally LaTeX."""

import argparse
import csv
import math
from pathlib import Path
import statistics


def number(value):
    """Missing/nonfinite measurements remain absent rather than becoming zero."""
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def mean(values):
    return statistics.fmean(values) if values else None


def bks_cost(path):
    last = ''
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                last = line.strip()
    fields = last.split()
    if len(fields) != 2 or fields[0] != 'Cost' or number(fields[1]) is None:
        raise ValueError(f'{path}: missing final Cost value')
    return float(fields[1])


def latex_escape(value):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                    '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{',
                    '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(char, char) for char in value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--bks-dir', type=Path)
    parser.add_argument('--ref', type=Path)
    parser.add_argument('--latex', type=Path)
    args = parser.parse_args()
    groups = {}
    with args.results.open(newline='', encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            groups.setdefault((row['label'], row['instance']), []).append(row)
    references = {}
    if args.ref:
        with args.ref.open(newline='', encoding='utf-8-sig') as source:
            for row in csv.DictReader(source):
                costs, times = [], []
                for key, value in row.items():
                    if key and key[0] in 'zt' and key[1:].isdigit():
                        parsed = number(value)
                        if parsed is not None:
                            (costs if key[0] == 'z' else times).append(parsed)
                references[row['ID']] = (mean(costs), mean(times))
    headers = ['Label', 'Instance', 'Seeds', 'Mean cost', 'Min cost',
               'Mean wall (s)', 'All valid']
    if args.bks_dir:
        headers += ['BKS', 'Mean gap (%)', 'Min gap (%)']
    if args.ref:
        headers += ['Ref mean cost', 'Ref mean time (s)']
    table = []
    for (label, instance), rows in sorted(groups.items()):
        costs = [v for row in rows if (v := number(row['cost'])) is not None]
        walls = [v for row in rows if (v := number(row['wall_seconds'])) is not None]
        average, best = mean(costs), min(costs) if costs else None
        all_valid = all(row['valid'].strip().lower() in ('true', '1', 'yes') for row in rows)
        values = [label, instance, len({row['seed'] for row in rows}), average,
                  best, mean(walls), 'yes' if all_valid else 'no']
        if args.bks_dir:
            path = args.bks_dir / (Path(instance).stem + '.sol')
            bks = bks_cost(path) if path.exists() else None
            def gap(cost):
                return 100 * (cost - bks) / bks if cost is not None and bks else None
            values += [bks, gap(average), gap(best)]
        if args.ref:
            values += list(references.get(instance, (None, None)))
        table.append(['-' if v is None else f'{v:.3f}' if isinstance(v, float)
                      else str(v) for v in values])
    def markdown_row(row):
        return '| ' + ' | '.join(v.replace('|', r'\|').replace('\n', ' ') for v in row) + ' |'
    print(markdown_row(headers))
    print(markdown_row(['---'] * len(headers)))
    for row in table:
        print(markdown_row(row))
    if args.latex:
        with args.latex.open('w', encoding='utf-8') as target:
            target.write('\\begin{tabular}{' + 'll' + 'r' * (len(headers) - 2) + '}\n\\hline\n')
            for row in [headers, *table]:
                target.write(' & '.join(latex_escape(v) for v in row) + r' \\' + '\n')
                if row is headers:
                    target.write('\\hline\n')
            target.write('\\hline\n\\end{tabular}\n')


if __name__ == '__main__':
    main()
