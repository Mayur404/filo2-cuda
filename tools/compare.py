"""Compare benchmark results with FILO2's published results.

Usage:
  python tools/compare.py RESULTS.csv --short results/csvs/filo2-i.csv [--long results/csvs/filo2-i-long.csv]
                          [--bks-dir results/i-bks] [--label LABEL] [--markdown]

For every instance in RESULTS.csv (written by tools/run_bench.py) it prints our mean cost and time, FILO2's published
mean cost and time over its seeds (short and, if given, long runs), the relative difference (negative = we are better)
and the gap to the best known solution. A final line counts on how many instances we are better than each reference.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def load_reference(path):
    ref = {}
    if not path:
        return ref
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            costs = [float(row[k]) for k in row if k.startswith("z") and row[k]]
            times = [float(row[k]) for k in row if k.startswith("t") and row[k]]
            ref[row["ID"]] = (statistics.mean(costs), min(costs), statistics.mean(times))
    return ref


def load_bks(directory, instance):
    if not directory:
        return None
    stem = Path(instance).stem
    path = Path(directory) / f"{stem}.sol"
    if not path.exists():
        return None
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("Cost"):
            return float(line.split()[1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--short", required=True)
    ap.add_argument("--long")
    ap.add_argument("--bks-dir")
    ap.add_argument("--label")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    short = load_reference(args.short)
    long_ = load_reference(args.long)

    ours = defaultdict(list)
    with open(args.results, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if args.label and row["label"] != args.label:
                continue
            if row["valid"] != "True" or not row["cost"]:
                continue
            ours[row["instance"]].append((float(row["cost"]), float(row["wall_seconds"])))

    header = ["Instance", "Ours", "Time(s)", "FILO2 short", "t(s)", "vs short %", "FILO2 long", "t(s)", "vs long %", "BKS gap %"]
    rows = []
    wins_short = wins_long = n_short = n_long = 0
    for inst in sorted(ours, key=lambda s: (len(s), s)):
        cost = statistics.mean(c for c, _ in ours[inst])
        time = statistics.mean(t for _, t in ours[inst])
        s = short.get(inst)
        l = long_.get(inst)
        bks = load_bks(args.bks_dir, inst)
        vs_s = 100.0 * (cost - s[0]) / s[0] if s else None
        vs_l = 100.0 * (cost - l[0]) / l[0] if l else None
        if s:
            n_short += 1
            wins_short += cost < s[0]
        if l:
            n_long += 1
            wins_long += cost < l[0]
        rows.append([
            inst, f"{cost:,.0f}", f"{time:.1f}",
            f"{s[0]:,.0f}" if s else "-", f"{s[2]:.0f}" if s else "-", f"{vs_s:+.3f}" if s else "-",
            f"{l[0]:,.0f}" if l else "-", f"{l[2]:.0f}" if l else "-", f"{vs_l:+.3f}" if l else "-",
            f"{100.0 * (cost - bks) / bks:.3f}" if bks else "-",
        ])

    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))] if rows else [len(h) for h in header]
        print("  ".join(h.rjust(w) for h, w in zip(header, widths)))
        for r in rows:
            print("  ".join(c.rjust(w) for c, w in zip(r, widths)))
    print(f"\nBetter than FILO2 short mean on {wins_short}/{n_short} instances"
          + (f"; better than FILO2 long mean on {wins_long}/{n_long}" if n_long else ""))


if __name__ == "__main__":
    main()
