"""Hybrid (CPU + GPU SISR) vs CPU-only, and both vs FILO2's published results, over several seeds.

Usage:
  python tools/ablation.py [--root bench/proper] [--markdown]

Reads <root>/{hybrid,cpu}/{I,B,X}/results.csv (tools/run_bench.py). For every instance with results for both
configurations: mean cost over the common seeds, relative difference hybrid vs CPU-only, hybrid vs FILO2's short- and
long-run means (published, 10 seeds, their machine) and the gap of the hybrid's best run to the best known solution
(I set). A paired sign test over instances tells whether the hybrid is better than CPU-only more often than by chance.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

REFS = {
    "I": ("results/csvs/filo2-i.csv", "results/csvs/filo2-i-long.csv", "results/i-bks"),
    "B": ("results/csvs/filo2-b.csv", "results/csvs/filo2-b-long.csv", None),
    "X": ("results/csvs/filo2-x.csv", "results/csvs/filo2-x-long.csv", None),
}


def load_runs(path):
    runs = defaultdict(dict)  # instance -> seed -> cost
    if not path.exists():
        return runs
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("valid", "True") != "True":
                continue
            runs[row["instance"]][int(row["seed"])] = float(row["cost"])
    return runs


def load_reference(path):
    ref = {}
    if not Path(path).exists():
        return ref
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            costs = [float(row[k]) for k in row if k.startswith("z") and row[k]]
            ref[row["ID"]] = statistics.mean(costs)
    return ref


def load_bks(directory, instance):
    if not directory:
        return None
    path = Path(directory) / f"{Path(instance).stem}.sol"
    if not path.exists():
        return None
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("Cost"):
            return float(line.split()[1])
    return None


def sign_test(wins, losses):
    """Two-sided exact binomial p-value for `wins` vs `losses` (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pct(a, b):
    return 100.0 * (a - b) / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="bench/proper")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)

    sep = " | " if args.markdown else "  "
    totals = {"wins": 0, "losses": 0, "short": 0, "long": 0, "n": 0}
    for s in ("I", "B", "X"):
        hyb = load_runs(root / "hybrid" / s / "results.csv")
        cpu = load_runs(root / "cpu" / s / "results.csv")
        short, long_, bks_dir = (load_reference(REFS[s][0]), load_reference(REFS[s][1]), REFS[s][2])
        rows = []
        for inst in sorted(hyb):
            seeds = sorted(set(hyb[inst]) & set(cpu.get(inst, {})))
            if not seeds:
                continue
            h = statistics.mean(hyb[inst][k] for k in seeds)
            c = statistics.mean(cpu[inst][k] for k in seeds)
            hb = min(hyb[inst][k] for k in seeds)
            bks = load_bks(bks_dir, inst)
            rows.append((inst, len(seeds), h, c, hb, short.get(inst), long_.get(inst), bks))
        if not rows:
            continue
        print(f"\n=== {s} ===")
        head = ["instance", "seeds", "hybrid mean", "CPU-only mean", "hyb vs CPU %", "hyb vs FILO2 short %",
                "hyb vs FILO2 long %", "best gap to BKS %"]
        if args.markdown:
            print("| " + " | ".join(head) + " |")
            print("|" + "---|" * len(head))
        else:
            print(sep.join(head))
        wins = losses = n_short = n_long = 0
        for inst, k, h, c, hb, sh, lo, bks in rows:
            d = pct(h, c)
            wins += h < c
            losses += h > c
            n_short += sh is not None and h < sh
            n_long += lo is not None and h < lo
            cells = [inst, str(k), f"{h:.0f}", f"{c:.0f}", f"{d:+.3f}",
                     f"{pct(h, sh):+.3f}" if sh else "-", f"{pct(h, lo):+.3f}" if lo else "-",
                     f"{pct(hb, bks):.3f}" if bks else "-"]
            print(("| " + " | ".join(cells) + " |") if args.markdown else sep.join(cells))
        n = len(rows)
        print(f"hybrid better than CPU-only on {wins}/{n} (worse on {losses}; sign test p = {sign_test(wins, losses):.3g}); "
              f"better than FILO2 short mean on {n_short}/{n}, long mean on {n_long}/{n}")
        for key, val in (("wins", wins), ("losses", losses), ("short", n_short), ("long", n_long), ("n", n)):
            totals[key] += val
    if totals["n"]:
        print(f"\nALL: hybrid better than CPU-only on {totals['wins']}/{totals['n']} (worse on {totals['losses']}; "
              f"sign test p = {sign_test(totals['wins'], totals['losses']):.3g}); better than FILO2 short mean on "
              f"{totals['short']}/{totals['n']}, long mean on {totals['long']}/{totals['n']}")


if __name__ == "__main__":
    main()
