"""Uncertainty for the attack results: 95 % Wilson intervals, and exact paired tests between two attacks.

python report.py              # every results/attack_*.csv as a table with intervals
python report.py A.csv B.csv  # two results/pairs/ files: McNemar exact test per mode and eps on the pairs both attacked

Two attacks on the same target attack the same pairs (attack.py picks them from the target's clean decisions), so
the paired test is the right one: it uses only the pairs where the two attacks disagree, and is much more sensitive
than comparing two intervals.
"""
import csv
import sys
from pathlib import Path

from metrics import mcnemar_p, wilson


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def tables():
    for path in sorted(Path("results").glob("attack_*.csv")):
        print(f"\n{path.name}\n| mode | eps (/255) | attack success [95 % CI] | random noise [95 % CI] | n |\n|---|---|---|---|---|")
        for r in csv.DictReader(open(path)):
            n = int(r["n"])
            k, k_noise = (round(float(r[c]) * n) for c in ("success_rate", "random_noise_rate"))
            print(f"| {r['mode']} | {float(r['eps_255']):g} | {ci(k, n)} | {ci(k_noise, n)} | {n} |")


def compare(path_a, path_b):
    a, b = ({(r["mode"], float(r["eps_255"]), r["pair"]): r["success"] == "1" for r in csv.DictReader(open(p))}
            for p in (path_a, path_b))
    shared = a.keys() & b.keys()
    if not shared:
        sys.exit("the two files have no attacked pair in common: were they run against the same target?")
    print(f"A = {Path(path_a).name}\nB = {Path(path_b).name}")
    print("| mode | eps (/255) | A [95 % CI] | B [95 % CI] | flipped by A only / B only | McNemar p | n |\n|---|---|---|---|---|---|---|")
    for mode, eps in sorted({k[:2] for k in shared}):
        keys = [k for k in shared if k[:2] == (mode, eps)]
        only_a, only_b = sum(a[k] and not b[k] for k in keys), sum(b[k] and not a[k] for k in keys)
        print(f"| {mode} | {eps:g} | {ci(sum(a[k] for k in keys), len(keys))} | {ci(sum(b[k] for k in keys), len(keys))} "
              f"| {only_a} / {only_b} | {mcnemar_p(only_a, only_b):.2g} | {len(keys)} |")


if __name__ == "__main__":
    compare(*sys.argv[1:3]) if len(sys.argv) == 3 else tables()
