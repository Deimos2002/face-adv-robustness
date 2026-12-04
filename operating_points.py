"""Robustness at matched operating points, from the per-pair scores of scores.py (CPU only, seconds).

For every scores file and eps, the threshold is set four ways: so that the clean test pairs reach a TAR of 99 / 95 /
90 / 80 % ("tar0.99" ...), and the model's calibrated threshold from results/baseline_<target>.json ("calibrated").
The tarX thresholds are set on the test scores themselves: they compare score distributions at equal clean TAR
and are not a deployable calibration. At each threshold, over every test pair (not only correctly decided ones):
clean TAR / FAR, and adversarial TAR (genuine pairs still accepted after dodging) and FAR (impostor pairs accepted
after impersonation). Writes results/operating_points.csv and prints it with 95 % Wilson intervals.

python operating_points.py results/scores_facenet-vggface2_to_facenet-vggface2.csv results/scores_...csv
"""
import argparse
import csv
import json
from pathlib import Path

import torch

from metrics import rates, threshold_at_tar, wilson

parser = argparse.ArgumentParser()
parser.add_argument("scores", nargs="+", help="results/scores_*.csv files written by scores.py")
parser.add_argument("--tar", default="0.99,0.95,0.9,0.8", help="clean TAR levels to set thresholds at")
args = parser.parse_args()

rows = []
for path in map(Path, args.scores):
    target = path.stem.split("_to_")[1].split("_")[0]  # scores_<surrogates>_to_<target>[_pgd<k>][_n<n>]
    table = list(csv.DictReader(open(path)))
    for eps in sorted({float(r["eps_255"]) for r in table}):
        part = [r for r in table if float(r["eps_255"]) == eps]
        same = torch.tensor([r["same"] == "1" for r in part])
        clean, adv = (torch.tensor([float(r[k]) for r in part]) for k in ("clean_sim", "adv_sim"))
        thresholds = {f"tar{t:g}": threshold_at_tar(clean, same, t) for t in map(float, args.tar.split(","))}
        thresholds["calibrated"] = json.loads(Path(f"results/baseline_{target}.json").read_text())["threshold"]
        for op, thr in thresholds.items():
            c, d = rates(clean, same, thr), rates(adv, same, thr)
            rows.append({"scores": path.stem, "eps_255": eps, "operating_point": op, "threshold": round(thr, 4),
                         "clean_tar": round(c["tar"], 4), "clean_far": round(c["far"], 4),
                         "adv_tar": round(d["tar"], 4), "adv_far": round(d["far"], 4),
                         "n_genuine": int(same.sum()), "n_impostor": int((~same).sum())})

with open("results/operating_points.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)


def ci(rate, n):
    lo, hi = wilson(round(rate * n), n)
    return f"{rate:.1%} [{lo:.1%}, {hi:.1%}]"


print("| scores | eps | operating point | threshold | clean TAR | clean FAR | adv. TAR [95 % CI] | adv. FAR [95 % CI] |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['scores']} | {r['eps_255']:g} | {r['operating_point']} | {r['threshold']:.3f} | {r['clean_tar']:.1%} | "
          f"{r['clean_far']:.1%} | {ci(r['adv_tar'], r['n_genuine'])} | {ci(r['adv_far'], r['n_impostor'])} |")
