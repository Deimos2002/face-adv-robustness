"""The tests fixed in docs/plan-unseen-targets.md: do the transfer findings repeat on models they were not chosen on?
python unseen.py -> results/unseen_targets.csv

Needs results/baseline_<target>.json and the results/pairs/ files of attacks A1-A5 (attack.py --n 500 --eps 0,8,16).
"""
import csv
import json
from pathlib import Path

import numpy as np

from metrics import holm, mcnemar_p
from report import ci

TARGETS = ["arcface-mbf", "arcface-r100", "adaface-vit"]
BAR = 0.95  # clean TAR at an equal 1 % test FAR; below it a target is reported but not part of the hypotheses
V, D, C, BOOST = "facenet-vggface2", "facenet-vggface2-at50", "facenet-casia", "_mi1_di0.5"
ATTACKS = {"A1": (V, ""), "A2": (D, ""), "A3": (f"{V}+{C}", ""), "A4": (f"{V}+{C}", BOOST), "A5": (f"{D}+{C}", BOOST)}
HYPOTHESES = {"H1": ("A3", "A4", "impersonation"), "H2": ("A1", "A2", "dodging"), "H3": ("A4", "A5", "impersonation")}


def flips(attack, target, mode, eps=16, suffix=""):
    """{pair: 0 or 1} for one attack, goal and budget."""
    surrogates, boost = ATTACKS[attack]
    with open(f"results/pairs/attack_{surrogates}_to_{target}{boost}{suffix}.csv") as f:
        return {int(r["pair"]): int(r["success"]) for r in csv.DictReader(f) if r["mode"] == mode and float(r["eps_255"]) == eps}


def paired(old, new):
    """Compare two attacks on the same pairs: counts, gain with a 95 % bootstrap interval over pairs, McNemar p."""
    assert old.keys() == new.keys(), "the two attacks must cover the same pairs"
    diff = np.array([new[k] - old[k] for k in sorted(old)])
    boot = np.random.default_rng(0).choice(diff, (10_000, len(diff))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    lost, won = int((diff < 0).sum()), int((diff > 0).sum())
    return {"n": len(diff), "old": round(sum(old.values()) / len(diff), 4), "new": round(sum(new.values()) / len(diff), 4),
            "gain": round(diff.mean(), 4), "gain_lo": round(lo, 4), "gain_hi": round(hi, 4),
            "old_only": lost, "new_only": won, "p": mcnemar_p(lost, won)}


def main():
    clean = {t: json.loads(Path(f"results/baseline_{t}.json").read_text())["tar_at_equal_test_far"] for t in TARGETS}
    rows = []
    for suffix in ("", "_pgdseed1"):  # the second random start has A4 and A5 only, and is reported without a verdict
        for t in TARGETS:
            for h, (old, new, mode) in HYPOTHESES.items():
                if not suffix or h == "H3":
                    rows.append({"hypothesis": h, "target": t, "pgd_seed": int(bool(suffix)), "clean_tar": round(clean[t], 4),
                                 "in_test": clean[t] >= BAR and not suffix,
                                 **paired(flips(old, t, mode, suffix=suffix), flips(new, t, mode, suffix=suffix))})
    tested = [r for r in rows if r["in_test"]]
    for r, p in zip(tested, holm([r["p"] for r in tested])):
        r["p_holm"], r["repeats"] = p, r["gain"] > 0 and p < 0.05
    with open("results/unseen_targets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tested[0].keys(), restval="")
        w.writeheader()
        w.writerows(rows)
    print("| | Target | PGD seed | old -> new | gain [95 % CI] | old only / new only | p | Holm p | repeats |\n|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        verdict = f"{r['p_holm']:.2g} | {'yes' if r['repeats'] else 'not shown'}" if r["in_test"] else "- | not tested"
        print(f"| {r['hypothesis']} | {r['target']} | {r['pgd_seed']} | {r['old']:.1%} -> {r['new']:.1%} | {100 * r['gain']:+.1f} "
              f"[{100 * r['gain_lo']:+.1f}, {100 * r['gain_hi']:+.1f}] | {r['old_only']} / {r['new_only']} | {r['p']:.2g} | {verdict} |")
    for label, group in (("all three targets", TARGETS), ("targets past the bar", [t for t in TARGETS if clean[t] >= BAR])):
        hit = [flips("A5", t, "impersonation") for t in group]
        shared = set.intersection(*(set(h) for h in hit))
        print(f"A5 impersonation at 16/255 on {label} at once: {ci(sum(all(h[p] for h in hit) for p in shared), len(shared))}, n = {len(shared)}")


if __name__ == "__main__":
    main()
