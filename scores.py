"""Step 6: similarity of every LFW test pair before and after attack, so any threshold can be evaluated afterwards.

attack.py attacks only the pairs the target decides correctly at its calibrated threshold, so each success rate
belongs to one operating point, and two models with different thresholds are compared at different points.
Here every genuine pair is attacked by dodging and every impostor pair by impersonation. PGD moves the cosine
similarity, which does not depend on the threshold, so one run gives the attacked score of every pair and
operating_points.py can sweep the threshold afterwards (e.g. compare two models at the same clean TAR).

Writes results/scores_<surrogates>_to_<target>[_pgd<steps>][_n<n>].csv: pair (LFW test index), same, eps_255,
clean_sim, adv_sim.
"""
import argparse
import csv
from pathlib import Path

import torch

from common import DEVICE, embed, load_model, load_pairs
from pgd import ensemble, pgd

parser = argparse.ArgumentParser()
parser.add_argument("--surrogates", default="facenet-vggface2", help="comma-separated differentiable models (facenet-*)")
parser.add_argument("--target", default="facenet-vggface2")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--eps", default="0,2,4,8", help="comma-separated L-inf budgets, in 1/255 units")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--n", type=int, default=0, help="attack a seeded random n/2 genuine + n/2 impostor pairs (0 = all 1000)")
args = parser.parse_args()

surrogate_names = args.surrogates.split(",")
surrogates = [load_model(s) for s in surrogate_names]
if not all(isinstance(m, torch.nn.Module) for m in surrogates):  # ArcFace is ONNX: no gradients
    parser.error("surrogates must be differentiable models (facenet-*, optionally -jpeg<q>)")
surrogate, target = ensemble(surrogates), load_model(args.target)

a, b, same = load_pairs("test")  # the attacker perturbs a; b is the enrolled reference and stays clean
pair_ids = torch.arange(len(a))
if args.n:  # same seed -> same pairs for every model, so two scores files can be compared pair by pair
    gen = torch.Generator().manual_seed(0)
    pick = lambda ids: ids[torch.randperm(len(ids), generator=gen)[: args.n // 2]].sort().values
    pair_ids = torch.cat([pick(same.nonzero().flatten()), pick((~same).nonzero().flatten())])
    a, b, same = a[pair_ids], b[pair_ids], same[pair_ids]
ref_surrogate, ref_target = embed(surrogate, b), embed(target, b)
clean = (embed(target, a) * ref_target).sum(1)
sign = (1 - 2 * same.float()).view(-1, 1, 1, 1)  # genuine -> -1 (dodging), impostor -> +1 (impersonation)

torch.manual_seed(0)
rows = []
for eps in (float(e) for e in args.eps.split(",")):
    x_adv = torch.cat([
        pgd(surrogate, a[i:i + args.batch].to(DEVICE), ref_surrogate[i:i + args.batch].to(DEVICE), eps / 255, args.steps,
            sign[i:i + args.batch].to(DEVICE)).cpu()
        for i in range(0, len(a), args.batch)
    ])
    adv = (embed(target, x_adv) * ref_target).sum(1)
    rows += [{"pair": i, "same": int(s), "eps_255": eps, "clean_sim": round(c, 5), "adv_sim": round(d, 5)}
             for i, s, c, d in zip(pair_ids.tolist(), same.tolist(), clean.tolist(), adv.tolist())]
    print(f"eps {eps:g}/255: mean similarity genuine {clean[same].mean():.3f} -> {adv[same].mean():.3f}, "
          f"impostor {clean[~same].mean():.3f} -> {adv[~same].mean():.3f}", flush=True)

Path("results").mkdir(exist_ok=True)
suffix = ("" if args.steps == 20 else f"_pgd{args.steps}") + (f"_n{args.n}" if args.n else "")
out = Path(f"results/scores_{'+'.join(surrogate_names)}_to_{args.target}{suffix}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out}")
