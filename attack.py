"""Step 2-3: PGD crafted on surrogate model(s), success measured on a target model.

surrogate == target -> white-box attack. surrogate != target -> black-box transfer: the attacker never queries the target.
Defense: target facenet-vggface2-jpeg75 with surrogate facenet-vggface2 is the naive attack (attacker ignores the
defense); with surrogate facenet-vggface2-jpeg75 it is the adaptive attack (BPDA through the JPEG step).
"""
import argparse
import csv
from pathlib import Path

import torch

from common import DEVICE, embed, load_model, load_pairs, similarity, threshold_for
from pgd import ensemble, pgd

parser = argparse.ArgumentParser()
parser.add_argument("--surrogates", default="facenet-vggface2", help="comma-separated differentiable models (facenet-*)")
parser.add_argument("--target", default="facenet-vggface2", help="facenet-vggface2 | facenet-casia | arcface-r50")
parser.add_argument("--n", type=int, default=200, help="pairs attacked per mode")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--eps", default="0,1,2,4,8,16", help="comma-separated L-inf budgets, in 1/255 units")
parser.add_argument("--batch", type=int, default=32)
args = parser.parse_args()

surrogate_names = args.surrogates.split(",")
surrogates = [load_model(s) for s in surrogate_names]
if not all(isinstance(m, torch.nn.Module) for m in surrogates):  # ArcFace is ONNX: no gradients
    parser.error("surrogates must be differentiable models (facenet-*, optionally -jpeg<q>)")
surrogate = ensemble(surrogates)
target, thr = load_model(args.target), threshold_for(args.target)

a, b, same = load_pairs("test")
sim = similarity(target, a, b)

# Attack only pairs the target decides correctly, so a success means the attack flipped the target's decision.
# The attacker perturbs image a; image b is the enrolled reference and stays clean.
modes = {
    "dodging": (same & (sim > thr), -1),  # genuine pair, accepted -> make it rejected
    "impersonation": (~same & (sim <= thr), +1),  # impostor pair, rejected -> make it accepted
}

torch.manual_seed(0)
noise_gen = torch.Generator().manual_seed(1)  # separate stream, so adding the control leaves the PGD random starts unchanged
rows = []
for mode, (mask, sign) in modes.items():
    idx = mask.nonzero().squeeze(1)[: args.n]
    ref_surrogate, ref_target = embed(surrogate, b[idx]), embed(target, b[idx])

    def success_rate(x):
        s = (embed(target, x) * ref_target).sum(1)
        return round((s <= thr if sign < 0 else s > thr).float().mean().item(), 4)

    for eps in (float(e) for e in args.eps.split(",")):
        x_adv = torch.cat([
            pgd(surrogate, a[idx[i:i + args.batch]].to(DEVICE), ref_surrogate[i:i + args.batch].to(DEVICE), eps / 255, args.steps, sign).cpu()
            for i in range(0, len(idx), args.batch)
        ])
        # Control: random +-eps per pixel, the same L-inf size as a saturated PGD perturbation but with no gradient behind it.
        x_rand = (a[idx] + eps / 255 * (torch.randint(0, 2, a[idx].shape, generator=noise_gen) * 2 - 1)).clamp(0, 1)
        rows.append({"surrogates": "+".join(surrogate_names), "target": args.target, "mode": mode, "eps_255": eps,
                     "success_rate": success_rate(x_adv), "random_noise_rate": success_rate(x_rand), "n": len(idx)})
        print(rows[-1])

Path("results").mkdir(exist_ok=True)
steps_suffix = "" if args.steps == 20 else f"_pgd{args.steps}"
with open(f"results/attack_{'+'.join(surrogate_names)}_to_{args.target}{steps_suffix}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\n{'+'.join(surrogate_names)} -> {args.target}\n| mode | eps (/255) | PGD success | random-noise success | n |\n|---|---|---|---|---|")
for r in rows:
    print(f"| {r['mode']} | {r['eps_255']:g} | {r['success_rate']:.1%} | {r['random_noise_rate']:.1%} | {r['n']} |")
