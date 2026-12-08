"""Step 2-3: PGD crafted on surrogate model(s), success measured on a target model.

surrogate == target -> white-box attack. surrogate != target -> black-box transfer: the attacker never queries the target.
Defense: target facenet-vggface2-jpeg75 with surrogate facenet-vggface2 is the naive attack (attacker ignores the
defense); with surrogate facenet-vggface2-jpeg75 it is the adaptive attack (BPDA through the JPEG step).
--momentum / --di turn PGD into MI / DI / MI-DI transfer attacks (see pgd.py); everything else stays the same.

Writes results/attack_<surrogates>_to_<target><suffix>.csv (one row per mode and eps) and
results/pairs/<same name>.csv (one row per attacked pair: which pairs flipped, for paired tests with report.py).
"""
import argparse
import csv
from pathlib import Path

import torch

from common import DEVICE, embed, load_model, load_pairs, similarity, threshold_for
from pgd import ensemble, glasses_mask, pgd, square

parser = argparse.ArgumentParser()
parser.add_argument("--surrogates", default="facenet-vggface2", help="comma-separated differentiable models (facenet-*)")
parser.add_argument("--target", default="facenet-vggface2", help="facenet-vggface2 | facenet-casia | arcface-r50 | ... (see common.load_model)")
parser.add_argument("--n", type=int, default=200, help="pairs attacked per mode")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--eps", default="0,1,2,4,8,16", help="comma-separated L-inf budgets, in 1/255 units")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--momentum", type=float, default=0.0, help="MI-FGSM decay, e.g. 1.0 (0 = plain PGD)")
parser.add_argument("--di", type=float, default=0.0, help="input-diversity probability, e.g. 0.5 (0 = off)")
parser.add_argument("--sample", choices=["random", "first"], default="random",
                    help="attack a seeded random sample of the eligible pairs, or the first n in LFW file order (sorted by name)")
parser.add_argument("--seed", type=int, default=0, help="seed of the random pair sample")
parser.add_argument("--patch", choices=["glasses"], help="perturb only an eyeglass-frame mask (eps up to 255 = any colour)")
parser.add_argument("--square", type=int, default=0,
                    help="instead of PGD, the gradient-free Square attack with this many queries to the surrogate (masking check)")
parser.add_argument("--quantize", action="store_true",
                    help="round adversarial images to the 8-bit grid, as a saved PNG would (needs whole-number eps)")
parser.add_argument("--pgd-seed", type=int, default=0, help="seed of PGD's random start (and DI's draws); pairs unchanged")
args = parser.parse_args()
if args.quantize and any(float(e) != int(float(e)) for e in args.eps.split(",")):
    parser.error("--quantize needs whole-number eps: LFW pixels are on the 8-bit grid, so rounding then stays inside the eps ball")

patch_mask = glasses_mask().to(DEVICE) if args.patch else None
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

# pairsDevTest.txt is sorted by name, so the first n eligible pairs cover only a few identities. One fixed shuffle of
# all test pairs, filtered per target, keeps the same seed's samples as alike as possible across targets.
order = torch.randperm(len(a), generator=torch.Generator().manual_seed(args.seed)) if args.sample == "random" else torch.arange(len(a))

torch.manual_seed(args.pgd_seed)
noise_gen = torch.Generator().manual_seed(1)  # separate stream, so adding the control leaves the PGD random starts unchanged
rows, pair_rows = [], []
for mode, (mask, sign) in modes.items():
    idx = order[mask[order]][: args.n]
    ref_surrogate, ref_target = embed(surrogate, b[idx]), embed(target, b[idx])

    def flipped(x):
        s = (embed(target, x) * ref_target).sum(1)
        return s <= thr if sign < 0 else s > thr

    for eps in (float(e) for e in args.eps.split(",")):
        attack = (lambda x, r: square(surrogate, x, r, eps / 255, args.square, sign)) if args.square else (
            lambda x, r: pgd(surrogate, x, r, eps / 255, args.steps, sign, args.momentum, args.di, patch_mask))
        x_adv = torch.cat([attack(a[idx[i:i + args.batch]].to(DEVICE), ref_surrogate[i:i + args.batch].to(DEVICE)).cpu()
                           for i in range(0, len(idx), args.batch)])
        if args.quantize:
            x_adv = (x_adv * 255).round() / 255
            assert ((x_adv - a[idx]).abs() <= eps / 255 + 1e-6).all(), "rounding left the eps ball"
        # Control: random +-eps per pixel, the same L-inf size as a saturated PGD perturbation but with no gradient behind it.
        x_rand = (a[idx] + (1 if patch_mask is None else patch_mask.cpu()) * eps / 255 * (torch.randint(0, 2, a[idx].shape, generator=noise_gen) * 2 - 1)).clamp(0, 1)
        hit, noise_hit = flipped(x_adv), flipped(x_rand)
        rows.append({"surrogates": "+".join(surrogate_names), "target": args.target, "mode": mode, "eps_255": eps,
                     "success_rate": round(hit.float().mean().item(), 4),
                     "random_noise_rate": round(noise_hit.float().mean().item(), 4), "n": len(idx)})
        pair_rows += [{"mode": mode, "eps_255": eps, "pair": p, "success": int(h), "noise_success": int(nh)}
                      for p, h, nh in zip(idx.tolist(), hit.tolist(), noise_hit.tolist())]
        print(rows[-1])

Path("results/pairs").mkdir(parents=True, exist_ok=True)
suffix = (f"_square{args.square}" if args.square else "" if args.steps == 20 else f"_pgd{args.steps}") + (f"_mi{args.momentum:g}" if args.momentum else "") + (
    f"_di{args.di:g}" if args.di else "") + ("_first" if args.sample == "first" else f"_seed{args.seed}" if args.seed else "") + (
    f"_pgdseed{args.pgd_seed}" if args.pgd_seed else "") + ("_q8" if args.quantize else "") + (f"_{args.patch}" if args.patch else "")
name = f"attack_{'+'.join(surrogate_names)}_to_{args.target}{suffix}.csv"
for path, table in ((f"results/{name}", rows), (f"results/pairs/{name}", pair_rows)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)

print(f"\n{name} (python report.py adds 95 % intervals)\n| mode | eps (/255) | attack success | random-noise success | n |\n|---|---|---|---|---|")
for r in rows:
    print(f"| {r['mode']} | {r['eps_255']:g} | {r['success_rate']:.1%} | {r['random_noise_rate']:.1%} | {r['n']} |")
