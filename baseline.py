"""Step 1: fix a model's decision threshold on LFW train pairs, then measure it clean on LFW test pairs."""
import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from common import at_calibration_split, load_model, load_pairs, similarity
from metrics import rates, threshold_at_far

FAR = 0.01  # 0.1 % would rest on ~1 impostor pair out of LFW train's 1100: too noisy to report
BOOTSTRAP = 1000

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="facenet-vggface2", help="facenet-vggface2 | facenet-casia | arcface-r50 | ... (see common.load_model)")
args = parser.parse_args()

model = load_model(args.model)
a, b, same = load_pairs("train")
if "-at" in args.model:  # an adversarially trained model has seen the other train pairs: calibrate on held-out ones only
    keep = at_calibration_split(len(a))
    a, b, same = a[keep], b[keep], same[keep]
cal_sim, cal_same = similarity(model, a, b), same
thr = threshold_at_far(cal_sim, cal_same, FAR)

a, b, same = load_pairs("test")
sim = similarity(model, a, b)
test = rates(sim, same, thr)

# How well is the operating point pinned down? Refit the threshold on bootstrap resamples of the calibration pairs
# (genuine and impostor resampled separately, so each resample keeps their counts) and apply each to the test pairs.
gen = torch.Generator().manual_seed(0)
groups = [cal_same.nonzero().flatten(), (~cal_same).nonzero().flatten()]
boot = []
for _ in range(BOOTSTRAP):
    idx = torch.cat([g[torch.randint(len(g), (len(g),), generator=gen)] for g in groups])
    boot.append(rates(sim, same, threshold_at_far(cal_sim[idx], cal_same[idx], FAR)))
q = lambda key: [round(torch.tensor([r[key] for r in boot]).quantile(p).item(), 4) for p in (0.025, 0.975)]

Path("results").mkdir(exist_ok=True)
out = {"model": args.model, "threshold": thr, "far_target": FAR, "test": test,
       "calibration_pairs": {"genuine": len(groups[0]), "impostor": len(groups[1])},
       "bootstrap_95": {"tar": q("tar"), "far": q("far")},
       "test_auc": round(roc_auc_score(same.numpy(), sim.numpy()), 4),
       # threshold fit on the test pairs themselves: compares models at one FAR, not a deployable calibration
       "tar_at_equal_test_far": rates(sim, same, threshold_at_far(sim, same, FAR))["tar"]}
Path(f"results/baseline_{args.model}.json").write_text(json.dumps(out, indent=2))
print(f"{args.model}: threshold {thr:.4f} (FAR {FAR:.0%} on {len(groups[1])} train impostor pairs)")
print(f"test: TAR {test['tar']:.3f} | FAR {test['far']:.3f} | accuracy {test['accuracy']:.3f} | AUC {out['test_auc']:.4f}")
print(f"calibration bootstrap 95 %: TAR {out['bootstrap_95']['tar']}, FAR {out['bootstrap_95']['far']}; "
      f"TAR at {FAR:.0%} test FAR: {out['tar_at_equal_test_far']:.3f}")
