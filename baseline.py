"""Step 1: fix a model's decision threshold on LFW train pairs, then measure it clean on LFW test pairs."""
import argparse
import json
from pathlib import Path

from common import at_calibration_split, load_model, load_pairs, similarity
from metrics import rates, threshold_at_far

FAR = 0.01  # 0.1 % would rest on ~1 impostor pair out of LFW train's 1100: too noisy to report

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="facenet-vggface2", help="facenet-vggface2 | facenet-casia | arcface-r50")
args = parser.parse_args()

model = load_model(args.model)
a, b, same = load_pairs("train")
if "-at" in args.model:  # an adversarially trained model has seen the other train pairs: calibrate on held-out ones only
    keep = at_calibration_split(len(a))
    a, b, same = a[keep], b[keep], same[keep]
thr = threshold_at_far(similarity(model, a, b), same, FAR)

a, b, same = load_pairs("test")
test = rates(similarity(model, a, b), same, thr)

Path("results").mkdir(exist_ok=True)
out = {"model": args.model, "threshold": thr, "far_target": FAR, "test": test}
Path(f"results/baseline_{args.model}.json").write_text(json.dumps(out, indent=2))
print(f"{args.model}: threshold {thr:.4f} (FAR {FAR:.0%} on train)")
print(f"test: TAR {test['tar']:.3f} | FAR {test['far']:.3f} | accuracy {test['accuracy']:.3f}")
