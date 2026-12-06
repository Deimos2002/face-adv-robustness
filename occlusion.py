"""Plain (non-adversarial) eyeglass frames: do they change a model's decisions? python occlusion.py -> results/occlusion.csv

The probe of every LFW test pair gets the glasses_mask() frame filled with one colour (black, grey, white) or random
colours, or dark sunglass lenses (the rims' interior: a shape no model was trained on); the reference stays clean. Reports the genuine acceptance (TAR) and impostor acceptance (FAR) at each model's
own threshold, against the clean pairs. A drop in TAR means people wearing such glasses get rejected.
"""
import csv
from pathlib import Path

import torch

from common import load_model, load_pairs, similarity, threshold_for
from metrics import wilson
from pgd import glasses_mask

MODELS = ["facenet-vggface2", "facenet-vggface2-at50", "facenet-vggface2-at75", "facenet-vggface2-at", "facenet-casia", "arcface-r50",
          *sorted(f.stem for f in Path("models").glob("facenet-vggface2-at?*.pt"))]  # variants from train_at.py --tag
a, b, same = load_pairs("test")
mask = glasses_mask()
gen = torch.Generator().manual_seed(0)
yy, xx = torch.meshgrid(torch.arange(128.0), torch.arange(128.0), indexing="ij")
lenses = (((xx - 38) / 14) ** 2 + ((yy - 45) / 8.5) ** 2 <= 1) | (((xx - 85) / 14) ** 2 + ((yy - 45) / 8.5) ** 2 <= 1)
fills = {"none": None, "black": 0.0, "grey": 0.5, "white": 1.0, "random": torch.rand(a.shape, generator=gen), "sunglasses": 0.05}

rows = []
for name in MODELS:
    model, thr = load_model(name), threshold_for(name)
    for fill, value in fills.items():
        m = (mask + lenses.float()).clamp(max=1) if fill == "sunglasses" else mask
        x = a if value is None else a * (1 - m) + m * value
        accept = similarity(model, x, b) > thr
        tar, far = accept[same], accept[~same]
        lo, hi = wilson(int(tar.sum()), len(tar))
        rows.append({"model": name, "frame": fill, "tar": round(tar.float().mean().item(), 4), "tar_lo": round(lo, 4),
                     "tar_hi": round(hi, 4), "far": round(far.float().mean().item(), 4), "n_genuine": len(tar), "n_impostor": len(far)})
        print(rows[-1])

with open("results/occlusion.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
