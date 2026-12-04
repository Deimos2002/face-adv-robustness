# Adversarial robustness of face verification

How easily can open-source face verifiers be fooled by small, crafted pixel changes, does the attack still work on a model the attacker never saw, and what does a defense really buy once the attacker knows about it?

## Threat model

- **Systems:** three verifiers on LFW pairs. A pair is accepted when cosine similarity > threshold, each threshold fixed at 1 % FAR on LFW train.

  | Name | Architecture | Training data | Role |
  |---|---|---|---|
  | `facenet-vggface2` | InceptionResnetV1 | VGGFace2 | surrogate / white-box target |
  | `facenet-casia` | InceptionResnetV1 | CASIA-WebFace | surrogate / target (same architecture, other data) |
  | `arcface-r50` | ResNet-50, ArcFace loss (InsightFace) | WebFace600K | black-box target only (ONNX, no gradients) |

- **Attacker:** changes only the probe image `a`, under an L-inf budget `eps`; the enrolled reference `b` stays clean.
  - *White-box:* knows the target's weights (surrogate = target).
  - *Transfer (black-box):* crafts on surrogate model(s) it owns and never queries the target.
- **Goals:** *dodging* (a genuine pair is rejected) and *impersonation* (an impostor pair is accepted).
- **Success rate:** share of pairs the target decides correctly whose decision the attack flips.

## Ground rules

Public research data only (LFW). No attack is run against any deployed identity system. This is a robustness study for defenders. The InsightFace pretrained models are licensed for non-commercial research only.

## Setup (Windows, Python 3.11, NVIDIA GPU)

```powershell
uv venv --python 3.11
.venv\Scripts\activate
uv pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt
pytest
```

The first run downloads LFW through scikit-learn (~230 MB, cached in `~/scikit_learn_data`) and the FaceNet weights (cached by torch). For the ArcFace target, download [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) and extract `w600k_r50.onnx` into `models/`.

## Run

```powershell
# 1. thresholds, one per model -> results/baseline_<model>.json
python baseline.py --model facenet-vggface2
python baseline.py --model facenet-casia
python baseline.py --model arcface-r50

# 2. white-box PGD (defaults: facenet-vggface2 -> facenet-vggface2)
python attack.py

# 3. transfer: same architecture other data, then other architecture, then an ensemble surrogate
python attack.py --surrogates facenet-vggface2 --target facenet-casia
python attack.py --surrogates facenet-vggface2 --target arcface-r50
python attack.py --surrogates facenet-vggface2,facenet-casia --target arcface-r50

# 4. JPEG defense (any model + -jpeg<quality>): clean cost, naive attack, adaptive BPDA attack
python baseline.py --model facenet-vggface2-jpeg10
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-jpeg10
python attack.py --surrogates facenet-vggface2-jpeg10 --target facenet-vggface2-jpeg10

# 5. adversarial fine-tuning -> models/facenet-vggface2-at.pt, then the same evaluation plus two masking checks
python train_at.py
python baseline.py --model facenet-vggface2-at
python attack.py --surrogates facenet-vggface2-at --target facenet-vggface2-at
python attack.py --surrogates facenet-vggface2-at --target facenet-vggface2-at --steps 100 --eps 0,4,8,16
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-at

# 6. transfer boosters: momentum (MI), input diversity (DI), both; same pairs, steps, step size and random start as PGD
python attack.py --surrogates facenet-vggface2 --target facenet-casia --momentum 1 --di 0.5
python attack.py --surrogates facenet-vggface2 --target facenet-casia --momentum 1
python attack.py --surrogates facenet-vggface2 --target facenet-casia --di 0.5
python attack.py --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# 7. per-pair attacked scores (same seeded 200 pairs for both models; no --n = all 1,000) -> compare at equal clean TAR
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2 --n 200
python scores.py --surrogates facenet-vggface2-at --target facenet-vggface2-at --n 200
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2
python operating_points.py results/scores_facenet-vggface2_to_facenet-vggface2_n200.csv results/scores_facenet-vggface2-at_to_facenet-vggface2-at_n200.csv results/scores_facenet-vggface2_to_facenet-vggface2.csv --tar 0.99,0.95,0.9,0.75

# 8. uncertainty: 95 % Wilson intervals for every attack CSV, exact paired tests between two attacks
python report.py
python report.py results/pairs/attack_facenet-vggface2_to_facenet-casia.csv results/pairs/attack_facenet-vggface2_to_facenet-casia_mi1_di0.5.csv
```

Each attack run writes `results/attack_<surrogates>_to_<target>[_pgd<steps>][_mi<m>][_di<p>].csv` (one row per mode and eps) and `results/pairs/<same name>.csv` (one row per attacked pair), and prints a markdown table. Runs made before per-pair output existed have no `results/pairs/` file.

## Results

| Clean system (LFW test, threshold at 1 % train FAR) | TAR | FAR | Accuracy |
|---|---|---|---|
| facenet-vggface2 | 99.2 % | 1.8 % | 98.7 % |
| facenet-casia | 94.8 % | 1.6 % | 96.6 % |
| arcface-r50 | 97.8 % | 1.2 % | 98.3 % |

PGD, 20 steps, 200 pairs per cell (attacked pairs are ones the target decides correctly):

| Impersonation success | eps 1/255 | 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 26.0 % | 81.5 % | 100 % | 100 % | 100 % |
| vggface2 -> casia (transfer, same architecture) | 2.0 % | 6.0 % | 23.5 % | 45.5 % | 58.5 % |
| vggface2 -> arcface (transfer, other architecture) | 1.0 % | 2.5 % | 5.0 % | 8.0 % | 12.5 % |
| vggface2 + casia -> arcface (ensemble transfer) | 1.5 % | 3.0 % | 8.5 % | 13.0 % | 23.5 % |

| Dodging success | eps 1/255 | 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 30.5 % | 85.5 % | 100 % | 100 % | 100 % |
| vggface2 -> casia (transfer, same architecture) | 6.5 % | 22.5 % | 57.5 % | 95.5 % | 100 % |
| vggface2 -> arcface (transfer, other architecture) | 0.5 % | 1.5 % | 3.5 % | 8.5 % | 23.0 % |
| vggface2 + casia -> arcface (ensemble transfer) | 1.0 % | 1.0 % | 5.0 % | 14.5 % | 35.5 % |

**Random-noise control:** same pairs, random +-eps on every pixel (same L-inf size as PGD, no gradient). Success rate:

| Target | dodging 4/255 | 8/255 | 16/255 | impersonation 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|---|
| vggface2 | 0 % | 0 % | 0 % | 0 % | 0.5 % | 0.5 % |
| casia | 0.5 % | 3.5 % | 7.5 % | 0 % | 0 % | 1.0 % |
| arcface | 0 % | 0 % | 1.0 % | 0 % | 0 % | 0 % |

Run time on an RTX 4060 laptop: 1-3 min for FaceNet targets; ArcFace runs on CPU and took 5-7 min, up to ~50 min when the machine was busy.

**Uncertainty:** every rate above is k flipped pairs out of n = 200, from one run with one random start per pair. `python report.py` prints each cell with its 95 % Wilson interval (Wilson 1927; Brown, Cai & DasGupta 2001). For scale: 0/200 is [0, 1.9 %], 10/200 is [2.7, 9.0 %], 100/200 is [43.1, 56.9 %]. So a difference of a few points between two cells is noise unless a paired test says otherwise: two attacks on the same target attack the same 200 pairs, and `python report.py A B` runs the exact McNemar test on the pairs where they disagree (McNemar 1947).

**Reading:** white-box PGD breaks the verifier with an invisible 4/255 budget. Transfer drops with distance from the surrogate: same architecture keeps most of the attack, a different architecture (ArcFace) stops most of it (for plain PGD; a transfer-boosted attack does 2.5x better, see *Transfer boosters* below). Ensembling two surrogates nearly doubles impersonation transfer to ArcFace at 16/255 (12.5 % -> 23.5 %). Dodging transfers better than impersonation: pushing a face away from one identity is easier than pulling it towards a precise target. Random noise of the same size flips at most 7.5 % of decisions (casia dodging at 16/255) and almost nothing elsewhere, so the success comes from the gradient direction, not the noise level; even ArcFace's small transfer rates (5-13 % impersonation) sit well above its 0 % noise floor. With 200 pairs per cell, rates below ~3 % rest on fewer than 6 pairs.

### Transfer boosters: momentum (MI) and input diversity (DI)

Two standard ways to make an attack transfer: MI-FGSM (Dong et al. 2018) accumulates an L1-normalised gradient with decay 1.0. DI (Xie et al. 2019) takes each gradient through a random resize to [0.9, 1] x 128 and zero-pad back to 128, with probability 0.5. Both are options of the same `pgd()`: same 200 pairs, 20 steps, step size 2.5 eps / 20, random start and projection as the PGD rows above. Only the booster changes. (This differs from the original papers, which use step eps / T and no random start. Here the aim is to isolate the booster.) With both options off, `pgd()` is bit-identical to the previous version: rerunning `python attack.py --surrogates facenet-vggface2 --target facenet-casia` with the new code reproduces the committed CSV byte for byte.

Surrogate facenet-vggface2, target facenet-casia (same architecture, other training data). Success rate [95 % Wilson CI]; p = exact McNemar test against PGD on the same pairs (`python report.py results/pairs/<PGD file> results/pairs/<booster file>`); n = 200 per cell:

| Impersonation | eps 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| PGD | 23.5 % [18.2, 29.8] | 45.5 % [38.7, 52.4] | 58.5 % [51.6, 65.1] |
| MI | 27.0 % [21.3, 33.5], p = 0.065 | 49.5 % [42.6, 56.4], p = 0.077 | 57.0 % [50.1, 63.7], p = 0.70 |
| DI | 28.0 % [22.2, 34.6], p = 0.012 | 52.5 % [45.6, 59.3], p = 0.0005 | **75.0 %** [68.6, 80.5], p = 1e-8 |
| MI + DI | **32.0 %** [25.9, 38.8], p = 8e-5 | **58.5 %** [51.6, 65.1], p = 3e-6 | 71.0 % [64.4, 76.8], p = 4e-5 |

| Dodging | eps 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| PGD | 57.5 % [50.6, 64.1] | 95.5 % [91.7, 97.6] | 100 % |
| MI | 60.5 % [53.6, 67.0], p = 0.11 | 99.0 % [96.4, 99.7], p = 0.039 | 100 % |
| DI | 61.0 % [54.1, 67.5], p = 0.016 | 99.0 % [96.4, 99.7], p = 0.016 | 100 % |
| MI + DI | **69.5 %** [62.8, 75.5], p = 3e-6 | 99.5 % [97.2, 99.9], p = 0.008 | 100 % |

Random-noise control: identical to the PGD run (same noise stream), at most 7.5 % (dodging, 16/255).

Surrogate facenet-vggface2, target arcface-r50 (other architecture, black box), MI + DI only (CPU-bound target; `--eps 0,8,16`). The PGD row is the committed run, which a rerun with the new code reproduced byte for byte and which wrote the per-pair file for the test:

| facenet-vggface2 -> arcface-r50 | impersonation 8/255 | 16/255 | dodging 8/255 | 16/255 |
|---|---|---|---|---|
| PGD | 8.0 % [5.0, 12.6] | 12.5 % [8.6, 17.8] | 8.5 % [5.4, 13.2] | 23.0 % [17.7, 29.3] |
| MI + DI | **20.0 %** [15.0, 26.1] | **32.0 %** [25.9, 38.8] | **27.5 %** [21.8, 34.1] | **68.0 %** [61.2, 74.1] |
| flipped by PGD only / MI + DI only, McNemar p | 0 / 24, p = 1e-7 | 0 / 39, p = 4e-12 | 0 / 38, p = 7e-12 | 0 / 90, p = 2e-27 |
| For comparison: vggface2 + casia ensemble, PGD | 13.0 % [9.0, 18.4] | 23.5 % [18.2, 29.8] | 14.5 % [10.3, 20.0] | 35.5 % [29.2, 42.3] |

Random-noise control for the MI + DI run: at most 0.5 %.

**Reading:**
- **DI is the booster that matters here; momentum alone does not help significantly** (impersonation p >= 0.065 at 4, 8 and 16/255, and no gain at all at 16/255). DI alone adds 16.5 points of impersonation at 16/255 (58.5 -> 75.0 %; 35 pairs flipped by DI only, 2 by PGD only).
- **MI + DI is the best attack at 4-8/255** (impersonation +8.5 and +13 points over PGD, p < 1e-4; MI + DI against DI alone: p = 0.021 and 0.017). At 16/255 it is not better than DI alone (71.0 % against 75.0 %, p = 0.096). With a large budget and a fixed step size, momentum seems to overshoot. That is a hypothesis; it has not been tested.
- **Against ArcFace the boosters matter far more than the second surrogate.** MI + DI on one surrogate multiplies impersonation transfer by 2.5 at both budgets (8.0 -> 20.0 %, 12.5 -> 32.0 %) and dodging by 3 (23.0 -> 68.0 % at 16/255). At 8 and 16/255, every pair PGD flipped was also flipped by MI + DI. That beats the two-surrogate PGD ensemble (23.5 % impersonation at 16/255), but the intervals overlap and the ensemble run has no per-pair file, so that comparison is suggestive only. The earlier reading "a different architecture stops most of the attack" was a statement about plain PGD, not about a transfer attacker. Next: MI + DI on the ensemble, and DI alone on ArcFace.
- The paired test matters. The MI + DI interval at 4/255 ([25.9, 38.8]) overlaps PGD's ([18.2, 29.8]), but 18 pairs flip only under MI + DI against 1 only under PGD (p = 8e-5). Comparing intervals alone would have called this a tie.

### Defense: JPEG re-encoding, and an adaptive attack against it

Every input (probe and reference) is JPEG re-encoded before facenet-vggface2 (Guo et al. 2018). Each quality gets its own threshold at 1 % train FAR.
- *Naive attack:* PGD on the undefended model; the attacker ignores the JPEG step.
- *Adaptive attack:* PGD through the defense with BPDA (Athalye et al. 2018): real JPEG on the forward pass, identity on the backward pass.

| Clean cost (LFW test) | TAR | FAR | Accuracy |
|---|---|---|---|
| No defense | 99.2 % | 1.8 % | 98.7 % |
| JPEG 75 | 99.2 % | 2.0 % | 98.6 % |
| JPEG 30 | 98.6 % | 1.0 % | 98.8 % |
| JPEG 10 | 93.2 % | 1.2 % | 96.0 % |

| Impersonation success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense | 81.5 % | 100 % | 100 % | 100 % |
| JPEG 75, naive / adaptive | 64.5 / 66.0 % | 98.5 / 99.0 % | 100 / 100 % | 100 / 100 % |
| JPEG 30, naive / adaptive | 23.0 / 27.5 % | 74.0 / 83.0 % | 99.5 / 100 % | 100 / 100 % |
| JPEG 10, naive / adaptive | 3.0 / 6.5 % | 8.0 / **27.5 %** | 21.5 / **84.5 %** | 56.0 / **100 %** |

| Dodging success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense | 85.5 % | 100 % | 100 % | 100 % |
| JPEG 10, naive / adaptive | 23.0 / 30.5 % | 41.0 / 73.5 % | 81.5 / 99.0 % | 97.5 / 100 % |

Random-noise control stays at or below 4 % in every defended setting.

**Reading:** mild JPEG (75, 30) is nearly free on clean data but is not a defense: the naive attack already succeeds at 4-8/255. Strong JPEG (10) costs 6 points of TAR and, against the naive attack, looks like a real defense (impersonation at 8/255 drops from 100 % to 21.5 %). The adaptive attack takes that back: 84.5 % at 8/255 and 100 % at 16/255. The protection came from the attacker not knowing the defense, not from robustness. This is the obfuscated-gradients result of Athalye et al. reproduced on face verification, and why a defense evaluated only against non-adaptive attacks proves little.

### Defense 2: adversarial fine-tuning

`train_at.py` fine-tunes facenet-vggface2 (Madry et al. 2017) on LFW people who appear in no evaluation or calibration pair, drawing fresh pairs every epoch. For every pair, PGD-5 at 8/255 finds the worst-case probe (dodging for genuine pairs, impersonation for impostors), and the model learns to decide both the clean and the attacked pair correctly. Nothing is hidden from the attacker, so white-box PGD is already the adaptive attack. Two gradient-masking checks from Athalye et al.: PGD-100 should not beat PGD-20 by much, and transfer from the original model should be weaker than white-box. Results of the earlier attempts are kept in `results/first-attempt/` and `results/attempt-2/`; the files in `results/` are attempt 3.

| Clean (LFW test) | TAR | FAR | Accuracy |
|---|---|---|---|
| No defense | 99.2 % | 1.8 % | 98.7 % |
| Attempt 1: no anchor, threshold set on the training pairs | 94.4 % | **26.4 %** | 84.0 % |
| Attempt 2: anchor weight 5, threshold on held-out train pairs | 97.2 % | 1.2 % | 98.0 % |
| Attempt 3: 4,912 photos of 937 unseen-in-eval people, fresh pairs, anchor 1 | 82.6 % | 2.0 % | 90.3 % |

| Impersonation success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense, white-box | 81.5 % | 100 % | 100 % | 100 % |
| Attempt 1, PGD-20 / PGD-100 | 16.0 % / - | 37.0 / 37.5 % | 66.5 / 68.0 % | 95.0 / 96.5 % |
| Attempt 1, transfer from original model | 1.0 % | 3.0 % | 5.5 % | 8.5 % |
| Attempt 2, PGD-20 / PGD-100 | 29.5 % / - | 65.5 / 68.5 % | 96.0 / 98.0 % | 99.0 / 100 % |
| Attempt 2, transfer from original model | 6.5 % | 12.5 % | 18.0 % | 21.5 % |
| Attempt 2, random-noise control | 0.5 % | 2.0 % | 6.5 % | 9.5 % |
| **Attempt 3, PGD-20 / PGD-100** | **1.5 % / -** | **7.0 / 7.0 %** | **20.0 / 22.0 %** | 68.0 / 71.0 % |
| Attempt 3, transfer from original model | 0 % | 0 % | 0.5 % | 2.0 % |
| Attempt 3, random-noise control | 0 % | 0 % | 0 % | 0 % |
| For comparison: JPEG 10, adaptive (BPDA) | 6.5 % | 27.5 % | 84.5 % | 100 % |

| Dodging success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense, white-box | 85.5 % | 100 % | 100 % | 100 % |
| Attempt 1, PGD-20 | 3.0 % | 12.0 % | 42.5 % | 92.5 % |
| Attempt 2, PGD-20 | 71.0 % | 94.0 % | 99.5 % | 100 % |
| Attempt 2, random-noise control | 0.5 % | 1.0 % | 12.5 % | 35.0 % |
| Attempt 3, PGD-20 / PGD-100 | 21.5 % / - | 46.5 / 47.5 % | 86.5 / 88.0 % | 100 / 100 % |
| Attempt 3, random-noise control | 0.5 % | 0 % | 1.5 % | 3.5 % |

**Reading:**
- **No gradient masking in any attempt:** PGD-100 adds at most 3 points over PGD-20, and transfer stays well below white-box. Whatever robustness there is, is real.
- **Attempt 1** buys real robustness (impersonation at 4/255: 100 % -> 37 %) but wrecks the clean system: with the threshold set on pairs the model had memorised, it accepts 26 % of impostors on new people. That calibration was a methodology error; its attack numbers are not comparable.
- **Attempt 2** keeps the clean system (98.0 % accuracy, 1.2 % FAR) through the anchor and honest calibration, but most of the robustness is gone: gains only at 2-4/255. It also becomes more sensitive to plain noise (35 % dodging from random noise at 16/255), because its higher threshold leaves genuine pairs closer to the boundary.
- **Attempt 3** trains on identity-labelled photos instead of a fixed pair list: every LFW person with >= 2 photos except anyone in the test or calibration pairs (4,912 photos, 937 people), with 4,000 fresh pairs per epoch. It is the first defense that survives the adaptive attack: impersonation at 8/255 falls from 100 % to 20 % (22 % with PGD-100), against 84.5 % for JPEG 10 under BPDA, with no sign of gradient masking (PGD-100 within 3 points of PGD-20, transfer at most 2 %, noise 0 %).
- **The price is clean accuracy:** TAR drops from 99.2 % to 82.6 % at 2 % FAR, so about 1 genuine user in 6 is rejected. The defense is also lopsided: impersonation (the access-control threat) is well defended, dodging much less (86.5 % at 8/255), partly because the stricter threshold (0.56 vs 0.41) leaves genuine pairs closer to the boundary.
- **The trade-off is the finding:** robustness bought by adversarial training is real but costs clean accuracy, and the price falls with more data. Excluding every evaluation identity left only 937 people; published adversarial training for faces uses hundreds of thousands of identity-labelled images (e.g. CASIA-WebFace in RobFR).
- **Control for the stricter threshold:** see *Robustness at matched clean TAR* below. At 2/255 most of the gain is the threshold. From 4/255 up the gain is real (impersonation at 8/255: 25 % against 100 % for the undefended model at the same clean TAR).

### Robustness at matched clean TAR: how much of adversarial training is just a stricter threshold?

The tables above measure each model at its own threshold, on the pairs it decides correctly. The fine-tuned model's threshold is much stricter (0.56 against 0.41) and it accepts only 82.6 % of genuine pairs. A stricter threshold makes impersonation harder by itself, so the comparison above mixes two effects. `scores.py` attacks a fixed, seeded random sample of LFW test pairs (`--n 200`: 100 genuine by dodging, 100 impostor by impersonation, PGD-20, the same pairs for both models) and saves each pair's clean and attacked cosine similarity. PGD moves the similarity without looking at the threshold, so `operating_points.py` can then apply any threshold to the same attacked scores. These thresholds are set on the test scores themselves: this compares score distributions and is not a deployable calibration. On this sample the fine-tuned model's calibrated threshold gives a clean TAR of 75 % (82.6 % on all 500 genuine pairs; 75/100 has the 95 % CI [65.7, 82.5 %]), so "matched" below means a clean TAR of 75 %.

Adversarial FAR = share of the 100 impostor pairs accepted after impersonation; adversarial TAR = share of the 100 genuine pairs still accepted after dodging; 95 % Wilson intervals. Source: `results/operating_points.csv` (rows `*_n200`).

| Model, threshold | clean TAR / FAR | adv. FAR, eps 2/255 | 4/255 | 8/255 | adv. TAR, eps 8/255 |
|---|---|---|---|---|---|
| vggface2, calibrated (0.41) | 99 % / 2 % | 80 % [71, 87] | 100 % [96, 100] | 100 % [96, 100] | 0 % [0, 4] |
| vggface2, threshold raised to 75 % TAR (0.69) | 75 % / 0 % | 23 % [16, 32] | 90 % [83, 95] | 100 % [96, 100] | 0 % [0, 4] |
| vggface2-at, calibrated (0.56), 75 % TAR | 75 % / 3 % | 9 % [5, 16] | 10 % [6, 17] | 25 % [18, 34] | 4 % [2, 10] |
| vggface2-at, threshold lowered to 95 % TAR (0.34) | 95 % / 12 % | 19 % [13, 28] | 32 % [24, 42] | 63 % [53, 72] | 38 % [29, 48] |
| vggface2-at, threshold lowered to 99 % TAR (0.24) | 99 % / 19 % | 32 % [24, 42] | 49 % [39, 59] | 74 % [65, 82] | 59 % [49, 68] |

Cross-check on all 1,000 test pairs for the undefended model (`results/scores_facenet-vggface2_to_facenet-vggface2.csv`): calibrated, clean TAR / FAR 99.2 / 1.8 % (identical to `baseline_facenet-vggface2.json`), adversarial FAR at 2/255 83.4 %; raised to 75 % TAR, 18.4 % at 2/255, 83.8 % at 4/255, 100 % at 8/255.

**Reading:**
- **At 2/255 the threshold explains most of the gain.** Raising the undefended model's threshold to the fine-tuned model's clean TAR cuts impersonation from 80 % to 23 % with no training at all. The fine-tuned model reaches 9 %. The intervals overlap ([16, 32] against [5, 16]), so on 100 impostor pairs the remaining gap is suggestive, not established.
- **From 4/255 up, the robustness is real.** At the same 75 % clean TAR, impersonation at 8/255 is 100 % for the undefended model and 25 % for the fine-tuned one; at 4/255, 90 % against 10 %. The intervals are far apart. The headline claim of attempt 3 survives the operating-point control.
- **The clean cost is larger than the 1 %-FAR table shows.** The fine-tuned model's ROC is worse everywhere it was measured: to accept 95 % of genuine pairs it must accept 12 % of impostors (undefended: 0 %), and its robustness falls as the threshold is lowered (adversarial FAR at 8/255: 25 % → 63 % → 74 %). There is no threshold at which it is both accurate and robust. That is the trade-off to report, not a single TAR at one FAR.
- **Dodging stays broken at every operating point:** at 8/255 at most 4 % of genuine pairs survive at the calibrated threshold. Adversarial training here protects the access-control direction (impersonation), not the evasion one.

## Threats to validity

What a reviewer should discount, from the code and data as they are:

- **Sample size and seeds.** 200 pairs per cell, one PGD run with one random start (seed 0). Intervals: `python report.py`. Differences inside the intervals are not findings unless a paired test (`report.py A B`) supports them.
- **Which pairs.** `attack.py` takes the first 200 correctly decided pairs in LFW file order, which is alphabetical by name (genuine test pair 200 is Jacques Chirac), not a random sample of the 500. `scores.py` attacks a seeded random sample (`--n`) or all 1,000 test pairs.
- **Operating point.** A success rate from `attack.py` is tied to each model's own threshold and to the pairs that model decides correctly. Models with different thresholds (vggface2 0.41, the `-at` model 0.56) are therefore compared at different operating points. `scores.py` + `operating_points.py` compare at equal clean TAR.
- **Calibration of the `-at` threshold.** It is set on the held-out every-5th train pairs: 220 impostor pairs, so "1 % FAR" means "2 impostors above the threshold" (`threshold_at_far` keeps scores strictly above index `int(0.01 * 220) = 2`). The test FAR it produced, 2.0 % (10/500, 95 % CI [1.1, 3.6 %]), is consistent with that noise. Base models use all 1,100 train impostors (11 above the threshold).
- **Preprocessing.** Fixed 128 x 128 crop, no alignment (see the shortcut in `common.py`). eps is measured on that crop; each model resizes it (160 x 160 FaceNet, 112 x 112 ArcFace), so the perturbation the network sees is the bilinear resample of an eps-bounded one.
- **Overlap with pre-training data.** Not checked: LFW test identities may appear in VGGFace2, CASIA-WebFace or WebFace600K. This affects clean accuracy more than the attack comparisons, which share the same pairs.
- **One dataset.** LFW only, at 1 % FAR. Operational face verification is evaluated at much lower FAR (e.g. 0.1 % or below), which LFW's 500 test impostor pairs cannot resolve.

## Roadmap

Minimal version:
- [x] Baseline verifiers and thresholds
- [x] White-box PGD, dodging and impersonation
- [x] Transfer attack, with an ensemble surrogate
- [x] Uncertainty for every result: Wilson intervals, per-pair outputs, exact paired tests (`report.py`)
- [x] Better transfer, first step: momentum (MI-FGSM) and input diversity (DI), ablated on the same pairs
- [ ] Better transfer, next: compare with Sibling-Attack / DPA ideas
- [x] Robustness at matched clean TAR (`scores.py`, `operating_points.py`)
- [ ] Repeat the headline cells over 3+ seeds and a shuffled pair order
- [x] One defense (JPEG re-encoding at quality 75 / 30 / 10), clean accuracy cost
- [x] Adaptive attack against that defense (BPDA, Athalye et al. 2018)
- [x] Adversarial fine-tuning (Madry et al. 2017) on 1,760 fixed pairs: robust or accurate, not both
- [x] Adversarial fine-tuning on 4,912 identity-labelled photos: survives the adaptive attack, costs 16.6 points of TAR
- [ ] Larger training set (e.g. CASIA-WebFace) to cut the clean-accuracy cost
- [ ] Technical report

Full version:
- [ ] Face morphing attack and a simple morphing attack detector
- [ ] Adversarial eyeglasses patch (Sharif et al. 2016)
- [ ] Prompt injection hidden in an ID document image, against a VLM-based KYC check

Background: [docs/state-of-the-art.md](docs/state-of-the-art.md).

## References

- Goodfellow, Shlens, Szegedy. *Explaining and Harnessing Adversarial Examples.* 2014 (FGSM).
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* 2017 (PGD).
- Dong et al. *Boosting Adversarial Attacks with Momentum.* CVPR 2018 (MI-FGSM).
- Li et al. *Sibling-Attack: Rethinking Transferable Adversarial Attacks against Face Recognition.* CVPR 2023.
- Zhou et al. *Improving the Transferability of Adversarial Attacks on Face Recognition with Diverse Parameters Augmentation.* CVPR 2025.
- Sharif et al. *Accessorize to a Crime.* CCS 2016.
- Athalye, Carlini, Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018.
- Guo, Rana, Cisse, van der Maaten. *Countering Adversarial Images using Input Transformations.* ICLR 2018 (JPEG and other input transformations).
- Xie et al. *Improving Transferability of Adversarial Examples with Input Diversity.* CVPR 2019, [arXiv:1803.06978](https://arxiv.org/abs/1803.06978) (DI).
- Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* JASA 22(158), 1927 (score interval).
- Brown, Cai, DasGupta. *Interval Estimation for a Binomial Proportion.* Statistical Science 16(2), 2001 (why Wilson, not the normal approximation).
- McNemar. *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.* Psychometrika 12(2), 1947 (paired test).
