# Adversarial robustness of face verification

How easily can open-source face verifiers be fooled by small, crafted pixel changes, does the attack still work on a model the attacker never saw, and what does a defense really buy once the attacker knows about it?

## Findings in short

- **White-box:** a 4/255 change per pixel flips every decision of an undefended FaceNet, in both directions.
- **Transfer:** plain PGD reaches 23.0 % impersonation on ArcFace at 16/255, a model the attacker never queries. Standard boosters, a second surrogate and a half-robust surrogate raise it to 62.0 % (56-64 % over three pair samples). This attack was chosen by its results on ArcFace and has not been tested on another black-box model, so the figure may be optimistic.
- **JPEG defense:** quality 10 cuts impersonation at 8/255 to 26.0 %, until the attacker accounts for it (88.5 %).
- **Adversarial fine-tuning:** holds against a white-box attacker (27.0 % at 8/255), at a cost of 22 points of TAR at an equal 1 % FAR. Averaging its weights with the original model's gives settings in between.
- **Hidden cost:** at an equal 1 % clean FAR, a plain black eyeglass frame leaves the fine-tuned model accepting 5.8 % of genuine pairs, against 76.2 % for the original model.

Details are under *Results*, limits under *Threats to validity*, and the same argument in report form in [docs/report.md](docs/report.md).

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
# 1. thresholds, one per model -> results/baseline_<model>.json (also: calibration bootstrap, test AUC, TAR at equal test FAR)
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
python attack.py --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --di 0.5
python attack.py --surrogates facenet-vggface2,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# 7. per-pair attacked scores (same seeded 200 pairs for both models; no --n = all 1,000) -> compare at equal clean TAR
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2 --n 200
python scores.py --surrogates facenet-vggface2-at --target facenet-vggface2-at --n 200
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2
python scores.py --surrogates facenet-vggface2-at --target facenet-vggface2-at
python operating_points.py results/scores_facenet-vggface2_to_facenet-vggface2_n200.csv results/scores_facenet-vggface2-at_to_facenet-vggface2-at_n200.csv results/scores_facenet-vggface2_to_facenet-vggface2.csv results/scores_facenet-vggface2-at_to_facenet-vggface2-at.csv --tar 0.99,0.95,0.9,0.75

# 8. uncertainty: 95 % Wilson intervals for every attack CSV, exact paired tests between two attacks
python report.py
python report.py results/pairs/attack_facenet-vggface2_to_facenet-casia.csv results/pairs/attack_facenet-vggface2_to_facenet-casia_mi1_di0.5.csv

# 9. the same headline runs on other pair samples -> results/attack_..._seed<s>.csv (ArcFace runs with --eps 0,8,16)
python attack.py --seed 1
python attack.py --seed 1 --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5
python attack.py --pgd-seed 1  # same pairs, other PGD random start -> ..._pgdseed1.csv

# 10. robustness dial without retraining: weights pct % of the way to the AT model (pct = 25, 50, 75, 90)
python baseline.py --model facenet-vggface2-at75
python attack.py --surrogates facenet-vggface2-at75 --target facenet-vggface2-at75
python attack.py --surrogates facenet-vggface2-at75 --target facenet-vggface2-at75 --steps 100 --eps 0,4,8,16
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-at75
# ... and each dial point as a transfer surrogate against ArcFace (pct = 25, 50, 100 = "-at")
python attack.py --surrogates facenet-vggface2-at50 --target arcface-r50 --eps 0,8,16   # also at25, at40, at60, at75, at
python attack.py --surrogates facenet-vggface2-at50,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# ... eyeglasses patch: perturb only a glasses-frame mask, eps up to 255 inside it
python attack.py --patch glasses --steps 100 --eps 0,16,32,64,255
python attack.py --patch glasses --steps 100 --eps 0,64,255 --target arcface-r50
# ... plain (non-adversarial) glasses frames on every test probe, all models -> results/occlusion.csv
python occlusion.py
# ... and a fix attempt: AT with random-colour frames on half the probes -> models/facenet-vggface2-atocc.pt
python train_at.py --occlude 0.5 --tag occ
python train_at.py --occlude 0.2 --tag occl
python train_at.py --seed 1 --tag s   # training-seed checks: plain AT, then both occlusion doses
python train_at.py --occlude 0.5 --seed 1 --tag occs
python train_at.py --occlude 0.2 --seed 1 --tag occls
python baseline.py --model facenet-vggface2-atocc
python attack.py --surrogates facenet-vggface2-atocc --target facenet-vggface2-atocc
python attack.py --surrogates facenet-vggface2-atocc --target facenet-vggface2-atocc --patch glasses --steps 100 --eps 0,64,255
# ... masking check without gradients: Square attack, 5,000 queries
python attack.py --square 5000 --surrogates facenet-vggface2-at --target facenet-vggface2-at --eps 0,4,8
# ... any attack with --quantize rounds the adversarial images to 8 bits (suffix _q8), e.g.
python attack.py --quantize --surrogates facenet-vggface2-at50,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# 11. figures for docs/report.md -> docs/figures/*.svg (plain SVG, no extra dependency)
python figures.py
```

Each attack run writes `results/attack_<surrogates>_to_<target>[_pgd<steps>][_mi<m>][_di<p>][_first|_seed<s>].csv` (one row per mode and eps) and `results/pairs/<same name>.csv` (one row per attacked pair), and prints a markdown table. The attacked pairs are a seeded random sample (`--seed`, default 0) of the test pairs the target decides correctly; `--sample first` takes the first n in LFW file order instead, which is how the results before this change were made (see *Threats to validity*). Runs made before per-pair output existed have no `results/pairs/` file.

## Results

| Clean system (LFW test, threshold at 1 % train FAR) | TAR | FAR | Accuracy |
|---|---|---|---|
| facenet-vggface2 | 99.2 % | 1.8 % | 98.7 % |
| facenet-casia | 94.8 % | 1.6 % | 96.6 % |
| arcface-r50 | 97.8 % | 1.2 % | 98.3 % |

PGD, 20 steps, 200 pairs per cell (a seeded random sample of the pairs the target decides correctly):

| Impersonation success | eps 1/255 | 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 30.5 % | 84.5 % | 100 % | 100 % | 100 % |
| vggface2 -> casia (transfer, same architecture) | 1.5 % | 7.5 % | 23.5 % | 47.0 % | 61.5 % |
| vggface2 -> arcface (transfer, other architecture) | 1.0 % | 2.5 % | 6.0 % | 12.0 % | 23.0 % |
| vggface2 + casia -> arcface (ensemble transfer) | 2.0 % | 2.5 % | 11.0 % | 19.5 % | 29.5 % |

| Dodging success | eps 1/255 | 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 27.0 % | 85.5 % | 100 % | 100 % | 100 % |
| vggface2 -> casia (transfer, same architecture) | 3.0 % | 15.5 % | 55.5 % | 95.5 % | 100 % |
| vggface2 -> arcface (transfer, other architecture) | 0.5 % | 1.0 % | 2.5 % | 8.5 % | 18.0 % |
| vggface2 + casia -> arcface (ensemble transfer) | 1.0 % | 1.0 % | 1.5 % | 10.5 % | 33.0 % |

**Random-noise control:** same pairs, random +-eps on every pixel (same L-inf size as PGD, no gradient). Success rate:

| Target | dodging 4/255 | 8/255 | 16/255 | impersonation 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|---|---|
| vggface2 | 0 % | 0 % | 1.0 % | 0.5 % | 0.5 % | 1.5 % |
| casia | 0 % | 2.5 % | 3.5 % | 0 % | 0 % | 0 % |
| arcface | 0 % | 0 % | 0 % | 0 % | 0 % | 0.5 % |

Run time on an RTX 4060 laptop: 1-3 min for FaceNet targets; ArcFace runs on CPU and took 5-7 min, up to ~50 min when the machine was busy.

**Uncertainty:** every rate above is k flipped pairs out of n = 200, from one run with one random start per pair. `python report.py` prints each cell with its 95 % Wilson interval (Wilson 1927; Brown, Cai & DasGupta 2001). For scale: 0/200 is [0, 1.9 %], 10/200 is [2.7, 9.0 %], 100/200 is [43.1, 56.9 %]. So a difference of a few points between two cells is noise unless a paired test says otherwise: two attacks on the same target attack the same 200 pairs, and `python report.py A B` runs the exact McNemar test on the pairs where they disagree (McNemar 1947).

**Reading:** white-box PGD breaks the verifier with an invisible 4/255 budget. Transfer drops with distance from the surrogate: same architecture keeps most of the attack, a different architecture (ArcFace) stops most of it (for plain PGD; a transfer-boosted attack does much better, see *Transfer boosters* below). Ensembling two surrogates raises impersonation transfer to ArcFace from 12.0 to 19.5 % at 8/255 (0 pairs lost, 15 gained, McNemar p = 6e-5) and from 23.0 to 29.5 % at 16/255 (p = 0.019). Dodging transfers well to casia but, with plain PGD, not better than impersonation to ArcFace. Random noise of the same size flips at most 3.5 % of decisions (casia dodging at 16/255) and almost nothing elsewhere, so the success comes from the gradient direction, not the noise level; even ArcFace's small transfer rates (6-23 % impersonation) sit well above its noise floor (at most 0.5 %). With 200 pairs per cell, rates below ~3 % rest on fewer than 6 pairs.

### Transfer boosters: momentum (MI) and input diversity (DI)

Two standard ways to make an attack transfer: MI-FGSM (Dong et al. 2018) accumulates an L1-normalised gradient with decay 1.0. DI (Xie et al. 2019) takes each gradient through a random resize to [0.9, 1] x 128 and zero-pad back to 128, with probability 0.5. Both are options of the same `pgd()`: same 200 pairs, 20 steps, step size 2.5 eps / 20, random start and projection as the PGD rows above. Only the booster changes. (This differs from the original papers, which use step eps / T and no random start. Here the aim is to isolate the booster.) With both options off, `pgd()` is bit-identical to the previous version: on the old pair order (`--sample first`), `python attack.py --surrogates facenet-vggface2 --target facenet-casia` reproduces the pre-booster CSV byte for byte.

Surrogate facenet-vggface2, target facenet-casia (same architecture, other training data). Success rate [95 % Wilson CI]; p = exact McNemar test against PGD on the same pairs (`python report.py results/pairs/<PGD file> results/pairs/<booster file>`); n = 200 per cell:

| Impersonation | eps 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| PGD | 23.5 % [18.2, 29.8] | 47.0 % [40.2, 53.9] | 61.5 % [54.6, 68.0] |
| MI | 27.5 % [21.8, 34.1], p = 0.039 | 54.0 % [47.1, 60.8], p = 0.0066 | 59.0 % [52.1, 65.6], p = 0.44 |
| DI | 29.0 % [23.2, 35.6], p = 0.001 | 54.5 % [47.6, 61.3], p = 0.0007 | **75.5 %** [69.1, 80.9], p = 6e-8 |
| MI + DI | **31.0 %** [25.0, 37.7], p = 0.0003 | **61.0 %** [54.1, 67.5], p = 8e-9 | 73.0 % [66.5, 78.7], p = 0.0003 |

| Dodging | eps 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| PGD | 55.5 % [48.6, 62.2] | 95.5 % [91.7, 97.6] | 100 % |
| MI | 57.5 % [50.6, 64.1], p = 0.29 | 98.5 % [95.7, 99.5], p = 0.031 | 100 % |
| DI | 62.0 % [55.1, 68.4], p = 0.0002 | 98.5 % [95.7, 99.5], p = 0.031 | 100 % |
| MI + DI | **67.0 %** [60.2, 73.1], p = 2e-6 | 99.0 % [96.4, 99.7], p = 0.016 | 100 % |

Random-noise control: identical to the PGD run (same noise stream), at most 3.5 % (dodging, 16/255).

Surrogate facenet-vggface2, target arcface-r50 (other architecture, black box), MI + DI only (CPU-bound target; `--eps 0,8,16`). All rows attack the same pairs, so every comparison is paired:

| facenet-vggface2 -> arcface-r50 | impersonation 8/255 | 16/255 | dodging 8/255 | 16/255 |
|---|---|---|---|---|
| PGD | 12.0 % [8.2, 17.2] | 23.0 % [17.7, 29.3] | 8.5 % [5.4, 13.2] | 18.0 % [13.3, 23.9] |
| MI + DI | **22.5 %** [17.3, 28.8] | **36.0 %** [29.7, 42.9] | **24.0 %** [18.6, 30.4] | **62.0 %** [55.1, 68.4] |
| flipped by PGD only / MI + DI only, McNemar p | 1 / 22, p = 6e-6 | 4 / 30, p = 6e-6 | 0 / 31, p = 9e-10 | 0 / 88, p = 7e-27 |
| For comparison: vggface2 + casia ensemble, PGD | 19.5 % [14.6, 25.5] | 29.5 % [23.6, 36.2] | 10.5 % [7.0, 15.5] | 33.0 % [26.9, 39.8] |
| flipped by ensemble only / MI + DI only, McNemar p | 4 / 10, p = 0.18 | 11 / 24, p = 0.041 | 2 / 29, p = 5e-7 | 3 / 61, p = 5e-15 |
| DI alone | 17.0 % [12.4, 22.8] | 31.5 % [25.5, 38.2] | 13.5 % [9.4, 18.9] | 40.0 % [33.5, 46.9] |
| flipped by DI only / MI + DI only, McNemar p | 2 / 13, p = 0.0074 | 6 / 15, p = 0.078 | 0 / 21, p = 1e-6 | 4 / 48, p = 1e-10 |
| **vggface2 + casia ensemble, MI + DI** | **32.5 %** [26.4, 39.3] | **50.0 %** [43.1, 56.9] | **36.0 %** [29.7, 42.9] | **76.5 %** [70.2, 81.8] |
| flipped by single-surrogate MI + DI only / ensemble MI + DI only, McNemar p | 3 / 23, p = 9e-5 | 6 / 34, p = 8e-6 | 6 / 30, p = 7e-5 | 3 / 32, p = 4e-7 |

Random-noise control for the MI + DI, DI and ensemble MI + DI runs: 0 %.

![Transfer to ArcFace by budget](docs/figures/transfer_arcface.svg)

**Reading:**
- **DI is the booster that matters most; momentum alone helps a little and only at small budgets.** MI alone adds 4-7 points of impersonation at 4-8/255 (p = 0.039 and 0.0066) and nothing at 16/255 (59.0 % against 61.5 %, p = 0.44). On the earlier, alphabetical pair sample the same comparison was not significant (p >= 0.065), so the MI effect is small and depends on the sample. DI alone adds 14 points of impersonation at 16/255 (61.5 -> 75.5 %; 29 pairs flipped by DI only, 1 by PGD only).
- **MI + DI is the best attack at 4-8/255** (impersonation +7.5 and +14 points over PGD, p <= 3e-4; against DI alone: p = 0.29 at 4/255 and 0.0072 at 8/255). At 16/255 it is not better than DI alone (73.0 % against 75.5 %, p = 0.44). With a large budget and a fixed step size, momentum seems to overshoot. That is a hypothesis; it has not been tested.
- **Against ArcFace, MI + DI on one surrogate beats a second surrogate.** It raises impersonation transfer from 12.0 to 22.5 % at 8/255 and from 23.0 to 36.0 % at 16/255, and dodging from 18.0 to 62.0 % at 16/255. It beats the two-surrogate PGD ensemble clearly on dodging (p <= 5e-7) but only weakly on impersonation (p = 0.18 at 8/255, 0.041 at 16/255). The earlier reading "a different architecture stops most of the attack" was a statement about plain PGD, not about a transfer attacker.
- **On ArcFace, momentum matters more than on casia.** DI alone adds 5-9 points of impersonation over PGD (p <= 0.0063) and 22 of dodging at 16/255; adding momentum on top adds another 22 points of dodging at 16/255 (p = 1e-10) and 5.5 of impersonation at 8/255 (p = 0.0074).
- **Boosters and a second surrogate add up.** MI + DI on the two-surrogate ensemble reaches **50.0 % impersonation and 76.5 % dodging at 16/255**, against 36.0 and 62.0 % for one surrogate (p <= 8e-6) and 29.5 and 33.0 % for the ensemble without boosters. Half of all impostor pairs now pass on a model the attacker never queried, with two public FaceNets and two standard tricks.
- **The pair sample mattered most here.** On the earlier alphabetical sample, plain PGD to ArcFace reached only 12.5 % impersonation at 16/255 and MI + DI looked like a 2.5x gain; on the random sample PGD reaches 23.0 % and the gain is 1.6x. Both samples are 200 pairs from the same 500, so neither is wrong. The gap shows how much one 200-pair sample can move a cell, and why the headline cells still need more seeds.
- The paired test matters. The MI + DI interval at 4/255 ([25.0, 37.7]) overlaps PGD's ([18.2, 29.8]), but 16 pairs flip only under MI + DI against 1 only under PGD (p = 0.0003). Comparing intervals alone would have called this a tie.

### Eyeglasses patch (digital)

Sharif et al. (2016) fooled face recognition with printed eyeglass frames. Here the digital version: `attack.py --patch glasses` lets PGD change only the pixels of a fixed eyeglass-frame mask (two elliptical rims, a bridge and temples; 6.5 % of the 128 x 128 crop, placed on the mean test face's eyes), with an L-inf budget inside the frame of 16-255 levels (255 = any colour). PGD-100, same pairs as before. No printability or smoothness terms, so this is an upper bound on what a printed frame does. The random-noise control puts random +-eps colours in the same frame.

| Glasses frame, PGD-100 | Imp. 16/255 | 32/255 | 64/255 | any colour (255) | Dodg. 16/255 | 32/255 | 64/255 | 255 |
|---|---|---|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 43.0 % | 76.0 % | 88.0 % | **94.5 %** | 55.5 % | 92.0 % | 98.5 % | 100 % |
| 50 % dial point (white-box) | 13.0 % | 29.0 % | 53.5 % | 69.5 % | 30.0 % | 75.0 % | 98.0 % | 100 % |
| 75 % dial point (white-box) | 7.5 % | 21.0 % | 41.0 % | 62.5 % | 19.5 % | 63.5 % | 95.0 % | 100 % |
| vggface2-at -> vggface2-at (white-box) | 5.5 % | 11.0 % | 27.0 % | **49.5 %** | 25.5 % | 64.0 % | 93.0 % | 100 % |
| vggface2 -> casia (transfer) | 3.5 % | 7.5 % | 7.5 % | 3.0 % | 14.0 % | 29.0 % | 42.5 % | 57.5 % |
| vggface2 -> arcface (transfer) | | | 0.5 % | 0 % | | | 0.5 % | 0.5 % |
| vggface2 -> arcface, MI + DI | | | 1.0 % | 0 % | | | 0.5 % | 1.0 % |

![Clean probe, probe with the adversarial frame, and the enrolled impostor reference](docs/figures/glasses_example.png)

**Reading:**
- **A frame is enough against an undefended model.** With any colour allowed, 94.5 % of impostor pairs are accepted and every genuine pair is rejected; at 32/255 inside the frame, 76 % of impersonations succeed.
- **L-inf adversarial training helps against the patch, partly.** The AT model was never trained on patches, yet the unbounded frame breaks only 49.5 % of its impostor pairs (against 94.5 %). Along the dial, patch robustness grows with the weight on the AT model (impersonation at 255: 94.5, 69.5, 62.5, 49.5 % at 0, 50, 75, 100 %). But robustness to occlusion falls in step: a *random* full-contrast frame alone rejects 3.5, 26.0, 38.0 and 60.5 % of genuine pairs. L-inf fine-tuning trades sensitivity to adversarial frames for sensitivity to any frame.
- **The patch does not transfer.** From vggface2 it reaches at most 7.5 % impersonation on casia and nothing on ArcFace (at most 0.5 %, the noise level; with MI + DI, at most 1.0 %). Dodging on casia (57.5 % at 255) is partly occlusion: random frames alone reach 20 %. A patch attacker needs the target model, or a transfer method this study did not try.
- **Limits:** one fixed frame position for unaligned crops (so the frame is sometimes off the eyes), digital only, one seed.

### Plain glasses: a side effect of adversarial fine-tuning

The patch results above showed that random frames alone reject many of the AT model's genuine pairs. `occlusion.py` measures this directly with no attack: the probe of every test pair (500 genuine, 500 impostor) gets the same eyeglass frame filled with one plain colour, the reference stays clean, and each model keeps its own threshold. Genuine acceptance (TAR, 95 % Wilson interval for the black frame) and impostor acceptance:

| Model (own threshold) | no frame | black frame | grey | white | random colours | sunglasses | FAR, black frame |
|---|---|---|---|---|---|---|---|
| vggface2 | 99.2 % | 83.4 % [79.9, 86.4] | 95.2 % | 91.2 % | 95.6 % | 89.0 % | 1.2 % |
| 50 % dial point | 96.2 % | **37.4 %** [33.3, 41.7] | 76.8 % | 62.6 % | 74.2 % | 57.6 % | 0.2 % |
| 75 % dial point | 92.6 % | **18.0 %** [14.9, 21.6] | 69.4 % | 57.0 % | 62.2 % | 38.6 % | 1.0 % |
| vggface2-at (100 %) | 82.6 % | **8.0 %** [5.9, 10.7] | 54.6 % | 43.4 % | 45.4 % | 13.4 % | 1.4 % |
| vggface2-ats (AT, training seed 1) | 84.8 % | **15.4 %** [12.5, 18.8] | 65.8 % | 46.6 % | 57.0 % | 22.6 % | 2.4 % |
| vggface2-atocc (AT + frames on 50 % of probes, below) | 86.0 % | 37.2 % [33.1, 41.5] | 58.6 % | 43.0 % | 53.8 % | 35.6 % | 1.2 % |
| vggface2-atoccl (AT + frames on 20 % of probes) | 81.4 % | 30.4 % [26.5, 34.6] | 62.6 % | 45.2 % | 58.2 % | 32.2 % | 2.4 % |
| vggface2-atoccs (frames on 50 %, training seed 1) | 93.6 % | 73.2 % [69.2, 76.9] | 83.2 % | 74.2 % | 81.0 % | 65.4 % | 1.8 % |
| vggface2-atoccls (frames on 20 %, training seed 1) | 82.0 % | 24.0 % [20.5, 27.9] | 62.4 % | 41.2 % | 55.4 % | 25.8 % | 2.0 % |
| JPEG 10 | 93.2 % | 51.6 % [47.2, 56.0] | 75.2 % | 60.2 % | 74.0 % | 58.4 % | 0.2 % |
| casia | 94.8 % | 65.0 % | 80.4 % | 72.8 % | 80.0 % | 69.0 % | 0.4 % |
| arcface-r50 | 97.8 % | 97.0 % | 97.6 % | 97.2 % | 97.6 % | 97.4 % | 1.4 % |

*Sunglasses* = the black frame plus dark lenses filling the rims (a shape no model saw in training).

**Control for the threshold.** Own thresholds differ (0.41 for vggface2, 0.56 for AT), and a stricter one rejects more framed faces by itself. The same scores at matched operating points, with each threshold set on the clean test pairs (a comparison, not a deployable calibration):

| Model | TAR, black frame, own threshold | at 1 % clean FAR: no frame -> black | at 75 % clean TAR: black | AUC: no frame -> black |
|---|---|---|---|---|
| vggface2 | 83.4 % | 99.2 % -> 76.2 % | 7.4 % | 0.999 -> 0.991 |
| JPEG 10 | 51.6 % | 89.6 % -> 42.0 % | 18.4 % | 0.996 -> 0.968 |
| 50 % dial point | 37.4 % | 95.2 % -> 33.0 % | 4.0 % | 0.997 -> 0.964 |
| 75 % dial point | 18.0 % | 90.0 % -> 12.8 % | 4.0 % | 0.993 -> 0.905 |
| AT, seed 0 / `-at` | 8.0 % | 77.0 % -> 5.8 % | 5.2 % | 0.982 -> 0.812 |
| AT, seed 1 / `-ats` | 15.4 % | 76.6 % -> 7.2 % | 6.6 % | 0.982 -> 0.867 |
| AT + frames on 50 %, seed 0 / `-atocc` | 37.2 % | 88.2 % -> 40.0 % | 23.4 % | 0.990 -> 0.953 |
| AT + frames on 50 %, seed 1 / `-atoccs` | 73.2 % | 90.0 % -> 60.6 % | 35.6 % | 0.993 -> 0.973 |
| AT + frames on 20 %, seed 0 / `-atoccl` | 30.4 % | 73.0 % -> 14.8 % | 16.6 % | 0.982 -> 0.905 |
| AT + frames on 20 %, seed 1 / `-atoccls` | 24.0 % | 74.2 % -> 14.6 % | 14.6 % | 0.981 -> 0.913 |
| casia | 65.0 % | 90.8 % -> 55.8 % | 15.4 % | 0.993 -> 0.975 |
| arcface-r50 | 97.0 % | 97.8 % -> 97.0 % | 58.0 % | 0.997 -> 0.996 |

- **At their own thresholds, the fine-tuned models reject most people in dark glasses.** A plain black frame drops the AT model's TAR from 82.6 % to 8.0 % (training seed 1: 84.8 % to 15.4 %). The dial points sit in between (50 %: 37.4 %; 75 %: 18.0 %), and the undefended model loses 16 points (83.4 %). Impostor acceptance does not rise, so this is a usability failure, not a security one.
- **At an equal 1 % clean FAR the gap remains:** 5.8 and 7.2 % for the two AT seeds against 76.2 % for the original model. AUC, which needs no threshold, agrees: the frame costs the original 0.007 and the AT models 0.171 and 0.115.
- **At an equal 75 % clean TAR the gap disappears:** 7.4 % for the original against 5.2 and 6.6 %. Made strict enough to reject a quarter of clean genuine pairs, the original model fails on the frame too. So the frame moves genuine pairs about as far down the clean genuine score distribution in both models. The difference is margin: the original separates genuine from impostor pairs well enough to run at a threshold that absorbs the shift, and the AT model does not.
- **ArcFace is barely affected** (97.0 % with a black frame against 97.8 % without; 58.0 % at a 75 % clean TAR, where every FaceNet is at or below 35.6 %), so the sensitivity is not inherent to the task. FaceNet trained on casia is also sensitive (65.0 %).
- **This changes the dial-against-JPEG comparison.** Both keep about 90 % clean TAR at 1 % FAR, and the 75 % dial point is more robust to an adaptive attacker. But with a black frame at that same operating point it accepts 12.8 % of genuine pairs against 42.0 % for JPEG 10. A defense evaluation that reports only clean accuracy and adversarial robustness misses this. Training with occluded probes trades one for the other (next section).
- **Limits:** a digital frame drawn at one fixed position (its temples cross hair or background on some crops), on the probe only. Real glasses also change shading and reflections. The direction of the effect, and its size on the fine-tuned models, are large enough that these limits are unlikely to reverse it.

#### Trying a fix: adversarial fine-tuning with frame occlusion

`train_at.py --occlude 0.5 --tag occ` repeats attempt 3 (same data, epochs, PGD-5 at 8/255, anchor) but draws, on half of the training probes, the eyeglass frame in a random solid colour, shifted by up to +-6 pixels. The model is `facenet-vggface2-atocc`, calibrated and attacked exactly like `-at`. `-atoccl` draws frames on 20 % of the probes instead. Every setting was trained with two seeds (seed 1: `-ats`, `-atoccs`, `-atoccls`).

| | AT, seed 0 / 1 | AT + frames on 50 %, seed 0 / 1 | AT + frames on 20 %, seed 0 / 1 |
|---|---|---|---|
| TAR at equal 1 % test FAR | 77.0 / 76.6 % | **88.2 / 90.0 %** | 73.0 / 74.2 % |
| AUC | 0.982 / 0.982 | **0.990 / 0.993** | 0.982 / 0.981 |
| TAR with a black frame, own threshold | 8.0 / 15.4 % | **37.2 / 73.2 %** | 30.4 / 24.0 % |
| TAR with a black frame, at 1 % clean FAR | 5.8 / 7.2 % | **40.0 / 60.6 %** | 14.8 / 14.6 % |
| White-box impersonation, 8/255 | **27.0 / 32.0 %** | 49.0 / 80.0 % | 30.0 / 28.0 % |
| Adversarial glasses, impersonation at 255 | 49.5 % / not run | 29.5 / 48.0 % | 37.5 / 35.5 % |
| Random +-8/255 noise alone, genuine pairs rejected | 0.5 / 0.5 % | 32.5 / 4.5 % | 1.0 / 0.5 % |

- **Frames on 50 % of the probes: better with glasses, much less robust.** Both seeds gain 11-13 points of clean TAR at equal FAR and accept far more genuine pairs with a black frame (40.0 and 60.6 % against 5.8 and 7.2 %). Both also lose L-inf robustness: 49.0 and 80.0 % impersonation at 8/255.
- **That setting is unstable between training runs.** Impersonation at 8/255 differs by 31 points between the two seeds. The resistance to adversarial glasses seen on seed 0 (29.5 %) does not repeat (48.0 %, about the plain AT level), and the strong sensitivity to random noise (32.5 % of genuine pairs rejected at 8/255) is mostly a seed-0 effect (4.5 % on seed 1, though 19.5 % at 16/255).
- **Frames on 20 %: a small gain that repeats.** L-inf robustness stays at the AT level (30.0 and 28.0 %) with no noise sensitivity. At equal FAR a black frame leaves 14.8 and 14.6 % TAR, about twice plain AT but still a failure. The larger gain at its own threshold (30.4 % on seed 0) came partly from a looser operating point. Clean TAR at equal FAR is 2-4 points below plain AT on both seeds.
- **No setting gives both.** None of the six models keeps the AT level of L-inf robustness and accepts most genuine pairs with a dark frame.
- **Limits:** two training seeds per setting, which shows instability but does not measure it well. No paired tests: each model is attacked on the pairs it decides correctly, at its own threshold.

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
| No defense | 84.5 % | 100 % | 100 % | 100 % |
| JPEG 75, naive / adaptive | 67.0 / 67.5 % | 98.0 / 98.5 % | 100 / 100 % | 100 / 100 % |
| JPEG 30, naive / adaptive | 26.5 / 31.0 % | 79.5 / 90.0 % | 99.5 / 100 % | 100 / 100 % |
| JPEG 10, naive / adaptive | 3.0 / 8.5 % | 11.5 / **30.0 %** | 26.0 / **88.5 %** | 64.0 / **99.5 %** |

| Dodging success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense | 85.5 % | 100 % | 100 % | 100 % |
| JPEG 10, naive / adaptive | 18.0 / 29.5 % | 38.5 / 71.0 % | 78.5 / 99.0 % | 98.5 / 100 % |

Random-noise control stays at or below 2.5 % in every defended setting.

**Reading:** mild JPEG (75, 30) is nearly free on clean data but is not a defense: the naive attack already succeeds at 4-8/255. Strong JPEG (10) costs 6 points of TAR and, against the naive attack, looks like a real defense (impersonation at 8/255 drops from 100 % to 26.0 %). The adaptive attack takes that back: 88.5 % at 8/255 and 99.5 % at 16/255. On the same pairs, BPDA flips 125 impostor pairs at 8/255 that the naive attack missed, and the naive attack flips none that BPDA missed (McNemar p = 5e-38). The protection came from the attacker not knowing the defense, not from robustness. This is the obfuscated-gradients result of Athalye et al. reproduced on face verification, and why a defense evaluated only against non-adaptive attacks proves little.

### Defense 2: adversarial fine-tuning

`train_at.py` fine-tunes facenet-vggface2 (Madry et al. 2017) on LFW people who appear in no evaluation or calibration pair, drawing fresh pairs every epoch. For every pair, PGD-5 at 8/255 finds the worst-case probe (dodging for genuine pairs, impersonation for impostors), and the model learns to decide both the clean and the attacked pair correctly. Nothing is hidden from the attacker, so white-box PGD is already the adaptive attack. Two gradient-masking checks from Athalye et al.: PGD-100 should not beat PGD-20 by much, and transfer from the original model should be weaker than white-box. Results of the earlier attempts are kept in `results/first-attempt/` and `results/attempt-2/`; the files in `results/` are attempt 3. Attempts 1 and 2 were attacked on the old pair order (first 200 in file order), and their models were overwritten, so their rows (marked *old pairs*) are not on the same pairs as the rest of the table.

| Clean (LFW test) | TAR | FAR | Accuracy |
|---|---|---|---|
| No defense | 99.2 % | 1.8 % | 98.7 % |
| Attempt 1: no anchor, threshold set on the training pairs | 94.4 % | **26.4 %** | 84.0 % |
| Attempt 2: anchor weight 5, threshold on held-out train pairs | 97.2 % | 1.2 % | 98.0 % |
| Attempt 3: 4,912 photos of 937 unseen-in-eval people, fresh pairs, anchor 1 | 82.6 % | 2.0 % | 90.3 % |

The attempt-3 threshold is fit on only 220 impostor pairs (see *Threats to validity*), so its operating point is uncertain, and the two models above sit at different test FARs (1.8 % and 2.0 %). `baseline.py` therefore also reports a calibration bootstrap (1,000 resamples of the calibration pairs, threshold refit each time, applied to test), the test ROC AUC, and the TAR at an equal 1 % FAR set on the test pairs themselves (a like-for-like comparison, not a deployable threshold):

| Model | TAR at its threshold | 95 % bootstrap, TAR / FAR | Test AUC | TAR at equal 1 % test FAR |
|---|---|---|---|---|
| No defense (vggface2) | 99.2 % | 99.0-99.2 % / 1.0-2.4 % | 0.9985 | 99.2 % |
| Attempt 3 (vggface2-at) | 82.6 % | **78.2-90.0 % / 1.4-6.0 %** | 0.9823 | **77.0 %** |
| JPEG 10 | 93.2 % | 90.4-95.6 % / 1.2-1.8 % | 0.9960 | 89.6 % |
| casia (for scale) | 94.8 % | 92.0-95.8 % / 1.4-2.0 % | 0.9931 | 90.8 % |

| Impersonation success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense, white-box | 84.5 % | 100 % | 100 % | 100 % |
| Attempt 1, PGD-20 / PGD-100 (old pairs) | 16.0 % / - | 37.0 / 37.5 % | 66.5 / 68.0 % | 95.0 / 96.5 % |
| Attempt 1, transfer from original model (old pairs) | 1.0 % | 3.0 % | 5.5 % | 8.5 % |
| Attempt 2, PGD-20 / PGD-100 (old pairs) | 29.5 % / - | 65.5 / 68.5 % | 96.0 / 98.0 % | 99.0 / 100 % |
| Attempt 2, transfer from original model (old pairs) | 6.5 % | 12.5 % | 18.0 % | 21.5 % |
| Attempt 2, random-noise control (old pairs) | 0.5 % | 2.0 % | 6.5 % | 9.5 % |
| **Attempt 3, PGD-20 / PGD-100** | **4.5 % / -** | **9.5 / 9.5 %** | **27.0 / 28.5 %** | 71.5 / 77.0 % |
| Attempt 3, transfer from original model | 0 % | 1.0 % | 3.0 % | 5.0 % |
| Attempt 3, random-noise control | 0 % | 0 % | 0 % | 0.5 % |
| For comparison: JPEG 10, adaptive (BPDA) | 8.5 % | 30.0 % | 88.5 % | 99.5 % |

| Dodging success | eps 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense, white-box | 85.5 % | 100 % | 100 % | 100 % |
| Attempt 1, PGD-20 (old pairs) | 3.0 % | 12.0 % | 42.5 % | 92.5 % |
| Attempt 2, PGD-20 (old pairs) | 71.0 % | 94.0 % | 99.5 % | 100 % |
| Attempt 2, random-noise control (old pairs) | 0.5 % | 1.0 % | 12.5 % | 35.0 % |
| Attempt 3, PGD-20 / PGD-100 | 19.5 % / - | 50.5 / 50.5 % | 89.0 / 89.5 % | 100 / 100 % |
| Attempt 3, random-noise control | 0 % | 0.5 % | 0.5 % | 3.0 % |

**Reading:**
- **No sign of gradient masking:** transfer from the original model stays far below white-box (at most 5 %), and PGD-100 never does worse than PGD-20. For attempt 3 it adds 0-1.5 points up to 8/255 but 5.5 points at 16/255 (71.5 -> 77.0 %; 11 pairs gained, 0 lost, p = 0.001). That is not masking, which would show as an attack that stops improving; it means PGD-20 has not fully converged at large budgets, so the PGD-20 16/255 cell is a lower bound. PGD-200 (`--steps 200`) gives exactly the PGD-100 rates (impersonation 28.5 % at 8/255 and 77.0 % at 16/255; 2 pairs differ each way), so PGD-100 has converged and 77.0 % is the figure to use. Whatever robustness there is up to 8/255 is real. A gradient-free attack confirms it: the Square attack (Andriushchenko et al. 2020; `attack.py --square 5000`, 5,000 queries to the model's scores, no gradients) reaches 4.5 / 10.0 % impersonation and 22.5 / 55.0 % dodging at 4 / 8/255, below PGD-20 in every cell, and breaks no pair that PGD-20 missed (0 in all four cells; p <= 0.002). Masked gradients would let a query attack beat PGD.
- **Attempt 1** buys real robustness (impersonation at 4/255: 100 % -> 37 %) but wrecks the clean system: with the threshold set on pairs the model had memorised, it accepts 26 % of impostors on new people. That calibration was a methodology error; its attack numbers are not comparable.
- **Attempt 2** keeps the clean system (98.0 % accuracy, 1.2 % FAR) through the anchor and honest calibration, but most of the robustness is gone: gains only at 2-4/255. It also becomes more sensitive to plain noise (35 % dodging from random noise at 16/255), because its higher threshold leaves genuine pairs closer to the boundary.
- **Attempt 3** trains on identity-labelled photos instead of a fixed pair list: every LFW person with >= 2 photos except anyone in the test or calibration pairs (4,912 photos, 937 people), with 4,000 fresh pairs per epoch. It is the first defense that survives the adaptive attack: impersonation at 8/255 falls from 100 % to 27 % (28.5 % with PGD-100), against 88.5 % for JPEG 10 under BPDA, with no sign of gradient masking (PGD-100 within 1.5 points of PGD-20 up to 8/255, transfer at most 5 %, noise at most 0.5 %).
- **The price is clean accuracy, and it is larger than the calibrated threshold shows:** TAR drops from 99.2 % to 82.6 % at the model's own threshold (2 % test FAR), so about 1 genuine user in 6 is rejected. At the same 1 % FAR as the undefended model it is 77.0 %, nearly 1 in 4. And the 220-impostor calibration leaves the operating point loose: its bootstrap range is TAR 78-90 % at FAR 1.4-6 %. Report the AT model by its AUC (0.982 against 0.9985) or at an equal FAR, not by one calibrated TAR. The defense is also lopsided: impersonation (the access-control threat) is well defended, dodging much less (89.0 % at 8/255), partly because the stricter threshold (0.56 vs 0.41) leaves genuine pairs closer to the boundary.
- **The trade-off is the finding:** robustness bought by adversarial training is real but costs clean accuracy, and the price falls with more data. Excluding every evaluation identity left only 937 people; published adversarial training for faces uses hundreds of thousands of identity-labelled images (e.g. CASIA-WebFace in RobFR).
- **Control for the stricter threshold:** see *Robustness at matched clean TAR* below. At 2/255 most of the gain is the threshold, but a real part remains (on all pairs: 3.8 against 18.4 % at the same clean TAR, p = 1e-18). From 4/255 up the gain is large (impersonation at 8/255: 21.0 % against 100 %).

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

**On all 1,000 test pairs** (500 genuine, 500 impostor; `scores.py` without `--n`; same pairs for both models, so the comparison is paired):

| Model, threshold | clean TAR / FAR | adv. FAR, eps 2/255 | 4/255 | 8/255 | adv. TAR, eps 8/255 |
|---|---|---|---|---|---|
| vggface2, calibrated (0.41) | 99.2 % / 1.8 % | 83.4 % [79.9, 86.4] | 100 % | 100 % | 0 % |
| vggface2, raised to 75 % TAR (0.72) | 75 % / 0 % | 18.4 % [15.2, 22.0] | 83.8 % [80.3, 86.8] | 100 % [99.2, 100] | 0 % |
| vggface2-at, threshold at 75 % TAR (0.61) | 75 % / 1.0 % | **3.8 %** [2.4, 5.9] | **8.8 %** [6.6, 11.6] | **21.0 %** [17.7, 24.8] | 6.4 % |
| vggface2-at, calibrated (0.56) | 82.6 % / 2.0 % | 6.4 % | 10.8 % | 27.8 % | 10.8 % |
| vggface2-at, lowered to 95 % TAR (0.39) | 95 % / 9.2 % | 16.8 % | 25.4 % | 54.8 % | 37.0 % |

At 75 % clean TAR, impostor pairs broken by the undefended model only / by the fine-tuned model only: 77 / 4 at 2/255 (McNemar p = 1e-18), 376 / 1 at 4/255, 395 / 0 at 8/255. The calibrated undefended row matches `baseline_facenet-vggface2.json` (99.2 / 1.8 %). Files: `results/scores_*_to_*.csv` (no `_n200` suffix).

**Reading:**
- **At 2/255 the threshold explains most of the gain, but not all.** Raising the undefended model's threshold to the fine-tuned model's clean TAR cuts impersonation from 80 % to 23 % (all pairs: 83.4 to 18.4 %) with no training at all. The fine-tuned model reaches 9 % on the 100-pair sample, where the intervals overlap; on all 500 impostor pairs it reaches 3.8 % against 18.4 %, and the paired test is decisive (77 pairs against 4, p = 1e-18). So the stricter threshold accounts for about 65 of the 80 points, and the training for the rest.
- **From 4/255 up, the robustness is real.** At the same 75 % clean TAR, impersonation at 8/255 is 100 % for the undefended model and 25 % for the fine-tuned one; at 4/255, 90 % against 10 %. The intervals are far apart. The headline claim of attempt 3 survives the operating-point control.
- **The clean cost is larger than the 1 %-FAR table shows.** The fine-tuned model's ROC is worse everywhere it was measured: to accept 95 % of genuine pairs it must accept 12 % of impostors (undefended: 0 %), and its robustness falls as the threshold is lowered (adversarial FAR at 8/255: 25 % → 63 % → 74 %). There is no threshold at which it is both accurate and robust. That is the trade-off to report, not a single TAR at one FAR.
- **Dodging is only bought back with false accepts:** at 8/255 the calibrated threshold keeps 4 % of genuine pairs (10.8 % on all pairs). Lowering it to 95 % clean TAR keeps 38 % (37.0 %), but then 12 % (9.2 %) of clean impostors are accepted. Adversarial training here protects the access-control direction (impersonation), not the evasion one.

### A robustness dial without retraining: weight interpolation

The fine-tuned model is one point: robust, but 22 TAR points below the original at equal FAR. WiSE-FT (Wortsman et al. 2022) interpolates the weights of a model and its fine-tuned version to trade between the two. Here `facenet-vggface2-at<pct>` loads every float tensor `pct` % of the way from `facenet-vggface2` to `facenet-vggface2-at` (exact at 0 and 100, checked in the tests). Each point gets its own threshold from the same held-out calibration as `-at` and the same white-box PGD-20 evaluation on the same random pair sample. No training. (A first run used the old pair order; the numbers below are on the random sample.)

| Weights (% of the way to AT) | TAR at own threshold | TAR at equal 1 % test FAR | AUC | Imp. 2/255 | 4/255 | 8/255 | 16/255 | Dodg. 4/255 | 8/255 |
|---|---|---|---|---|---|---|---|---|---|
| 0 % (`facenet-vggface2`) | 99.2 % | 99.2 % | 0.9985 | 84.5 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| 25 % | 98.8 % | 98.2 % | 0.9984 | 47.5 % | 95.0 % | 100 % | 100 % | 96.5 % | 100 % |
| 50 % | 96.2 % | 95.2 % | 0.9972 | 12.5 % | 48.0 % | 94.5 % | 100 % | 82.5 % | 99.5 % |
| **75 %** | 92.6 % | **90.0 %** | 0.9929 | 6.0 % | 21.0 % | **61.5 %** | 93.5 % | 53.0 % | 96.0 % |
| 90 % | 88.4 % | 82.4 % | 0.9875 | 4.5 % | 13.0 % | 39.5 % | 82.5 % | 46.5 % | 89.5 % |
| 100 % (`facenet-vggface2-at`) | 82.6 % | 77.0 % | 0.9823 | 4.5 % | 9.5 % | 27.0 % | 71.5 % | 50.5 % | 89.0 % |
| JPEG 10, adaptive (BPDA), for comparison | 93.2 % | **89.6 %** | 0.9960 | 8.5 % | 30.0 % | **88.5 %** | 99.5 % | 71.0 % | 99.0 % |

n = 200 per attack cell (95 % Wilson intervals: `python report.py`). Random noise flips at most 1.5 % of decisions in every new cell. Files: `results/baseline_facenet-vggface2-at{25,50,75,90}.json`, `results/attack_facenet-vggface2-at{25,50,75,90}_to_*.csv` and their `pairs/` files.

**Masking checks on the 75 % point:** Square-5000 stays below PGD-20 in every cell (impersonation at 8/255: 21.5 against 61.5 %) and breaks no pair that PGD-20 missed. PGD-100 adds at most 1.5 points up to 8/255 (impersonation at 8/255: 61.5 -> 63.0 %, p = 0.25) and 4 points at 16/255 (93.5 -> 97.5 %, p = 0.008), the same pattern as the 100 % model. Transfer from the original model reaches at most 8.5 % impersonation and 22.5 % dodging, far below white-box.

**Reading:**
- **At equal clean cost, the 75 % point beats JPEG 10 against an attacker who knows each defense.** Both keep about 90 % TAR at 1 % test FAR (90.0 % and 89.6 %). On the 196 impostor pairs both attacked, impersonation at 8/255 is 61.2 % against 88.3 % (57 pairs broken only by BPDA against JPEG, 4 only by PGD against the dial; McNemar p = 5e-13), and at 4/255 20.4 % against 28.6 % (p = 0.023). Dodging at 4/255: 51.0 % against 69.8 % (p = 7e-6). At their own thresholds the comparison favours JPEG, which accepts fewer impostors on clean pairs (FAR 1.2 % against 2.6 %).
- **The win is smaller than first reported.** The first run, on the alphabetical pairs, had 50.5 % at 8/255 for the 75 % point; on the random sample it is 61.5 %. The conclusion holds, the margin shrinks.
- **Small-budget robustness is cheap, large-budget robustness is not.** Halfway (50 %) costs 4 TAR points at equal FAR and cuts impersonation at 2/255 from 84.5 % to 12.5 %, but at 8/255 it still lets 94.5 % through. The last quarter of the way (75 -> 100 %) costs 13 TAR points and halves impersonation at 8/255 (61.5 -> 27.0 %). The curve is not linear in the weights, so a deployment can pick its point on a calibration set instead of retraining.
- **Dodging robustness saturates early:** from 75 % on, dodging at 4/255 stays near 50 % while impersonation keeps falling. The fine-tuning protects the access-control direction much more than the evasion one, at every point of the dial.
- **Limits:** one AT model, one pair sample per point, and each point's own 220-impostor calibration (the bootstrap TAR range of the 75 % point is 83-96 %).

![Clean TAR against impersonation at 8/255 along the dial](docs/figures/dial.svg)

#### The dial as a transfer surrogate

A slightly robust surrogate can transfer better than a standard one (Springer et al. 2021 report it for image classifiers). Here each dial point is the PGD surrogate against ArcFace, with the same pairs, steps and step size as the plain vggface2 row above:

| Surrogate -> arcface-r50, PGD | Imp. 8/255 | Imp. 16/255 | Dodg. 8/255 | Dodg. 16/255 |
|---|---|---|---|---|
| 0 % (`facenet-vggface2`) | 12.0 % | 23.0 % | 8.5 % | 18.0 % |
| 25 % | 17.5 %, p = 0.0034 | 27.5 %, p = 0.093 | 17.0 %, p = 8e-5 | 48.0 %, p = 3e-17 |
| 40 % | 19.0 % | 32.0 %, p = 0.0003 | 18.5 % | 57.5 %, p = 7e-23 |
| **50 %** | 17.0 %, p = 0.013 | **32.0 %**, p = 0.0009 | 15.0 %, p = 0.0023 | **68.5 %**, p = 2e-29 |
| 60 % | 15.0 % | 32.0 %, p = 0.0039 | 14.5 % | 65.5 %, p = 2e-26 |
| 75 % | 11.0 % | 24.0 %, p = 0.86 | 7.5 % | 52.0 %, p = 7e-18 |
| 100 % (`facenet-vggface2-at`) | 6.0 %, p = 0.0042 | 13.5 %, p = 0.0026 | 4.0 %, p = 0.035 | 28.0 %, p = 0.0055 |

p: exact McNemar against the 0 % row, same pairs. Random noise: at most 0.5 %.

![Transfer to ArcFace along the dial](docs/figures/dial_surrogate.svg)

- **Transfer peaks halfway, as an inverted U.** Dodging at 16/255 climbs from 18.0 % (0 %) through 48.0 and 57.5 % to 68.5 % (50 %), then falls through 65.5 and 52.0 % to 28.0 % (100 %); impersonation plateaus at 32.0 % from 40 to 60 %. The 50 % surrogate lifts dodging at 16/255 from 18.0 to 68.5 % (102 pairs flipped only by it, 1 only by the original) and impersonation from 23.0 to 32.0 %. The fully robust model transfers worse than the original for impersonation (13.5 %): its gradients are smoother, but it no longer computes the same features as ArcFace.
- **No booster needed.** Plain PGD from the 50 % surrogate matches MI + DI from the original on dodging at 16/255 (68.5 against 62.0 %, p = 0.079) and on impersonation at 16/255 (32.0 against 36.0 %, p = 0.18). It costs nothing at attack time; the attacker only needs a robust fine-tune and a weight average.
- **It holds on other pair samples.** On pair seeds 1 and 2 the 50 % surrogate against plain PGD from the original: dodging at 16/255 65.0 against 23.0 % and 63.5 against 20.5 % (p <= 2e-24), impersonation at 16/255 27.0 against 18.5 % and 32.0 against 18.5 % (p = 0.0023 and 4e-5). At 8/255 the impersonation gain is small and not significant on seed 1 (p = 0.23). Files: `results/attack_facenet-vggface2-at50_to_arcface-r50_seed{1,2}.csv`.
- **It adds to the boosters at 16/255, not at 8/255.** With MI + DI, the 50 % surrogate reaches 41.5 % impersonation and 78.5 % dodging at 16/255 (vs 36.0 and 62.0 % from the original; p = 0.061 and 6e-6). Swapped into the two-surrogate ensemble (50 % point + casia, MI + DI) it gives the strongest transfer attack here: **62.0 % impersonation and 85.0 % dodging on ArcFace at 16/255**, against 50.0 and 76.5 % with the original vggface2 in the ensemble (p = 0.0002 and 0.0033). At 8/255 it gains nothing (impersonation 32.0 against 32.5 %) and loses on dodging (28.5 against 36.0 %, p = 0.0081).
- **On pair seeds 1 and 2** the robust ensemble with MI + DI reaches 56.0 and 64.0 % impersonation and 81.0 and 82.5 % dodging at 16/255. Against the plain ensemble with MI + DI on the same pairs (51.5 and 52.5 % impersonation), the impersonation gain at 16/255 is +4.5 points (p = 0.15) and +11.5 points (p = 0.0002); dodging at 16/255 gains on both (p = 0.027, 0.0015), and dodging at 8/255 loses on both (p = 0.001, 0.012). So: a consistent gain at 16/255, significant on 2 of 3 samples for impersonation, and a consistent small loss at 8/255. The plain ensemble's 50 % is stable too (50.0 / 51.5 / 52.5 %). Files: `results/attack_facenet-vggface2*+facenet-casia_to_arcface-r50_mi1_di0.5*.csv`.

### Stability across pair samples

Every table above attacks one random sample of 200 pairs (seed 0). To see how much a different sample moves a cell, the headline runs were repeated with `--seed 1` and `--seed 2`: white-box vggface2; transfer to casia (PGD, MI + DI); transfer to ArcFace (PGD, MI + DI, budgets 8 and 16 only); JPEG 10 naive and BPDA; the fine-tuned model white-box. Same models, steps and PGD random start; only the pairs change. Files: `results/attack_*_seed1.csv`, `*_seed2.csv`, with per-pair files.

| Cell (impersonation unless noted) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| vggface2 white-box, 2/255 | 84.5 % | 81.0 % | 85.5 % |
| vggface2 -> casia, PGD, 8/255 | 47.0 % | 47.0 % | 46.0 % |
| vggface2 -> casia, MI + DI, 8/255 | 61.0 % | 59.0 % | 60.5 % |
| vggface2 -> arcface, PGD, 16/255 | 23.0 % | 18.5 % | 18.5 % |
| vggface2 -> arcface, MI + DI, 16/255 | 36.0 % | 36.5 % | 37.0 % |
| vggface2 -> arcface, dodging 16/255, PGD / MI + DI | 18.0 / 62.0 % | 23.0 / 65.0 % | 20.5 / 68.0 % |
| JPEG 10, 8/255, naive / BPDA | 26.0 / 88.5 % | 26.5 / 86.0 % | 20.0 / 88.5 % |
| Fine-tuned model (attempt 3), 8/255 | 27.0 % | 29.0 % | 27.0 % |
| Fine-tuned model (attempt 3), dodging 8/255 | 89.0 % | 87.0 % | 83.5 % |

**Reading:**
- **Cells are stable to a few points.** Over all 64 cells run on the three seeds, 55 vary by 5 points or less and the largest range is 8.5 points (casia PGD impersonation at 4/255: 23.5 / 31.0 / 22.5 %). That is within what the Wilson intervals already allow for n = 200.
- **Every paired finding holds on every seed.** MI + DI beats PGD on ArcFace at 8 and 16/255, both modes (McNemar p <= 2e-6 on seeds 1 and 2), and on casia impersonation at 4-16/255 (p <= 0.012). BPDA beats the naive attack on JPEG 10 at 8/255 (p <= 3e-36). The fine-tuned model's 27-29 % impersonation at 8/255 is the same on all three samples.
- **Seed 0 was the high sample for plain PGD to ArcFace** (23.0 % against 18.5 % on the other two), so the MI + DI gain there is 1.6x on seed 0 and 2x on seeds 1 and 2.
- **PGD's own randomness matters less than the pair sample.** The same headline runs plus the 75 % dial point, repeated on the seed-0 pairs with `--pgd-seed 1` and `--pgd-seed 2` (a different random start, and different DI draws; files `*_pgdseed<s>.csv`): over 66 cells, 54 vary by 2 points or less and 65 by 5 or less. White-box cells are nearly deterministic (vggface2, the AT model and the 75 % point: at most 1.5 points). Transfer cells move more, up to 6.5 points (ArcFace MI + DI dodging at 16/255: 62.0 / 68.5 / 67.0 %). For ArcFace MI + DI, PGD seed 0 was the lowest of the three in all four cells (impersonation at 16/255: 36.0 / 38.5 / 38.5 %), so the tables slightly understate that attack.
- **The three samples are not independent.** They are drawn from the same ~490 eligible pairs, so two seeds share about 80 of their 200 pairs. The seed range is a lower bound on the sampling spread, not a confidence interval.

## Threats to validity

What a reviewer should discount, from the code and data as they are:

- **Sample size and seeds.** 200 pairs per cell, one PGD run with one random start (seed 0). Intervals: `python report.py`. Differences inside the intervals are not findings unless a paired test (`report.py A B`) supports them.
- **Which pairs.** `attack.py` attacks a seeded random sample (seed 0) of the correctly decided test pairs. Earlier versions took the first 200 in LFW file order, which is alphabetical by name (genuine test pair 200 is Jacques Chirac); `--sample first` still does, and reproduces those files byte for byte. Re-running every table on the random sample moved 166 of 186 cells by less than 5 points; the largest moves were plain PGD transfer to ArcFace (impersonation at 16/255: 12.5 -> 23.0 %) and the fine-tuned model (impersonation at 8/255: 20.0 -> 27.0 %). The attempt 1 and 2 rows are still on the old pairs. Two more sample seeds for the headline cells move them by at most 8.5 points and change no paired finding (see *Stability across pair samples*); the other cells have one sample only. Pairs also share identities, so the intervals are somewhat too narrow. `scores.py` attacks a seeded random sample (`--n`) or all 1,000 test pairs.
- **Operating point.** A success rate from `attack.py` is tied to each model's own threshold and to the pairs that model decides correctly. Models with different thresholds (vggface2 0.41, the `-at` model 0.56) are therefore compared at different operating points. `scores.py` + `operating_points.py` compare at equal clean TAR.
- **Calibration of the `-at` threshold.** It is set on the held-out every-5th train pairs: 220 impostor pairs, so "1 % FAR" means "2 impostors above the threshold" (`threshold_at_far` keeps scores strictly above index `int(0.01 * 220) = 2`). The test FAR it produced, 2.0 % (10/500, 95 % CI [1.1, 3.6 %]), is consistent with that noise. A bootstrap of the calibration pairs puts its test operating point anywhere in TAR 78-90 % / FAR 1.4-6 % (`results/baseline_facenet-vggface2-at.json`, key `bootstrap_95`), against 99.0-99.2 % / 1.0-2.4 % for the undefended model. Base models use all 1,100 train impostors (11 above the threshold). Attack success rates depend on the threshold too, so the AT attack cells carry this calibration uncertainty on top of their Wilson intervals; the matched-TAR comparison (`operating_points.py`) avoids it.
- **Float images.** Attacks return float images; a real probe is an 8-bit file. LFW pixels are on the 8-bit grid and every budget is a whole number of levels, so rounding stays inside the eps ball (`attack.py --quantize`, checked by an assert). Rounding changed 6 of 4,800 decisions on white-box vggface2 and the AT model and 1 of 1,200 on the strongest ArcFace transfer attack (all McNemar p >= 0.25; files `*_q8.csv`). The float results stand.
- **Preprocessing.** Fixed 128 x 128 crop, no alignment (see the shortcut in `common.py`). eps is measured on that crop; each model resizes it (160 x 160 FaceNet, 112 x 112 ArcFace), so the perturbation the network sees is the bilinear resample of an eps-bounded one.
- **Overlap with pre-training data.** Not checked: LFW test identities may appear in VGGFace2, CASIA-WebFace or WebFace600K. This affects clean accuracy more than the attack comparisons, which share the same pairs.
- **Multiple comparisons.** This README quotes about 95 paired p-values. A Bonferroni bar over all of them is 0.05 / 95 = 5e-4. Every headline finding clears it: white-box breaks, MI + DI over PGD on ArcFace, the ensemble with MI + DI over one surrogate, BPDA over naive JPEG, the AT model over the original, the 75 % dial point over JPEG 10 at 8/255, the 50 % surrogate's dodging transfer, the AT gain at 2/255 at matched TAR (p = 1e-18), and the robust ensemble's impersonation gain at 16/255 on 2 of 3 pair samples (p = 0.0002 each). The following are only nominal (5e-4 < p < 0.05) and should be read as suggestive: the MI-alone gains on casia, single-surrogate MI + DI over the plain PGD ensemble on ArcFace impersonation (p = 0.041), the 50 % surrogate's impersonation gain (p = 0.0009), the dial over JPEG at 4/255 (p = 0.023), the PGD-100 gains on the defended models, and the Square-attack cells at 4/255 on the AT model (p = 0.002; the conclusion rests on 0 pairs found by Square only, in every cell).
- **One black-box target, also used for selection.** The strongest transfer attack was picked by comparing variants on ArcFace, so its 62.0 % may be optimistic and may not carry over to other models. [A test on three unseen models](docs/plan-unseen-targets.md) is planned in detail but has not been run.
- **One dataset.** LFW only, at 1 % FAR. Operational face verification is evaluated at much lower FAR (e.g. 0.1 % or below), which LFW's 500 test impostor pairs cannot resolve.

## Roadmap

Minimal version:
- [x] Baseline verifiers and thresholds
- [x] White-box PGD, dodging and impersonation
- [x] Transfer attack, with an ensemble surrogate
- [x] Uncertainty for every result: Wilson intervals, per-pair outputs, exact paired tests (`report.py`)
- [x] Better transfer, first step: momentum (MI-FGSM) and input diversity (DI), ablated on the same pairs
- [x] Better transfer, second step: DI alone and MI + DI on the two-surrogate ensemble against ArcFace (50 % impersonation at 16/255)
- [x] Slightly robust surrogates: the dial's 50 % point transfers best (dodging on ArcFace 18 -> 68.5 % at 16/255 with plain PGD; with casia and MI + DI, 62 % impersonation)
- [ ] Test the frozen transfer attacks on three unseen models: loaders, clean baselines and analysis script ready, attacks not run ([docs/plan-unseen-targets.md](docs/plan-unseen-targets.md))
- [ ] Better transfer, next: compare with Sibling-Attack / DPA ideas
- [x] Robustness at matched clean TAR (`scores.py`, `operating_points.py`)
- [x] Attack a seeded random pair sample instead of the alphabetical first 200 (`--sample`, `--seed`)
- [x] Repeat the headline cells over 3 pair-sample seeds (`--seed 1`, `--seed 2`)
- [x] Repeat over PGD random-start seeds too (`--pgd-seed`): at most 6.5 points, no finding changes
- [x] One defense (JPEG re-encoding at quality 75 / 30 / 10), clean accuracy cost
- [x] Adaptive attack against that defense (BPDA, Athalye et al. 2018)
- [x] Adversarial fine-tuning (Madry et al. 2017) on 1,760 fixed pairs: robust or accurate, not both
- [x] Adversarial fine-tuning on 4,912 identity-labelled photos: survives the adaptive attack, costs 16.6 points of TAR at its own threshold (22.2 at an equal 1 % test FAR)
- [x] Robustness dial without retraining (WiSE-FT weight interpolation): at equal clean cost it beats JPEG 10 + BPDA
- [ ] Larger training set (e.g. CASIA-WebFace) to cut the clean-accuracy cost
- [x] Technical report ([docs/report.md](docs/report.md)), with figures (`figures.py`)

Full version:
- [ ] Face morphing attack and a simple morphing attack detector
- [x] Adversarial eyeglasses patch, digital version (Sharif et al. 2016): 94.5 % white-box impersonation, no transfer
- [ ] Physically printable eyeglasses (smoothness and printability terms, real photos)
- [ ] Prompt injection hidden in an ID document image, against a VLM-based KYC check

Technical report (the argument and headline numbers in paper form): [docs/report.md](docs/report.md). Background: [docs/state-of-the-art.md](docs/state-of-the-art.md).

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
- Wortsman et al. *Robust Fine-Tuning of Zero-Shot Models.* CVPR 2022, [arXiv:2109.01903](https://arxiv.org/abs/2109.01903) (WiSE-FT, weight interpolation).
- Springer, Mitchell, Kenyon. *A Little Robustness Goes a Long Way: Leveraging Robust Features for Targeted Transfer Attacks.* NeurIPS 2021, [arXiv:2106.02105](https://arxiv.org/abs/2106.02105) (slightly robust surrogates).
- Andriushchenko, Croce, Flammarion, Hein. *Square Attack: a query-efficient black-box adversarial attack via random search.* ECCV 2020, [arXiv:1912.00049](https://arxiv.org/abs/1912.00049).
- McNemar. *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.* Psychometrika 12(2), 1947 (paired test).
