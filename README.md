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
```

Each attack run writes `results/attack_<surrogates>_to_<target>.csv` and prints a markdown table.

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

**Reading:** white-box PGD breaks the verifier with an invisible 4/255 budget. Transfer drops with distance from the surrogate: same architecture keeps most of the attack, a different architecture (ArcFace) stops most of it. Ensembling two surrogates nearly doubles impersonation transfer to ArcFace at 16/255 (12.5 % -> 23.5 %). Dodging transfers better than impersonation: pushing a face away from one identity is easier than pulling it towards a precise target. Random noise of the same size flips at most 7.5 % of decisions (casia dodging at 16/255) and almost nothing elsewhere, so the success comes from the gradient direction, not the noise level; even ArcFace's small transfer rates (5-13 % impersonation) sit well above its 0 % noise floor. With 200 pairs per cell, rates below ~3 % rest on fewer than 6 pairs.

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

## Roadmap

Minimal version:
- [x] Baseline verifiers and thresholds
- [x] White-box PGD, dodging and impersonation
- [x] Transfer attack, with an ensemble surrogate
- [ ] Better transfer: momentum (MI-FGSM) and input diversity (DI), then compare with Sibling-Attack / DPA ideas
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
