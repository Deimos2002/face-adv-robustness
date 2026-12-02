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

## Roadmap

Minimal version:
- [x] Baseline verifiers and thresholds
- [x] White-box PGD, dodging and impersonation
- [x] Transfer attack, with an ensemble surrogate
- [ ] Better transfer: momentum (MI-FGSM) and input diversity (DI), then compare with Sibling-Attack / DPA ideas
- [ ] One defense (JPEG compression or adversarial fine-tuning), clean accuracy cost
- [ ] Adaptive attack against that defense (BPDA / EOT, Athalye et al. 2018)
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
