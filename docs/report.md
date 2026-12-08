# Adversarial robustness of open-source face verification on LFW: attacks, transfer, and what defenses buy against an adaptive attacker

Technical report, December 2026. Code, data pointers and every result file: this repository. [results.md](results.md) holds the full tables; this report gives the argument and the numbers that carry it.

## Abstract

We measure how small L-inf pixel perturbations affect three open-source face verifiers (two FaceNet models trained on different data, and an ArcFace ResNet-50) on LFW pairs at a 1 % false accept rate. White-box PGD flips every correctly decided pair at 4/255 for both goals, impersonation and dodging. Transfer to a model the attacker never queries depends on the attacker more than on the target. Plain PGD from one FaceNet reaches 23.0 % impersonation on ArcFace at 16/255. Adding momentum and input diversity raises that to 36.0 % (paired McNemar p = 6e-6), and dodging to 62 %; on a two-model ensemble they reach 50.0 % and 76.5 %, and 62.0 % and 85.0 % when one ensemble member is a half-robust weight average of the surrogate and its adversarially fine-tuned version. We then evaluate defenses against attackers who know them. JPEG re-encoding at quality 10 looks strong against a naive attacker (26 % impersonation at 8/255) and falls to 88.5 % under BPDA. Adversarial fine-tuning on 937 identities is the only defense that holds (27 % at 8/255), at a clean cost larger than its calibrated threshold suggests: 77.0 % TAR at an equal 1 % FAR against 99.2 % undefended. Interpolating the weights of the original and fine-tuned models (WiSE-FT) gives a dial with no retraining. At the same clean cost as JPEG 10 (90 % TAR at 1 % FAR), the 75 % point lets through 61 % of impersonations at 8/255 against 88 % for JPEG 10 under BPDA (p = 5e-13). Both fine-tuned models, however, reject most genuine pairs when a plain black eyeglass frame is drawn on the probe: at 1 % clean FAR the 75 % point accepts 12.8 % and the fully fine-tuned model 5.8 %, against 76.2 % undefended and 42.0 % for JPEG 10. The gap to the undefended model disappears at an equal 75 % clean TAR, so the cause is lost score margin rather than a larger reaction to the frame. Every rate comes with a Wilson interval, every comparison with an exact paired test, and the headline cells are repeated over three pair samples and three PGD seeds.

## 1. Introduction

Face verification decides whether two photos show the same person by thresholding the cosine similarity of their embeddings. An attacker who can change the probe image by a few intensity levels per pixel can try two things: get a genuine pair rejected (*dodging*) or an impostor pair accepted (*impersonation*). The second is the access-control threat.

The question has three parts:

1. How easy is the attack when the attacker has the model?
2. Does it still work on a model the attacker has never queried?
3. What does a defense buy once the attacker knows about it?

The answers in the literature are mostly known for image classifiers (Madry et al. 2017; Athalye et al. 2018; Dong et al. 2018; Xie et al. 2019) and for face recognition benchmarks such as RobFR (Yang et al. 2020). This report re-measures them on a small, fully reproducible setup, with the statistics needed to separate findings from noise.

**Contributions.**
- A white-box, transfer and defense evaluation of three open-source verifiers on LFW, with a random-noise control in every cell.
- An ablation of two transfer boosters (MI, DI) on the same pairs, showing that input diversity carries most of the gain, that boosters beat a second surrogate model, and that the two add up (50 % impersonation transfer to ArcFace at 16/255).
- A demonstration of the obfuscated-gradient failure of JPEG re-encoding on face verification, and a defense (adversarial fine-tuning) that survives the adaptive attack, with its clean cost measured at equal FAR and with calibration uncertainty.
- A matched-operating-point analysis that separates real robustness from a stricter threshold.
- A digital eyeglasses-patch attack, and the finding that L-inf adversarial fine-tuning removes the score margin that lets the original model tolerate plain dark glasses, with controls at matched operating points.
- A weight-interpolation robustness dial that dominates JPEG at equal clean cost, and whose middle point is the best plain-PGD transfer surrogate.
- An evaluation protocol whose own robustness is checked: random pair samples, three pair seeds, three PGD seeds, PGD-100/200, Square-attack and transfer masking checks, and a calibration bootstrap.

## 2. Setup

### 2.1 Models and data

| Name | Architecture | Training data | Role |
|---|---|---|---|
| `facenet-vggface2` | InceptionResnetV1 | VGGFace2 | surrogate and white-box target |
| `facenet-casia` | InceptionResnetV1 | CASIA-WebFace | transfer target (same architecture, other data) |
| `arcface-r50` | ResNet-50, ArcFace loss (InsightFace ONNX) | WebFace600K | black-box transfer target, no gradients |
| `facenet-vggface2-jpeg<q>` | JPEG re-encoding at quality q, then vggface2 | | input-transformation defense |
| `facenet-vggface2-at` | vggface2 adversarially fine-tuned | 4,912 LFW photos of 937 people | adversarial-training defense |
| `facenet-vggface2-at<pct>` | weights pct % of the way from vggface2 to -at | | robustness dial |

Data: LFW through scikit-learn, a fixed 128 x 128 crop, no alignment. Thresholds are set at 1 % FAR on the LFW train pairs (the adversarially trained models on a held-out fifth of them, 220 impostor pairs, because they saw the rest during training). Attacks run on the 1,000 LFW test pairs. The adversarially trained model never saw any identity that appears in a test or calibration pair.

### 2.2 Attacks

- **PGD** (Madry et al. 2017): 20 steps, step size 2.5 eps / 20, random start, projection onto the L-inf ball of radius eps in [0, 1] pixel space. The attacker perturbs the probe `a`; the enrolled reference `b` stays clean. The loss is the cosine similarity, pushed down for dodging and up for impersonation.
- **Transfer:** PGD on one or two surrogate FaceNets, success measured on the target.
- **Boosters:** momentum (MI-FGSM, Dong et al. 2018, decay 1.0) and input diversity (DI, Xie et al. 2019: random resize to [0.9, 1] x 128 and zero-pad, probability 0.5). Both are options of the same `pgd()`, so only the booster changes between rows.
- **Adaptive attack on JPEG:** BPDA (Athalye et al. 2018), real JPEG on the forward pass and identity on the backward pass.

### 2.3 Protocol

- **Pairs:** for each model and goal, the attack targets 200 pairs drawn at random (fixed seed) from the test pairs that the target decides correctly. A success therefore means the attack flipped the target's own decision.
- **Budgets:** eps from 1/255 to 16/255.
- **Control:** every cell also reports the same pairs perturbed by random +-eps noise, the same L-inf size as a saturated PGD perturbation with no gradient behind it.
- **Statistics:** 95 % Wilson intervals (Wilson 1927; Brown et al. 2001) on every rate. Two attacks on the same target attack the same pairs, so comparisons use the exact McNemar test on the pairs where the attacks disagree (McNemar 1947).

## 3. Attacks

### 3.1 White-box

PGD on `facenet-vggface2` against itself flips 100 % of decisions in both goals at 4/255, a change invisible to a human. At 2/255 it already reaches 84.5 % impersonation and 85.5 % dodging; at 1/255, 30.5 % and 27.0 %. Random noise of the same size flips at most 1.5 % of decisions.

### 3.2 Transfer

| Impersonation success | 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| vggface2 -> casia (same architecture) | 23.5 % | 47.0 % | 61.5 % |
| vggface2 -> arcface (other architecture) | 6.0 % | 12.0 % | 23.0 % [17.7, 29.3] |
| vggface2 + casia -> arcface (ensemble) | 11.0 % | 19.5 % | 29.5 % |

Transfer falls with the distance between surrogate and target. With plain PGD, a different architecture stops most of the attack: 23.0 % impersonation on ArcFace at 16/255, against ArcFace's noise floor of at most 0.5 %. A second surrogate helps (19.5 % against 12.0 % at 8/255, p = 6e-5).

### 3.3 Transfer boosters

On casia, same pairs, impersonation at 4 / 8 / 16 /255:

| Attack | 4/255 | 8/255 | 16/255 |
|---|---|---|---|
| PGD | 23.5 % | 47.0 % [40.2, 53.9] | 61.5 % |
| MI | 27.5 % (p = 0.039) | 54.0 % (p = 0.007) | 59.0 % (p = 0.44) |
| DI | 29.0 % (p = 0.001) | 54.5 % (p = 0.0007) | **75.5 %** (p = 6e-8) |
| MI + DI | **31.0 %** (p = 0.0003) | **61.0 %** [54.1, 67.5] (p = 8e-9) | 73.0 % (p = 0.0003) |

p: exact McNemar against PGD on the same pairs.

Input diversity carries most of the gain. Momentum alone helps a little at small budgets and not at 16/255; on an earlier, alphabetical pair sample its gain was not significant at all, so the momentum effect is small and sample-dependent. MI + DI is the best attack at 4-8/255.

On ArcFace, MI + DI from the single vggface2 surrogate:

| facenet-vggface2 -> arcface-r50 | Imp. 8/255 | Imp. 16/255 | Dodg. 8/255 | Dodg. 16/255 |
|---|---|---|---|---|
| PGD | 12.0 % | 23.0 % | 8.5 % | 18.0 % |
| MI + DI | **22.5 %** | **36.0 %** [29.7, 42.9] | **24.0 %** | **62.0 %** |
| McNemar p, PGD vs MI + DI | 6e-6 | 6e-6 | 9e-10 | 7e-27 |
| Two-surrogate ensemble, PGD | 19.5 % | 29.5 % | 10.5 % | 33.0 % |
| DI alone | 17.0 % | 31.5 % | 13.5 % | 40.0 % |
| **Two-surrogate ensemble, MI + DI** | **32.5 %** | **50.0 %** [43.1, 56.9] | **36.0 %** | **76.5 %** |
| McNemar p, MI + DI vs ensemble MI + DI | 9e-5 | 8e-6 | 7e-5 | 4e-7 |

One surrogate with boosters beats two surrogates without them: clearly for dodging (p <= 5e-7), weakly for impersonation (p = 0.18 at 8/255, 0.041 at 16/255). The earlier conclusion "a different architecture stops most of the attack" is a statement about plain PGD, not about a competent transfer attacker. On ArcFace, unlike on casia, momentum adds clearly on top of DI (dodging at 16/255: 40.0 -> 62.0 %, p = 1e-10). Boosters and a second surrogate add up: MI + DI on the ensemble lets half of all impostor pairs through at 16/255 (50.0 %), and three quarters of genuine pairs are rejected (76.5 %).

![Impersonation transfer to ArcFace by budget](figures/transfer_arcface.svg)

*Figure 1. Impersonation success on ArcFace (black box) against the L-inf budget, same 200 pairs per point. Boosted and dial-surrogate runs were made at 8 and 16/255 only (CPU-bound target); the dial surrogates are in section 4.7.*

### 3.4 An eyeglasses patch

A digital version of the eyeglasses attack of Sharif et al. (2016): PGD-100 restricted to a fixed eyeglass-frame mask covering 6.5 % of the crop, with any colour allowed inside it.

| Glasses frame, PGD-100 | Imp. 16/255 | 32/255 | 64/255 | any colour (255) | Dodg. 16/255 | 32/255 | 64/255 | 255 |
|---|---|---|---|---|---|---|---|---|
| vggface2 -> vggface2 (white-box) | 43.0 % | 76.0 % | 88.0 % | **94.5 %** | 55.5 % | 92.0 % | 98.5 % | 100 % |
| 50 % dial point (white-box) | 13.0 % | 29.0 % | 53.5 % | 69.5 % | 30.0 % | 75.0 % | 98.0 % | 100 % |
| 75 % dial point (white-box) | 7.5 % | 21.0 % | 41.0 % | 62.5 % | 19.5 % | 63.5 % | 95.0 % | 100 % |
| vggface2-at -> vggface2-at (white-box) | 5.5 % | 11.0 % | 27.0 % | **49.5 %** | 25.5 % | 64.0 % | 93.0 % | 100 % |
| vggface2 -> casia (transfer) | 3.5 % | 7.5 % | 7.5 % | 3.0 % | 14.0 % | 29.0 % | 42.5 % | 57.5 % |
| vggface2 -> arcface (transfer) | - | - | 0.5 % | 0 % | - | - | 0.5 % | 0.5 % |
| vggface2 -> arcface, MI + DI | - | - | 1.0 % | 0 % | - | - | 0.5 % | 1.0 % |

A frame alone controls the undefended model (94.5 % impersonation). The L-inf fine-tuned model resists it partly (49.5 %) without ever seeing a patch in training, but a random full-contrast frame alone rejects 60.5 % of its genuine pairs. Along the dial the two move together: impersonation with an unbounded frame falls from 94.5 to 69.5, 62.5 and 49.5 % (0, 50, 75, 100 %), while random frames reject 3.5, 26.0, 38.0 and 60.5 % of genuine pairs. The patch does not transfer: at most 7.5 % impersonation on casia and nothing on ArcFace, even with MI + DI. So against the black-box target, the L-inf perturbation with boosters is the much stronger threat; the patch matters when the attacker has the model.

## 4. Defenses

### 4.1 JPEG re-encoding, and the adaptive attack

Every input is JPEG re-encoded before `facenet-vggface2` (Guo et al. 2018), each quality with its own threshold.

| Impersonation success | 2/255 | 4/255 | 8/255 | 16/255 |
|---|---|---|---|---|
| No defense | 84.5 % | 100 % | 100 % | 100 % |
| JPEG 75, naive / BPDA | 67.0 / 67.5 % | 98.0 / 98.5 % | 100 / 100 % | 100 / 100 % |
| JPEG 30, naive / BPDA | 26.5 / 31.0 % | 79.5 / 90.0 % | 99.5 / 100 % | 100 / 100 % |
| JPEG 10, naive / BPDA | 3.0 / 8.5 % | 11.5 / **30.0 %** | 26.0 / **88.5 %** | 64.0 / **99.5 %** |

Mild JPEG is nearly free on clean data and is not a defense. JPEG 10 looks like one against the naive attacker, and the adaptive attacker takes it back: on the same pairs at 8/255, BPDA flips 125 pairs the naive attack missed and the naive attack flips none that BPDA missed (p = 5e-38). The protection came from the attacker not knowing the defense. This is the obfuscated-gradients result of Athalye et al. (2018), reproduced on face verification.

### 4.2 Adversarial fine-tuning

`train_at.py` fine-tunes `facenet-vggface2` (Madry et al. 2017) on LFW people absent from every evaluation and calibration pair: 4,912 photos of 937 people, 4,000 fresh pairs per epoch, PGD-5 at 8/255 for the worst-case probe. Two earlier attempts on a fixed pair list either broke calibration (26 % test FAR) or lost the robustness; [results.md](results.md) keeps their numbers.

White-box PGD is already the adaptive attack here, since nothing is hidden. Impersonation success at 2 / 4 / 8 / 16 /255 is 4.5 / 9.5 / **27.0 %** [21.3, 33.5] / 71.5 %, against 84.5 / 100 / 100 / 100 % undefended. Dodging is defended much less: 89.0 % at 8/255.

**Masking checks** (Athalye et al. 2018; Carlini et al. 2019): transfer from the original model reaches at most 5 % impersonation, far below white-box; PGD-100 adds at most 1.5 points up to 8/255. At 16/255 it adds 5.5 points (71.5 -> 77.0 %, 11 pairs gained, 0 lost, p = 0.001), so PGD-20 has not fully converged at that budget and the PGD-20 16/255 cell is a lower bound. PGD-200 gives exactly the PGD-100 rates (77.0 % at 16/255), so the attack has converged there. An attack that kept improving with more steps is the opposite of masking. A gradient-free Square attack with 5,000 queries (Andriushchenko et al. 2020) stays below PGD-20 in every cell on both the fine-tuned model and the 75 % dial point, and breaks no pair that PGD-20 missed; masked gradients would show the opposite.

### 4.3 The clean cost, measured honestly

The fine-tuned model's threshold is set on 220 impostor pairs, so "1 % FAR" rests on 2 pairs. Three measurements beyond the calibrated TAR:

| Model | TAR at own threshold | 95 % calibration bootstrap, TAR / FAR | Test AUC | TAR at equal 1 % test FAR |
|---|---|---|---|---|
| No defense | 99.2 % | 99.0-99.2 % / 1.0-2.4 % | 0.9985 | 99.2 % |
| Adversarially fine-tuned | 82.6 % | 78.2-90.0 % / 1.4-6.0 % | 0.9823 | **77.0 %** |
| JPEG 10 | 93.2 % | 90.4-95.6 % / 1.2-1.8 % | 0.9960 | 89.6 % |

The bootstrap resamples the calibration pairs 1,000 times and refits the threshold; the equal-FAR TAR uses a threshold fit on the test pairs, which is a comparison, not a deployable calibration. At the same impostor rate the fine-tuned model rejects nearly one genuine user in four, not one in six.

### 4.4 Robustness at matched clean TAR

A stricter threshold makes impersonation harder by itself, and the fine-tuned model's threshold is stricter (0.56 against 0.41). `scores.py` saves the clean and attacked similarity of every pair for both models (all 500 genuine and 500 impostor test pairs below); `operating_points.py` then applies any threshold to the same attacked scores.

| Model, threshold | Clean TAR / FAR | Adv. FAR 2/255 | 4/255 | 8/255 |
|---|---|---|---|---|
| vggface2, calibrated | 99.2 % / 1.8 % | 83.4 % [79.9, 86.4] | 100 % | 100 % |
| vggface2, raised to 75 % TAR | 75 % / 0 % | 18.4 % [15.2, 22.0] | 83.8 % [80.3, 86.8] | 100 % [99.2, 100] |
| fine-tuned, at 75 % TAR | 75 % / 1.0 % | 3.8 % [2.4, 5.9] | 8.8 % [6.6, 11.6] | 21.0 % [17.7, 24.8] |
| fine-tuned, lowered to 95 % TAR | 95 % / 9.2 % | 16.8 % | 25.4 % | 54.8 % |

At 2/255 the stricter threshold explains most of the gain: raising the undefended model's threshold alone cuts impersonation from 83.4 % to 18.4 %. The rest is real: at the same clean TAR the fine-tuned model reaches 3.8 %, and on the shared impostor pairs 77 break only the undefended model against 4 only the fine-tuned one (p = 1e-18). An earlier 100-pair sample could not separate the two (intervals overlapped). From 4/255 up the gap is large (8/255: 100 % against 21.0 %). There is no threshold at which the fine-tuned model is both accurate and robust: to accept 95 % of genuine pairs it must accept 9.2 % of impostors, and its adversarial FAR at 8/255 rises to 54.8 %.

### 4.5 A robustness dial without retraining

WiSE-FT (Wortsman et al. 2022) interpolates the weights of a model and its fine-tuned version. `facenet-vggface2-at<pct>` loads every float tensor `pct` % of the way from the original model to the fine-tuned one; each point is calibrated like the fine-tuned model and attacked white-box.

| Weights -> fine-tuned | TAR at equal 1 % test FAR | Imp. 2/255 | 4/255 | 8/255 | Dodg. 4/255 |
|---|---|---|---|---|---|
| 0 % | 99.2 % | 84.5 % | 100 % | 100 % | 100 % |
| 25 % | 98.2 % | 47.5 % | 95.0 % | 100 % | 96.5 % |
| 50 % | 95.2 % | 12.5 % | 48.0 % | 94.5 % | 82.5 % |
| **75 %** | **90.0 %** | 6.0 % | 21.0 % | **61.5 %** [54.6, 68.0] | 53.0 % |
| 90 % | 82.4 % | 4.5 % | 13.0 % | 39.5 % | 46.5 % |
| 100 % | 77.0 % | 4.5 % | 9.5 % | 27.0 % | 50.5 % |
| JPEG 10, BPDA | **89.6 %** | 8.5 % | 30.0 % | **88.5 %** [83.3, 92.2] | 71.0 % |

At the same clean cost, the 75 % point beats JPEG 10 against an attacker who knows each defense. On the 196 impostor pairs both attacked, impersonation at 8/255 is 61.2 % against 88.3 % (57 pairs broken only under JPEG, 4 only under the dial; p = 5e-13), at 4/255 20.4 % against 28.6 % (p = 0.023); dodging at 4/255 is 51.0 % against 69.8 % (p = 7e-6). The same masking checks pass on the 75 % point (PGD-100 within 1.5 points up to 8/255; transfer at most 8.5 %).

![Clean TAR against impersonation at 8/255 along the dial](figures/dial.svg)

*Figure 2. Each blue point is a dial setting (% of the way from the original to the fine-tuned weights), each calibrated and attacked white-box; the orange square is JPEG 10 under BPDA. Down and to the right is better.*

The dial is strongly non-linear. Halfway costs 4 TAR points and removes most small-budget attacks (2/255: 84.5 -> 12.5 %) but almost none at 8/255 (94.5 %). The last quarter costs 13 TAR points and halves impersonation at 8/255. Dodging robustness stops improving from 75 % on, while impersonation keeps falling: at every point the fine-tuning protects the access-control direction far more than the evasion one.

### 4.6 A hidden cost: plain glasses

The patch experiment (section 3.4) hinted that the fine-tuned model is fragile to occlusion. With no attack at all, a plain eyeglass frame drawn on every test probe (the reference stays clean) gives:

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

At its own threshold the fine-tuned model rejects 92 % of genuine pairs with a black frame (85 % on a second training seed), and the 75 % dial point rejects 82 %. ArcFace is barely affected. Impostor acceptance does not rise, so this is a usability cost rather than a security hole, but the usual clean-accuracy-plus-robustness evaluation does not see it.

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

The two controls give different answers, and both matter. At an equal 1 % clean FAR the gap remains (5.8 and 7.2 % for the two fine-tuned seeds against 76.2 % undefended), and AUC agrees. At an equal 75 % clean TAR it disappears (5.2 and 6.6 % against 7.4 %): made that strict, the undefended model fails on the frame too. The frame moves genuine pairs about as far down the clean genuine score distribution in both models; what fine-tuning removes is the margin between genuine and impostor scores that lets the undefended model absorb the shift. JPEG 10 keeps more of that margin than the 75 % dial point at the same clean cost (42.0 against 12.8 % at 1 % clean FAR), which counts against the dial in section 4.5. The frame is digital and at one fixed position, so the exact numbers are rough.

**Fix attempts.** Repeating the fine-tuning with a random-colour frame on some training probes (`train_at.py --occlude`), two training seeds per setting:

| Seed 0 / 1 | AT | AT + frames on 50 % | AT + frames on 20 % |
|---|---|---|---|
| TAR at equal 1 % test FAR | 77.0 / 76.6 % | 88.2 / 90.0 % | 73.0 / 74.2 % |
| TAR with a black frame, at 1 % clean FAR | 5.8 / 7.2 % | 40.0 / 60.6 % | 14.8 / 14.6 % |
| White-box impersonation, 8/255 | 27.0 / 32.0 % | 49.0 / 80.0 % | 30.0 / 28.0 % |
| Adversarial glasses, impersonation at 255 | 49.5 % / not run | 29.5 / 48.0 % | 37.5 / 35.5 % |
| Random +-8/255 noise, genuine pairs rejected | 0.5 / 0.5 % | 32.5 / 4.5 % | 1.0 / 0.5 % |

Frames on half of the probes improve clean accuracy and tolerance to glasses on both seeds, but give up much of the L-inf robustness, by an amount that varies by 31 points between seeds. The seed-0 gains against adversarial glasses and its noise sensitivity mostly do not repeat. Frames on 20 % keep the L-inf robustness on both seeds and about double the black-frame TAR at equal FAR, which is still a failure. No setting gives both kinds of robustness; that problem is open.

### 4.7 The dial points as transfer surrogates

A slightly robust model can be a better transfer surrogate than a standard one (Springer et al. 2021, for classifiers). Using each dial point as the plain-PGD surrogate against ArcFace, on the same pairs:

| Surrogate -> arcface-r50, PGD | Imp. 8/255 | Imp. 16/255 | Dodg. 8/255 | Dodg. 16/255 |
|---|---|---|---|---|
| 0 % | 12.0 % | 23.0 % | 8.5 % | 18.0 % |
| 25 % | 17.5 % | 27.5 % | 17.0 % | 48.0 % |
| 40 % | 19.0 % | 32.0 % | 18.5 % | 57.5 % |
| **50 %** | 17.0 % | **32.0 %** (p = 0.0009) | 15.0 % | **68.5 %** (p = 2e-29) |
| 60 % | 15.0 % | 32.0 % | 14.5 % | 65.5 % |
| 75 % | 11.0 % | 24.0 % | 7.5 % | 52.0 % |
| 100 % | 6.0 % | 13.5 % | 4.0 % | 28.0 % |

![Transfer to ArcFace along the dial](figures/dial_surrogate.svg)

*Figure 3. Plain PGD at 16/255 from each dial point to ArcFace, same 200 pairs per point.*

Transfer peaks halfway, in an inverted U (figure 3). The 50 % surrogate, with no booster, matches MI + DI from the original model on dodging (68.5 against 62.0 % at 16/255, p = 0.079) and comes close on impersonation (32.0 against 36.0 %, p = 0.18). The fully robust model transfers worse than the original for impersonation. The dodging gain repeats on pair seeds 1 and 2 (65.0 and 63.5 % against 23.0 and 20.5 %, p <= 2e-24), and the impersonation gain at 16/255 too (p = 0.0023 and 4e-5). Combined with MI + DI in the two-surrogate ensemble (50 % point + casia), it gives the strongest transfer attack in this study: 62.0 % impersonation and 85.0 % dodging on ArcFace at 16/255, against 50.0 and 76.5 % with the original model in the ensemble (p = 0.0002 and 0.0033); at 8/255 it gains nothing. Over three pair samples the impersonation gain at 16/255 is +12.0, +4.5 and +11.5 points (p = 0.0002, 0.15, 0.0002), and the attack reaches 56-64 % impersonation and 81-85 % dodging; at 8/255 it loses a little dodging on every sample. The same weight average that a defender uses to buy robustness cheaply gives an attacker a better surrogate for free.

## 5. How robust is the evaluation itself?

- **Pair sample.** The first version attacked the first 200 eligible pairs in file order, which is alphabetical by name. Moving to a random sample changed 166 of 186 cells by less than 5 points; the largest move was plain PGD transfer to ArcFace (12.5 -> 23.0 % impersonation at 16/255), which shrank the apparent booster gain from 2.5x to 1.6x.
- **Three pair samples.** The headline runs on pair seeds 0, 1, 2: 55 of 64 cells vary by 5 points or less, the largest range is 8.5 points, and every paired finding holds on every seed (MI + DI over PGD p <= 0.012; BPDA over naive p <= 3e-36). The samples share about 80 of their 200 pairs, so this range is a lower bound on sampling spread.
- **Three PGD seeds** on fixed pairs: 54 of 66 cells vary by 2 points or less, at most 6.5 (a transfer cell). White-box cells are nearly deterministic.
- **Masking checks** pass for the fine-tuned model and the 75 % dial point (section 4.2, 4.5).
- **8-bit rounding** of the adversarial images changes 7 of 6,000 decisions (section 6).

## 6. Threats to validity

- **One dataset at one operating point.** LFW, 1 % FAR. Deployed systems run at 0.1 % FAR or below, which LFW's 500 test impostor pairs cannot resolve.
- **One black-box target, also used for selection.** The strongest transfer attack (section 4.7) was picked by its results on ArcFace, so its rates may be optimistic and may not carry over to other models. A test on three unseen models is [planned](plan-unseen-targets.md) but has not been run.
- **Pairs share identities,** so the Wilson intervals, which assume independent pairs, are somewhat too narrow.
- **Calibration of the fine-tuned models** rests on 220 impostor pairs (section 4.3). Their attack success rates carry this uncertainty on top of the Wilson intervals; the matched-TAR comparison avoids it.
- **Few fine-tuned models.** Plain AT on two training seeds (clean TAR at equal FAR 77.0 and 76.6 %; impersonation at 8/255 27.0 and 32.0 %), and the two occlusion variants on two each. The 50 % variant differs by 31 points of impersonation at 8/255 between its seeds, so single-run differences of that kind should not be trusted. Attempts 1 and 2 were evaluated on the old pair order and their models overwritten.
- **Float images.** Attacks return floats, a real probe is 8-bit. Rounding to the 8-bit grid (which stays inside the eps ball, since LFW pixels and the budgets are on it) changed 7 of 6,000 decisions across white-box, AT and ArcFace-transfer runs, so the results stand.
- **Preprocessing.** No face alignment. ArcFace sees a crop it was not trained on, which may lower its clean accuracy and change transfer rates.
- **Pre-training overlap** with LFW identities was not checked; it affects clean accuracy more than the paired attack comparisons.
- **Multiple comparisons.** About 95 paired tests are reported in [results.md](results.md). A Bonferroni bar over all of them is 5e-4; every conclusion in this report clears it except those stated as weak, and the 50 % surrogate's impersonation gain (p = 0.0009), which is just above it.

## 7. Related work

Transfer attacks on face recognition beyond MI and DI include Sibling-Attack (Li et al. 2023) and Diverse Parameters Augmentation (Zhou et al. 2025); RobFR (Yang et al. 2020) benchmarks 15 models and 9 defenses and finds adversarial training the most robust, at a clean-accuracy cost. Adversarial eyeglasses (Sharif et al. 2016) are reproduced digitally in section 3.4; printed ones are out of scope. [docs/state-of-the-art.md](state-of-the-art.md) gives a broader overview.

## 8. Conclusion

A crafted change of 4/255 per pixel controls an undefended FaceNet completely. Against an unseen architecture, plain PGD transfers weakly, but standard boosters raise impersonation transfer to ArcFace to over a third of pairs and dodging to nearly two thirds; with a second surrogate, half of all impostor pairs get through at 16/255, so architecture diversity is not a defense against a competent attacker. A half-robust surrogate, made by the same weight averaging, transfers better than either end of the dial. JPEG re-encoding protects only against attackers who ignore it. Adversarial fine-tuning gives real robustness against impersonation from 4/255, at a clean cost of 22 TAR points at equal FAR with this little training data, and a weight-interpolation dial lets a deployment buy part of that robustness for a fraction of the cost, more cheaply than JPEG. Neither should be deployed as is: at a 1 % FAR both reject most genuine pairs with a dark eyeglass frame, a cost that clean accuracy and adversarial robustness do not show.

**Next steps:** fine-tuning that is robust to occlusion and to L-inf perturbations at once (section 4.6); adversarial training on a large identity-labelled set (e.g. CASIA-WebFace) to cut the clean cost; aligned faces and a second black-box target; a printable eyeglasses patch (the digital one is in section 3.4) and transfer methods for patches; face morphing with a detector.

## Reproducibility

Every number above is in a CSV or JSON under `results/`, written by the scripts in this repository; [reproduce.md](reproduce.md) lists the commands (steps 1-11); `python figures.py` redraws the figures. Hardware: one RTX 4060 laptop GPU, 32 GB RAM; ArcFace runs on CPU. A FaceNet attack run takes 1-3 minutes, an ArcFace run 5-8 minutes. `pytest` runs the unit tests. `python report.py` prints every rate with its Wilson interval; `python report.py A.csv B.csv` runs the paired test between two per-pair files.

## References

- Andriushchenko, Croce, Flammarion, Hein. *Square Attack: a query-efficient black-box adversarial attack via random search.* ECCV 2020.
- Athalye, Carlini, Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018.
- Brown, Cai, DasGupta. *Interval Estimation for a Binomial Proportion.* Statistical Science 16(2), 2001.
- Carlini et al. *On Evaluating Adversarial Robustness.* arXiv:1902.06705, 2019.
- Dong et al. *Boosting Adversarial Attacks with Momentum.* CVPR 2018.
- Guo, Rana, Cisse, van der Maaten. *Countering Adversarial Images using Input Transformations.* ICLR 2018.
- Li et al. *Sibling-Attack: Rethinking Transferable Adversarial Attacks against Face Recognition.* CVPR 2023.
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018 (arXiv 2017).
- McNemar. *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.* Psychometrika 12(2), 1947.
- Sharif et al. *Accessorize to a Crime.* CCS 2016.
- Springer, Mitchell, Kenyon. *A Little Robustness Goes a Long Way: Leveraging Robust Features for Targeted Transfer Attacks.* NeurIPS 2021, [arXiv:2106.02105](https://arxiv.org/abs/2106.02105).
- Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* JASA 22(158), 1927.
- Wortsman et al. *Robust Fine-Tuning of Zero-Shot Models.* CVPR 2022.
- Xie et al. *Improving Transferability of Adversarial Examples with Input Diversity.* CVPR 2019.
- Yang et al. RobFR, a benchmark of adversarial robustness in face recognition. [arXiv:2007.04118](https://arxiv.org/abs/2007.04118), 2020.
- Zhou et al. *Improving the Transferability of Adversarial Attacks on Face Recognition with Diverse Parameters Augmentation.* CVPR 2025.
