# Adversarial robustness of open-source face verification on LFW: attacks, transfer, and what defenses buy against an adaptive attacker

Technical report, December 2026. Code, data pointers and every result file: this repository. The README holds the full tables; this report gives the argument and the numbers that carry it.

## Abstract

We measure how small L-inf pixel perturbations affect three open-source face verifiers (two FaceNet models trained on different data, and an ArcFace ResNet-50) on LFW pairs at a 1 % false accept rate. White-box PGD flips every correctly decided pair at 4/255 for both goals, impersonation and dodging. Transfer to a model the attacker never queries depends on the attacker more than on the target. Plain PGD from one FaceNet reaches 23.0 % impersonation on ArcFace at 16/255. Adding momentum and input diversity raises that to 36.0 % (paired McNemar p = 6e-6), and dodging to 62 %. We then evaluate defenses against attackers who know them. JPEG re-encoding at quality 10 looks strong against a naive attacker (26 % impersonation at 8/255) and falls to 88.5 % under BPDA. Adversarial fine-tuning on 937 identities is the only defense that holds (27 % at 8/255), at a clean cost larger than its calibrated threshold suggests: 77.0 % TAR at an equal 1 % FAR against 99.2 % undefended. Interpolating the weights of the original and fine-tuned models (WiSE-FT) gives a dial with no retraining. At the same clean cost as JPEG 10 (90 % TAR at 1 % FAR), the 75 % point lets through 61 % of impersonations at 8/255 against 88 % for JPEG 10 under BPDA (p = 5e-13). Every rate comes with a Wilson interval, every comparison with an exact paired test, and the headline cells are repeated over three pair samples and three PGD seeds.

## 1. Introduction

Face verification decides whether two photos show the same person by thresholding the cosine similarity of their embeddings. An attacker who can change the probe image by a few intensity levels per pixel can try two things: get a genuine pair rejected (*dodging*) or an impostor pair accepted (*impersonation*). The second is the access-control threat.

The question has three parts:

1. How easy is the attack when the attacker has the model?
2. Does it still work on a model the attacker has never queried?
3. What does a defense buy once the attacker knows about it?

The answers in the literature are mostly known for image classifiers (Madry et al. 2017; Athalye et al. 2018; Dong et al. 2018; Xie et al. 2019) and for face recognition benchmarks such as RobFR (Yang et al. 2020). This report re-measures them on a small, fully reproducible setup, with the statistics needed to separate findings from noise.

**Contributions.**
- A white-box, transfer and defense evaluation of three open-source verifiers on LFW, with a random-noise control in every cell.
- An ablation of two transfer boosters (MI, DI) on the same pairs, showing that input diversity carries most of the gain, and that boosters beat a second surrogate model.
- A demonstration of the obfuscated-gradient failure of JPEG re-encoding on face verification, and a defense (adversarial fine-tuning) that survives the adaptive attack, with its clean cost measured at equal FAR and with calibration uncertainty.
- A matched-operating-point analysis that separates real robustness from a stricter threshold.
- A weight-interpolation robustness dial that dominates JPEG at equal clean cost.
- An evaluation protocol whose own robustness is checked: random pair samples, three pair seeds, three PGD seeds, PGD-100 and transfer masking checks, and a calibration bootstrap.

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

One surrogate with boosters beats two surrogates without them: clearly for dodging (p <= 5e-7), weakly for impersonation (p = 0.18 at 8/255, 0.041 at 16/255). The earlier conclusion "a different architecture stops most of the attack" is a statement about plain PGD, not about a competent transfer attacker.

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

`train_at.py` fine-tunes `facenet-vggface2` (Madry et al. 2017) on LFW people absent from every evaluation and calibration pair: 4,912 photos of 937 people, 4,000 fresh pairs per epoch, PGD-5 at 8/255 for the worst-case probe. Two earlier attempts on a fixed pair list either broke calibration (26 % test FAR) or lost the robustness; the README keeps their numbers.

White-box PGD is already the adaptive attack here, since nothing is hidden. Impersonation success at 2 / 4 / 8 / 16 /255 is 4.5 / 9.5 / **27.0 %** [21.3, 33.5] / 71.5 %, against 84.5 / 100 / 100 / 100 % undefended. Dodging is defended much less: 89.0 % at 8/255.

**Masking checks** (Athalye et al. 2018; Carlini et al. 2019): transfer from the original model reaches at most 5 % impersonation, far below white-box; PGD-100 adds at most 1.5 points up to 8/255. At 16/255 it adds 5.5 points (71.5 -> 77.0 %, 11 pairs gained, 0 lost, p = 0.001), so PGD-20 has not fully converged at that budget and the 16/255 cell is a lower bound. An attack that kept improving with more steps is the opposite of masking.

### 4.3 The clean cost, measured honestly

The fine-tuned model's threshold is set on 220 impostor pairs, so "1 % FAR" rests on 2 pairs. Three measurements beyond the calibrated TAR:

| Model | TAR at own threshold | 95 % calibration bootstrap, TAR / FAR | Test AUC | TAR at equal 1 % test FAR |
|---|---|---|---|---|
| No defense | 99.2 % | 99.0-99.2 % / 1.0-2.4 % | 0.9985 | 99.2 % |
| Adversarially fine-tuned | 82.6 % | 78.2-90.0 % / 1.4-6.0 % | 0.9823 | **77.0 %** |
| JPEG 10 | 93.2 % | 90.4-95.6 % / 1.2-1.8 % | 0.9960 | 89.6 % |

The bootstrap resamples the calibration pairs 1,000 times and refits the threshold; the equal-FAR TAR uses a threshold fit on the test pairs, which is a comparison, not a deployable calibration. At the same impostor rate the fine-tuned model rejects nearly one genuine user in four, not one in six.

### 4.4 Robustness at matched clean TAR

A stricter threshold makes impersonation harder by itself, and the fine-tuned model's threshold is stricter (0.56 against 0.41). `scores.py` saves the clean and attacked similarity of 100 genuine and 100 impostor pairs for both models; `operating_points.py` then applies any threshold to the same attacked scores.

| Model, threshold | Clean TAR / FAR | Adv. FAR 2/255 | 4/255 | 8/255 |
|---|---|---|---|---|
| vggface2, raised to 75 % TAR | 75 % / 0 % | 23 % [16, 32] | 90 % [83, 95] | 100 % [96, 100] |
| fine-tuned, calibrated (75 % TAR on this sample) | 75 % / 3 % | 9 % [5, 16] | 10 % [6, 17] | 25 % [18, 34] |
| fine-tuned, lowered to 95 % TAR | 95 % / 12 % | 19 % [13, 28] | 32 % [24, 42] | 63 % [53, 72] |

At 2/255 the stricter threshold explains most of the gain: raising the undefended model's threshold alone cuts impersonation from 80 % to 23 %, and the intervals of the two models overlap. From 4/255 up the robustness is real (8/255: 100 % against 25 % at the same clean TAR). There is no threshold at which the fine-tuned model is both accurate and robust: to accept 95 % of genuine pairs it must accept 12 % of impostors, and its adversarial FAR at 8/255 rises to 63 %.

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

The dial is strongly non-linear. Halfway costs 4 TAR points and removes most small-budget attacks (2/255: 84.5 -> 12.5 %) but almost none at 8/255 (94.5 %). The last quarter costs 13 TAR points and halves impersonation at 8/255. Dodging robustness stops improving from 75 % on, while impersonation keeps falling: at every point the fine-tuning protects the access-control direction far more than the evasion one.

## 5. How robust is the evaluation itself?

- **Pair sample.** The first version attacked the first 200 eligible pairs in file order, which is alphabetical by name. Moving to a random sample changed 166 of 186 cells by less than 5 points; the largest move was plain PGD transfer to ArcFace (12.5 -> 23.0 % impersonation at 16/255), which shrank the apparent booster gain from 2.5x to 1.6x.
- **Three pair samples.** The headline runs on pair seeds 0, 1, 2: 55 of 64 cells vary by 5 points or less, the largest range is 8.5 points, and every paired finding holds on every seed (MI + DI over PGD p <= 0.012; BPDA over naive p <= 3e-36). The samples share about 80 of their 200 pairs, so this range is a lower bound on sampling spread.
- **Three PGD seeds** on fixed pairs: 54 of 66 cells vary by 2 points or less, at most 6.5 (a transfer cell). White-box cells are nearly deterministic.
- **Masking checks** pass for the fine-tuned model and the 75 % dial point (section 4.2, 4.5).
- **8-bit rounding** of the adversarial images was not applied here. An independent check during development (arena solution a015) found it changed 1 decision in 2,400 on the old pairs, because the budgets are whole multiples of 1/255.

## 6. Threats to validity

- **One dataset at one operating point.** LFW, 1 % FAR. Deployed systems run at 0.1 % FAR or below, which LFW's 500 test impostor pairs cannot resolve.
- **Pairs share identities,** so the Wilson intervals, which assume independent pairs, are somewhat too narrow.
- **Calibration of the fine-tuned models** rests on 220 impostor pairs (section 4.3). Their attack success rates carry this uncertainty on top of the Wilson intervals; the matched-TAR comparison avoids it.
- **One fine-tuned model,** one training seed. Attempts 1 and 2 were evaluated on the old pair order and their models overwritten.
- **Preprocessing.** No face alignment. ArcFace sees a crop it was not trained on, which may lower its clean accuracy and change transfer rates.
- **Pre-training overlap** with LFW identities was not checked; it affects clean accuracy more than the paired attack comparisons.
- **Multiple comparisons.** Dozens of paired tests are reported. The conclusions in this report rest on p-values below 1e-4, except where stated as weak.

## 7. Related work

Transfer attacks on face recognition beyond MI and DI include Sibling-Attack (Li et al. 2023) and Diverse Parameters Augmentation (Zhou et al. 2025); RobFR (Yang et al. 2020) benchmarks 15 models and 9 defenses and finds adversarial training the most robust, at a clean-accuracy cost. Physical attacks such as adversarial eyeglasses (Sharif et al. 2016) are out of scope here. [docs/state-of-the-art.md](state-of-the-art.md) gives a broader overview.

## 8. Conclusion

A crafted change of 4/255 per pixel controls an undefended FaceNet completely. Against an unseen architecture, plain PGD transfers weakly, but standard boosters raise impersonation transfer to ArcFace to over a third of pairs and dodging to nearly two thirds, so architecture diversity is not a defense against a competent attacker. JPEG re-encoding protects only against attackers who ignore it. Adversarial fine-tuning gives real robustness against impersonation from 4/255, at a clean cost of 22 TAR points at equal FAR with this little training data, and a weight-interpolation dial lets a deployment buy part of that robustness for a fraction of the cost, more cheaply than JPEG.

**Next steps:** adversarial training on a large identity-labelled set (e.g. CASIA-WebFace) to cut the clean cost; aligned faces and a second black-box target; a physical (eyeglasses-patch) attack; face morphing with a detector.

## Reproducibility

Every number above is in a CSV or JSON under `results/`, written by the scripts in this repository; the README's *Run* section lists the commands (steps 1-10). Hardware: one RTX 4060 laptop GPU, 32 GB RAM; ArcFace runs on CPU. A FaceNet attack run takes 1-3 minutes, an ArcFace run 5-8 minutes. `pytest` runs the unit tests (19). `python report.py` prints every rate with its Wilson interval; `python report.py A.csv B.csv` runs the paired test between two per-pair files.

## References

- Athalye, Carlini, Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018.
- Brown, Cai, DasGupta. *Interval Estimation for a Binomial Proportion.* Statistical Science 16(2), 2001.
- Carlini et al. *On Evaluating Adversarial Robustness.* arXiv:1902.06705, 2019.
- Dong et al. *Boosting Adversarial Attacks with Momentum.* CVPR 2018.
- Guo, Rana, Cisse, van der Maaten. *Countering Adversarial Images using Input Transformations.* ICLR 2018.
- Li et al. *Sibling-Attack: Rethinking Transferable Adversarial Attacks against Face Recognition.* CVPR 2023.
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018 (arXiv 2017).
- McNemar. *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.* Psychometrika 12(2), 1947.
- Sharif et al. *Accessorize to a Crime.* CCS 2016.
- Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* JASA 22(158), 1927.
- Wortsman et al. *Robust Fine-Tuning of Zero-Shot Models.* CVPR 2022.
- Xie et al. *Improving Transferability of Adversarial Examples with Input Diversity.* CVPR 2019.
- Yang et al. RobFR, a benchmark of adversarial robustness in face recognition. [arXiv:2007.04118](https://arxiv.org/abs/2007.04118), 2020.
- Zhou et al. *Improving the Transferability of Adversarial Attacks on Face Recognition with Diverse Parameters Augmentation.* CVPR 2025.
