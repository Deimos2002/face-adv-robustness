# Test plan: do the transfer findings hold on models we have never attacked?

Written 7 December 2026, before any of the target models below was downloaded or attacked. Changes after the first attack run go in the *Deviations* section at the end, with the reason.

**Status, 8 December 2026: not carried out.** Steps 1-3 are done (models, loaders, clean baselines) and the analysis script `unseen.py` is written. No attack run finished, because the laptop used for them shut down twice during the first one. There are no attack results on these models, for or against the hypotheses.

## Why

The README's strongest transfer attack (50 % dial point + casia, MI + DI) was found by comparing variants on ArcFace. ArcFace is therefore the model the attack was selected on, and its 62.0 % impersonation at 16/255 may be optimistic. A fair test needs targets that played no part in that choice. Yu et al. (2023) give a reason to expect changes: the ranking of 12 transfer attacks changed, and sometimes reversed, with the source and target models.

## Targets

Chosen for what differs from `arcface-r50` (ResNet-50, WebFace600K), not for expected results:

| Name | Architecture, training data | What differs | File | Download | Licence |
|---|---|---|---|---|---|
| `arcface-mbf` | MobileFaceNet, WebFace600K | architecture only, as far as documented | `w600k_mbf.onnx` in [buffalo_sc.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip) | 15.0 MB | non-commercial research |
| `arcface-r100` | ResNet-100, Glint360K | training data and depth | `glintr100.onnx` in [antelopev2.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip) | 360.7 MB | non-commercial research |
| `adaface-vit` | ViT-Base (patch 8, 24 blocks), AdaFace loss, WebFace4M | no convolutional backbone, other loss | `model.safetensors` in [cvlface_adaface_vit_base_webface4m](https://huggingface.co/minchul/cvlface_adaface_vit_base_webface4m), revision `c6fed2f` | 459.5 MB | none named on the model page ("follow the license of the training dataset"); code repository is MIT |

- **Total download:** 835 MB. SHA-256 of the ViT file: `5fafd6b7d599a3ede5fac5bd1d01ad05e9e93e89b39b7687d4a3bc93ff2aebc0`. GitHub lists no checksum for the two zips; recorded on download: `buffalo_sc.zip` `57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72`, `antelopev2.zip` `8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5`.
- **No remote code.** The ViT's published loader needs `trust_remote_code`. We write the inference-only network in plain PyTorch instead, load the safetensors weights with a strict key match, and never run the repository's code.
- **Weights stay out of git,** as for the other models.
- **Reserve:** [AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) (ResNet-100, Apache 2.0, 260.7 MB) replaces `arcface-r100` only if that file cannot be obtained. No target is replaced because of its results.

**Entry bar, clean pairs only:** at least 95 % TAR at an equal 1 % test FAR (`tar_at_equal_test_far` from `baseline.py`), on the same unaligned 128 x 128 crop as every other model. `arcface-r50` reaches 97.8 %. A model below the bar is reported with its clean numbers and attack results, but left out of the hypotheses: rejecting genuine faces without an attack makes its attack rates hard to interpret.

## Attacks, frozen

Exactly the existing settings: PGD-20, step 2.5 eps / 20, `--momentum 1 --di 0.5` for MI + DI, eps 0, 8 and 16/255, both goals, random-noise control. No setting is changed on the new targets.

| | Surrogates | Boosters |
|---|---|---|
| A1 | vggface2 | none |
| A2 | 50 % dial point | none |
| A3 | vggface2 + casia | none |
| A4 | vggface2 + casia | MI + DI |
| A5 | 50 % dial point + casia | MI + DI |

**Pairs:** every test pair the target decides correctly (`--n 500`, at most 500 per goal), not a sample of 200. This removes the pair seed as a source of variation. Each target keeps its own threshold, set at 1 % FAR on the LFW train pairs.

## Hypotheses

All at 16/255, the budget where the effects were found:

- **H1, boosters help:** A4 beats A3 on impersonation.
- **H2, a half-robust surrogate helps:** A2 beats A1 on dodging.
- **H3, the two combine:** A5 beats A4 on impersonation.

**Test:** exact two-sided McNemar on the same pairs, for each hypothesis and each target that passes the bar. With three targets that is 9 tests, corrected together with Holm's method at 0.05.

**A hypothesis repeats on a target** if the gain is positive and its corrected p-value is below 0.05. Wording is fixed now:

| Result | What the README will say |
|---|---|
| repeats on every target, with at least two targets past the bar | "holds on the unseen models tested" |
| repeats on some | "holds on X, not shown on Y", naming the models |
| repeats on none | "found on ArcFace only", and the headline is changed |

A non-significant result is reported as "not shown", with the gain and its 95 % bootstrap interval (10,000 resamples of the pairs, seed 0), not as "no effect".

**Power,** estimated from the ArcFace pair files, at the strictest Holm step (0.05 / 9) and treating pairs as independent:

| | Gain on ArcFace | 200 pairs, full / half the gain | 480 pairs, full / half the gain |
|---|---|---|---|
| H1 | +20.5 points | 1.00 / 0.88 | 1.00 / 1.00 |
| H2 | +45.8 points | 1.00 / 1.00 | 1.00 / 1.00 |
| H3 | +10.5 points | 0.77 / 0.20 | 1.00 / 0.67 |

So H3 can be missed if the true gain is half of what ArcFace showed. The gains pool the pairs of the seeds that were run (H1: 200 pairs, H2: 389, H3: 392).

**Expectations, stated so they can be wrong:** MobileFaceNet is the easiest target (RobFR found light models easy to attack by transfer) and the ViT the hardest (Yu et al. found transfer between model types lower than within one).

## Also reported, without a pass or fail

- Every rate with its Wilson interval and noise control, at 8 and 16/255, both goals, all five attacks.
- The share of impostor pairs A5 breaks on every target at once, among pairs all targets decide correctly (protocol 3 of Yu et al.).
- A4 and A5 repeated with `--pgd-seed 1`.

## What this cannot show

- **All face models.** Three more targets support a statement about these models.
- **Causes.** `arcface-r100` changes depth and data together; `adaface-vit` changes architecture, loss and data.
- **Independence.** Three of the four black-box models come from InsightFace, and the WebFace sets behind three of them probably overlap (not checked).
- **Real pipelines.** There is no face detection or alignment. Croft et al. (2025) found that the choice of face detector alone can cut attack success by up to 78 %.
- **Stricter operating points.** Published face attacks often count success at 0.1 % FAR (e.g. Zhong & Deng 2020). LFW's 1,100 training impostors would leave one pair above that threshold.
- **New pairs.** The models are new, but the LFW test pairs are the ones used before.

## Steps

1. Download the three files and record their checksums.
2. Add the models to `common.py`, with tests for the ViT's output shape and strict weight loading. Commit.
3. Run `baseline.py` on each and apply the entry bar. Commit the clean results before any attack.
4. Run A1-A5 on each target, then the `--pgd-seed 1` repeats: 21 runs, roughly 4-6 hours (estimate; ArcFace runs on CPU).
5. Write a small script for the 9 tests, Holm correction and bootstrap intervals, with a test. Update the README and report using the wording above.

## Deviations

- **8 December 2026, before any attack result existed:** the PC crashed during the first run, and the batch was restarted from the beginning. ONNX models now run with denormal numbers treated as zero, for speed. On 64 test images the embeddings of all three ONNX models are bit-identical with and without it.
- **8 December 2026:** the PC shut down again during the first run of the restarted batch. Steps 4 and 5 are on hold.

## References

- Croft, Du, Joseph, Kumar. *Investigating Adversarial Robustness against Preprocessing used in Blackbox Face Recognition.* 2025, [arXiv:2510.17169](https://arxiv.org/abs/2510.17169).
- Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics 6(2), 1979.
- Yang et al. *RobFR: Benchmarking Adversarial Robustness on Face Recognition.* [arXiv:2007.04118](https://arxiv.org/abs/2007.04118).
- Yu, Gu, Li, Torr. *Reliable Evaluation of Adversarial Transferability.* 2023, [arXiv:2306.08565](https://arxiv.org/abs/2306.08565).
- Zhong, Deng. *Towards Transferable Adversarial Attack against Deep Face Recognition.* 2020, [arXiv:2004.05790](https://arxiv.org/abs/2004.05790).
